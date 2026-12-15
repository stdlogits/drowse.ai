// Which instruments one generation on melatonin measures, from the session's state when it
// starts: the attached probes, each family's live switch and the installed packs. Each family's
// reads live beside this file (`geometryReads.ts`, `rlensReads.ts`, `saeReads.ts`, …);
// `instrumentReads.ts` drives them.

import type { MelatoninModel } from "@stdlogits/melatonin";
import type { BrowserFeasibilityCorePackCompiler, BrowserProbeGateSource } from "../browserCorePack";
import type { BrowserInstrumentRuntime } from "../browserInstrumentRuntime";
import { GenerationMeasurements, type FamilyReads, type MeasurementBindings } from "./instrumentReads";
import { geometryReads } from "./geometryReads";
import type { MelatoninGenerationPlan } from "./melatoninGeneration";
import type { ResidentReadouts } from "./residentReadouts";
import { jlensGate, rlensFamily } from "./rlensReads";
import { saeFamily, saeGate } from "./saeReads";
import type { ResidualGatePort } from "./steering";

/** What a family's reads are built from. */
export interface InstrumentFamilyContext {
  readonly compiler: BrowserFeasibilityCorePackCompiler;
  /** The session's instruments (live switches beyond geometry's), when the session has them. */
  readonly instruments: BrowserInstrumentRuntime | null;
  /** The loaded model (its lens reads and SAE run on it), absent in a scripted runtime. */
  readonly model: MelatoninModel | null;
  readonly plan: MelatoninGenerationPlan;
  /** The live lens and SAE readouts' device state (the R lens's matrices, the SAE encoder),
   *  absent where the engine has none. */
  readonly readouts?: ResidentReadouts | null;
  /** A token id's text (native `decode_id`: `tokenizer.decode([id])`). */
  readonly tokenText?: (id: number) => string;
}

export type InstrumentFamilyFactory = (
  context: InstrumentFamilyContext,
) => FamilyReads | null | Promise<FamilyReads | null>;

/** The geometry family: every attached geometry probe drowse-core can read. */
const geometryFamily: InstrumentFamilyFactory = ({ compiler, plan }) =>
  geometryReads(compiler.geometryReadPorts(), {
    live: compiler.geometryLiveEnabled(),
    subspace: plan.sampling?.persist_subspace_coords === true,
    nLayers: compiler.layerCount(),
  });

/** The families every generation consults, in envelope order. */
export const INSTRUMENT_FAMILIES: readonly InstrumentFamilyFactory[] = [geometryFamily, rlensFamily, saeFamily];

/** What a probe gate's reading is built from. */
export interface ProbeGateContext {
  /** The compiler serving the session now (a manifold refresh replaces it). */
  compiler(): BrowserFeasibilityCorePackCompiler;
  readonly model: MelatoninModel | null;
  /** The engine's lens and SAE readouts (the backend's, once loaded). */
  readouts?(): ResidentReadouts | null;
}

type GatedProbe = Parameters<BrowserProbeGateSource>[0];

/** A family's gate reading of one attached probe, or null when the family does not read it. */
export type ProbeGateFactory = (probe: GatedProbe, context: ProbeGateContext) => ResidualGatePort | null;

/** The families whose attached probes a gate can read (beyond geometry and units, which the
 *  compiler binds itself). */
export const PROBE_GATES: readonly ProbeGateFactory[] = [jlensGate, saeGate];

/** The compiler's probe gates (`setProbeGates`): the first family that reads the probe. */
export function probeGateSource(
  context: ProbeGateContext,
  factories: readonly ProbeGateFactory[] = PROBE_GATES,
): BrowserProbeGateSource {
  return (probe) => {
    for (const factory of factories) {
      const port = factory(probe, context);
      if (port !== null) return port;
    }
    return null;
  };
}

/** One generation's measurements, or null when no family reads anything. */
export async function generationMeasurements(
  context: InstrumentFamilyContext,
  specialTokenIds: readonly number[],
  factories: readonly InstrumentFamilyFactory[] = INSTRUMENT_FAMILIES,
): Promise<GenerationMeasurements | null> {
  const families: FamilyReads[] = [];
  for (const factory of factories) {
    const family = await factory(context);
    if (family !== null) families.push(family);
  }
  if (families.length === 0) return null;
  const { plan, compiler } = context;
  const descriptor = compiler.instrumentDescriptor();
  const bindings: MeasurementBindings = {
    steering: plan.steeringExpression ?? null,
    lensSources: { R: descriptor.jlens?.source ?? null },
    sae: { source: descriptor.sae?.source ?? null, layer: descriptor.sae?.layer ?? null },
  };
  const measurements = new GenerationMeasurements(families, {
    bindings,
    returnAggregate: plan.sampling?.return_probe_readings !== false,
    specialTokenIds: plan.measurementSpecialTokenIds ?? specialTokenIds,
    ...(plan.measurementStartRawIndex === undefined ? {} : { startRawIndex: plan.measurementStartRawIndex }),
    ...(plan.measurementTargetRawIndex === undefined ? {} : { targetRawIndex: plan.measurementTargetRawIndex }),
  });
  return measurements.active ? measurements : null;
}
