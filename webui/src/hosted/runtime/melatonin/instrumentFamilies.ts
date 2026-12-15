// Which instruments one generation on melatonin measures, from the session's state when it
// starts: the attached probes, each family's live switch and the installed packs. Each family's
// reads live beside this file (`geometryReads.ts`, …); `instrumentReads.ts` drives them.

import type { BrowserFeasibilityCorePackCompiler } from "../browserCorePack";
import type { BrowserInstrumentRuntime } from "../browserInstrumentRuntime";
import { GenerationMeasurements, type FamilyReads, type MeasurementBindings } from "./instrumentReads";
import { geometryReads } from "./geometryReads";
import type { MelatoninGenerationPlan } from "./melatoninGeneration";

/** What a family's reads are built from. */
export interface InstrumentFamilyContext {
  readonly compiler: BrowserFeasibilityCorePackCompiler;
  /** The session's instruments (live switches beyond geometry's), when the session has them. */
  readonly instruments: BrowserInstrumentRuntime | null;
  readonly plan: MelatoninGenerationPlan;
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
export const INSTRUMENT_FAMILIES: readonly InstrumentFamilyFactory[] = [geometryFamily];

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
