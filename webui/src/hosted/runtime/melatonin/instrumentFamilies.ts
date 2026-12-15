// Which instruments one generation on melatonin measures, from the session's state when it
// starts: the attached probes, each family's live switch and the installed packs. Each family's
// reads live beside this file (`geometryReads.ts`, `rlensReads.ts`, `slensReads.ts`,
// `saeReads.ts`, `unitReads.ts`, …);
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
import { compilerSlensReader, slensGatePort, slensProbes, slensReads } from "./slensReads";
import { melatoninSites, type ResidualGatePort, type SteeringModelPort, type UnitGatePort } from "./steering";
import { rawUnitGateSpecs, unitReads } from "./unitReads";
import type { UnitRef } from "../units/unitReader";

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
  /** The loaded model's unit gates (`MelatoninRuntime.unitGates`): a unit probe's raw firing is
   *  its scale-1 gate's reading. Absent in a scripted runtime. */
  readonly unitGates?: UnitGateBuilder;
}

/** `MelatoninRuntime.unitGates`: each spec's gate on the loaded model, by key. */
export type UnitGateBuilder = (
  specs: ReadonlyMap<string, { readonly unit: UnitRef; readonly scale: readonly number[] }>,
) => Promise<Map<string, UnitGatePort>>;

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

/** The `slens/` probes: per token while the lens family is live, else once for the aggregate. */
const slensFamily: InstrumentFamilyFactory = ({ compiler, instruments, model }) => {
  const probes = slensProbes(compiler.listProbes());
  if (probes.size === 0) return null;
  const reader = compilerSlensReader(compiler, model);
  return reader === null ? null : slensReads(probes, reader, { live: instruments?.lensLiveEnabled() ?? false });
};

/** Each loaded model's scale-1 unit gates (a head's gram is read off the device once), by unit. */
const rawUnitGates = new WeakMap<object, Map<string, Promise<UnitGatePort | undefined>>>();

/** The attached unit probes: per token while units are live (native's default), and in the
 *  aggregate either way. */
const unitsFamily: InstrumentFamilyFactory = async ({ compiler, instruments, model, unitGates }) => {
  const probes = compiler.unitProbeTaps();
  if (probes.size === 0 || model === null || unitGates === undefined) return null;
  const specs = rawUnitGateSpecs(probes);
  let cache = rawUnitGates.get(model);
  if (cache === undefined) rawUnitGates.set(model, cache = new Map());
  const missing = new Map([...specs].filter(([key]) => !cache.has(key)));
  if (missing.size > 0) {
    const built = unitGates(missing);
    for (const key of missing.keys()) {
      const gate = built.then((gates) => gates.get(key));
      gate.catch(() => cache.delete(key));
      cache.set(key, gate);
    }
  }
  const raw = new Map<string, UnitGatePort>();
  for (const key of specs.keys()) {
    const gate = await cache.get(key)!;
    if (gate !== undefined) raw.set(key, gate);
  }
  return unitReads(probes, raw, {
    live: instruments?.unitsLiveEnabled() ?? true,
    nLayers: compiler.layerCount(),
    sites: melatoninSites(model as unknown as SteeringModelPort),
  });
};

/** The families every generation consults, in envelope order. */
export const INSTRUMENT_FAMILIES: readonly InstrumentFamilyFactory[] = [
  geometryFamily, rlensFamily, slensFamily, saeFamily, unitsFamily,
];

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

/** An `slens/` probe's value from the S lens on the host. */
const slensGate: ProbeGateFactory = (probe, context) => {
  if (probe.family !== "lens" || probe.namespace !== "slens" || probe.token_id === null) return null;
  const reader = compilerSlensReader(context.compiler(), context.model);
  return reader === null ? null : slensGatePort(probe.name, probe.token_id, reader);
};

/** The families whose attached probes a gate can read (beyond geometry and units, which the
 *  compiler binds itself). */
export const PROBE_GATES: readonly ProbeGateFactory[] = [jlensGate, slensGate, saeGate];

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
  content: { readonly skipIds: Iterable<number>; decode(id: number): string },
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
    lensSources: { R: descriptor.jlens?.source ?? null, S: compiler.instrumentRegistry().lensSource("S") },
    sae: { source: descriptor.sae?.source ?? null, layer: descriptor.sae?.layer ?? null },
  };
  const measurements = new GenerationMeasurements(families, {
    bindings,
    returnAggregate: plan.sampling?.return_probe_readings !== false,
    contentSkipIds: plan.measurementSpecialTokenIds ?? content.skipIds,
    decode: content.decode,
    ...(plan.measurementStartRawIndex === undefined ? {} : { startRawIndex: plan.measurementStartRawIndex }),
    ...(plan.measurementTargetRawIndex === undefined ? {} : { targetRawIndex: plan.measurementTargetRawIndex }),
  });
  return measurements.active ? measurements : null;
}
