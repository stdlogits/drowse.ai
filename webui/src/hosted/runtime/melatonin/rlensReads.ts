// The R-lens family's reads on melatonin: the live workspace readout (native
// `live_readout_step`: per live layer the top tokens of `softmax(W_U · norm(J_L h))`, and the
// layer-aggregated chips `strength(v) = mean_L p_L(v)` with their depth moments) and the attached
// `jlens/<word>` probes' readings (`score_probes`: the mean over layers of the word's exact
// probability), through the resident `J_L` matrices (`residentReadouts.ts`).
//
// Each read is one `lensReadLayers` call over its layers: the live readout's carries the
// per-layer top tokens, every probe token's probability and the exact full-vocabulary aggregate
// with each chip's per-layer probabilities (its depth moments); a probe reading's or a gate's
// asks for the probe tokens alone.
//
// Which layers: the token envelope's readings read the live layers a probe was fitted on (native
// `score_probes_from_rows`); the aggregate's and a gate's read every probe layer. With the lens
// not live the readings ride the aggregate alone, read once from its selected forward's rows.

import type {
  LensAggregateTokenJSON,
  LensReadoutBlockJSON,
  LensReadoutLayerJSON,
  ProbeInfo,
  ScalarReadingJSON,
} from "@stdlogits/drowse/webui/lib/types";
import { roundReading } from "../measurementRows";
import type { FamilyForward, FamilyReads, ForwardRows, MeasurementParts } from "./instrumentReads";
import type { InstrumentFamilyFactory, ProbeGateFactory } from "./instrumentFamilies";
import { LENS_TOP_K_MAX, readProbeProb, type LensLayersRead, type ResidentLens } from "./residentReadouts";
import type { ResidualGatePort } from "./steering";

export const UNIT_MEAN_TOKEN_PROBABILITY = "mean_token_probability";

type JlensProbe = Extract<ProbeInfo, { family: "lens" }> & { token_id: number };

/** An attached `jlens/` probe this family reads. */
export function isJlensProbe(probe: ProbeInfo): probe is JlensProbe {
  return probe.family === "lens" && probe.namespace === "jlens" && probe.token_id !== null;
}

/** The live readout of one forward: per-layer rows, aggregate chips, and every probe token's
 *  exact probability at each read layer. */
export interface LensReadout {
  readonly readout: LensReadoutBlockJSON;
  /** `layer → token id → p` for the probe ids passed in. */
  readonly probeProbs: ReadonlyMap<number, ReadonlyMap<number, number>>;
}

export interface LensReadoutOptions {
  /** The live layers, ascending. */
  layers: readonly number[];
  /** Each layer's residual. */
  row(layer: number): ArrayLike<number>;
  /** The readout's width (per layer and aggregate). */
  width: number;
  /** The probe tokens whose exact probabilities ride the read. */
  probeIds: readonly number[];
  /** The model's layer count (the depth denominator). */
  nLayers: number;
  tokenText(id: number): string;
}

/** The width a read asks for: within the vocabulary and melatonin's bound. */
function clampWidth(lens: ResidentLens, width: number): number {
  return Math.max(1, Math.min(Math.floor(width), lens.maxTopK));
}

/** Native `live_readout_step` over `lens`, exact, in one read. */
export async function lensReadout(lens: ResidentLens, options: LensReadoutOptions): Promise<LensReadout> {
  const { layers, nLayers, tokenText } = options;
  const w = clampWidth(lens, options.width);
  const read = await lens.read({ layers, row: options.row, topK: w, probeIds: options.probeIds, aggregateTopW: w });
  const n = layers.length;
  const depths = layers.map((layer) => layerDepth(layer, nLayers));
  const chips = read.aggregate!;
  const aggregate: LensAggregateTokenJSON[] = [];
  for (let i = 0; i < Math.min(w, chips.topW); i += 1) {
    const id = chips.ids[i];
    const { center, spread } = depthMoments(Array.from(chips.perLayerProbs.subarray(i * n, (i + 1) * n)), depths);
    aggregate.push({ token: tokenText(id), id, strength: chips.strengths[i], com: Math.fround(center), spread: Math.fround(spread) });
  }
  const perLayer: LensReadoutLayerJSON[] = layers.map((layer, l) => {
    const tokens = [];
    for (let i = 0; i < Math.min(w, read.topK); i += 1) {
      const id = read.topIds[l * read.topK + i];
      tokens.push({ token: tokenText(id), id, logprob: Math.log(Math.max(read.topProbs[l * read.topK + i], 1e-45)) });
    }
    return { layer, tokens };
  });
  return { readout: { layers: perLayer, aggregate }, probeProbs: probeTable(read, options.probeIds) };
}

/** `layer → token id → p` over `ids` from one read. */
function probeTable(read: LensLayersRead, ids: readonly number[]): Map<number, ReadonlyMap<number, number>> {
  return new Map(read.layers.map((layer, l) => [layer, new Map(ids.map((id) => [id, readProbeProb(read, l, id)]))]));
}

/** Native `_depth_moments` of one token over the read layers. */
export function depthMoments(p: readonly number[], depths: readonly number[]): { center: number; spread: number } {
  let total = 0;
  for (const value of p) total += value;
  const mass = Math.max(total, 1e-12);
  let center = 0;
  p.forEach((value, i) => { center += value * depths[i]; });
  center /= mass;
  let variance = 0;
  p.forEach((value, i) => { variance += value * (depths[i] - center) ** 2; });
  return { center, spread: Math.sqrt(Math.max(variance / mass, 0)) };
}

export function layerDepth(layer: number, nLayers: number): number {
  return nLayers <= 1 ? 0 : layer / (nLayers - 1);
}

/** A `jlens/` probe's reading from its per-layer probabilities (native `token_readout_rows` +
 *  `ScalarReading`, rounded as the wire rounds it), and the exact value a gate reads. */
export function jlensReading(
  perLayer: readonly (readonly [number, number])[],
  nLayers: number,
): { reading: ScalarReadingJSON; value: number } {
  const p = perLayer.map(([, value]) => value);
  let sum = 0;
  for (const value of p) sum += value;
  const value = sum / p.length;
  const { center, spread } = depthMoments(p, perLayer.map(([layer]) => layerDepth(layer, nLayers)));
  return {
    value,
    reading: {
      value: roundReading(value),
      unit: UNIT_MEAN_TOKEN_PROBABILITY,
      per_layer: Object.fromEntries(perLayer.map(([layer, prob]) => [String(layer), roundReading(prob)])),
      depth: { center: [roundReading(center)], spread: [roundReading(spread)], basis: "readout_probability_mass" },
    },
  };
}

/** Each probe token's exact probability at `layers`, in one read (a gate's memoized read of the
 *  same rows serves it). */
async function probeProbabilities(
  lens: ResidentLens,
  rows: ForwardRows,
  layers: readonly number[],
  probeIds: readonly number[],
): Promise<Map<number, ReadonlyMap<number, number>>> {
  if (layers.length === 0) return new Map();
  const read = await lens.read({ layers, row: (layer) => rows.row(layer), topK: 1, probeIds });
  return probeTable(read, probeIds);
}

function readings(
  probes: readonly JlensProbe[],
  probs: ReadonlyMap<number, ReadonlyMap<number, number>>,
  restrict: ReadonlySet<number> | null,
  nLayers: number,
): Record<string, ScalarReadingJSON> {
  const out: Record<string, ScalarReadingJSON> = {};
  for (const probe of probes) {
    const layers = [...probe.layers]
      .filter((layer) => (restrict === null || restrict.has(layer)) && probs.has(layer))
      .sort((left, right) => left - right);
    if (layers.length === 0) continue;
    out[probe.name] = jlensReading(layers.map((layer) => [layer, probs.get(layer)!.get(probe.token_id)!]), nLayers).reading;
  }
  return out;
}

/** The readout's width: a token readout's `topK` (native default 8), else the generation's
 *  alternatives (`return_top_k || 8`), within `[1, 256]`. */
export function readoutWidth(plan: { readoutTopK?: number; readoutFamily?: string; sampling?: { return_top_k?: number | null } | null }): number {
  const width = plan.readoutTopK ?? (plan.readoutFamily !== undefined ? 8 : plan.sampling?.return_top_k || 8);
  return Math.max(1, Math.min(LENS_TOP_K_MAX, Math.floor(width)));
}

/** The R-lens family: the live readout while the lens is live (or a token readout replays it),
 *  and the attached `jlens/` probes' readings. */
export const rlensFamily: InstrumentFamilyFactory = ({ compiler, instruments, plan, readouts, tokenText }) => {
  if (plan.readoutFamily !== undefined && plan.readoutFamily !== "lens") return null;
  const lens = readouts?.rlens() ?? null;
  if (lens === null) return null;
  const probes = compiler.listProbes().filter(isJlensProbe);
  const probeIds = [...new Set(probes.map((probe) => probe.token_id))].sort((left, right) => left - right);
  const replay = plan.readoutFamily === "lens";
  const fitted = new Set(lens.layers);
  const live = replay
    ? [...(plan.readoutLayers ?? lens.layers)]
    : instruments?.lensLiveEnabled() === true
      ? [...(instruments.lensLiveLayers() ?? lens.layers)]
      : null;
  const readoutLayers = live === null ? null : live.filter((layer) => fitted.has(layer)).sort((a, b) => a - b);
  const width = readoutWidth(plan);
  lens.plan = {
    live: readoutLayers === null || readoutLayers.length === 0 ? null : { layers: readoutLayers, width: clampWidth(lens, width) },
    probeIds,
  };
  if ((readoutLayers === null || readoutLayers.length === 0) && probes.length === 0) return null;
  const probeLayers = [...new Set(probes.flatMap((probe) => probe.layers))]
    .filter((layer) => fitted.has(layer))
    .sort((left, right) => left - right);
  const nLayers = compiler.layerCount();
  const text = tokenText ?? ((id: number) => `<${id}>`);
  const allReadings = async (rows: ForwardRows): Promise<Record<string, ScalarReadingJSON>> =>
    readings(probes, await probeProbabilities(lens, rows, probeLayers, probeIds), null, nLayers);
  // A probe fitted beyond the live layers: the aggregate (and a token readout) reads them all.
  const narrowed = readoutLayers !== null && probeLayers.some((layer) => !readoutLayers.includes(layer));
  return {
    layers: [...new Set([...(readoutLayers ?? []), ...probeLayers])].sort((a, b) => a - b),
    async forward(rows: ForwardRows, display: boolean): Promise<FamilyForward> {
      if (!display) return {};
      if (readoutLayers === null || readoutLayers.length === 0) return probes.length > 0 ? { deferred: true } : {};
      const measured = await lensReadout(lens, {
        layers: readoutLayers,
        row: (layer) => rows.row(layer),
        width,
        probeIds,
        nLayers,
        tokenText: text,
      });
      const token: MeasurementParts = { lensReadout: measured.readout };
      if (probes.length > 0) {
        // A token readout scores every probe layer (native `score_probes`); the live token, the
        // live layers it read.
        token.lensReadings = replay && narrowed
          ? await allReadings(rows)
          : readings(probes, measured.probeProbs, new Set(readoutLayers), nLayers);
      }
      return narrowed && probes.length > 0 && !replay ? { token, deferred: true } : { token };
    },
    async aggregate(rows: ForwardRows): Promise<MeasurementParts> {
      return { lensReadings: await allReadings(rows) };
    },
  } satisfies FamilyReads;
};

/** A gate on an attached `jlens/` probe: the mean over its layers of its token's exact
 *  probability, under the keys `name` and `name[0]` (native `scalar_gate_keys`). */
export const jlensGate: ProbeGateFactory = (probe, context) => {
  if (!isJlensProbe(probe)) return null;
  const readouts = context.readouts?.() ?? null;
  if (readouts === null) return null;
  const tokenId = probe.token_id;
  const layers = [...probe.layers].sort((left, right) => left - right);
  const port: ResidualGatePort = {
    layers,
    async gateValue(hidden, key) {
      if (key !== probe.name && key !== `${probe.name}[0]`) return undefined;
      const lens = readouts.rlens();
      if (lens === null) return undefined;
      // Read every attached probe's token, at the live readout's shape when the live layers are
      // this probe's: the forward's envelope (and another gate's) then reuses this read.
      const plan = lens.plan;
      const probeIds = plan === null ? [tokenId] : plan.probeIds.includes(tokenId) ? plan.probeIds : [...plan.probeIds, tokenId];
      const live = plan?.live ?? null;
      const shared = live !== null && live.layers.length === layers.length && live.layers.every((layer, l) => layer === layers[l]);
      const read = await lens.read({
        layers,
        row: (layer) => layerRow(hidden, layer),
        probeIds,
        ...(shared ? { topK: live.width, aggregateTopW: live.width } : { topK: 1 }),
      });
      let sum = 0;
      for (let l = 0; l < layers.length; l += 1) sum += readProbeProb(read, l, tokenId);
      return sum / layers.length;
    },
  };
  return port;
};

function layerRow(hidden: Parameters<ResidualGatePort["gateValue"]>[0], layer: number): ArrayLike<number> {
  const row = hidden instanceof Map ? hidden.get(layer) : (hidden as Record<number, ArrayLike<number>>)[layer];
  if (row === undefined) {
    throw Object.assign(new Error(`a jlens gate read no residual at layer ${layer}`), {
      code: "MEASUREMENT_READBACK_MISSING",
      status: 500,
      recoverable: false,
    });
  }
  return row;
}
