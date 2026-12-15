// The R-lens family's reads on melatonin: the live workspace readout (native
// `live_readout_step`: per live layer the top tokens of `softmax(W_U · norm(J_L h))`, and the
// layer-aggregated chips `strength(v) = mean_L p_L(v)` with their depth moments) and the attached
// `jlens/<word>` probes' readings (`score_probes`: the mean over layers of the word's exact
// probability), through the resident `J_L` matrices (`residentReadouts.ts`).
//
// melatonin's `lensRead` returns one layer's top-k and the probabilities of named tokens, never a
// full probability row, so the aggregate is made exact in two passes (the certificate is in
// `lensReadout`): pass 1 reads every live layer's top `K1` (64, then 256) with the probe tokens;
// their bounds prove which tokens can reach the aggregate's top `w`; pass 2 reads those tokens'
// exact probabilities where pass 1 did not see them.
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
import type { LayerLensRead, ResidentLens } from "./residentReadouts";
import type { ResidualGatePort } from "./steering";

export const UNIT_MEAN_TOKEN_PROBABILITY = "mean_token_probability";

/** Pass 1's width before the certificate asks for more. */
export const LENS_PASS1_TOP_K = 64;
/** melatonin's exact top-k bound (and native's readout cap). */
export const LENS_TOP_K_MAX = 256;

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
  /** Whether the aggregate's top `w` was proven exact (always, short of a very flat one). */
  readonly certified: boolean;
}

export interface LensReadoutOptions {
  /** The live layers, ascending. */
  layers: readonly number[];
  /** Each layer's residual. */
  row(layer: number): ArrayLike<number>;
  /** The readout's width (per layer and aggregate). */
  width: number;
  /** The probe tokens whose exact probabilities ride pass 1. */
  probeIds: readonly number[];
  /** The model's layer count (the depth denominator). */
  nLayers: number;
  tokenText(id: number): string;
}

/** Native `live_readout_step` over `lens`, exact. */
export async function lensReadout(lens: ResidentLens, options: LensReadoutOptions): Promise<LensReadout> {
  const { layers, width, probeIds, nLayers } = options;
  const n = layers.length;
  const cap = Math.min(LENS_TOP_K_MAX, lens.vocabSize);
  const w = Math.max(1, Math.min(width, cap));
  const pass1 = (k: number) => Promise.all(layers.map((layer) => lens.read(layer, options.row(layer), k, probeIds)));
  let k1 = Math.min(Math.max(LENS_PASS1_TOP_K, w), cap);
  let reads = await pass1(k1);
  let bounds = aggregateBounds(reads, w, lens.vocabSize);
  if (!bounds.certified && k1 < cap) {
    k1 = cap;
    reads = await pass1(k1);
    bounds = aggregateBounds(reads, w, lens.vocabSize);
  }
  if (!bounds.certified) lens.warnUncertified(w);
  // Pass 2: the candidates' probabilities where pass 1 did not see them.
  const { known, candidates } = bounds;
  await Promise.all(layers.map(async (layer, l) => {
    const missing = candidates.filter((id) => known.get(id)![l] === undefined);
    if (missing.length === 0) return;
    const read = await lens.read(layer, options.row(layer), 1, missing, false);
    for (const id of missing) known.get(id)![l] = read.probes.get(id)!;
  }));
  const depths = layers.map((layer) => layerDepth(layer, nLayers));
  const chips = candidates
    .map((id) => {
      const p = known.get(id)! as number[];
      let sum = 0;
      for (const value of p) sum += value;
      return { id, p, strength: sum / n };
    })
    .sort((left, right) => right.strength - left.strength || left.id - right.id)
    .slice(0, w);
  const aggregate: LensAggregateTokenJSON[] = chips.map(({ id, p, strength }) => {
    const { center, spread } = depthMoments(p, depths);
    return {
      token: options.tokenText(id),
      id,
      strength: Math.fround(strength),
      com: Math.fround(center),
      spread: Math.fround(spread),
    };
  });
  const perLayer: LensReadoutLayerJSON[] = layers.map((layer, l) => {
    const read = reads[l];
    const count = Math.min(w, read.topIds.length);
    const tokens = [];
    for (let i = 0; i < count; i += 1) {
      const id = read.topIds[i];
      tokens.push({ token: options.tokenText(id), id, logprob: Math.log(Math.max(read.topProbs[i], 1e-45)) });
    }
    return { layer, tokens };
  });
  const probeProbs = new Map<number, ReadonlyMap<number, number>>();
  layers.forEach((layer, l) => probeProbs.set(layer, reads[l].probes));
  return { readout: { layers: perLayer, aggregate }, probeProbs, certified: bounds.certified };
}

/** Pass 1's certificate. Over `C` (every token a layer's top list or the probes saw), with `τ_l`
 *  the smallest probability layer `l` listed: `lb(v)` sums what was seen, `ub(v)` adds `τ_l` for
 *  each layer that did not see `v`, and a token outside `C` has strength at most `B = mean τ_l`.
 *  With `θ` the `w`-th largest `lb`, `B < θ` proves the true top `w` lies in `C′ = {ub ≥ θ}`
 *  (a token with strength below `θ` is beaten by the `w` tokens whose `lb ≥ θ`). */
export function aggregateBounds(
  reads: readonly LayerLensRead[],
  width: number,
  vocabSize: number,
): { certified: boolean; known: Map<number, (number | undefined)[]>; candidates: number[] } {
  const n = reads.length;
  const known = new Map<number, (number | undefined)[]>();
  const tau = new Float64Array(n);
  reads.forEach((read, l) => {
    const see = (id: number, p: number) => {
      let row = known.get(id);
      if (row === undefined) {
        row = new Array<number | undefined>(n).fill(undefined);
        known.set(id, row);
      }
      row[l] = p;
    };
    for (let i = 0; i < read.topIds.length; i += 1) see(read.topIds[i], read.topProbs[i]);
    for (const [id, p] of read.probes) see(id, p);
    // A complete list leaves nothing unseen.
    tau[l] = read.topIds.length >= vocabSize ? 0 : read.topProbs[read.topIds.length - 1] ?? 0;
  });
  let tauSum = 0;
  for (const value of tau) tauSum += value;
  const bound = tauSum / n;
  const lower = new Map<number, number>();
  const upper = new Map<number, number>();
  for (const [id, row] of known) {
    let lb = 0;
    let missing = 0;
    row.forEach((p, l) => {
      if (p === undefined) missing += tau[l];
      else lb += p;
    });
    lower.set(id, lb / n);
    upper.set(id, (lb + missing) / n);
  }
  const ranked = [...lower.values()].sort((left, right) => right - left);
  const theta = ranked.length >= width ? ranked[width - 1] : -Infinity;
  const certified = ranked.length >= width && bound < theta;
  const candidates = [...known.keys()].filter((id) => upper.get(id)! >= theta);
  return { certified, known, candidates };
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

/** Each probe token's exact probability at `layers` (a memoized read serves a layer the live
 *  readout or a gate already read). */
async function probeProbabilities(
  lens: ResidentLens,
  rows: ForwardRows,
  layers: readonly number[],
  probeIds: readonly number[],
  topK: number,
): Promise<Map<number, ReadonlyMap<number, number>>> {
  const reads = await Promise.all(layers.map((layer) => lens.read(layer, rows.row(layer), topK, probeIds)));
  return new Map(layers.map((layer, l) => [layer, reads[l].probes]));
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
  lens.shape = readoutLayers === null || readoutLayers.length === 0 ? null : {
    layers: new Set(readoutLayers),
    topK: Math.min(Math.max(LENS_PASS1_TOP_K, width), LENS_TOP_K_MAX),
    probeIds,
  };
  if ((readoutLayers === null || readoutLayers.length === 0) && probes.length === 0) return null;
  const probeLayers = [...new Set(probes.flatMap((probe) => probe.layers))].filter((layer) => fitted.has(layer));
  const nLayers = compiler.layerCount();
  const text = tokenText ?? ((id: number) => `<${id}>`);
  const allReadings = async (rows: ForwardRows): Promise<Record<string, ScalarReadingJSON>> =>
    readings(probes, await probeProbabilities(lens, rows, probeLayers, probeIds, 1), null, nLayers);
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
      const shape = lens.shape;
      const p = await Promise.all(layers.map(async (layer) => {
        // Read the live readout's pass-1 shape where it reads this layer: its envelope then
        // reuses this read.
        const live = shape !== null && shape.layers.has(layer);
        const ids = live ? (shape.probeIds.includes(tokenId) ? shape.probeIds : [...shape.probeIds, tokenId]) : [tokenId];
        const read = await lens.read(layer, layerRow(hidden, layer), live ? shape.topK : 1, ids);
        return read.probes.get(tokenId)!;
      }));
      let sum = 0;
      for (const value of p) sum += value;
      return sum / p.length;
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
