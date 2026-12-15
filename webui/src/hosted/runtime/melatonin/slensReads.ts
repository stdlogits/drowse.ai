// `slens/` probes on melatonin: their readings (native `LensInstrument._input_block`), the gate
// reading of one, and an `slens/<word>` atom's directions, all on the host from the S-lens pack.
//
// Per S:out layer L, a residual `h_L` pulls back to the embedding basis `u_L = (h_L − μ_L) K_L`
// (`μ_L` the core pack's neutral `out` mean), and a probe token v reads its footprint z
// `z_L(v) = u_L·ẽ_v / sqrt(max(u_Lᵀ Σ_E u_L, 1e-30))`, with `ẽ_v = s_E·E[v] − mean_E` over the S
// pack's masked embedding statistics and `E[v]` the model's own (raw, dequantized) embedding row.
// A probe's value is `Σ_L w_S(L) z_L` (the depth rule's S weights, normalized), its per-layer
// readings every `z_L`, its depth the centre and spread under `w_S(L)·max(z_L, 0)`
// (`footprint_probe_rows`). A probe needs `|probes|` dot products per layer after the pullback, so
// the host does it in fp32 steps as native's torch does, rather than melatonin's full-vocabulary
// `sLensFootprint`. An `slens/<word>` atom is `{L: K_L ẽ_v}` over every S:out layer.
//
// With the lens family live every token carries the readings; off, the reply's aggregate reads
// them once from its selected forward's rows. A gate on an `slens/` probe reads its value from the
// layers the S weights cover (the others add nothing to it).

import type { ProbeInfo, ScalarReadingJSON } from "@stdlogits/drowse/webui/lib/types";
import { roundReading } from "../measurementRows";
import { DEFAULT_LENS_BAND, LensNotFittedError, layerDepth, sWeights, type LensBand } from "../units/lensReads";
import { compilerUnitsPackSource, type UnitsPackCompiler } from "../units/packSource";
import { noLensText } from "../units/referenceContext";
import { footprintProbeRows, InvalidTokenIdError } from "../units/slens";
import type { UnitsPackSource } from "../units/unitsService";
import type { FamilyForward, FamilyReads, ForwardRows, MeasurementParts } from "./instrumentReads";
import type { ResidualGatePort } from "./steering";

/** Native `UNIT_MEAN_FOOTPRINT_Z`. */
export const UNIT_MEAN_FOOTPRINT_Z = "mean_footprint_z";

/** Native `_MIN_VARIANCE`, as the fp32 clamp sees it. */
const MIN_VARIANCE = Math.fround(1e-30);

/** The S pack's embedding statistics an S read divides by. */
export interface SlensStatistics {
  /** `[d]` mean of the scaled kept embeddings. */
  readonly meanE: Float32Array;
  /** `[d, d]` covariance of the centred kept embeddings, row-major. */
  readonly sigmaE: Float32Array;
  /** Bit `v & 31` of word `v >> 5` is set when token `v` is kept. */
  readonly mask: Uint32Array;
  /** `s_E`, the factor the model applies to an embedding row on lookup. */
  readonly embeddingScale: number;
  readonly maskDigest: string;
  readonly maskSource: string;
}

/** What an S read needs, from the packs and the loaded model. */
export interface SlensSource {
  readonly hiddenSize: number;
  readonly nLayers: number;
  readonly band: LensBand;
  /** The S lens's identity (an `slens/` probe's digest binds it). */
  readonly identity: string;
  /** The S lens's `out` layers, ascending. */
  readonly layers: readonly number[];
  /** `K_L` `[d, d]` row-major (residual rows, embedding columns). */
  matrix(layer: number): Promise<Float32Array>;
  /** The neutral `out` means `[L, d]` every S read of a residual centres on. */
  outMeans(): Promise<Float32Array>;
  statistics(): Promise<SlensStatistics>;
  /** The model's raw embedding rows `[ids, d]` (dequantized, before `s_E`). */
  embedRows(tokenIds: readonly number[]): Promise<Float32Array>;
}

/** The slice of a loaded melatonin model an S read takes embedding rows from. */
export interface SlensModelPort {
  readonly info: { readonly hidden_size: number; readonly num_layers: number };
  embedRows(tokenIds: number[] | Uint32Array): Promise<Float32Array>;
}

/** Native `LensNotFittedError` for an S use with no S lens (404), or one without an `out` site. */
export function requireSLens(packs: Pick<UnitsPackSource, "lens" | "offersPack">, modelId: string): NonNullable<ReturnType<UnitsPackSource["lens"]>> {
  const lens = packs.lens("S");
  if (lens === null) throw new LensNotFittedError(noLensText("S", modelId, packs.offersPack?.("slens") ?? true));
  if (!lens.sites.includes("out")) {
    throw new LensNotFittedError(
      `this S lens has no 'out' site (it holds: ${lens.sites.join(", ") || "none"}); fit or fetch a S lens that carries out`,
    );
  }
  return lens;
}

/** An S read's inputs over the units members' pack source and the loaded model, or null when the
 *  session has no S lens with an `out` site. */
export function slensSource(
  packs: Pick<UnitsPackSource, "band" | "lens" | "means" | "embeddingStatistics">,
  model: SlensModelPort,
): SlensSource | null {
  const lens = packs.lens("S");
  if (lens === null || !lens.sites.includes("out")) return null;
  const d = model.info.hidden_size;
  return {
    hiddenSize: d,
    nLayers: model.info.num_layers,
    band: packs.band,
    identity: lens.identity,
    layers: [...lens.layers("out")].sort((a, b) => a - b),
    matrix: (layer) => lens.fetch("out", layer),
    async outMeans() {
      const { out } = await packs.means();
      if (out === null) {
        throw Object.assign(new Error("the core pack carries no neutral out means for an S read"), {
          code: "NeutralMeansError", status: 409, recoverable: false,
        });
      }
      return out;
    },
    async statistics() {
      const stats = await packs.embeddingStatistics();
      if (typeof stats.embeddingScale !== "number") {
        throw Object.assign(new Error("the S pack's embedding statistics name no embedding scale"), {
          code: "SLENS_PACK_INVALID", status: 409, recoverable: false,
        });
      }
      return {
        meanE: stats.meanE,
        sigmaE: stats.sigmaE,
        mask: stats.mask,
        embeddingScale: stats.embeddingScale,
        maskDigest: stats.maskDigest,
        maskSource: stats.source,
      };
    },
    embedRows: (tokenIds) => model.embedRows(Uint32Array.from(tokenIds)),
  };
}

/** S reads over one source: footprint z of residual rows, probe rows, gate values, atom
 *  directions; each probe token's centred embedding read once. */
export class SlensReader {
  readonly layers: readonly number[];
  /** Each S:out layer's depth `L / (n − 1)` (fp32). */
  readonly depths: readonly number[];
  /** Each S:out layer's normalized S weight (fp32). */
  readonly weights: readonly number[];
  private readonly centredRows = new Map<number, Promise<Float32Array>>();

  constructor(readonly source: SlensSource) {
    this.layers = source.layers;
    this.depths = source.layers.map((layer) => Math.fround(layerDepth(layer, source.nLayers)));
    this.weights = sWeights([...source.layers], source.nLayers, source.band).map(Math.fround);
  }

  /** The layers a probe's value reads (those with S weight; the first layer when none has). */
  get valueLayers(): number[] {
    const weighted = this.layers.filter((_, index) => this.weights[index] > 0);
    return weighted.length > 0 ? weighted : this.layers.slice(0, 1);
  }

  /** Whether the S read's token mask keeps `tokenId`. */
  async kept(tokenId: number): Promise<boolean> {
    const { mask } = await this.source.statistics();
    return Number.isSafeInteger(tokenId) && tokenId >= 0 && ((mask[tokenId >>> 5] >>> (tokenId & 31)) & 1) === 1;
  }

  /** Refuse a token the S mask drops (native `_input_token`). */
  async requireKept(word: string, tokenId: number): Promise<void> {
    if (await this.kept(tokenId)) return;
    const { maskSource } = await this.source.statistics();
    throw new InvalidTokenIdError(
      `slens/${word} names token ${tokenId}, which the S read's token mask drops (special, added and byte-fallback pieces, embedding padding rows and tokens too rare in the counted text never rank in an S read; mask: ${maskSource})`,
    );
  }

  /** `ẽ_v = s_E·E[v] − mean_E` in fp32 (native `TokenEmbeddings.centred`). */
  centred(tokenId: number): Promise<Float32Array> {
    let row = this.centredRows.get(tokenId);
    if (row === undefined) {
      row = (async () => {
        const [stats, raw] = await Promise.all([this.source.statistics(), this.source.embedRows([tokenId])]);
        const d = this.source.hiddenSize;
        if (raw.length < d) throw new Error(`melatonin returned ${raw.length} embedding values for token ${tokenId}`);
        const scale = Math.fround(stats.embeddingScale);
        const out = new Float32Array(d);
        for (let i = 0; i < d; i += 1) out[i] = Math.fround(Math.fround(raw[i] * scale) - stats.meanE[i]);
        return out;
      })();
      row.catch(() => this.centredRows.delete(tokenId));
      this.centredRows.set(tokenId, row);
    }
    return row;
  }

  /** Footprint z `[layers.length, P]` of the residuals `hidden(L)` for `tokenIds`. */
  async z(
    hidden: (layer: number) => ArrayLike<number>,
    layers: readonly number[],
    tokenIds: readonly number[],
  ): Promise<Float32Array> {
    const d = this.source.hiddenSize;
    const [means, stats, centred] = await Promise.all([
      this.source.outMeans(),
      this.source.statistics(),
      Promise.all(tokenIds.map((id) => this.centred(id))),
    ]);
    const P = tokenIds.length;
    const out = new Float32Array(layers.length * P);
    const c = new Float32Array(d);
    for (const [row, layer] of layers.entries()) {
      const h = hidden(layer);
      const at = layer * d;
      for (let i = 0; i < d; i += 1) c[i] = Math.fround(h[i] - means[at + i]);
      const u = pullback(c, await this.source.matrix(layer), d);
      const den = Math.fround(Math.sqrt(Math.max(quadratic(u, stats.sigmaE, d), MIN_VARIANCE)));
      for (let p = 0; p < P; p += 1) {
        const e = centred[p];
        let dot = 0;
        for (let i = 0; i < d; i += 1) dot += u[i] * e[i];
        out[row * P + p] = Math.fround(Math.fround(dot) / den);
      }
    }
    return out;
  }

  /** Each probe's `[3 + L]` row over every S:out layer (native `footprint_probe_rows`): `Σ w z`,
   *  the depth centre and spread, then every `z_L`. */
  async probeRows(hidden: (layer: number) => ArrayLike<number>, tokenIds: readonly number[]): Promise<Float32Array[]> {
    const z = await this.z(hidden, this.layers, tokenIds);
    const P = tokenIds.length;
    return tokenIds.map((_, p) => footprintProbeRows(
      Float32Array.from(this.layers, (_, l) => z[l * P + p]),
      this.layers.length,
      this.depths,
      this.weights,
    ));
  }

  /** A probe's value `Σ w z` (the scalar its gate reads), from the weighted layers only: the
   *  same fp32 terms `probeRows` sums, without the layers that add nothing. */
  async value(hidden: (layer: number) => ArrayLike<number>, tokenId: number): Promise<number> {
    const indices = this.layers.flatMap((_, index) => this.weights[index] > 0 ? [index] : []);
    if (indices.length === 0) return 0;
    const z = await this.z(hidden, indices.map((index) => this.layers[index]), [tokenId]);
    let sum = 0;
    for (const [row, index] of indices.entries()) sum += Math.fround(this.weights[index] * z[row]);
    return Math.fround(sum);
  }

  /** `{L: K_L ẽ_v}` over every S:out layer (native `register_input_direction`'s footprints). */
  async directions(tokenId: number): Promise<Map<number, Float32Array>> {
    const d = this.source.hiddenSize;
    const e = await this.centred(tokenId);
    const out = new Map<number, Float32Array>();
    for (const layer of this.layers) {
      const matrix = await this.source.matrix(layer);
      const direction = new Float32Array(d);
      for (let i = 0; i < d; i += 1) {
        let sum = 0;
        const base = i * d;
        for (let j = 0; j < d; j += 1) sum += matrix[base + j] * e[j];
        direction[i] = sum;
      }
      out.set(layer, direction);
    }
    return out;
  }
}

/** `u = c K` (fp32 result of an f64 accumulation). */
function pullback(c: Float32Array, matrix: Float32Array, d: number): Float32Array {
  const acc = new Float64Array(d);
  for (let i = 0; i < d; i += 1) {
    const ci = c[i];
    if (ci === 0) continue;
    const base = i * d;
    for (let j = 0; j < d; j += 1) acc[j] += ci * matrix[base + j];
  }
  return Float32Array.from(acc);
}

/** `uᵀ Σ u` (native `((u @ Σ) * u).sum()`, each step rounded to fp32). */
function quadratic(u: Float32Array, sigma: Float32Array, d: number): number {
  let total = 0;
  for (let i = 0; i < d; i += 1) {
    let row = 0;
    const base = i * d;
    for (let j = 0; j < d; j += 1) row += sigma[base + j] * u[j];
    total += Math.fround(Math.fround(row) * u[i]);
  }
  return Math.fround(total);
}

/** An `slens/` reading from its probe row (native `_InputBlock.readings`, rounded as the
 *  envelope serializes it). */
export function slensReading(row: Float32Array, layers: readonly number[]): ScalarReadingJSON {
  return {
    value: roundReading(row[0]),
    unit: UNIT_MEAN_FOOTPRINT_Z,
    per_layer: Object.fromEntries(layers.map((layer, l) => [String(layer), roundReading(row[3 + l])])),
    depth: { center: [roundReading(row[1])], spread: [roundReading(row[2])], basis: "footprint_z" },
  };
}

export interface SlensReadsOptions {
  /** Per-token readings (the lens family's live switch). */
  live: boolean;
}

/** The `slens/` family over `probes` (token id by attached name), or null when none is attached. */
export function slensReads(
  probes: ReadonlyMap<string, number>,
  reader: SlensReader,
  options: SlensReadsOptions,
): FamilyReads | null {
  if (probes.size === 0 || reader.layers.length === 0) return null;
  const names = [...probes.keys()];
  const ids = names.map((name) => probes.get(name)!);
  const readAll = async (rows: ForwardRows): Promise<MeasurementParts> => {
    const probeRows = await reader.probeRows((layer) => rows.row(layer), ids);
    return { lensReadings: Object.fromEntries(names.map((name, p) => [name, slensReading(probeRows[p], reader.layers)])) };
  };
  return {
    layers: [...reader.layers],
    async forward(rows: ForwardRows, display: boolean): Promise<FamilyForward> {
      if (!display) return {};
      return options.live ? { token: await readAll(rows) } : { deferred: true };
    },
    aggregate: readAll,
  };
}

/** A gate's reading of the attached `slens/` probe `name` (its value, under `name` and
 *  `name[0]`, the keys native's `scalar_gate_keys` gives a scalar). */
export function slensGatePort(name: string, tokenId: number, reader: SlensReader): ResidualGatePort {
  return {
    layers: Uint32Array.from(reader.valueLayers),
    gateValue: async (hidden, key) => {
      if (key !== name && key !== `${name}[0]`) return undefined;
      return reader.value((layer) => {
        const row = (hidden as Record<number, ArrayLike<number>>)[layer];
        if (row === undefined) throw new Error(`the gate on ${name} read no layer ${layer}`);
        return row;
      }, tokenId);
    },
  };
}

/** The attached `slens/` probes with a token, by name. */
export function slensProbes(probes: readonly ProbeInfo[]): Map<string, number> {
  const out = new Map<string, number>();
  for (const probe of probes) {
    if (probe.family === "lens" && probe.namespace === "slens" && probe.token_id !== null) out.set(probe.name, probe.token_id);
  }
  return out;
}

/** The compiler slice an S read is built over. */
export type SlensCompiler = UnitsPackCompiler & { sessionModelId(): string };

const NEVER_ABORTED = new AbortController().signal;
const readers = new WeakMap<object, { identity: string; reader: SlensReader }>();

/** The session's S reader over `compiler`'s packs and the loaded model (one per instrument
 *  registry and S lens, so a manifold refresh keeps its embedding rows), or null without an S
 *  lens or a model. */
export function compilerSlensReader(
  compiler: SlensCompiler,
  model: SlensModelPort | null,
  band: LensBand = DEFAULT_LENS_BAND,
): SlensReader | null {
  if (model === null) return null;
  const registry = compiler.instrumentRegistry();
  const identity = registry.lensIdentity("S");
  if (identity === null) return null;
  const cached = readers.get(registry);
  if (cached !== undefined && cached.identity === identity) return cached.reader;
  const packs = compilerUnitsPackSource(() => compiler, compiler.sessionModelId(), NEVER_ABORTED, band);
  const source = slensSource(packs, model);
  if (source === null) return null;
  const reader = new SlensReader(source);
  readers.set(registry, { identity, reader });
  return reader;
}
