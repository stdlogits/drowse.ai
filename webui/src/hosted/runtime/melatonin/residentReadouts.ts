// What the live lens and SAE readouts keep on the device for one loaded model: the active R
// lens's `J_L` matrices (one `createLensMatrix` per fitted `out` layer, uploaded on first read and
// freed when the source changes or the model unloads) and the installed SAE's encoder
// (`createSae`, encoder only). The pack's tensors stay the registry's; these are their device
// copies.
//
// One matrix per layer, not one stacked upload: `createLensMatrix` copies its argument into wasm
// memory whole (qwen3-1.7b's 27 out layers are 453 MB), and a live readout touches only its live
// layers. A read hands melatonin's `lensReadLayers` the read layers' handles: every layer's rows,
// projections, unembedding and softmax in one submission and one readback.
//
// The last lens read is memoized on the rows it read: a forward's gate and its token envelope
// read the same `resid_post` rows (drowse-core's gate tags and the measurement tags are the same
// site after writes), so a gate's read at the live readout's shape serves the envelope (native's
// live step reuses the gate's stash the same way).

import type {
  LensAggregateResult,
  MelatoninLensMatrix,
  MelatoninModel,
  MelatoninSae,
  MultiLayerLensReadResult,
  SaeTopKResult,
} from "@stdlogits/melatonin";
import type { BrowserInstrumentRegistry, BrowserSaeWeights } from "../browserInstrumentPacks";

/** The slice of a `MelatoninModel` the readouts run on (a test hands in a scripted one). */
export type ReadoutModel = Pick<MelatoninModel, "info" | "createLensMatrix" | "lensReadLayers" | "createSae">;

/** The registry slice the readouts read their packs from. */
export type ReadoutPacks = Pick<
  BrowserInstrumentRegistry,
  "lensSource" | "lensIdentity" | "lensSiteLayers" | "lensMatrix" | "saeWeights"
>;

/** melatonin's exact top-k bound (per layer and aggregate; native's readout cap). */
export const LENS_TOP_K_MAX = 256;

/** What one lens read asks for. */
export interface LensReadRequest {
  /** The layers read, ascending (the aggregate is over exactly these). */
  readonly layers: readonly number[];
  /** Each layer's residual (`[hidden]`). */
  row(layer: number): ArrayLike<number>;
  /** Each layer's top tokens. */
  readonly topK: number;
  /** The tokens whose exact probability every layer reads. */
  readonly probeIds: readonly number[];
  /** The layer-aggregated top `w` (`strength(v) = mean_L p_L(v)`, exact); 0 for none. */
  readonly aggregateTopW?: number;
}

/** One lens read over its layers: per layer the top tokens by probability (descending, ties id
 *  ascending) and the probe tokens' exact probabilities, and the aggregate when asked. A memoized
 *  read may be wider than asked (more top tokens, more probes, a longer aggregate). */
export interface LensLayersRead {
  readonly layers: readonly number[];
  readonly topK: number;
  /** `[layers, topK]`. */
  readonly topIds: Uint32Array;
  readonly topProbs: Float32Array;
  /** Probe id → its column in `probeProbs` (`[layers, probes]`). */
  readonly probeColumns: ReadonlyMap<number, number>;
  readonly probeProbs: Float32Array;
  readonly aggregate: LensAggregateResult | null;
}

/** The probability `read` gives `id` at its `l`-th layer. */
export function readProbeProb(read: LensLayersRead, l: number, id: number): number {
  const column = read.probeColumns.get(id);
  if (column === undefined) throw new Error(`lens read did not ask for token ${id}`);
  return read.probeProbs[l * read.probeColumns.size + column];
}

/** What the generation's lens family reads, so a gate's read of the same forward serves it. */
export interface LensReadPlan {
  /** The live readout's layers (ascending) and width; null when it is off. */
  readonly live: { readonly layers: readonly number[]; readonly width: number } | null;
  /** Every attached `jlens/` probe's token, ascending. */
  readonly probeIds: readonly number[];
}

/** The device readouts of one loaded model. */
export class ResidentReadouts {
  private lens: ResidentLens | null = null;
  private sae: ResidentSae | null = null;

  constructor(
    private readonly model: ReadoutModel,
    private readonly packs: () => ReadoutPacks,
  ) {}

  /** The active R lens, built on first use and rebuilt when the source changed; null without an
   *  R pack. */
  rlens(): ResidentLens | null {
    const packs = this.packs();
    const source = packs.lensSource("R");
    if (source === null) {
      this.release("lens");
      return null;
    }
    const key = `${source}\u0000${packs.lensIdentity("R") ?? ""}`;
    if (this.lens?.key !== key) {
      this.release("lens");
      this.lens = new ResidentLens(key, this.model, packs, packs.lensSiteLayers("R", "out"));
    }
    return this.lens;
  }

  /** The installed SAE's encoder, built on first use; null without an SAE pack. */
  saeEncoder(): ResidentSae | null {
    const weights = this.packs().saeWeights();
    if (weights === null) {
      this.release("sae");
      return null;
    }
    if (this.sae?.weights !== weights.encoder) {
      this.release("sae");
      this.sae = new ResidentSae(this.model, weights);
    }
    return this.sae;
  }

  /** Free a family's device copies (a source switch, the live readout turned off). */
  release(family: "lens" | "sae"): void {
    if (family === "lens") {
      this.lens?.free();
      this.lens = null;
    } else {
      this.sae?.free();
      this.sae = null;
    }
  }

  free(): void {
    this.release("lens");
    this.release("sae");
  }
}

interface LensMemo {
  readonly layers: readonly number[];
  readonly rows: Float32Array;
  readonly topK: number;
  readonly probeIds: ReadonlySet<number>;
  readonly aggregateTopW: number;
  readonly read: Promise<LensLayersRead>;
}

/** One R lens source's matrices on the device, and its reads. */
export class ResidentLens {
  /** The fitted `out` layers, ascending. */
  readonly layers: readonly number[];
  /** What this generation's lens family reads (null before one plans). */
  plan: LensReadPlan | null = null;
  readonly vocabSize: number;
  private readonly matrices = new Map<number, Promise<MelatoninLensMatrix>>();
  /** The uploaded ones (a pending upload checks `freed` before it creates its matrix). */
  private readonly uploaded: MelatoninLensMatrix[] = [];
  private memo: LensMemo | null = null;
  private freed = false;

  constructor(
    readonly key: string,
    private readonly model: ReadoutModel,
    private readonly packs: ReadoutPacks,
    layers: readonly number[],
  ) {
    this.layers = [...layers].sort((left, right) => left - right);
    this.vocabSize = model.info.vocab_size;
  }

  /** The widest top-k or aggregate a read can ask for. */
  get maxTopK(): number {
    return Math.min(LENS_TOP_K_MAX, this.vocabSize);
  }

  /** One read of `request.layers` (one `lensReadLayers` call), or the memoized read of the same
   *  rows when it covers the request. */
  read(request: LensReadRequest): Promise<LensLayersRead> {
    const { layers, probeIds } = request;
    const topK = Math.max(1, Math.min(Math.floor(request.topK), this.maxTopK));
    const aggregateTopW = request.aggregateTopW ? Math.max(1, Math.min(Math.floor(request.aggregateTopW), this.maxTopK)) : 0;
    const d = this.model.info.hidden_size;
    const rows = new Float32Array(layers.length * d);
    layers.forEach((layer, l) => {
      const row = request.row(layer);
      if (row.length !== d) throw new Error(`a lens read's row at layer ${layer} has ${row.length} values, not ${d}`);
      rows.set(row, l * d);
    });
    const cached = this.memo;
    if (
      cached !== null && sameLayers(cached.layers, layers) && cached.topK >= topK &&
      cached.aggregateTopW >= aggregateTopW &&
      probeIds.every((id) => cached.probeIds.has(id)) && sameRow(cached.rows, rows)
    ) {
      return cached.read;
    }
    const ids = [...new Set(probeIds)];
    const read = this.readNow([...layers], rows, topK, ids, aggregateTopW);
    const memo: LensMemo = { layers: [...layers], rows, topK, probeIds: new Set(ids), aggregateTopW, read };
    this.memo = memo;
    read.catch(() => {
      if (this.memo === memo) this.memo = null;
    });
    return read;
  }

  free(): void {
    this.freed = true;
    this.memo = null;
    this.matrices.clear();
    for (const matrix of this.uploaded.splice(0)) matrix.free();
  }

  private async readNow(
    layers: readonly number[],
    rows: Float32Array,
    topK: number,
    probeIds: readonly number[],
    aggregateTopW: number,
  ): Promise<LensLayersRead> {
    const lensMatrices = await Promise.all(layers.map((layer) => this.matrix(layer)));
    if (this.freed) throw lensReleased();
    const result: MultiLayerLensReadResult = await this.model.lensReadLayers(rows, {
      nLayers: layers.length,
      lensMatrices,
      topK,
      probeTokenIds: Uint32Array.from(probeIds),
      ...(aggregateTopW > 0 ? { aggregateTopW } : {}),
    });
    if (result.nLayers !== layers.length || (aggregateTopW > 0 && result.aggregate === null)) {
      throw Object.assign(new Error(`lensReadLayers read ${result.nLayers} layers of ${layers.length}`), {
        code: "MEASUREMENT_READBACK_MISSING",
        status: 500,
        recoverable: false,
      });
    }
    return {
      layers,
      topK: result.topK,
      topIds: result.topIds,
      topProbs: result.topProbs,
      probeColumns: new Map(probeIds.map((id, column) => [id, column])),
      probeProbs: result.probeProbs,
      aggregate: aggregateTopW > 0 ? result.aggregate : null,
    };
  }

  private matrix(layer: number): Promise<MelatoninLensMatrix> {
    if (this.freed) return Promise.reject(lensReleased());
    let matrix = this.matrices.get(layer);
    if (matrix === undefined) {
      matrix = this.packs.lensMatrix("R", "out", layer, NEVER).then((data) => {
        if (data === null) {
          throw Object.assign(new Error(`The installed R lens has no fitted out layer ${layer}`), {
            code: "JLENS_PACK_LAYER_MISMATCH",
            status: 409,
            recoverable: true,
          });
        }
        if (this.freed) throw lensReleased();
        const uploaded = this.model.createLensMatrix(data);
        this.uploaded.push(uploaded);
        return uploaded;
      });
      matrix.catch(() => {
        if (this.matrices.get(layer) === matrix) this.matrices.delete(layer);
      });
      this.matrices.set(layer, matrix);
    }
    return matrix;
  }
}

/** The installed SAE's encoder on the device. */
export class ResidentSae {
  readonly layer: number;
  readonly featureCount: number;
  private handle: MelatoninSae | null = null;
  private memo: { row: Float32Array; topK: number; read: Promise<SaeTopKResult> } | null = null;

  constructor(private readonly model: ReadoutModel, private readonly pack: BrowserSaeWeights) {
    this.layer = pack.layer;
    this.featureCount = pack.featureCount;
  }

  /** The pack tensor the encoder was built from (its identity). */
  get weights(): Float32Array {
    return this.pack.encoder;
  }

  /** The top `topK` raw activations of `row` (descending, ties id ascending; zeros included when
   *  fewer are positive, as native's `torch.topk`). */
  encodeTopK(row: ArrayLike<number>, topK: number): Promise<SaeTopKResult> {
    const k = Math.max(1, Math.min(topK, 256, this.featureCount));
    const cached = this.memo;
    if (cached !== null && cached.topK >= k && sameRow(cached.row, row)) return cached.read;
    const vector = Float32Array.from(row);
    const read = this.encoder().encodeTopK(vector, k, 1);
    this.memo = { row: vector, topK: k, read };
    read.catch(() => {
      if (this.memo?.read === read) this.memo = null;
    });
    return read;
  }

  free(): void {
    this.memo = null;
    this.handle?.free();
    this.handle = null;
  }

  /** An encoder-only `createSae` over the pack's tensors, `W_enc` transposed into melatonin's
   *  `wEnc [features, hidden]` (`b_dec` rides along for the inputs it centers). No `maxAct`:
   *  melatonin would divide every activation by it, and native ranks the raw activations. */
  private encoder(): MelatoninSae {
    if (this.handle !== null) return this.handle;
    const { hiddenSize, featureCount } = this.pack;
    this.handle = this.model.createSae({
      dModel: hiddenSize,
      nFeatures: featureCount,
      wEnc: transpose(this.pack.encoder, hiddenSize, featureCount),
      bEnc: this.pack.encoderBias,
      bDec: this.pack.decoderBias,
      ...(this.pack.activation === "jump_relu" ? { threshold: this.pack.threshold } : {}),
      subtractBDec: this.pack.subtractDecoderBias,
    });
    return this.handle;
  }
}

/** `[cols, rows]` of a row-major `[rows, cols]` matrix. */
export function transpose(data: Float32Array, rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r += 1) {
    const base = r * cols;
    for (let c = 0; c < cols; c += 1) out[c * rows + r] = data[base + c];
  }
  return out;
}

function sameLayers(left: readonly number[], right: readonly number[]): boolean {
  return left.length === right.length && left.every((layer, index) => layer === right[index]);
}

function sameRow(left: Float32Array, right: ArrayLike<number>): boolean {
  if (left.length !== right.length) return false;
  for (let index = 0; index < left.length; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

const NEVER = new AbortController().signal;

function lensReleased(): Error {
  return Object.assign(new Error("The R lens source changed while a lens read was in flight"), {
    code: "JLENS_SOURCE_CHANGED",
    status: 409,
    recoverable: true,
  });
}
