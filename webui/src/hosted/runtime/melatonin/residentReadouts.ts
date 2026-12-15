// What the live lens and SAE readouts keep on the device for one loaded model: the active R
// lens's `J_L` matrices (one `createLensMatrix` per fitted `out` layer, uploaded on first read and
// freed when the source changes or the model unloads) and the installed SAE's encoder
// (`createSae`). The pack's tensors stay the registry's; these are their device copies.
//
// One matrix per layer, not one stacked upload: `createLensMatrix` copies its argument into wasm
// memory whole (qwen3-1.7b's 27 out layers are 453 MB), and melatonin splits a stack into
// per-layer matrices anyway. A live readout touches only its live layers.
//
// A lens read is memoized per layer on the residual it read: a forward's gate and its token
// envelope read the same `resid_post` rows (drowse-core's gate tags and the measurement tags are
// the same site after writes), so the gate's read serves the envelope when its shape covers it
// (native's live step reuses the gate's stash the same way).

import type { LensReadResult, MelatoninLensMatrix, MelatoninModel, MelatoninSae, SaeTopKResult } from "@stdlogits/melatonin";
import type { BrowserInstrumentRegistry, BrowserSaeWeights } from "../browserInstrumentPacks";

/** The slice of a `MelatoninModel` the readouts run on (a test hands in a scripted one). */
export type ReadoutModel = Pick<MelatoninModel, "info" | "createLensMatrix" | "lensRead" | "createSae">;

/** The registry slice the readouts read their packs from. */
export type ReadoutPacks = Pick<
  BrowserInstrumentRegistry,
  "lensSource" | "lensIdentity" | "lensSiteLayers" | "lensMatrix" | "saeWeights"
>;

/** One layer's lens read: the top tokens by probability (descending, ties id ascending) and the
 *  exact probability of each requested probe token. */
export interface LayerLensRead {
  readonly topIds: Uint32Array;
  readonly topProbs: Float32Array;
  readonly probes: ReadonlyMap<number, number>;
}

/** The pass-1 shape the live readout reads its layers at, so a gate's read of the same forward
 *  serves it. */
export interface LensReadShape {
  readonly layers: ReadonlySet<number>;
  readonly topK: number;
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
  readonly row: Float32Array;
  readonly topK: number;
  readonly probeIds: ReadonlySet<number>;
  readonly read: Promise<LayerLensRead>;
}

/** One R lens source's matrices on the device, and its reads. */
export class ResidentLens {
  /** The fitted `out` layers, ascending. */
  readonly layers: readonly number[];
  /** What the live readout reads this generation (null when it is off). */
  shape: LensReadShape | null = null;
  readonly vocabSize: number;
  private readonly matrices = new Map<number, Promise<MelatoninLensMatrix>>();
  /** The uploaded ones (a pending upload checks `freed` before it creates its matrix). */
  private readonly uploaded: MelatoninLensMatrix[] = [];
  private readonly memo = new Map<number, LensMemo>();
  private freed = false;
  private warned = false;

  constructor(
    readonly key: string,
    private readonly model: ReadoutModel,
    private readonly packs: ReadoutPacks,
    layers: readonly number[],
  ) {
    this.layers = [...layers].sort((left, right) => left - right);
    this.vocabSize = model.info.vocab_size;
  }

  /** `layer`'s lens read of `row` (`[hidden]`): the top `topK` tokens and each of `probeIds`'s
   *  exact probability. `memoize` keeps it for a later read of the same row (a pass-2 read, which
   *  only fills a few probabilities in, does not). The result may be wider than asked. */
  read(
    layer: number,
    row: ArrayLike<number>,
    topK: number,
    probeIds: readonly number[],
    memoize = true,
  ): Promise<LayerLensRead> {
    const k = Math.max(1, Math.min(topK, 256, this.vocabSize));
    const cached = this.memo.get(layer);
    if (
      cached !== undefined && cached.topK >= k && probeIds.every((id) => cached.probeIds.has(id)) &&
      sameRow(cached.row, row)
    ) {
      return cached.read;
    }
    const vector = Float32Array.from(row);
    const read = this.readNow(layer, vector, k, probeIds);
    if (memoize) {
      this.memo.set(layer, { row: vector, topK: k, probeIds: new Set(probeIds), read });
      read.catch(() => {
        if (this.memo.get(layer)?.read === read) this.memo.delete(layer);
      });
    }
    return read;
  }

  /** Log once that an aggregate could not be certified exact (a very flat aggregate). */
  warnUncertified(width: number): void {
    if (this.warned) return;
    this.warned = true;
    console.warn(
      `drowse: an R-lens aggregate's top-${width} could not be certified exact from the per-layer top-256 reads; ` +
        "it ranks the tokens those reads saw",
    );
  }

  free(): void {
    this.freed = true;
    this.memo.clear();
    this.matrices.clear();
    for (const matrix of this.uploaded.splice(0)) matrix.free();
  }

  private async readNow(
    layer: number,
    vector: Float32Array,
    topK: number,
    probeIds: readonly number[],
  ): Promise<LayerLensRead> {
    const lensMatrix = await this.matrix(layer);
    if (this.freed) throw lensReleased();
    const result: LensReadResult = await this.model.lensRead(vector, {
      nRows: 1,
      lensMatrix,
      lensLayer: 0,
      topK,
      probeTokenIds: Uint32Array.from(probeIds),
    });
    const probes = new Map<number, number>();
    probeIds.forEach((id, index) => probes.set(id, result.probeProbs[index]));
    return {
      topIds: result.topIds.subarray(0, result.topK),
      topProbs: result.topProbs.subarray(0, result.topK),
      probes,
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

  /** `createSae` over the pack's tensors, transposed into melatonin's layout (`wEnc [features,
   *  hidden]`, `wDec [hidden, features]`). No `maxAct`: melatonin would divide every activation
   *  by it, and native ranks the raw activations. */
  private encoder(): MelatoninSae {
    if (this.handle !== null) return this.handle;
    const { hiddenSize, featureCount } = this.pack;
    this.handle = this.model.createSae({
      dModel: hiddenSize,
      nFeatures: featureCount,
      wEnc: transpose(this.pack.encoder, hiddenSize, featureCount),
      bEnc: this.pack.encoderBias,
      wDec: transpose(this.pack.decoder, featureCount, hiddenSize),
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
