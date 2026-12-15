// The block-sites surface (`BrowserBlockSitesBackend`, B1 §2-§6) on melatonin: the replays,
// static reads and vocabulary products the units room (anatomy, activity, attention patterns,
// unit reads) runs on, over the model melatonin holds.
//
// - Replay: one fresh melatonin session per replay, fed segment by segment in prefill-sized
//   chunks under the node's steering (the drowse-core wire `PreparedSteering` emits, each
//   segment's frame applied as its mask), with read actions appended for the anatomy taps at one
//   absolute position and the post-RoPE keys and query the attention rows read. A segment outside
//   the steering positions runs every write off and every read on. Gates score from the last
//   chunk's reads, as generation scores them.
// - Unit activity (the per-unit peaks, traces and population over a node) runs on drowse-core's
//   replay reducers (`replayActivity.ts`): their wire replaces the steering wire (reducers first,
//   so they read each site before the program writes it), and the session's state slot is read
//   back once at the end.
// - Head write grams run drowse-core's gram kernel (`packHeadGram`) once per layer on the GPU.
// - Layers read through native's anatomy conventions (`model/units.py`): under LayerNorms
//   (GPT-2, GPT-NeoX) writes, read rows and cotangents are centred over `d`, an ungated MLP's
//   neuron reads one row (its second is zero), and a parallel block's `mid` is its input plus
//   the attention write.
// - Static reads are host fp32/f64 over melatonin's weight reads (`neuronWeights`,
//   `headWeights`, `normWeights`, `embedRows`, `unembedRows`), with the large products on the
//   GPU through a tiled custom-WGSL product (`ctx.runCustomWgsl`). Products with the units'
//   write vectors (neuron and head contributions, write scores) run on melatonin's
//   `neuronWriteDots` and `headWriteDots`, which read `down_proj` and `o_proj` where they live,
//   so no weight comes back to the host.
// - Lens matrices live on the GPU from upload to release (`createLensMatrix`); every product
//   with one runs on melatonin's `lensTransport`, many matrices in one submission.
// - Full-vocabulary logits run a forward over placeholder tokens whose final norm output is
//   patched (alpha 1, exact) with the rows: `lm_head` itself, so `W_U · x` for every token.
// - S-lens footprints rank the input embedding on the GPU (melatonin's `sLensFootprint`), so
//   only each row's top `k` comes back.
import type { MelatoninContext, MelatoninLensMatrix, MelatoninModel, MelatoninSession, PreparedHookProgram, TensorRead } from "@stdlogits/melatonin";
import {
  activityStateLayout,
  anatomyTapLayout,
  f32Tensor,
  i32Tensor,
  requireTensorShape,
  STANDARD_BLOCK_SITES_LIMITS,
  UnsupportedBlockError,
  validateBlockSitesCapabilities,
  validateReplayRequest,
  type BlockSitesActivityRequest,
  type BlockSitesCapabilities,
  type BlockSitesEmbeddingStatistics,
  type BlockSitesForwardReadback,
  type BlockSitesLensLayer,
  type BlockSitesReplayRequest,
  type BlockSitesReplayResult,
  type BlockSitesReplaySegment,
  type BlockSitesResident,
  type BlockSitesResidentKind,
  type BlockSitesUnitRef,
  type BrowserBlockSitesBackend,
  type BrowserBlockSitesReplay,
  type F32Tensor,
  type LensFamily,
  type LensSite,
  type UnitWeightRowsKind,
} from "../modelBackend";
import { isLocalAttentionLayer, type BlockSpec } from "../units/blockSpec";
import type { ReplayProgram } from "../units/replayProgram";
import type { CompiledMelatoninSteering } from "./melatoninGeneration";
import { melatoninFailure } from "./errors";
import type { ActivityPlan } from "@stdlogits/drowse/core";
import { activityPlan, activityResult, type ReplayKernels } from "./replayActivity";
import {
  PreparedSteering,
  type ExtraReadAction,
  type SteeringModelPort,
  type SteeringWirePort,
} from "./steering";

/** The slice of a loaded `MelatoninModel` the surface reads. */
export type BlockSitesModelPort = Pick<
  MelatoninModel,
  | "info" | "sites" | "normSites" | "normWeights" | "neuronWeights" | "neuronWriteDots" | "headWeights" | "headWriteDots"
  | "embedRows" | "unembedRows" | "forward" | "newSession" | "prepareHooksFromWire" | "lensRead" | "createLensMatrix"
  | "lensTransport" | "sLensFootprint"
>;

/** A replay's program as the melatonin loom compiled it: the controls a replay segments on,
 *  and the compiled steering the replay prepares on the model. */
export interface MelatoninReplayProgram extends ReplayProgram {
  readonly compiled: CompiledMelatoninSteering;
}

/** The replay program of a compiled steering (null: nothing to steer). */
export function melatoninReplayProgram(compiled: CompiledMelatoninSteering | null): MelatoninReplayProgram | null {
  const program = compiled?.program ?? null;
  if (compiled === null || program === null) return null;
  return {
    controls: program.controls,
    frame: (prefill, thinking, genStep, scores, endsPrompt, rows) =>
      program.frame(prefill, thinking, genStep, scores ?? null, endsPrompt ?? false, rows ?? 0),
    compiled,
  };
}

// ------------------------------------------------------------------ block spec ---

/** The families whose layers units read: softmax attention and a dense MLP, under RMSNorms
 *  (gemma3_text, qwen3) or LayerNorms (gpt2, gpt_neox, whose blocks run in parallel). */
const UNIT_FAMILIES: ReadonlySet<string> = new Set(["gemma3_text", "gemma3", "qwen3", "gpt2", "gpt_neox"]);

/** The block spec units read on `model` (native `model/anatomy.py`: softmax attention and a
 *  dense MLP, RMSNorm or LayerNorm, sequential or parallel), or the refusal native gives a model
 *  without unit sites. */
export async function melatoninBlockSpec(
  model: Pick<MelatoninModel, "info" | "sites" | "normSites" | "normWeights">,
  config: Record<string, unknown>,
): Promise<{ spec: BlockSpec | null; refusal: string | null }> {
  const family = model.info.model_type;
  if (!UNIT_FAMILIES.has(family)) {
    return { spec: null, refusal: UNIT_REFUSALS[family] ?? `${family} blocks are not described: units read softmax-attention blocks with a dense MLP` };
  }
  const c = flatConfig(config);
  const sites = new Map(model.sites().map((site) => [site.name, site]));
  const z = sites.get("blocks.0.attn.z");
  const act = sites.get("blocks.0.mlp.act");
  const kRot = sites.get("blocks.0.attn.k_rot") ?? sites.get("blocks.0.attn.k");
  const headDim = z?.unit_width ?? 0;
  const width = (shape: readonly number[] | undefined) => (shape ?? []).reduce((a, b) => a * b, 1);
  if (!z || !act || !kRot || headDim < 1) {
    return { spec: null, refusal: `melatonin describes no head and neuron sites on this ${family} model` };
  }
  const norms = new Set(model.normSites());
  const gemma = family === "gemma3_text" || family === "gemma3";
  const d = model.info.hidden_size;
  const blockNorm = await model.normWeights("blocks.0.ln2");
  const eps = blockNorm.eps;
  const windowSize = numberOr(c.sliding_window ?? c.sliding_window_size, null);
  const layerTypes = Array.isArray(c.layer_types) ? c.layer_types as string[] : null;
  const pattern = layerTypes !== null
    ? (layerTypes.indexOf("full_attention") + 1 || null)
    : numberOr(c.sliding_window_pattern, null);
  const spec: BlockSpec = {
    dFF: width(act.shape),
    nHeads: width(z.shape) / headDim,
    nKvHeads: width(kRot.shape) / headDim,
    headDim,
    sandwich: norms.has("blocks.0.attn.post_norm") && norms.has("blocks.0.mlp.post_norm"),
    centred: blockNorm.kind === "layer_norm",
    // melatonin taps no `resid_mid` where both sublayers read the block's input.
    parallel: !sites.has("blocks.0.resid_mid"),
    gated: sites.has("blocks.0.mlp.gate"),
    normOffset: gemma ? 1 : 0,
    activation: gemma ? "gelu_tanh" : family === "qwen3" ? "silu" : geluKind(family, c),
    embedScale: gemma ? Math.sqrt(d) : 1,
    rmsEps: eps,
    qkNorm: norms.has("blocks.0.attn.q_norm"),
    attnScaling: gemma ? numberOr(c.query_pre_attn_scalar, headDim)! ** -0.5 : headDim ** -0.5,
    attnLogitSoftcap: numberOr(c.attn_logit_softcapping, null),
    finalLogitSoftcap: numberOr(c.final_logit_softcapping, null),
    ropeTheta: numberOr(c.rope_theta ?? c.position_embedding_base ?? c.rotary_emb_base, 10000)!,
    ropeLocalTheta: gemma ? numberOr(c.rope_local_base_freq, null) : null,
    ropeGlobalScale: 1 / numberOr((c.rope_scaling as { factor?: unknown } | null)?.factor, 1)!,
    ropeInGraph: gemma,
    slidingWindow: gemma && windowSize !== null && windowSize > 0 ? windowSize : null,
    slidingPattern: gemma && windowSize !== null && windowSize > 0 ? pattern : null,
  };
  if (!Number.isSafeInteger(spec.nHeads) || !Number.isSafeInteger(spec.nKvHeads) || spec.nHeads % spec.nKvHeads !== 0) {
    return { spec: null, refusal: `melatonin's head sites on this ${family} model do not describe whole heads` };
  }
  return { spec, refusal: null };
}

/** Native `model_spec`'s refusal of each family without unit sites (the runtime lock's text on
 *  main). */
const UNIT_REFUSALS: Readonly<Record<string, string>> = {
  qwen3_5: "layer 0: linear-attention layer ('linear_attn') in a hybrid stack; only softmax self-attention blocks are described",
  qwen3_5_text: "layer 0: linear-attention layer ('linear_attn') in a hybrid stack; only softmax self-attention blocks are described",
};

/** Native `model_spec`'s refusal of the unit families its dense RoPE `BlockSpec` does not
 *  describe: a head's OV and input reads, which model a whole attention block, still raise it
 *  there (422); every other unit read runs on the layers' anatomy. */
const HEAD_READ_REFUSALS: Readonly<Record<string, string>> = {
  gpt2: "no rotary embedding beside the block list ('rotary_emb'); a dense block here is RoPE attention",
  gpt_neox: "layer 0: block has no softmax self-attention ('self_attn'; found attention, input_layernorm, mlp, post_attention_dropout, post_attention_layernorm, post_mlp_dropout)",
};

/** An ungated MLP's activation as melatonin runs it: GPT-2 `gelu_new` (tanh) unless `gelu`;
 *  GPT-NeoX `gelu` (erf) unless a tanh variant. */
function geluKind(family: string, c: Record<string, unknown>): BlockSpec["activation"] {
  const tanh = ["gelu_new", "gelu_pytorch_tanh", "gelu_fast"];
  if (family === "gpt2") return c.activation_function === "gelu" ? "gelu" : "gelu_tanh";
  return tanh.includes(String(c.hidden_act ?? "gelu")) ? "gelu_tanh" : "gelu";
}

/** An HF config, or an MLC chat config's `model_config` (and its `text_config` and `kwargs`),
 *  as one flat record. */
function flatConfig(config: Record<string, unknown>): Record<string, unknown> {
  const layers: Record<string, unknown>[] = [];
  const visit = (value: unknown) => {
    if (value === null || typeof value !== "object" || Array.isArray(value)) return;
    const record = value as Record<string, unknown>;
    layers.push(record);
    for (const key of ["model_config", "text_config", "kwargs"]) visit(record[key]);
  };
  visit(config);
  // Depth-first, so a nested record (MLC's `text_config`, its `kwargs`) overrides its parent's
  // placeholders (MLC's top-level `sliding_window_size: -1`).
  const out: Record<string, unknown> = {};
  for (const layer of layers) Object.assign(out, layer);
  return out;
}

function numberOr(value: unknown, fallback: number | null): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

// ------------------------------------------------------------------ GPU product ---

/** `out[r, j] = Σ_i rows[r, i] · factor[i, j]` for one row per workgroup: the row is staged in
 *  workgroup memory (the site buffer is the output too, `max(k, m)` wide), each thread sums its
 *  columns in order. `u0 = k`, `u1 = m`, `u2` the row stride. */
const PRODUCT_WGSL = /* wgsl */ `
struct HookContext {
  batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
  phase: u32, step: u32, pos_start: u32, pos_end: u32,
  n_pos: u32, n_rows: u32, grid_x: u32, flags: u32,
  u0: u32, u1: u32, u2: u32, u3: u32, u4: u32, u5: u32, u6: u32, u7: u32,
};
@group(0) @binding(0) var<storage, read_write> site_data: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;
var<workgroup> row: array<f32, 4096>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r = wid.x + wid.y * ctx.grid_x;
  let k = ctx.u0;
  let m = ctx.u1;
  let stride = ctx.u2;
  let live = r < ctx.n_rows;
  let base = r * stride;
  for (var i = lid; i < k; i = i + 256u) {
    if (live) { row[i] = site_data[base + i]; }
  }
  workgroupBarrier();
  if (!live) { return; }
  for (var j = lid; j < m; j = j + 256u) {
    var acc = 0.0;
    for (var i = 0u; i < k; i = i + 1u) {
      acc = acc + row[i] * params[i * m + j];
    }
    site_data[base + j] = acc;
  }
}
`;
const PRODUCT_MAX_INNER = 4096;
/** Row-block size of one product dispatch (bounds the staged buffer). */
const PRODUCT_ROWS = 8192;

// ------------------------------------------------------------------ residents ---

interface StoredLens {
  readonly family: LensFamily;
  readonly site: LensSite;
  readonly layer: number;
  /** The `[d, d]` matrix on the GPU, freed on release. */
  readonly matrix: MelatoninLensMatrix;
}

interface StoredStatistics {
  readonly meanE: Float32Array;
  readonly sigmaE: Float32Array;
  /** `Σ_E` on the GPU too, for the footprints' `uᵀ Σ_E u` (freed on release). */
  readonly sigma: MelatoninLensMatrix;
  readonly keep: Uint8Array;
  /** The ids the mask drops (the footprint's `−∞`), and how many it keeps. */
  readonly dropped: Uint32Array;
  readonly kept: number;
}

interface StoredPatterns {
  readonly layers: readonly number[];
  /** Per layer `[p + 1, KV, hd]`. */
  readonly keys: Float32Array[];
  /** Per layer `[H, hd]` at the anatomy position. */
  readonly queries: Float32Array[];
  readonly position: number;
}

export interface MelatoninBlockSitesOptions {
  readonly model: BlockSitesModelPort;
  readonly context: Pick<MelatoninContext, "runCustomWgsl">;
  readonly spec: BlockSpec | null;
  readonly unitRefusal: string | null;
  readonly contextTokens: number;
  readonly prefillChunkSize: number;
  /** drowse-core's head-gram kernel and activity wires. */
  readonly core: ReplayKernels;
}

/** Rows per placeholder forward of a full-vocabulary product (`[rows, V]` logits each). */
const VOCAB_FORWARD_ROWS = 64;
/** Neurons per weight read (bounds the `[n, d]` host copies of gate and up). */
const NEURON_CHUNK = 2048;
const SCALE_EPS = 1e-30;

export function melatoninBlockSitesBackend(options: MelatoninBlockSitesOptions): BrowserBlockSitesBackend {
  const { model, spec } = options;
  const L = model.info.num_layers;
  const d = model.info.hidden_size;
  const V = model.info.vocab_size;
  const units = spec !== null;
  const limits = STANDARD_BLOCK_SITES_LIMITS;
  const capabilities = validateBlockSitesCapabilities({
    limits,
    layerCount: L,
    hiddenSize: d,
    vocabSize: V,
    contextTokens: options.contextTokens,
    prefillChunkSize: options.prefillChunkSize,
    blockSpec: spec,
    unitRefusal: units ? null : options.unitRefusal ?? "the loaded model has no unit sites",
  });
  const requireUnits = (): BlockSpec => {
    if (spec === null) throw new UnsupportedBlockError(capabilities.unitRefusal!);
    return spec;
  };
  const siteNames = new Set(model.sites().map((site) => site.name));
  const normNames = new Set(model.normSites());
  /** Native still refuses a head's OV and input reads on these families (`model_spec`). */
  const headReadRefusal = HEAD_READ_REFUSALS[model.info.model_type] ?? null;

  // ---- residents (lens matrices on the GPU; the rest host-held, each a few d×d at most)
  const residents = new Map<string, { handle: BlockSitesResident; data: unknown }>();
  let serial = 0;
  const resident = <K extends BlockSitesResidentKind>(kind: K, shape: readonly number[], data: unknown, extra: object = {}): BlockSitesResident<K> => {
    const elements = shape.reduce((a, b) => a * b, 1);
    const handle = Object.freeze({ kind, id: `melatonin-${kind}-${(serial += 1)}`, bytes: 4 * elements, shape: Object.freeze([...shape]), ...extra });
    residents.set(handle.id, { handle, data });
    return handle as BlockSitesResident<K>;
  };
  const stored = <T>(handle: BlockSitesResident, kind: BlockSitesResidentKind): T => {
    const entry = residents.get(handle.id);
    if (!entry || entry.handle.kind !== kind) throw new TypeError(`${handle.id} is not a resident ${kind}`);
    return entry.data as T;
  };
  const statistics = (handle: BlockSitesResident<"embedding_statistics">) => stored<StoredStatistics>(handle, "embedding_statistics");
  const lens = (handle: BlockSitesLensLayer) => stored<StoredLens>(handle, "lens_layer");

  // ---- weights
  const gains = new Map<string, Promise<NormGain | null>>();
  const gain = (site: string) => {
    let entry = gains.get(site);
    if (!entry) {
      entry = normNames.has(site)
        ? model.normWeights(site).then((norm) => ({ weight: norm.weight, bias: norm.bias, eps: norm.eps, centred: norm.kind === "layer_norm" }))
        : Promise.resolve(null);
      gains.set(site, entry);
    }
    return entry;
  };
  const checkLayer = (layer: number) => {
    if (!Number.isSafeInteger(layer) || layer < 0 || layer >= L) throw new RangeError(`layer ${layer} is outside the model`);
  };
  /** `γ_ao`, `γ_mo` (sandwich post norms), `γ_ai`, `γ_mi` (input norms), `γ_f`. */
  const attnOutGain = (layer: number) => gain(`blocks.${layer}.attn.post_norm`);
  const mlpOutGain = (layer: number) => gain(`blocks.${layer}.mlp.post_norm`);
  const attnInGain = (layer: number) => gain(`blocks.${layer}.ln1`);
  const mlpInGain = (layer: number) => gain(`blocks.${layer}.ln2`);
  const finalGain = async () => {
    const norm = await gain("norm_final");
    if (norm === null) throw new Error("melatonin reports no final norm on this model");
    return norm;
  };
  const allIds = (n: number) => Uint32Array.from({ length: n }, (_, i) => i);
  /** Each neuron's rows at `layer` in chunks: `(first, {gate, up, down})`, `[n, d]` each. */
  async function* neuronChunks(layer: number) {
    const F = requireUnits().dFF;
    for (let first = 0; first < F; first += NEURON_CHUNK) {
      const ids = Uint32Array.from({ length: Math.min(NEURON_CHUNK, F - first) }, (_, i) => first + i);
      yield { first, weights: await model.neuronWeights(layer, ids) };
    }
  }
  /** `vectors [m, d] · W_down` over every neuron at `layer` → `[m, dFF]`, on the GPU. */
  const writeDots = async (layer: number, vectors: Float32Array): Promise<Float32Array> => {
    try {
      return await model.neuronWriteDots(layer, vectors, allIds(requireUnits().dFF));
    } catch (error) {
      throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
    }
  };
  /** `vectors [m, d] · W_O` over every head's columns at `layer` → `[m, H·hd]`, on the GPU. */
  const headDots = async (layer: number, vectors: Float32Array): Promise<Float32Array> => {
    try {
      return await model.headWriteDots(layer, vectors, allIds(requireUnits().nHeads));
    } catch (error) {
      throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
    }
  };
  /** Rows `[c, m, d]` through resident lens matrices `handles [c]`: `x @ M`, or with
   *  `transposed` `x @ Mᵀ`, in one GPU submission. */
  const transportRows = async (rows: Float32Array, handles: readonly BlockSitesLensLayer[], transposed: boolean): Promise<Float32Array> => {
    if (rows.length === 0) return new Float32Array(0);
    const matrices = handles.map((handle) => lens(handle).matrix);
    try {
      return await model.lensTransport(rows, matrices, { transpose: transposed });
    } catch (error) {
      throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
    }
  };
  const gramCache = new Map<number, Promise<Float32Array>>();
  /** Every head's write gram at `layer`, `[H, hd, hd]`: drowse-core's gram kernel over `W_O`'s
   *  rows `[H·hd, d]`, `γ_ao` applied on a sandwich block, each write centred over `d` under
   *  LayerNorms. */
  const layerGrams = (layer: number): Promise<Float32Array> => {
    let entry = gramCache.get(layer);
    if (!entry) {
      entry = (async () => {
        const s = requireUnits();
        checkLayer(layer);
        const hd = s.headDim;
        const size = s.nHeads * hd * hd;
        const o = (await model.headWeights(layer, allIds(s.nHeads))).o;
        const gamma = s.sandwich ? (await attnOutGain(layer))?.weight ?? null : null;
        const kernel = options.core.packHeadGram(s.nHeads, hd, d, { gamma, centred: s.centred });
        try {
          const [x, y, z] = kernel.workgroups;
          const result = await options.context.runCustomWgsl(kernel.source, o, {
            shape: [s.nHeads * hd, d],
            entryPoint: kernel.entryPoint,
            params: kernel.params,
            uniforms: kernel.uniforms,
            state: new Float32Array(kernel.stateLen),
            workgroups: [x, y, z],
          });
          if (result.state === null || result.state.length < size) throw new Error(`the head gram kernel returned no grams at layer ${layer}`);
          return result.state.slice(0, size);
        } catch (error) {
          throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
        } finally {
          kernel.free();
        }
      })();
      entry.catch(() => gramCache.delete(layer));
      gramCache.set(layer, entry);
    }
    return entry;
  };

  // ---- products
  /** `rows [n, k] · factor [k, m]` → `[n, m]`, on the GPU. */
  async function product(rows: Float32Array, n: number, k: number, factor: Float32Array, m: number): Promise<Float32Array> {
    const out = new Float32Array(n * m);
    if (n === 0 || m === 0) return out;
    if (k > PRODUCT_MAX_INNER) throw new RangeError(`a product's inner width ${k} exceeds ${PRODUCT_MAX_INNER}`);
    const width = Math.max(k, m);
    for (let first = 0; first < n; first += PRODUCT_ROWS) {
      const count = Math.min(PRODUCT_ROWS, n - first);
      const data = new Float32Array(count * width);
      for (let r = 0; r < count; r += 1) data.set(rows.subarray((first + r) * k, (first + r + 1) * k), r * width);
      let result;
      try {
        result = await options.context.runCustomWgsl(PRODUCT_WGSL, data, {
          shape: [count, width],
          params: factor,
          uniforms: [k, m, width],
          workgroups: "per_row",
        });
      } catch (error) {
        throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
      }
      for (let r = 0; r < count; r += 1) out.set(result.data.subarray(r * width, r * width + m), (first + r) * m);
    }
    return out;
  }
  /** `W_U · N_f(x)` of every token for each residual row of `rows [n, d]` → `[n, V]`. */
  async function vocabLogits(rows: Float32Array, n: number): Promise<Float32Array> {
    const x = await finalNormRows(rows, n);
    const out = new Float32Array(n * V);
    for (let first = 0; first < n; first += VOCAB_FORWARD_ROWS) {
      const count = Math.min(VOCAB_FORWARD_ROWS, n - first);
      const values = x.slice(first * d, (first + count) * d);
      const json = JSON.stringify({
        format: 1,
        actions: [{ op: "patch", site: "norm_final", buf_idx: 0, shape: [count, d], alpha: 1, positions: { kind: "all" } }],
      });
      const hooks = model.prepareHooksFromWire(json, [values]);
      try {
        const forward = await model.forward(new Uint32Array(count), { hooks, logits: "all" });
        out.set(forward.logits.subarray(0, count * V), first * V);
      } catch (error) {
        throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
      } finally {
        hooks.free();
      }
    }
    return out;
  }
  /** `N_f(rows)`: the final norm with its effective gain (a LayerNorm centres first and adds
   *  its bias). */
  async function finalNormRows(rows: Float32Array, n: number): Promise<Float32Array> {
    const { weight, bias, eps, centred } = await finalGain();
    const out = new Float32Array(n * d);
    for (let r = 0; r < n; r += 1) {
      const mean = centred ? rowMean(rows, r * d, d) : 0;
      const scale = normScale(rows, r * d, d, eps, centred);
      for (let i = 0; i < d; i += 1) out[r * d + i] = (rows[r * d + i] - mean) * scale * weight[i] + (bias === null ? 0 : bias[i]);
    }
    return out;
  }
  const logSumExpRow = (values: Float32Array, offset: number, width: number): number => {
    let max = -Infinity;
    for (let j = 0; j < width; j += 1) max = Math.max(max, values[offset + j]);
    let total = 0;
    for (let j = 0; j < width; j += 1) total += Math.exp(values[offset + j] - max);
    return max + Math.log(total);
  };
  /** Vocabulary rows `[n, d]`: `s_E·E[v] − mean_E` or `γ_f ⊙ W_U[v]`. */
  const vocabRows = async (kind: "embed" | "unembed", ids: Int32Array, stats: StoredStatistics | null): Promise<Float32Array> => {
    const n = ids.length;
    const u32 = Uint32Array.from(ids);
    if (kind === "embed") {
      if (stats === null) throw new TypeError("embedding rows need the embedding statistics");
      const s = embedScale();
      const raw = await model.embedRows(u32);
      const out = new Float32Array(n * d);
      for (let r = 0; r < n; r += 1) for (let i = 0; i < d; i += 1) out[r * d + i] = raw[r * d + i] * s - stats.meanE[i];
      return out;
    }
    const { weight } = await finalGain();
    const raw = await model.unembedRows(u32);
    const out = new Float32Array(n * d);
    for (let r = 0; r < n; r += 1) for (let i = 0; i < d; i += 1) out[r * d + i] = raw[r * d + i] * weight[i];
    return out;
  };
  const embedScale = () => spec?.embedScale ?? 1;
  /** `uᵀ Σ_E u`. */
  const variance = (stats: StoredStatistics, u: ArrayLike<number>, offset: number): number => {
    let s = 0;
    for (let i = 0; i < d; i += 1) {
      let row = 0;
      for (let j = 0; j < d; j += 1) row += stats.sigmaE[i * d + j] * u[offset + j];
      s += u[offset + i] * row;
    }
    return s;
  };
  const checkK = (k: number) => {
    if (!Number.isSafeInteger(k) || k < 1 || k > limits.maxLensReadTopK) throw new RangeError(`k must be in [1, ${limits.maxLensReadTopK}]`);
  };

  // ------------------------------------------------------------------ replay ---
  let replayOpen = false;
  const openReplay = async (request: BlockSitesReplayRequest, signal?: AbortSignal): Promise<BrowserBlockSitesReplay> => {
    const s = requireUnits();
    validateReplayRequest(capabilities, request);
    signal?.throwIfAborted();
    if (replayOpen) {
      throw Object.assign(new Error("The browser model is already replaying a node"), { code: "REPLAY_BUSY", status: 409, recoverable: true });
    }
    replayOpen = true;
    const tokenCount = request.tokenCount ?? capabilities.contextTokens;
    const controls = request.program?.controls.length ?? 0;
    const p = request.anatomyPosition;
    const layout = anatomyTapLayout(d, s);
    const H = s.nHeads;
    const KV = s.nKvHeads;
    const hd = s.headDim;
    const actions: ExtraReadAction[] = [];
    const at = (position: number) => ({ kind: "absolute", indices: [position] });
    const all = { kind: "all" };
    const site = (layer: number, name: string) => `blocks.${layer}.${name}`;
    const mlpOutSite = (layer: number) => s.sandwich ? site(layer, "mlp.proj") : site(layer, "mlp.out");
    const attnOutSite = (layer: number) => s.sandwich ? site(layer, "attn.proj") : site(layer, "attn.out");
    if (p !== null) {
      actions.push({ op: "read", site: site(0, "resid_pre"), tag: "anatomy.in", positions: at(p) });
      for (let layer = 0; layer < L; layer += 1) {
        // A parallel block taps no `mid`: it is the block's input plus the attention write.
        if (!s.parallel) actions.push({ op: "read", site: site(layer, "resid_mid"), tag: `anatomy.${layer}.mid`, positions: at(p) });
        actions.push(
          { op: "read", site: site(layer, "resid_post"), tag: `anatomy.${layer}.out_pre`, positions: at(p), before_writes: true },
          { op: "read", site: site(layer, "resid_post"), tag: `anatomy.${layer}.out`, positions: at(p) },
          { op: "read", site: site(layer, "mlp.act"), tag: `anatomy.${layer}.act`, positions: at(p) },
          { op: "read", site: mlpOutSite(layer), tag: `anatomy.${layer}.mlp_o`, positions: at(p) },
          { op: "read", site: site(layer, "attn.z"), tag: `anatomy.${layer}.z`, positions: at(p) },
          { op: "read", site: attnOutSite(layer), tag: `anatomy.${layer}.attn_o`, positions: at(p) },
        );
      }
    }
    const patternLayers = request.patternLayers ?? [];
    const rotated = (layer: number, name: "q" | "k") => siteNames.has(site(layer, `attn.${name}_rot`)) ? site(layer, `attn.${name}_rot`) : site(layer, `attn.${name}`);
    for (const layer of patternLayers) {
      actions.push(
        { op: "read", site: rotated(layer, "k"), tag: `pattern.${layer}.k`, positions: all },
        { op: "read", site: rotated(layer, "q"), tag: `pattern.${layer}.q`, positions: at(p!) },
      );
    }
    let plan: ActivityPlan | null = null;
    /** The unsteered replay's activity wire (a steered replay's belongs to its steering). */
    let activityWire: SteeringWirePort | null = null;
    let stateSlot: string | null = null;
    let steering: PreparedSteering | null = null;
    let hooks: PreparedHookProgram | null = null;
    let session: MelatoninSession | null = null;
    const release = () => {
      if (steering !== null) steering.free();
      else {
        hooks?.free();
        activityWire?.free();
      }
      session?.free();
      steering = null;
      hooks = null;
      activityWire = null;
      session = null;
      replayOpen = false;
    };
    /** The unsteered activity wire's mask, with the appended reads on. */
    let unsteeredMask: Uint8Array | null = null;
    try {
      if (request.activity !== null) {
        plan = activityPlan({
          spec: s,
          layerCount: L,
          request: request.activity,
          scales: stored<Float32Array>(request.activity.scales, "unit_scales"),
          grams: stored<Float32Array>(await backend.residentHeadGrams(), "head_grams"),
          attnOutNormEps: await Promise.all(Array.from({ length: L }, async (_, layer) =>
            s.sandwich ? (await attnOutGain(layer))?.eps ?? null : null)),
        });
      }
      const compiled = (request.program as MelatoninReplayProgram | null)?.compiled ?? null;
      if (compiled?.program) {
        const activity = plan;
        steering = await PreparedSteering.prepare(model as unknown as SteeringModelPort, compiled.program, compiled.gates, {
          extraReads: actions,
          ...(activity === null ? {} : {
            wire: (program, sites, down) => {
              const wire = program.toActivityWire(activity, sites, down);
              stateSlot = wire.stateSlot;
              return wire;
            },
          }),
        });
        hooks = steering.hooks as unknown as PreparedHookProgram;
      } else if (plan !== null) {
        const wire = options.core.buildActivityWire(plan);
        activityWire = wire;
        stateSlot = wire.stateSlot;
        const body = JSON.parse(wire.json) as { actions: unknown[] };
        const wireActions = body.actions.length;
        body.actions.push(...actions);
        hooks = model.prepareHooksFromWire(JSON.stringify(body), wire.buffers);
        unsteeredMask = new Uint8Array(wireActions + actions.length).fill(1);
        unsteeredMask.set(wire.mask(new Uint8Array(0)));
      } else if (actions.length > 0) {
        hooks = model.prepareHooksFromWire(JSON.stringify({ format: 1, actions }), []);
      }
      session = model.newSession(tokenCount);
    } catch (error) {
      release();
      throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
    }
    const anatomy = p === null ? null : new Float32Array(L * layout.stride);
    const keys = new Map<number, Float32Array>(patternLayers.map((layer) => [layer, new Float32Array((p! + 1) * KV * hd)]));
    const queries = new Map<number, Float32Array>();
    let fed = 0;
    let open = true;
    const take = (reads: Record<string, TensorRead>, tag: string, width: number): Float32Array | null => {
      const read = reads[tag];
      if (read === undefined || read.data.length < width) return null;
      return read.data.subarray(read.data.length - width);
    };
    const collect = (reads: Record<string, TensorRead>, first: number, count: number) => {
      if (anatomy !== null && p! >= first && p! < first + count) {
        const put = (layer: number, offset: number, tag: string, width: number) => {
          const value = take(reads, tag, width);
          if (value === null) throw new Error(`melatonin returned no ${tag} readback`);
          anatomy.set(value, layer * layout.stride + offset);
        };
        put(0, layout.blockIn, "anatomy.in", d);
        for (let layer = 0; layer < L; layer += 1) {
          if (layer > 0) anatomy.set(take(reads, `anatomy.${layer - 1}.out`, d)!, layer * layout.stride + layout.blockIn);
          if (!s.parallel) put(layer, layout.mid, `anatomy.${layer}.mid`, d);
          put(layer, layout.outPre, `anatomy.${layer}.out_pre`, d);
          put(layer, layout.out, `anatomy.${layer}.out`, d);
          put(layer, layout.act, `anatomy.${layer}.act`, s.dFF);
          put(layer, layout.mlpO, `anatomy.${layer}.mlp_o`, d);
          put(layer, layout.z, `anatomy.${layer}.z`, H * hd);
          put(layer, layout.attnO, `anatomy.${layer}.attn_o`, d);
          if (s.parallel) {
            const base = layer * layout.stride;
            for (let i = 0; i < d; i += 1) anatomy[base + layout.mid + i] = anatomy[base + layout.blockIn + i] + anatomy[base + layout.attnO + i];
          }
        }
        for (const layer of patternLayers) {
          const q = take(reads, `pattern.${layer}.q`, H * hd);
          if (q === null) throw new Error(`melatonin returned no pattern query at layer ${layer}`);
          queries.set(layer, Float32Array.from(q));
        }
      }
      for (const layer of patternLayers) {
        const stop = Math.min(first + count, p! + 1);
        if (stop <= first) continue;
        const read = reads[`pattern.${layer}.k`];
        if (read === undefined || read.data.length < count * KV * hd) throw new Error(`melatonin returned no pattern keys at layer ${layer}`);
        keys.get(layer)!.set(read.data.subarray(0, (stop - first) * KV * hd), first * KV * hd);
      }
    };
    const forward = async (segment: BlockSitesReplaySegment): Promise<BlockSitesForwardReadback> => {
      if (!open) throw new Error("The replay is closed");
      if (segment.frame.length !== controls) {
        throw new TypeError(`A replay frame has one byte per control (${controls}), got ${segment.frame.length}`);
      }
      const T = segment.tokenIds.length;
      if (fed + T > tokenCount) throw new RangeError(`The replay was sized to ${tokenCount} positions`);
      // A control firing on the segment's last row alone (fire code 2: the prompt's last
      // position) stays off in the chunks before the one holding that row.
      const lastOnly = segment.frame.includes(2);
      const before = lastOnly ? segment.frame.map((code) => (code === 2 ? 0 : code)) : segment.frame;
      if (steering === null && unsteeredMask !== null) hooks!.setActive(unsteeredMask);
      let last: Record<string, TensorRead> = {};
      for (let start = 0; start < T; start += capabilities.prefillChunkSize) {
        signal?.throwIfAborted();
        const chunk = segment.tokenIds.subarray(start, Math.min(T, start + capabilities.prefillChunkSize));
        const final = start + chunk.length === T;
        if (steering !== null && (start === 0 || (lastOnly && final))) {
          steering.applyFrame(final ? segment.frame : before);
        }
        try {
          const out = await model.forward(Uint32Array.from(chunk), { session: session!, ...(hooks ? { hooks } : {}), logits: "none" });
          last = out.reads;
        } catch (error) {
          throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
        }
        collect(last, fed, chunk.length);
        fed += chunk.length;
      }
      if (steering === null || !steering.hasGates) return { gateScores: null };
      return { gateScores: Object.fromEntries(await steering.score(last)) };
    };
    return {
      forward,
      async finish(): Promise<BlockSitesReplayResult> {
        if (!open) throw new Error("The replay is closed");
        open = false;
        try {
          if (fed !== tokenCount) throw new Error(`REPLAY_INCOMPLETE: ${fed} of ${tokenCount} positions were fed`);
          const activity = request.activity === null
            ? null
            : activityResult(await session!.getState(stateSlot!), s, L, request.activity);
          let patterns: BlockSitesResident<"pattern_capture"> | null = null;
          if (patternLayers.length > 0 && p !== null) {
            patterns = resident("pattern_capture", [patternLayers.length, KV, p + 1, hd], {
              layers: [...patternLayers],
              keys: patternLayers.map((layer) => keys.get(layer)!),
              queries: patternLayers.map((layer) => queries.get(layer)!),
              position: p,
            } satisfies StoredPatterns);
          }
          return {
            anatomyTaps: anatomy === null ? null : f32Tensor(anatomy, [L, layout.stride]),
            activity: activity === null || request.activity === null
              ? null
              : {
                  state: f32Tensor(activity.state, [L, activityStateLayout(s).stride]),
                  traces: f32Tensor(activity.traces, [request.activity.traces.length, request.activity.rowCount]),
                  population: activity.population === null ? null : f32Tensor(activity.population, [L, s.dFF + H]),
                },
            patterns,
          };
        } finally {
          release();
        }
      },
      async cancel() {
        if (!open) return;
        open = false;
        release();
      },
    };
  };

  // ------------------------------------------------------------------ surface ---
  let grams: BlockSitesResident<"head_grams"> | null = null;
  const backend: BrowserBlockSitesBackend = {
    capabilities: () => capabilities,

    async residentHeadGrams() {
      const s = requireUnits();
      if (grams === null) {
        const hd = s.headDim;
        const all = new Float32Array(L * s.nHeads * hd * hd);
        for (let layer = 0; layer < L; layer += 1) all.set(await layerGrams(layer), layer * s.nHeads * hd * hd);
        grams = resident("head_grams", [L, s.nHeads, hd, hd], all);
      }
      return grams;
    },
    async uploadUnitScales(scales: F32Tensor) {
      const s = requireUnits();
      requireTensorShape(scales, "f32", [L, 2 * s.dFF + s.nHeads], "unit scales");
      return resident("unit_scales", scales.shape, Float32Array.from(scales.data));
    },
    async uploadLensLayer(family, lensSite, layer, matrix) {
      requireTensorShape(matrix, "f32", [d, d], "lens matrix");
      if (lensSite === "mid") requireUnits();
      let gpu: MelatoninLensMatrix;
      try {
        gpu = model.createLensMatrix(matrix.data);
      } catch (error) {
        throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
      }
      return resident("lens_layer", [1, d, d], { family, site: lensSite, layer, matrix: gpu } satisfies StoredLens, { family, site: lensSite, layer }) as BlockSitesLensLayer;
    },
    async uploadEmbeddingStatistics(value: BlockSitesEmbeddingStatistics) {
      requireTensorShape(value.meanE, "f32", [d], "mean_E");
      requireTensorShape(value.sigmaE, "f32", [d, d], "Σ_E");
      requireTensorShape(value.mask, "u32", [Math.ceil(V / 32)], "token mask");
      const keep = Uint8Array.from({ length: V }, (_, v) => (value.mask.data[v >>> 5] >>> (v & 31)) & 1);
      const dropped: number[] = [];
      keep.forEach((bit, v) => { if (bit === 0) dropped.push(v); });
      let sigma: MelatoninLensMatrix;
      try {
        sigma = model.createLensMatrix(value.sigmaE.data);
      } catch (error) {
        throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
      }
      return resident("embedding_statistics", [d + d * d], {
        meanE: Float32Array.from(value.meanE.data),
        sigmaE: Float32Array.from(value.sigmaE.data),
        sigma,
        keep,
        dropped: Uint32Array.from(dropped),
        kept: V - dropped.length,
      } satisfies StoredStatistics);
    },
    async release(handle) {
      if (handle.kind === "head_grams") return;
      const entry = residents.get(handle.id);
      residents.delete(handle.id);
      if (entry?.handle.kind === "lens_layer") (entry.data as StoredLens).matrix.free();
      if (entry?.handle.kind === "embedding_statistics") (entry.data as StoredStatistics).sigma.free();
    },

    openReplay,
    async attentionRows(capture, heads) {
      const s = requireUnits();
      const data = stored<StoredPatterns>(capture, "pattern_capture");
      const pos = data.position;
      const H = s.nHeads;
      const KV = s.nKvHeads;
      const hd = s.headDim;
      const out = new Float32Array(heads.length * (pos + 1));
      heads.forEach(({ layer, head }, n) => {
        const index = data.layers.indexOf(layer);
        if (index < 0) throw new RangeError(`layer ${layer} was not captured`);
        if (!(Number.isSafeInteger(head) && head >= 0 && head < H)) throw new RangeError(`head ${head} is outside the layer`);
        const g = Math.floor(head / (H / KV));
        const local = isLocalAttentionLayer(s, layer) && s.slidingWindow !== null;
        const lo = local ? Math.max(0, pos - s.slidingWindow! + 1) : 0;
        const q = data.queries[index];
        const k = data.keys[index];
        const scores = new Float64Array(pos + 1).fill(-Infinity);
        let max = -Infinity;
        for (let j = lo; j <= pos; j += 1) {
          let dot = 0;
          for (let i = 0; i < hd; i += 1) dot += q[head * hd + i] * k[(j * KV + g) * hd + i];
          let score = dot * s.attnScaling;
          if (s.attnLogitSoftcap !== null) score = Math.tanh(score / s.attnLogitSoftcap) * s.attnLogitSoftcap;
          scores[j] = score;
          max = Math.max(max, score);
        }
        let total = 0;
        for (let j = lo; j <= pos; j += 1) total += Math.exp(scores[j] - max);
        for (let j = 0; j <= pos; j += 1) out[n * (pos + 1) + j] = scores[j] === -Infinity ? 0 : Math.exp(scores[j] - max) / total;
      });
      return f32Tensor(out, [heads.length, pos + 1]);
    },

    async unitWeightRows(kind: UnitWeightRowsKind, list: readonly BlockSitesUnitRef[]) {
      const s = requireUnits();
      const hd = s.headDim;
      const width = kind === "neuron_write" ? d : kind === "neuron_read" ? 2 * d : kind === "head_write" ? d * hd : 3 * hd * d;
      const out = new Float32Array(list.length * width);
      for (const [n, unit] of list.entries()) {
        checkLayer(unit.layer);
        const base = n * width;
        if (kind === "neuron_write" || kind === "neuron_read") {
          if (!(Number.isSafeInteger(unit.index) && unit.index >= 0 && unit.index < s.dFF)) throw new RangeError(`neuron ${unit.index} is outside the layer`);
          const weights = await model.neuronWeights(unit.layer, Uint32Array.of(unit.index));
          if (kind === "neuron_write") {
            const g = s.sandwich ? (await mlpOutGain(unit.layer))?.weight ?? null : null;
            const mean = s.centred ? rowMean(weights.down, 0, d) : 0;
            for (let i = 0; i < d; i += 1) out[base + i] = (weights.down[i] - mean) * (g === null ? 1 : g[i]);
          } else {
            const g = (await mlpInGain(unit.layer))!.weight;
            // `(â, b̂)`; an ungated MLP reads one row, its `b̂` zero.
            const rows = s.gated ? [weights.gate!, weights.up] : [weights.up];
            rows.forEach((row, part) => out.set(readRow(row, 0, g, s.centred), base + part * d));
          }
          continue;
        }
        if (!(Number.isSafeInteger(unit.index) && unit.index >= 0 && unit.index < s.nHeads)) throw new RangeError(`head ${unit.index} is outside the layer`);
        if (kind === "head_read" && headReadRefusal !== null) throw new UnsupportedBlockError(headReadRefusal);
        const weights = await model.headWeights(unit.layer, Uint32Array.of(unit.index));
        if (kind === "head_write") {
          const g = s.sandwich ? (await attnOutGain(unit.layer))?.weight ?? null : null;
          for (let j = 0; j < hd; j += 1) {
            const mean = s.centred ? rowMean(weights.o, j * d, d) : 0;
            for (let i = 0; i < d; i += 1) out[base + i * hd + j] = (g === null ? 1 : g[i]) * (weights.o[j * d + i] - mean);
          }
        } else {
          const g = (await attnInGain(unit.layer))!.weight;
          [weights.q, weights.k, weights.v].forEach((rows, role) => {
            for (let r = 0; r < hd; r += 1) {
              for (let i = 0; i < d; i += 1) out[base + (role * hd + r) * d + i] = g[i] * rows[r * d + i];
            }
          });
        }
      }
      const shape = kind === "neuron_write" ? [list.length, d] : kind === "neuron_read" ? [list.length, 2, d] : kind === "head_write" ? [list.length, d, hd] : [list.length, 3, hd, d];
      return f32Tensor(out, shape);
    },
    async headWriteGrams(heads) {
      const s = requireUnits();
      const hd = s.headDim;
      const out = new Float32Array(heads.length * hd * hd);
      for (const [n, { layer, head }] of heads.entries()) {
        checkLayer(layer);
        out.set((await layerGrams(layer)).subarray(head * hd * hd, (head + 1) * hd * hd), n * hd * hd);
      }
      return f32Tensor(out, [heads.length, hd, hd]);
    },
    async layerWriteScores(x, layers) {
      const s = requireUnits();
      requireTensorShape(x, "f32", [layers.length, null, d], "write-score rows");
      const [c, m] = [x.shape[0], x.shape[1]];
      const F = s.dFF;
      const out = new Float32Array(c * m * F);
      for (let l = 0; l < c; l += 1) {
        checkLayer(layers[l]);
        const g = s.sandwich ? (await mlpOutGain(layers[l]))?.weight ?? null : null;
        // vectors [m, d]: γ_mo ⊙ x_r as row r, centred under LayerNorms (`x · centred(w)`).
        const vectors = new Float32Array(m * d);
        for (let r = 0; r < m; r += 1) {
          for (let i = 0; i < d; i += 1) vectors[r * d + i] = x.data[(l * m + r) * d + i] * (g === null ? 1 : g[i]);
          if (s.centred) centre(vectors, r * d, d);
        }
        out.set(await writeDots(layers[l], vectors), l * m * F);
      }
      return f32Tensor(out, [c, m, F]);
    },
    async layerReadScores(x, layers) {
      const s = requireUnits();
      requireTensorShape(x, "f32", [layers.length, null, d], "read-score rows");
      const [c, m] = [x.shape[0], x.shape[1]];
      const F = s.dFF;
      const out = new Float32Array(c * 2 * m * F);
      for (let l = 0; l < c; l += 1) {
        checkLayer(layers[l]);
        const g = (await mlpInGain(layers[l]))!.weight;
        const factor = new Float32Array(d * m);
        for (let r = 0; r < m; r += 1) for (let i = 0; i < d; i += 1) factor[i * m + r] = x.data[(l * m + r) * d + i];
        for await (const { first, weights } of neuronChunks(layers[l])) {
          const count = weights.up.length / d;
          // An ungated MLP's second read row is zero, and so are its scores.
          for (const [part, rows] of (s.gated ? [weights.gate!, weights.up] : [weights.up]).entries()) {
            const unit = new Float32Array(count * d);
            for (let n = 0; n < count; n += 1) unit.set(readRow(rows, n * d, g, s.centred), n * d);
            const scores = await product(unit, count, d, factor, m);
            for (let n = 0; n < count; n += 1) for (let r = 0; r < m; r += 1) out[((l * 2 + part) * m + r) * F + first + n] = scores[n * m + r];
          }
        }
      }
      return f32Tensor(out, [c, 2, m, F]);
    },
    async neuronContributions(g, act, mlpO, layers) {
      const s = requireUnits();
      const c = layers.length;
      const F = s.dFF;
      const out = new Float32Array(c * F);
      for (let l = 0; l < c; l += 1) {
        checkLayer(layers[l]);
        const gm = s.sandwich ? (await mlpOutGain(layers[l]))?.weight ?? null : null;
        const r = s.sandwich ? normScale(mlpO.data, l * d, d, s.rmsEps, s.centred) : 1;
        const factor = writeCotangent(g.data, l * d, d, gm, s.centred);
        const dots = await writeDots(layers[l], factor);
        for (let n = 0; n < F; n += 1) out[l * F + n] = act.data[l * F + n] * dots[n] * r;
      }
      return f32Tensor(out, [c, F]);
    },
    async headContributions(g, z, attnO, layers) {
      const s = requireUnits();
      const c = layers.length;
      const H = s.nHeads;
      const hd = s.headDim;
      const out = new Float32Array(c * H);
      for (let l = 0; l < c; l += 1) {
        checkLayer(layers[l]);
        const ga = s.sandwich ? (await attnOutGain(layers[l]))?.weight ?? null : null;
        const r = s.sandwich ? normScale(attnO.data, l * d, d, s.rmsEps, s.centred) : 1;
        // ((g ⊙ γ_ao)ᵀ W_O)[h·hd + j] for every head's columns.
        const factor = writeCotangent(g.data, l * d, d, ga, s.centred);
        const dots = await headDots(layers[l], factor);
        for (let h = 0; h < H; h += 1) {
          let total = 0;
          for (let j = 0; j < hd; j += 1) total += dots[h * hd + j] * z.data[l * H * hd + h * hd + j];
          out[l * H + h] = r * total;
        }
      }
      return f32Tensor(out, [c, H]);
    },
    async headWriteNorms(z, attnO, layers) {
      const s = requireUnits();
      const c = layers.length;
      const H = s.nHeads;
      const hd = s.headDim;
      const out = new Float32Array(c * H);
      for (let l = 0; l < c; l += 1) {
        checkLayer(layers[l]);
        const G = await layerGrams(layers[l]);
        const r = s.sandwich ? normScale(attnO.data, l * d, d, s.rmsEps, s.centred) : 1;
        for (let h = 0; h < H; h += 1) {
          let q = 0;
          for (let a = 0; a < hd; a += 1) {
            let row = 0;
            for (let b = 0; b < hd; b += 1) row += G[(h * hd + a) * hd + b] * z.data[l * H * hd + h * hd + b];
            q += z.data[l * H * hd + h * hd + a] * row;
          }
          out[l * H + h] = Math.sqrt(Math.max(0, q)) * r;
        }
      }
      return f32Tensor(out, [c, H]);
    },
    async vocabRowsTimes(request) {
      const n = request.ids.length;
      const stats = request.kind === "embed" ? statistics(request.statistics!) : null;
      const rows = await vocabRows(request.kind, request.ids, stats);
      if ("lens" in request.factor) {
        return f32Tensor(await transportRows(rows, [request.factor.lens], request.factor.transpose), [n, d]);
      }
      requireTensorShape(request.factor, "f32", [d, null], "vocabulary factor");
      const m = request.factor.shape[1];
      return f32Tensor(await product(rows, n, d, request.factor.data, m), [n, m]);
    },
    async vocabReadoutTopK(rows, k) {
      checkK(k);
      const n = rows.shape[0];
      requireTensorShape(rows, "f32", [n, d], "readout rows");
      let read;
      try {
        read = await model.lensRead(rows.data, { nRows: n, topK: k });
      } catch (error) {
        throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
      }
      const width = read.topK;
      const ids = new Int32Array(n * k);
      const logits = new Float32Array(n * k).fill(-Infinity);
      for (let r = 0; r < n; r += 1) {
        for (let j = 0; j < Math.min(k, width); j += 1) {
          ids[r * k + j] = read.topIds[r * width + j];
          logits[r * k + j] = Math.log(read.topProbs[r * width + j]) + read.logsumexp[r];
        }
      }
      return { ids: i32Tensor(ids, [n, k]), logits: f32Tensor(logits, [n, k]), logSumExp: f32Tensor(Float32Array.from(read.logsumexp.subarray(0, n)), [n]) };
    },
    async vocabTokenLogits(rows, ids) {
      const n = rows.shape[0];
      const j = ids.shape[1];
      const all = await vocabLogits(rows.data, n);
      const out = new Float32Array(n * j);
      const lse = new Float32Array(n);
      for (let r = 0; r < n; r += 1) {
        lse[r] = logSumExpRow(all, r * V, V);
        for (let c = 0; c < j; c += 1) out[r * j + c] = all[r * V + ids.data[r * j + c]];
      }
      return { logits: f32Tensor(out, [n, j]), logSumExp: f32Tensor(lse, [n]) };
    },
    async vocabLogitMoments(rows, statsHandle) {
      const n = rows.shape[0];
      const keep = statsHandle ? statistics(statsHandle).keep : null;
      const all = await vocabLogits(rows.data, n);
      const out = new Float32Array(2 * n);
      for (let r = 0; r < n; r += 1) {
        let count = 0;
        let mean = 0;
        for (let v = 0; v < V; v += 1) if (!keep || keep[v]) { mean += all[r * V + v]; count += 1; }
        mean /= count;
        let m2 = 0;
        let m3 = 0;
        let m4 = 0;
        for (let v = 0; v < V; v += 1) {
          if (keep && !keep[v]) continue;
          const c = all[r * V + v] - mean;
          m2 += c * c;
          m3 += c * c * c;
          m4 += c * c * c * c;
        }
        const variance = Math.max(m2 / count, SCALE_EPS);
        out[2 * r] = m3 / count / variance ** 1.5;
        out[2 * r + 1] = m4 / count / variance ** 2;
      }
      return f32Tensor(out, [n, 2]);
    },
    async footprintTopK(u, k, handle) {
      checkK(k);
      const stats = statistics(handle);
      const n = u.shape[0];
      requireTensorShape(u, "f32", [n, d], "footprint rows");
      const width = Math.min(k, stats.kept);
      if (n === 0 || width === 0) return { ids: i32Tensor(new Int32Array(0), [n, 0]), z: f32Tensor(new Float32Array(0), [n, 0]) };
      // `z(v) = (s_E·(u · E[v]) − u · mean_E) / sqrt(uᵀ Σ_E u)` over the input embedding, the
      // dropped ids at `−∞`, ranked on the GPU: only the top `width` per row come back. `Σ_E u`
      // runs on the GPU too (`Σ_E` is symmetric), leaving the host `n·d` products.
      let read;
      try {
        const sigmaU = await model.lensTransport(u.data, [stats.sigma], { transpose: false });
        const varU = new Float32Array(n);
        for (let r = 0; r < n; r += 1) {
          let total = 0;
          for (let i = 0; i < d; i += 1) total += u.data[r * d + i] * sigmaU[r * d + i];
          varU[r] = total;
        }
        read = await model.sLensFootprint(u.data, stats.meanE, { nRows: n, varU, maskIds: stats.dropped, topK: width });
      } catch (error) {
        throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
      }
      const ids = new Int32Array(n * width);
      const z = new Float32Array(n * width);
      for (let r = 0; r < n; r += 1) {
        for (let j = 0; j < width; j += 1) {
          const v = read.topIds[r * read.topK + j];
          if (!(v < V && stats.keep[v])) throw new Error(`the footprint ranked token ${v}, which the mask drops or the vocabulary lacks`);
          ids[r * width + j] = v;
          z[r * width + j] = read.topScores[r * read.topK + j];
        }
      }
      return { ids: i32Tensor(ids, [n, width]), z: f32Tensor(z, [n, width]) };
    },
    async unembedCotangent(hFinal, ids) {
      const n = ids.length;
      const { weight, eps, centred } = await finalGain();
      const rows = await model.unembedRows(Uint32Array.from(ids));
      const out = new Float32Array(n * d);
      // `u = r · γ ⊙ W_U[v]`, centred under a LayerNorm final norm (native `unembed_cotangent`).
      for (let r = 0; r < n; r += 1) {
        const scale = normScale(hFinal.data, r * d, d, eps, centred);
        for (let i = 0; i < d; i += 1) out[r * d + i] = scale * weight[i] * rows[r * d + i];
        if (centred) centre(out, r * d, d);
      }
      return f32Tensor(out, [n, d]);
    },
    async slensProbes(request) {
      const stats = statistics(request.statistics);
      const P = request.eTilde.shape[0];
      const out = new Float32Array(request.lens.length * P);
      // `u = (h_L − μ_L) @ K_L` for every layer at once.
      const x = new Float32Array(request.lens.length * d);
      request.lens.forEach((handle, c) => {
        const { layer } = lens(handle);
        for (let i = 0; i < d; i += 1) x[c * d + i] = request.hidden.data[layer * d + i] - request.meansOut.data[layer * d + i];
      });
      const moved = await transportRows(x, request.lens, false);
      request.lens.forEach((_, c) => {
        const u = moved.subarray(c * d, (c + 1) * d);
        const scale = Math.sqrt(Math.max(variance(stats, u, 0), SCALE_EPS));
        for (let q = 0; q < P; q += 1) {
          let dot = 0;
          for (let i = 0; i < d; i += 1) dot += u[i] * request.eTilde.data[q * d + i];
          out[c * P + q] = dot / scale;
        }
      });
      return f32Tensor(out, [request.lens.length, P]);
    },
    async footprintDirections(handles, ids, statsHandle) {
      const stats = statistics(statsHandle);
      const e = await vocabRows("embed", ids, stats);
      // M e_v for every v and matrix: rows e [n, d] times each Mᵀ, in one submission.
      const rows = new Float32Array(handles.length * ids.length * d);
      handles.forEach((_, c) => rows.set(e, c * ids.length * d));
      return f32Tensor(await transportRows(rows, handles, true), [handles.length, ids.length, d]);
    },
    async lensTransport(rows, handles, transposed) {
      requireTensorShape(rows, "f32", [handles.length, null, d], "transport rows");
      return f32Tensor(await transportRows(rows.data, handles, transposed), rows.shape);
    },
    async batchedMatmul(a, b) {
      const [B, m, k] = a.shape;
      const n = b.shape[2];
      requireTensorShape(b, "f32", [B, k, null], "matmul right");
      const out = new Float32Array(B * m * n);
      for (let z = 0; z < B; z += 1) {
        out.set(await product(a.data.subarray(z * m * k, (z + 1) * m * k), m, k, b.data.subarray(z * k * n, (z + 1) * k * n), n), z * m * n);
      }
      return f32Tensor(out, [B, m, n]);
    },
    async batchedQuadraticForm(x, matrix) {
      const [B, n] = x.shape;
      const data = "data" in matrix ? matrix : null;
      const sigma = data ? null : statistics(matrix as BlockSitesResident<"embedding_statistics">).sigmaE;
      const shared = data ? data.shape.length === 2 : true;
      const out = new Float32Array(B);
      for (let z = 0; z < B; z += 1) {
        const M = sigma ?? data!.data;
        const base = shared ? 0 : z * n * n;
        let total = 0;
        for (let i = 0; i < n; i += 1) {
          let row = 0;
          for (let j = 0; j < n; j += 1) row += M[base + i * n + j] * x.data[z * n + j];
          total += x.data[z * n + i] * row;
        }
        out[z] = total;
      }
      return f32Tensor(out, [B]);
    },
    async groupedRowNorms(x, width) {
      const [n, total] = x.shape;
      const g = total / width;
      const out = new Float32Array(n * g);
      for (let r = 0; r < n; r += 1) {
        for (let c = 0; c < g; c += 1) {
          let sum = 0;
          for (let i = 0; i < width; i += 1) sum += x.data[r * total + c * width + i] ** 2;
          out[r * g + c] = Math.sqrt(sum);
        }
      }
      return f32Tensor(out, [n, g]);
    },
    async chanMerge(state, rows) {
      const [r, dim] = rows.shape;
      if (r === 0) return state;
      const mean = new Float32Array(dim);
      const m2 = new Float32Array(dim);
      for (let i = 0; i < dim; i += 1) {
        let chunkMean = 0;
        for (let t = 0; t < r; t += 1) chunkMean += rows.data[t * dim + i];
        chunkMean /= r;
        let chunkM2 = 0;
        for (let t = 0; t < r; t += 1) chunkM2 += (rows.data[t * dim + i] - chunkMean) ** 2;
        const total = state.count + r;
        const delta = chunkMean - state.mean.data[i];
        mean[i] = state.mean.data[i] + (delta * r) / total;
        m2[i] = state.m2.data[i] + chunkM2 + (delta * delta * state.count * r) / total;
      }
      return { count: state.count + r, mean: f32Tensor(mean, [dim]), m2: f32Tensor(m2, [dim]) };
    },
    async logSumExp(x) {
      const [n, m] = x.shape;
      const out = new Float32Array(n);
      for (let r = 0; r < n; r += 1) out[r] = logSumExpRow(x.data, r * m, m);
      return f32Tensor(out, [n]);
    },
    async topK(x, k) {
      const [n, m] = x.shape;
      if (!Number.isSafeInteger(k) || k < 1 || k > 1024) throw new RangeError("top-k takes 1 to 1024");
      const width = Math.min(k, m);
      const values = new Float32Array(n * width);
      const indices = new Int32Array(n * width);
      for (let r = 0; r < n; r += 1) {
        topIndices(x.data.subarray(r * m, (r + 1) * m), width).forEach((i, j) => {
          values[r * width + j] = x.data[r * m + i];
          indices[r * width + j] = i;
        });
      }
      return { values: f32Tensor(values, [n, width]), indices: i32Tensor(indices, [n, width]) };
    },
  };
  return backend;
}

/** A norm's effective gain, bias and ε, and whether it centres (a LayerNorm). */
interface NormGain {
  readonly weight: Float32Array;
  readonly bias: Float32Array | null;
  readonly eps: number;
  readonly centred: boolean;
}

function rowMean(x: ArrayLike<number>, offset: number, width: number): number {
  let sum = 0;
  for (let i = 0; i < width; i += 1) sum += x[offset + i];
  return sum / width;
}

/** Subtract the row's mean in place. */
function centre(x: Float32Array, offset: number, width: number): void {
  const mean = rowMean(x, offset, width);
  for (let i = 0; i < width; i += 1) x[offset + i] -= mean;
}

/** A norm's per-row scale `rsqrt(mean(x²) + ε)`, over `x − mean(x)` for a LayerNorm (native
 *  `Norm.rscale`). */
function normScale(x: ArrayLike<number>, offset: number, width: number, eps: number, centred: boolean): number {
  const mean = centred ? rowMean(x, offset, width) : 0;
  let sum = 0;
  for (let i = 0; i < width; i += 1) sum += (x[offset + i] - mean) ** 2;
  return 1 / Math.sqrt(sum / width + eps);
}

/** A cotangent as it reads a write through an output norm's gain, centred under LayerNorms
 *  (native `_write_cotangent`). */
function writeCotangent(g: ArrayLike<number>, offset: number, width: number, gain: Float32Array | null, centred: boolean): Float32Array {
  const row = Float32Array.from({ length: width }, (_, i) => g[offset + i] * (gain === null ? 1 : gain[i]));
  if (centred) centre(row, 0, width);
  return row;
}

/** A read row at a norm's input: times its gain, centred under LayerNorms, unit length (native
 *  `_as_read` then `_unit`). */
function readRow(rows: ArrayLike<number>, offset: number, gain: Float32Array, centred: boolean): Float32Array {
  const row = Float32Array.from({ length: gain.length }, (_, i) => gain[i] * rows[offset + i]);
  if (centred) centre(row, 0, row.length);
  let norm = 0;
  for (let i = 0; i < row.length; i += 1) norm += row[i] ** 2;
  norm = Math.max(Math.sqrt(norm), 1e-12);
  for (let i = 0; i < row.length; i += 1) row[i] /= norm;
  return row;
}

/** Top `k` of `values` by value desc, index asc, skipping `−∞`. */
function topIndices(values: ArrayLike<number>, k: number): number[] {
  const order: number[] = [];
  for (let i = 0; i < values.length; i += 1) if (values[i] !== -Infinity) order.push(i);
  order.sort((a, b) => (values[b] - values[a]) || a - b);
  return order.slice(0, k);
}
