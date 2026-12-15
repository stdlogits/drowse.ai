import type {
  BrowserRuntimeClass,
  CatalogFile,
  CatalogInstrumentPack,
  CatalogModel,
  ModelVariant,
  RuntimeProgressEvent,
  RuntimeServiceRequest,
} from "@stdlogits/drowse/webui/lib/runtime/contracts";
import type {
  WSGenerateRequest,
  WSServerMessage,
  WSSubmitRequest,
} from "@stdlogits/drowse/webui/lib/types";
import type { ActivationSpool } from "../fitting/activationSpool";
import type { GpuAdapterLike } from "./capabilities";
import type { SteeringManifoldEntry } from "./steeringExpression";
import { anatomyStride, checkedProduct, UNIT_POSITIONS_FROM, type BlockSpec } from "./units/blockSpec";
import type { ReplayProgram } from "./units/replayProgram";

export interface BrowserModelArtifact {
  manifest: CatalogFile;
  file: File;
}

export interface BrowserInstrumentPackArtifacts {
  pack: CatalogInstrumentPack;
  /** The files that install with the pack (`packInstallFiles`). */
  artifacts: BrowserModelArtifact[];
  /** A layer file the pack fetches on first read (`packFileResidency` "on_demand"): the verified
   *  local copy, downloaded into the pack's install the first time. Absent where nothing can be
   *  fetched (release validation, a fixture): such a read refuses. */
  fetchFile?: (manifest: CatalogFile, signal: AbortSignal) => Promise<File>;
}

export interface BrowserModelLoadRequest {
  model: CatalogModel;
  variant: ModelVariant;
  /** The runtime lock's `prefillChunkSize`: the positions one prefill forward feeds. Absent
   *  or null: the engine's default chunk. */
  prefillChunkSize?: number | null;
  /** The runtime lock's `legacyRuntimeIdentitySha256`: the drowse-web-runtime-v3 identity the
   *  variant's published core and instrument packs were bound to before the melatonin engine.
   *  A pack whose sidecars name it (and its context binding) is accepted as bound to this
   *  model; null for a model whose packs bind `modelIdentitySha256` only. */
  legacyRuntimeIdentitySha256: string | null;
  requiredCorePack: CatalogInstrumentPack;
  contextTokens: number;
  runtimeClass?: BrowserRuntimeClass;
  adapter: GpuAdapterLike | null;
  artifacts: BrowserModelArtifact[];
  optionalPacks: BrowserInstrumentPackArtifacts[];
  activationSpool: ActivationSpool;
  signal: AbortSignal;
  onProgress?: (event: RuntimeProgressEvent) => void;
  onDeviceLost(failure: {
    code: string;
    message: string;
    confirmedOom: boolean;
  }): void;
}

export interface BrowserModelLoadResult {
  prefillTokensPerSecond: number | null;
  decodeTokensPerSecond: number | null;
}

export type BrowserGenerationPerformance = BrowserModelLoadResult;
export type BrowserGenerationStopReason = "user" | "internal";

export interface BrowserModelBackend {
  load(request: BrowserModelLoadRequest): Promise<BrowserModelLoadResult>;
  unload(): Promise<void>;
  refreshManifolds(signal: AbortSignal): Promise<void>;
  // Aborting must roll back staged fitting artifacts and settle before unload can proceed.
  request(
    request: RuntimeServiceRequest,
    onProgress: (event: RuntimeProgressEvent) => void,
    signal: AbortSignal,
  ): Promise<unknown>;
  generate(
    request: WSSubmitRequest | WSGenerateRequest,
    emit: (message: WSServerMessage) => void | Promise<void>,
    onAdmitted?: () => void,
  ): Promise<BrowserGenerationPerformance | void>;
  stop(reason?: BrowserGenerationStopReason): Promise<void>;
  /** The loaded compiler's installed manifolds, read without waiting on anything, for the
   *  steering checks drowse makes before its session lock; `null` when there is none to ask. */
  steeringManifolds?(): readonly SteeringManifoldEntry[] | null;
  /** The loaded library's hook ABI v6 device surface (`block-sites-v6`), read without waiting.
   *  Before a v5 library is loaded its `capabilities()` is null and every member rejects. */
  blockSites(): BrowserBlockSitesBackend;
}

export class UnavailableBrowserModelBackend implements BrowserModelBackend {
  private readonly unavailableBlockSites = rejectingBlockSitesBackend(backendUnavailable);

  blockSites(): BrowserBlockSitesBackend {
    return this.unavailableBlockSites;
  }

  async load(): Promise<never> {
    throw backendUnavailable();
  }

  async unload(): Promise<void> {}

  async refreshManifolds(): Promise<void> {}

  async request(): Promise<never> {
    throw backendUnavailable();
  }

  async generate(): Promise<never> {
    throw backendUnavailable();
  }

  async stop(): Promise<void> {}
}

function backendUnavailable(): Error & {
  code: string;
  status: number;
  recoverable: boolean;
} {
  return Object.assign(
    new Error(
      "The melatonin WebGPU backend is not available in this build",
    ),
    {
      code: "BROWSER_BACKEND_UNAVAILABLE",
      status: 503,
      recoverable: false,
    },
  );
}

// =================================================================================
// Block sites: the device surface the units service (token anatomy, unit activity, attention
// patterns, unit reads) calls and an engine implements over the model it loaded. Section
// numbers are B1's. Every tensor crossing the seam is a typed array with explicit dims and
// dtype, row-major; every value is fp32 over the resident (dequantized) weights. The CPU
// reference (`units/cpuBackend.ts`) implements it over dense weights for the fixture runtime.
// =================================================================================

// --------------------------------------------------------------------- tensors ---

export type BlockSitesDType = "f32" | "i32" | "u32" | "f16";

interface TypedTensor<D extends BlockSitesDType, A> {
  readonly dtype: D;
  readonly shape: readonly number[];
  readonly data: A;
}

export type F32Tensor = TypedTensor<"f32", Float32Array>;
export type I32Tensor = TypedTensor<"i32", Int32Array>;
export type U32Tensor = TypedTensor<"u32", Uint32Array>;
/** IEEE binary16 bit patterns (native's packed `float16` little-endian population). */
export type F16Tensor = TypedTensor<"f16", Uint16Array>;
export type BlockSitesTensor = F32Tensor | I32Tensor | U32Tensor | F16Tensor;

function tensor<D extends BlockSitesDType, A extends { length: number }>(
  dtype: D,
  data: A,
  shape: readonly number[],
): TypedTensor<D, A> {
  const elements = checkedProduct(`${dtype} tensor`, ...shape);
  if (data.length !== elements) {
    throw new TypeError(`A ${dtype} tensor of shape [${shape.join(", ")}] needs ${elements} values`);
  }
  return Object.freeze({ dtype, shape: Object.freeze([...shape]), data });
}

export const f32Tensor = (data: Float32Array, shape: readonly number[]): F32Tensor =>
  tensor("f32", data, shape);
export const i32Tensor = (data: Int32Array, shape: readonly number[]): I32Tensor =>
  tensor("i32", data, shape);
export const u32Tensor = (data: Uint32Array, shape: readonly number[]): U32Tensor =>
  tensor("u32", data, shape);
export const f16Tensor = (data: Uint16Array, shape: readonly number[]): F16Tensor =>
  tensor("f16", data, shape);

/** Check a tensor's dtype and dims; `null` in `shape` accepts any extent there. */
export function requireTensorShape<T extends BlockSitesTensor>(
  value: T,
  dtype: T["dtype"],
  shape: readonly (number | null)[],
  label: string,
): T {
  const arrays = { f32: Float32Array, i32: Int32Array, u32: Uint32Array, f16: Uint16Array };
  if (
    value.dtype !== dtype ||
    !(value.data instanceof arrays[dtype]) ||
    value.shape.length !== shape.length ||
    value.shape.some((extent, axis) => shape[axis] !== null && extent !== shape[axis]) ||
    value.data.length !== checkedProduct(label, ...value.shape)
  ) {
    const want = shape.map((extent) => extent ?? "*").join(", ");
    throw new TypeError(`${label} must be ${dtype} [${want}], got ${value.dtype} [${value.shape.join(", ")}]`);
  }
  return value;
}

// ------------------------------------------------------------------- residency ---

/** Buffers that stay on the GPU across calls until released or the model unloads. */
export type BlockSitesResidentKind =
  | "head_grams"
  | "unit_scales"
  | "lens_layer"
  | "embedding_statistics"
  | "pattern_capture";

export interface BlockSitesResident<K extends BlockSitesResidentKind = BlockSitesResidentKind> {
  readonly kind: K;
  readonly id: string;
  readonly bytes: number;
  readonly shape: readonly number[];
}

export type LensFamily = "r" | "s";
export type LensSite = "out" | "mid";

/** One fp32 lens matrix, resident as a `[1, d, d]` chunk (v4's one-matrix-per-chunk rule): R's
 *  `J_L` or S's `K_L`, fetched per layer on first read (PLAN: full-depth packs, B1 §5.3). */
export interface BlockSitesLensLayer extends BlockSitesResident<"lens_layer"> {
  readonly family: LensFamily;
  readonly site: LensSite;
  readonly layer: number;
}

/** The S lens's embedding statistics (B1 §5.1): `mean_E [d]`, `Σ_E [d, d]` and the token mask
 *  (bit `v` of `mask[v >> 5]`, little-endian, set when `v` is kept). */
export interface BlockSitesEmbeddingStatistics {
  readonly meanE: F32Tensor;
  readonly sigmaE: F32Tensor;
  readonly mask: U32Tensor;
}

// ---------------------------------------------------------------- capabilities ---

/** The bounds one replay or lens read stays within (B1 §3.4), the same on every engine. */
export interface BlockSitesLimits {
  /** Units a unit activity replay traces row by row. */
  readonly maxActivityTraces: number;
  /** Activity spans (a node's producing-forward spans) per replay. */
  readonly maxActivitySpans: number;
  /** Layers a pattern capture keeps keys for (`attentionRows`). */
  readonly maxPatternLayers: number;
  /** `k` of a vocabulary or footprint top-k read. */
  readonly maxLensReadTopK: number;
}

export const STANDARD_BLOCK_SITES_LIMITS: BlockSitesLimits = Object.freeze({
  maxActivityTraces: 32,
  maxActivitySpans: 4,
  maxPatternLayers: 16,
  maxLensReadTopK: 256,
});

export interface BlockSitesCapabilities {
  readonly limits: BlockSitesLimits;
  readonly layerCount: number;
  readonly hiddenSize: number;
  readonly vocabSize: number;
  /** The loaded context window. */
  readonly contextTokens: number;
  /** No forward, replay included, carries more rows than this (B1 §2.3). */
  readonly prefillChunkSize: number;
  /** The model's blocks as the unit members read them; null on a model whose blocks a
   *  `BlockSpec` does not describe (no unit sites). */
  readonly blockSpec: BlockSpec | null;
  /** Native `UnsupportedBlockError`'s text for a model without unit sites (B1 §7): every unit,
   *  anatomy, activity and `mid` member rejects with it (422). Null otherwise. */
  readonly unitRefusal: string | null;
}

/** Validate a capabilities record (an engine builds it at load). */
export function validateBlockSitesCapabilities(value: BlockSitesCapabilities): BlockSitesCapabilities {
  for (const key of ["layerCount", "hiddenSize", "vocabSize", "contextTokens", "prefillChunkSize"] as const) {
    if (!Number.isSafeInteger(value[key]) || value[key] < 1) {
      throw new TypeError(`Block-sites capabilities ${key} must be a positive integer`);
    }
  }
  for (const [key, limit] of Object.entries(value.limits ?? {})) {
    if (!Number.isSafeInteger(limit) || limit < 1) {
      throw new TypeError(`Block-sites limit ${key} must be a positive integer`);
    }
  }
  if ((value.blockSpec === null) !== (typeof value.unitRefusal === "string")) {
    throw new TypeError("Block-sites capabilities carry a block spec and no refusal, or the reverse");
  }
  if (value.blockSpec === null && value.unitRefusal!.length === 0) {
    throw new TypeError("A model without unit sites must name the reason");
  }
  return value;
}

/** A replay request's bounds against the surface (B1 §3.4), checked before any forward: activity
 *  spans and traces, the pattern layers, and the anatomy position inside the context. */
export function validateReplayRequest(capabilities: BlockSitesCapabilities, request: BlockSitesReplayRequest): void {
  const { limits } = capabilities;
  const tokenCount = request.tokenCount ?? capabilities.contextTokens;
  if (!Number.isSafeInteger(tokenCount) || tokenCount < 1 || tokenCount > capabilities.contextTokens) {
    throw new RangeError(`A replay feeds 1 to ${capabilities.contextTokens} positions`);
  }
  if (request.anatomyPosition !== null &&
    !(Number.isSafeInteger(request.anatomyPosition) && request.anatomyPosition >= 0 && request.anatomyPosition < tokenCount)) {
    throw new RangeError("The anatomy position is outside the replay");
  }
  const activity = request.activity;
  if (activity !== null) {
    if (activity.spans.length === 0 || activity.spans.length > limits.maxActivitySpans) {
      throw new RangeError(`Unit activity takes 1 to ${limits.maxActivitySpans} spans`);
    }
    if (activity.traces.length > limits.maxActivityTraces) {
      throw new RangeError(`Unit activity traces at most ${limits.maxActivityTraces} units`);
    }
    if (!Number.isSafeInteger(activity.rowCount) || activity.rowCount < 1) {
      throw new RangeError("Unit activity needs at least one row");
    }
    if (activity.populationRow !== null &&
      !(Number.isSafeInteger(activity.populationRow) && activity.populationRow >= 0 && activity.populationRow < activity.rowCount)) {
      throw new RangeError("The population row is outside the node");
    }
  }
  const layers = request.patternLayers;
  if (layers !== null) {
    if (layers.length === 0 || layers.length > limits.maxPatternLayers) {
      throw new RangeError(`Pattern capture takes 1 to ${limits.maxPatternLayers} layers`);
    }
    if (request.anatomyPosition === null) throw new RangeError("Pattern capture needs the anatomy position");
    if (layers.some((layer) => !(Number.isSafeInteger(layer) && layer >= 0 && layer < capabilities.layerCount)) ||
      new Set(layers).size !== layers.length) {
      throw new RangeError("Pattern layers must be distinct layers of the model");
    }
  }
}

// ------------------------------------------------------------------ generation ---

/** What one replay forward reads back for the next segment's controls: the program's gate
 *  scores after the forward, scored as the engine's generation scores them (a unit tap, a
 *  geometry probe, a lens probe), keyed by the probe each gate reads (`ReplayControl.gate`).
 *  A gate the engine could not score is absent; null for a program without gates. */
export interface BlockSitesForwardReadback {
  readonly gateScores: Readonly<Record<string, number>> | null;
}

// ---------------------------------------------------------------------- replay ---

/** One logical segment of native's `replay_segments` (B1 §2.3): its tokens are fed at the next
 *  absolute positions (the first segment at 0, a fresh sequence) under one control frame. The
 *  engine runs a segment as consecutive chunks of at most `prefillChunkSize` rows with the frame
 *  held constant; the KV cache, curve state, activity state, traces and pattern keys persist
 *  across chunks and segments. The host evaluates each segment's frame from the previous
 *  segment's gate scores, as native `drive_segments` does (a gated decode run is one position
 *  per segment). Position-targeted spans are split into segments by the caller (an all-zero
 *  frame outside a span). */
export interface BlockSitesReplaySegment {
  readonly tokenIds: Int32Array;
  /** `ReplayProgram.frame` for this segment: one byte per control, `1` where it fires. Empty
   *  for an unsteered replay. */
  readonly frame: Uint8Array;
}

/** A node's token rows read at consecutive forward columns (native `ReplayForward.spans()`):
 *  row `firstRow + i` is column `firstPosition + i`. A negative `firstPosition` marks the span's
 *  first `−firstPosition` rows unproduced: no column holds them and they read 0. */
export interface BlockSitesActivitySpan {
  readonly firstRow: number;
  readonly rows: number;
  readonly firstPosition: number;
}

/** A unit the block sites read: an MLP neuron or an attention head. */
export type UnitKind = "neuron" | "head";

export interface BlockSitesUnitRef {
  readonly kind: UnitKind;
  readonly layer: number;
  readonly index: number;
}

/** Unit activity over a node (B1 §2.3, native `_activity`): per row the scaled value (neuron
 *  `act / S_pole`, head write norm `/ S_h`), excluded (0, rank −1) where the row's column is below
 *  `UNIT_POSITIONS_FROM`; peaks keep the strictly greater `|v|`, ties the earlier row. Columns
 *  outside every span are not node rows and are skipped. */
export interface BlockSitesActivityRequest {
  readonly spans: readonly BlockSitesActivitySpan[];
  /** Token rows of the node: the trace length. */
  readonly rowCount: number;
  readonly scales: BlockSitesResident<"unit_scales">;
  /** Units traced row by row (≤ `maxActivityTraces`). */
  readonly traces: readonly BlockSitesUnitRef[];
  /** The token row whose whole population to return, or null. */
  readonly populationRow: number | null;
}

/** What a replay captures; its segments are fed one by one through `BrowserBlockSitesReplay`. */
export interface BlockSitesReplayRequest {
  /** The program the node ran under, as the loom compiled it; null replays unsteered. */
  readonly program: ReplayProgram | null;
  /** Absolute position whose anatomy taps to capture, or null (B1 §2.3). */
  readonly anatomyPosition: number | null;
  readonly activity: BlockSitesActivityRequest | null;
  /** Capture post-RoPE keys of every KV head at these layers (≤ `maxPatternLayers`) for every
   *  position, and every head's query at `anatomyPosition`, for `attentionRows` (B1 §6). */
  readonly patternLayers: readonly number[] | null;
  /** Positions the segments will feed in all (sizes the pattern keys to the replay; a segment
   *  past it is refused, and so is a finish short of it); absent, the loaded context. */
  readonly tokenCount?: number;
}

export interface BlockSitesReplayResult {
  /** `[L, ANATOMY_STRIDE]` at `anatomyPosition` (`anatomyTapLayout`), or null. */
  readonly anatomyTaps: F32Tensor | null;
  readonly activity: {
    /** `[L, 3·dFF + 3·H]`, `activityStateLayout` order; host ranks it (B1 §2.3 tie order). */
    readonly state: F32Tensor;
    /** `[traces, rowCount]` scaled values; excluded and unproduced rows read 0. */
    readonly traces: F32Tensor;
    /** `[L, dFF + H]` scaled values at `populationRow`, or null. */
    readonly population: F32Tensor | null;
  } | null;
  /** Keys and queries kept resident for `attentionRows`; the caller releases it. */
  readonly patterns: BlockSitesResident<"pattern_capture"> | null;
}

/** One replay in progress (B1 §2.3, §3.4): a fresh KV sequence and the capture buffers, held
 *  until `finish` or `cancel`. Calls are sequential; another replay or a generation waits. */
export interface BrowserBlockSitesReplay {
  /** Feed one logical segment (chunked at `prefillChunkSize`) and return its last forward's
   *  gate scores, from which the host evaluates the next segment's frame. */
  forward(segment: BlockSitesReplaySegment): Promise<BlockSitesForwardReadback>;
  /** Read the captures back and drop the sequence. */
  finish(): Promise<BlockSitesReplayResult>;
  /** Drop the sequence and every capture buffer without reading them. */
  cancel(): Promise<void>;
}

// --------------------------------------------------------------- static reads ---

export type UnitWeightRowsKind = "neuron_write" | "neuron_read" | "head_write" | "head_read";

/** The device surface. Members whose formula touches a unit site or a block weight reject with
 *  `UnsupportedBlockError` (the model's refusal) on a model without unit sites; vocabulary,
 *  footprint, lens and utility members run on every model. Arguments are validated before any
 *  dispatch. */
export interface BrowserBlockSitesBackend {
  /** The loaded model's surface, or null before a model is loaded. */
  capabilities(): BlockSitesCapabilities | null;

  // ---- residency (§2.3, §5.3) ----
  /** §2.3: `head_grams [L, H, hd, hd]`, `G_h = Bᵀ B` for every head, built once per loaded model. */
  residentHeadGrams(signal?: AbortSignal): Promise<BlockSitesResident<"head_grams">>;
  /** §2.3: soft floored reading scales `[L, 2·dFF + H]` (`unitScalesLayout`) for activity. */
  uploadUnitScales(scales: F32Tensor): Promise<BlockSitesResident<"unit_scales">>;
  /** §5.3: one lens matrix `[d, d]` (R `J_L` or S `K_L`) at `family`/`site`/`layer`. */
  uploadLensLayer(
    family: LensFamily,
    site: LensSite,
    layer: number,
    matrix: F32Tensor,
  ): Promise<BlockSitesLensLayer>;
  /** §5.1: the S embedding statistics, resident while any S read may run. */
  uploadEmbeddingStatistics(
    statistics: BlockSitesEmbeddingStatistics,
  ): Promise<BlockSitesResident<"embedding_statistics">>;
  /** Free a resident buffer; head grams are dropped with the model, not here. */
  release(resident: BlockSitesResident): Promise<void>;

  // ---- replay (§2.3, §3.4, §6) ----
  /** §2.3/§3.4: open a KV-continuing replay with the anatomy, activity and pattern taps asked
   *  for (`validateReplayRequest`); the host feeds its segments one by one. */
  openReplay(request: BlockSitesReplayRequest, signal?: AbortSignal): Promise<BrowserBlockSitesReplay>;
  /** §6: `a_j = softmax_j(q_p·k_j·scaling)` over `j = 0…p` (`j > p` and, on a local layer,
   *  `j ≤ p − W` masked to 0) for each `(layer, head)` of the capture → `[n, p + 1]`. */
  attentionRows(
    capture: BlockSitesResident<"pattern_capture">,
    heads: readonly { layer: number; head: number }[],
  ): Promise<F32Tensor>;

  // ---- static reads over the resident weights (§4.1) ----
  /** §4.1 `drowse_unit_weight_rows`: `neuron_write` `s·γ_mo ⊙ W_down[:, n]` → `[n, d]`;
   *  `neuron_read` `(â, b̂)`, `â = γ_mi ⊙ W_gate[n] / max(‖·‖, 1e-12)` → `[n, 2, d]`;
   *  `head_write` `γ_ao ⊙ W_O[:, h·hd:(h+1)·hd]` → `[n, d, hd]`; `head_read` raw
   *  `(γ_ai ⊙ W_Q^h, γ_ai ⊙ W_K^g, γ_ai ⊙ W_V^g)` → `[n, 3, hd, d]`, units in request order, any
   *  number of them. */
  unitWeightRows(kind: UnitWeightRowsKind, units: readonly BlockSitesUnitRef[]): Promise<F32Tensor>;
  /** §2.2/§4.1 `drowse_head_write_grams`: `G_h = Bᵀ B` per head → `[n, hd, hd]`. */
  headWriteGrams(heads: readonly { layer: number; head: number }[]): Promise<F32Tensor>;
  /** §4.1 `drowse_layer_write_scores`: `x [c, m, d]` at `layers [c]` → `x · (s·γ_mo ⊙ W_down)`
   *  `[c, m, dFF]`. */
  layerWriteScores(x: F32Tensor, layers: Int32Array): Promise<F32Tensor>;
  /** §4.1 `drowse_layer_read_scores`: `(â·x, b̂·x)` → `[c, 2, m, dFF]`. */
  layerReadScores(x: F32Tensor, layers: Int32Array): Promise<F32Tensor>;
  /** §4.1 `drowse_neuron_contributions`: `c_n = act_n · ((g ⊙ γ_mo)·W_down[:, n]) · r_mo · s`,
   *  `r_mo = rsqrt(mean(mlp_o²) + ε)` (Gemma; 1 on Qwen3); `g, mlpO [c, d]`, `act [c, dFF]` →
   *  `[c, dFF]`. */
  neuronContributions(
    g: F32Tensor,
    act: F32Tensor,
    mlpO: F32Tensor,
    layers: Int32Array,
  ): Promise<F32Tensor>;
  /** §4.1 `drowse_head_contributions`: `c_h = r_ao · Σ_i ((g ⊙ γ_ao)ᵀ W_O)[h·hd+i] · z[h·hd+i]`;
   *  `g, attnO [c, d]`, `z [c, H·hd]` → `[c, H]`. */
  headContributions(
    g: F32Tensor,
    z: F32Tensor,
    attnO: F32Tensor,
    layers: Int32Array,
  ): Promise<F32Tensor>;
  /** §4.1 `drowse_head_write_norms`: `sqrt(max(0, z_hᵀ G_h z_h)) · r_ao` → `[c, H]`. */
  headWriteNorms(z: F32Tensor, attnO: F32Tensor, layers: Int32Array): Promise<F32Tensor>;
  /** §4.1 `drowse_vocab_rows_times`: rows `ẽ_v = s_E·E[v] − mean_E` (`embed`, needs the
   *  statistics) or `γ_f ⊙ W_U[v]` (`unembed`) for `ids [n]`, times `factor [d, m]` or a
   *  resident lens matrix (`transpose` picks `M` or `Mᵀ`) → `[n, m]`. */
  vocabRowsTimes(request: {
    readonly kind: "embed" | "unembed";
    readonly ids: Int32Array;
    readonly factor: F32Tensor | { readonly lens: BlockSitesLensLayer; readonly transpose: boolean };
    readonly statistics?: BlockSitesResident<"embedding_statistics">;
  }): Promise<F32Tensor>;
  /** §4.1 `drowse_vocab_readout_topk`: `softmax(W_U · N_f(rows))` over the full vocabulary,
   *  fp32 normalizer; top `k ≤ maxLensReadTopK` by logit desc, id asc. `rows [n, d]`. */
  vocabReadoutTopK(rows: F32Tensor, k: number): Promise<{
    readonly ids: I32Tensor;
    readonly logits: F32Tensor;
    readonly logSumExp: F32Tensor;
  }>;
  /** §4.1 `drowse_vocab_token_logits`: the same path at `ids [n, j]` → logits `[n, j]`. */
  vocabTokenLogits(rows: F32Tensor, ids: I32Tensor): Promise<{
    readonly logits: F32Tensor;
    readonly logSumExp: F32Tensor;
  }>;
  /** §4.1 `drowse_vocab_logit_moments`: skew and kurtosis of `W_U · N_f(row)` over the kept ids
   *  (the statistics' mask; every id when absent) → `[n, 2]`. */
  vocabLogitMoments(
    rows: F32Tensor,
    statistics?: BlockSitesResident<"embedding_statistics">,
  ): Promise<F32Tensor>;
  /** §4.1/§5.1 `drowse_footprint_topk`: `z_v = (s_E·(u·E[v]) − u·mean_E) / sqrt(max(uᵀΣ_E u,
   *  1e-30))`, masked ids `−∞`; top `k ≤ maxLensReadTopK`, z desc, id asc. `u [n, d]`. */
  footprintTopK(
    u: F32Tensor,
    k: number,
    statistics: BlockSitesResident<"embedding_statistics">,
  ): Promise<{ readonly ids: I32Tensor; readonly z: F32Tensor }>;
  /** §4.1 `drowse_unembed_cotangent`: `u = rsqrt(mean(h²) + ε_f) · γ_f ⊙ W_U[v]`;
   *  `hFinal [n, d]`, `ids [n]` → `[n, d]`. */
  unembedCotangent(hFinal: F32Tensor, ids: Int32Array): Promise<F32Tensor>;
  /** §5.1 `drowse_slens_probes`: `z_L(v)` of `u = (h_L − μ_L) @ K_L` for each S:out layer and
   *  probe token; `hidden, meansOut [L, d]`, `eTilde [P, d]` → `[c, P]`. */
  slensProbes(request: {
    readonly hidden: F32Tensor;
    readonly meansOut: F32Tensor;
    readonly lens: readonly BlockSitesLensLayer[];
    readonly eTilde: F32Tensor;
    readonly statistics: BlockSitesResident<"embedding_statistics">;
  }): Promise<F32Tensor>;
  /** §3.3/§5.3 `drowse_footprint_directions`: `K_L ẽ_v` per S:out layer and id → `[c, n, d]`. */
  footprintDirections(
    lens: readonly BlockSitesLensLayer[],
    ids: Int32Array,
    statistics: BlockSitesResident<"embedding_statistics">,
  ): Promise<F32Tensor>;

  // ---- exact-readout-v2 utilities (weight-free, §4.1) ----
  /** Rows `[c, m, d]` through resident lens matrices: `x @ M` or, with `transpose`, `x @ Mᵀ`
   *  (R's `x @ Jᵀ`, S's `x @ K`) → `[c, m, d]`. */
  lensTransport(
    rows: F32Tensor,
    lens: readonly BlockSitesLensLayer[],
    transpose: boolean,
  ): Promise<F32Tensor>;
  /** `a [b, m, k] @ b [b, k, n]` → `[b, m, n]`. */
  batchedMatmul(a: F32Tensor, b: F32Tensor): Promise<F32Tensor>;
  /** `xᵢᵀ Mᵢ xᵢ` for `x [b, n]`, `M [b, n, n]`, `[n, n]` shared, or the resident `Σ_E` → `[b]`. */
  batchedQuadraticForm(
    x: F32Tensor,
    matrix: F32Tensor | BlockSitesResident<"embedding_statistics">,
  ): Promise<F32Tensor>;
  /** Euclidean norms of consecutive `width`-wide groups of `x [n, g·width]` → `[n, g]`. */
  groupedRowNorms(x: F32Tensor, width: number): Promise<F32Tensor>;
  /** Chan's streamed merge of `rows [r, d]` into `(count, mean [d], m2 [d])`. */
  chanMerge(
    state: { readonly count: number; readonly mean: F32Tensor; readonly m2: F32Tensor },
    rows: F32Tensor,
  ): Promise<{ readonly count: number; readonly mean: F32Tensor; readonly m2: F32Tensor }>;
  /** Row-wise log-sum-exp of `x [n, m]` → `[n]`. */
  logSumExp(x: F32Tensor): Promise<F32Tensor>;
  /** Exact row-wise top `k ≤ 1024` of `x [n, m]`: value desc, index asc. */
  topK(x: F32Tensor, k: number): Promise<{ readonly values: F32Tensor; readonly indices: I32Tensor }>;
}

/** Every `BrowserBlockSitesBackend` member except `capabilities`, for wrappers and tests. */
export const BLOCK_SITES_BACKEND_MEMBERS = Object.freeze([
  "residentHeadGrams",
  "uploadUnitScales",
  "uploadLensLayer",
  "uploadEmbeddingStatistics",
  "release",
  "openReplay",
  "attentionRows",
  "unitWeightRows",
  "headWriteGrams",
  "layerWriteScores",
  "layerReadScores",
  "neuronContributions",
  "headContributions",
  "headWriteNorms",
  "vocabRowsTimes",
  "vocabReadoutTopK",
  "vocabTokenLogits",
  "vocabLogitMoments",
  "footprintTopK",
  "unembedCotangent",
  "slensProbes",
  "footprintDirections",
  "lensTransport",
  "batchedMatmul",
  "batchedQuadraticForm",
  "groupedRowNorms",
  "chanMerge",
  "logSumExp",
  "topK",
] as const satisfies readonly Exclude<keyof BrowserBlockSitesBackend, "capabilities">[]);

/** Members that need unit sites: on a model without them they reject with the refusal. */
export const BLOCK_SITES_UNIT_MEMBERS = Object.freeze([
  "residentHeadGrams",
  "uploadUnitScales",
  "openReplay",
  "attentionRows",
  "unitWeightRows",
  "headWriteGrams",
  "layerWriteScores",
  "layerReadScores",
  "neuronContributions",
  "headContributions",
  "headWriteNorms",
] as const satisfies readonly (typeof BLOCK_SITES_BACKEND_MEMBERS)[number][]);

// ---------------------------------------------------------------------- errors ---

/** Native `drowse.errors.UnsupportedBlockError` (422): a block outside what a `BlockSpec`
 *  describes, raised by every unit read, anatomy, unit activity and `mid` read on such a model. */
export class UnsupportedBlockError extends Error {
  readonly code = "UnsupportedBlockError";
  readonly status = 422;
  readonly recoverable = false;
  readonly layer: number | null;
  readonly reason: string;

  constructor(reason: string, options: { layer?: number | null } = {}) {
    const layer = options.layer ?? null;
    super(layer === null ? reason : `layer ${layer}: ${reason}`);
    this.name = "UnsupportedBlockError";
    this.layer = layer;
    this.reason = reason;
  }
}

/** A surface with no model behind it, or an engine that does not serve block sites:
 *  `capabilities()` is null and every member rejects with `error()`. */
export function rejectingBlockSitesBackend(error: () => Error): BrowserBlockSitesBackend {
  const backend: Record<string, unknown> = { capabilities: () => null };
  for (const member of BLOCK_SITES_BACKEND_MEMBERS) {
    backend[member] = () => Promise.reject(error());
  }
  return Object.freeze(backend) as unknown as BrowserBlockSitesBackend;
}

// --------------------------------------------------------------------- layouts ---

/** Per-layer anatomy taps (B1 §2.3): `block_in | mid | out_pre | out | attn_o | mlp_o | act | z`;
 *  `block_in[0]` is the prepared input embedding, `out_pre` the block output before the
 *  post-block steering hook, `out` after it. Offsets are floats within one layer's stride. */
export function anatomyTapLayout(hiddenSize: number, spec: BlockSpec): {
  readonly stride: number;
  readonly blockIn: number;
  readonly mid: number;
  readonly outPre: number;
  readonly out: number;
  readonly attnO: number;
  readonly mlpO: number;
  readonly act: number;
  readonly z: number;
} {
  const d = hiddenSize;
  return Object.freeze({
    stride: anatomyStride(hiddenSize, spec),
    blockIn: 0,
    mid: d,
    outPre: 2 * d,
    out: 3 * d,
    attnO: 4 * d,
    mlpO: 5 * d,
    act: 6 * d,
    z: 6 * d + spec.dFF,
  });
}

/** Per-layer activity state (B1 §2.3): `neuron_peak_value | neuron_peak_row | neuron_peak_rank`
 *  `[dFF]` each, then `head_peak_value | head_peak_row | head_peak_rank` `[H]` each, fp32 (rows
 *  are exact below 2²⁴). Initial: value 0, row −1, rank −1. */
export function activityStateLayout(spec: BlockSpec): {
  readonly stride: number;
  readonly neuronValue: number;
  readonly neuronRow: number;
  readonly neuronRank: number;
  readonly headValue: number;
  readonly headRow: number;
  readonly headRank: number;
} {
  const f = spec.dFF;
  const h = spec.nHeads;
  return Object.freeze({
    stride: 3 * f + 3 * h,
    neuronValue: 0,
    neuronRow: f,
    neuronRank: 2 * f,
    headValue: 3 * f,
    headRow: 3 * f + h,
    headRank: 3 * f + 2 * h,
  });
}

export function initialActivityState(layerCount: number, spec: BlockSpec): Float32Array {
  const layout = activityStateLayout(spec);
  const state = new Float32Array(checkedProduct("activity state", layerCount, layout.stride));
  for (let layer = 0; layer < layerCount; layer += 1) {
    const base = layer * layout.stride;
    state.fill(-1, base + layout.neuronRow, base + layout.headValue);
    state.fill(-1, base + layout.headRow, base + layout.stride);
  }
  return state;
}

/** Per-layer reading scales for activity (B1 §2.3): `S+ [dFF] | S− [dFF] | S_head [H]`, each
 *  `sqrt(top² + (0.25·m)²)` floored at 1e-6 by the host (native `stats.reading_scales`). */
export function unitScalesLayout(spec: BlockSpec): {
  readonly stride: number;
  readonly positive: number;
  readonly negative: number;
  readonly head: number;
} {
  return Object.freeze({
    stride: 2 * spec.dFF + spec.nHeads,
    positive: 0,
    negative: spec.dFF,
    head: 2 * spec.dFF,
  });
}

/** Vocabulary rows per `vocabRowsTimes` call in the unit reads (`unitReader.ts`): a longer read
 *  runs in several calls, each `[rows, d]` embedding block and `[rows, m ≤ H·hd]` product a
 *  bounded buffer. */
export const UNIT_VOCAB_ROWS = 8192;

/** Rows below this absolute position are never ablated or ranked (re-exported for callers). */
export { UNIT_POSITIONS_FROM };
