// A model's block description for the unit reads and the block-sites surface (B1 §8.2), and the
// small arithmetic the surface's layouts share. Engine-neutral: the engine that serves block
// sites builds a `BlockSpec` from the model it loaded.

export type BlockActivation = "silu" | "gelu_tanh" | "gelu";

/** One model's blocks as the unit reads, anatomy and activity read them (native
 *  `model/anatomy.py`'s `LayerAnatomy`: softmax attention and a dense MLP, under RMSNorms or
 *  LayerNorms, sequential or parallel). `null` means "none". The RoPE fields describe rotary
 *  models; GPT-2's learned positions are the engine's own and leave them at their defaults. */
export interface BlockSpec {
  readonly dFF: number;
  readonly nHeads: number;
  readonly nKvHeads: number;
  readonly headDim: number;
  /** Gemma's sandwich norms around the attention and MLP writes (`N_ao`, `N_mo`). */
  readonly sandwich: boolean;
  /** The residual's norms are LayerNorms (GPT-2, GPT-NeoX), which subtract their input's mean:
   *  a write's mean reaches no reader, so writes, read rows and cotangents are read centred
   *  over `d` (native `LayerAnatomy.centred`). */
  readonly centred: boolean;
  /** GPT-NeoX's parallel residual: attention and the MLP both read the block's input, and `mid`
   *  is that input plus the attention write (computed, not tapped). */
  readonly parallel: boolean;
  /** A gated MLP (`act(gate·x)·(up·x)`, two poles) or an ungated one (`act(fc·x)`, GPT-2's and
   *  GPT-NeoX's: one pole, whose second read row is zero). */
  readonly gated: boolean;
  /** RMSNorm weight offset: 1 for Gemma's `1 + w`, 0 for Qwen3's `w` (and LayerNorms). */
  readonly normOffset: 0 | 1;
  readonly activation: BlockActivation;
  /** Input embedding scale `s_E` (Gemma `√d`, Qwen3 1). */
  readonly embedScale: number;
  /** The blocks' norm ε (RMSNorm or LayerNorm). */
  readonly rmsEps: number;
  readonly qkNorm: boolean;
  /** Attention score scale (Gemma `query_pre_attn_scalar^-0.5`, Qwen3 `head_dim^-0.5`). */
  readonly attnScaling: number;
  readonly attnLogitSoftcap: number | null;
  readonly finalLogitSoftcap: number | null;
  /** RoPE θ of the global layers. */
  readonly ropeTheta: number;
  /** RoPE θ of the local (sliding) layers, or null when every layer uses `ropeTheta`. */
  readonly ropeLocalTheta: number | null;
  /** 1 / the global layers' rope scaling factor (1 when unscaled). */
  readonly ropeGlobalScale: number;
  /** Gemma rotates q/k in the graph; Qwen3 rotates them as its KV cache stores them. */
  readonly ropeInGraph: boolean;
  /** Local layers attend to `i − W < j ≤ i`. */
  readonly slidingWindow: number | null;
  /** Layer `L` is global when `(L + 1) % pattern == 0`, local otherwise. */
  readonly slidingPattern: number | null;
}

/** Rows whose producing position is below this are excluded from unit ablation and activity
 *  (the sink at 0; unproduced rows below 0). B1 §2.3, §3.1. */
export const UNIT_POSITIONS_FROM = 1;

/** Whether model layer `layer` is a local (sliding-window) layer under `spec`. */
export function isLocalAttentionLayer(spec: BlockSpec, layer: number): boolean {
  return spec.slidingPattern !== null && (layer + 1) % spec.slidingPattern !== 0;
}

/** `∏ factors`, refusing a non-integer factor or a product past safe integer arithmetic. */
export function checkedProduct(label: string, ...factors: number[]): number {
  let value = 1;
  for (const factor of factors) {
    if (!Number.isSafeInteger(factor) || factor < 0) throw new RangeError(`${label} has an invalid factor`);
    value *= factor;
    if (!Number.isSafeInteger(value)) throw new RangeError(`${label} exceeds safe integer arithmetic`);
  }
  return value;
}

/** Floats per layer of the replay's anatomy taps: `block_in | mid | out_pre | out | attn_o |
 *  mlp_o | act | z` = `6·d + d_ff + H·hd` (B1 §2.3). */
export function anatomyStride(hiddenSize: number, spec: BlockSpec): number {
  if (!Number.isSafeInteger(hiddenSize) || hiddenSize < 1) throw new RangeError("anatomy hidden size must be a positive integer");
  const stride = checkedProduct("anatomy residual fields", 6, hiddenSize) + spec.dFF +
    checkedProduct("anatomy head site", spec.nHeads, spec.headDim);
  if (!Number.isSafeInteger(stride)) throw new RangeError("anatomy stride exceeds safe integer arithmetic");
  return stride;
}
