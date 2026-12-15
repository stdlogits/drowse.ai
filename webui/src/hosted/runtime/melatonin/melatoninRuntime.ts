// A model loaded on melatonin: its weights streamed from a `WeightSource` (the verified local
// files, or a development snapshot), its tokenizer, one session, and the steering programs prepared
// on it. It is the engine the generation loop drives (`MelatoninGenerationEngine`).

import {
  HookProgram,
  initMelatonin,
  MelatoninModel,
  PreparedHookProgram,
  Tokenizer,
  type LoadProgress,
  type MelatoninContext,
  type MelatoninSession,
  type MemoryStats,
  type WeightDtype,
  type WeightSource,
} from "@stdlogits/melatonin";
import { loadDrowseCore, type DrowseCore } from "../drowseCore";
import { melatoninFailure } from "./errors";
import type {
  CompiledMelatoninSteering,
  MelatoninForwardResult,
  MelatoninGenerationEngine,
} from "./melatoninGeneration";
import {
  captureScene,
  grammarName,
  lastContentIndex,
  plainCaptureText,
  renderPromptIds,
  seatStops,
  segmentIds,
  type CaptureRowInput,
  type PromptFormat,
  type PromptPlan,
  type PromptRenderer,
  type PromptTokenizer,
  type RenderedPrompt,
} from "./promptIds";
import {
  PreparedSteering,
  melatoninSites,
  type PreparedHooksPort,
  type SteeringModelPort,
  type UnitGatePort,
} from "./steering";
import { SessionPrefix } from "./sessionPrefix";
import type { WireAction } from "./instrumentReads";
import type { UnitRef } from "../units/unitReader";
import type {
  PreparedCaptureRow,
  ResidualCapture,
  RuntimeCapabilities,
  ThinkingProfile,
} from "../generationPlan";


/** The weight formats a melatonin variant names in its identity. */
export const MELATONIN_WEIGHT_FORMATS = ["safetensors-f16", "mlc-q4f32_1"] as const;
export type MelatoninWeightFormat = (typeof MELATONIN_WEIGHT_FORMATS)[number];

/** A `WeightSource` over files already in hand (the verified OPFS copies, by catalog path). */
export class BlobWeightSource implements WeightSource {
  constructor(private readonly files: ReadonlyMap<string, Blob>) {}

  async hasFile(path: string): Promise<boolean> {
    return this.files.has(path);
  }

  async readText(path: string): Promise<string> {
    return this.require(path).text();
  }

  async readRange(path: string, start: number, end: number): Promise<Uint8Array> {
    return new Uint8Array(await this.require(path).slice(start, end).arrayBuffer());
  }

  private require(path: string): Blob {
    const file = this.files.get(path);
    if (file === undefined) {
      throw Object.assign(new Error(`The model files have no ${path}`), {
        code: "MODEL_ARTIFACT_MISSING",
        status: 409,
        recoverable: false,
      });
    }
    return file;
  }
}

/** What a model's tokenizer files say about its special tokens. */
export interface TokenizerSettings {
  /** The id the tokenizer's post-processor prepends to a single sequence, if any. */
  bosTokenId: number | null;
  /** The ids that end a generation, as native drowse's `chat_eos_ids` takes them. */
  eosTokenIds: number[];
  /** Every added token marked special. */
  specialTokenIds: number[];
  /** Whether the model ships no chat template (a base model: raw completion or markers). */
  baseModel: boolean;
  /** Every added token's id by its content (a special prompt segment's lookup). */
  addedTokens: ReadonlyMap<string, number>;
}

interface TokenizerJson {
  added_tokens?: { id: number; content: string; special?: boolean }[];
  post_processor?: {
    type?: string;
    single?: Array<{ SpecialToken?: { id: string } } | { Sequence?: unknown }>;
    processors?: TokenizerJson["post_processor"][];
  } | null;
  model?: { vocab?: Record<string, number> };
}

/** Added tokens native drowse stops on wherever they appear (`drowse.model.chat._EOT_TOKEN_NAMES`). */
const END_OF_TURN_TOKENS = new Set([
  "<end_of_turn>", "<|endoftext|>", "<|end|>", "<|eot_id|>", "<turn|>", "<|im_end|>",
]);

export function tokenizerSettings(
  tokenizerJson: string,
  tokenizerConfig: string | null,
  config: string,
  generationConfig: string | null,
  chatTemplate: string | null,
): TokenizerSettings {
  const tokenizer = JSON.parse(tokenizerJson) as TokenizerJson;
  const tokenizerConfiguration = tokenizerConfig === null
    ? {}
    : JSON.parse(tokenizerConfig) as {
        eos_token?: unknown;
        chat_template?: unknown;
        added_tokens_decoder?: Record<string, { content?: unknown; special?: unknown }>;
      };
  // The added tokens `AutoTokenizer` sees: tokenizer.json's, merged with tokenizer_config.json's
  // `added_tokens_decoder` (Qwen3.5's tokenizer.json leaves out `<think>`, `</think>` and others
  // that only its config lists).
  const addedTokens = new Map<number, { id: number; content: string; special: boolean }>();
  for (const token of tokenizer.added_tokens ?? []) {
    addedTokens.set(token.id, { id: token.id, content: token.content, special: token.special === true });
  }
  for (const [rawId, token] of Object.entries(tokenizerConfiguration.added_tokens_decoder ?? {})) {
    const id = Number(rawId);
    if (!Number.isSafeInteger(id) || id < 0 || typeof token.content !== "string") continue;
    addedTokens.set(id, { id, content: token.content, special: token.special === true });
  }
  const added = [...addedTokens.values()].sort((a, b) => a.id - b.id);
  const idOf = (content: string): number | null =>
    added.find((token) => token.content === content)?.id ??
    tokenizer.model?.vocab?.[content] ?? null;
  const templates = [tokenizer.post_processor, ...(tokenizer.post_processor?.processors ?? [])];
  let bosTokenId: number | null = null;
  for (const processor of templates) {
    if (processor?.type !== "TemplateProcessing") continue;
    const first = processor.single?.[0];
    if (first !== undefined && "SpecialToken" in first && first.SpecialToken) {
      bosTokenId = idOf(first.SpecialToken.id);
    }
  }
  const ids = (value: unknown): number[] =>
    typeof value === "number" ? [value] : Array.isArray(value) ? value.filter((entry) => typeof entry === "number") : [];
  // Native drowse's stop ids (`chat_eos_ids`): the generation config's EOS (HF reads
  // generation_config.json when the checkpoint has one, and only then falls back to config.json),
  // the tokenizer's EOS token, and every added token named as an end of turn.
  const eos = new Set<number>(ids(
    (JSON.parse(generationConfig ?? config) as { eos_token_id?: unknown }).eos_token_id,
  ));
  for (const token of added) {
    if (END_OF_TURN_TOKENS.has(token.content)) eos.add(token.id);
  }
  const eosToken = tokenizerConfiguration.eos_token;
  const eosContent = typeof eosToken === "string"
    ? eosToken
    : typeof eosToken === "object" && eosToken !== null && typeof (eosToken as { content?: unknown }).content === "string"
      ? (eosToken as { content: string }).content
      : null;
  if (eosContent !== null) {
    const id = idOf(eosContent);
    if (id !== null) eos.add(id);
  }
  return {
    bosTokenId,
    eosTokenIds: [...eos].sort((a, b) => a - b),
    specialTokenIds: added.filter((token) => token.special).map((token) => token.id),
    baseModel: tokenizerConfiguration.chat_template == null && chatTemplate === null,
    addedTokens: new Map(added.map((token) => [token.content, token.id])),
  };
}

export interface MelatoninLoadOptions {
  weightDtype?: WeightDtype;
  /** The catalog's word on whether the model is a base model, over what its tokenizer files say
   *  (Qwen3.5-2B-Base ships a chat template; the lock runs it as a base model). */
  baseModel?: boolean;
  /** The session's `max_seq`: the context profile's tokens. */
  maxSequence: number;
  prefillChunkSize: number;
  onProgress?: (progress: LoadProgress) => void;
  context?: MelatoninContext;
  signal?: AbortSignal;
}

let sharedContext: Promise<MelatoninContext> | null = null;

/** The page's one melatonin context (wasm plus a WebGPU device). */
export async function melatoninContext(): Promise<MelatoninContext> {
  // A lost device ends its context for good: the next load (the worker's device-loss reload)
  // requests a fresh adapter and device.
  const current = sharedContext === null ? null : await sharedContext.catch(() => null);
  if (current !== null && !current.isDeviceLost) return current;
  sharedContext = initMelatonin().catch((error: unknown) => {
    sharedContext = null;
    throw melatoninFailure(error, "WEBGPU_UNAVAILABLE");
  });
  return sharedContext;
}

export class MelatoninRuntime implements MelatoninGenerationEngine {
  readonly vocabSize: number;
  readonly stopTokenIds: ReadonlySet<number>;
  readonly specialTokenIds: readonly number[];
  /** Every special and added token: what native's `last_content_index` walks back past. */
  readonly contentSkipIds: ReadonlySet<number>;
  readonly baseModel: boolean;
  /** How a chat input renders, or null when drowse-core has no grammar for this family. */
  readonly promptFormat: PromptFormat | null;
  /** What the session holds that the next generation may reuse; every reset goes through it. */
  readonly sessionPrefix: SessionPrefix;
  private readonly promptTokenizer: PromptTokenizer;
  private prepared: {
    compiled: CompiledMelatoninSteering | null;
    actions: string;
    steering: PreparedSteering;
  } | null = null;
  private freed = false;

  private constructor(
    readonly model: MelatoninModel,
    readonly tokenizer: Tokenizer,
    readonly settings: TokenizerSettings,
    readonly session: MelatoninSession,
    readonly maxSequence: number,
    readonly prefillChunkSize: number,
    readonly context: MelatoninContext,
    private readonly renderer: PromptRenderer & Pick<DrowseCore, "UnitGate">,
    baseModel: boolean,
    /** The checkpoint's config (`config.json`, or an MLC repository's `mlc-chat-config.json`). */
    readonly modelConfig: Readonly<Record<string, unknown>> = {},
  ) {
    this.vocabSize = model.info.vocab_size;
    this.stopTokenIds = new Set(settings.eosTokenIds);
    this.specialTokenIds = settings.specialTokenIds;
    this.contentSkipIds = new Set([...settings.specialTokenIds, ...settings.addedTokens.values()]);
    this.baseModel = baseModel;
    this.sessionPrefix = new SessionPrefix(session);
    const grammar = baseModel ? null : grammarName(model.info.model_type);
    const builtin = grammar === null ? null : renderer.builtinGrammar(grammar);
    this.promptFormat = baseModel
      ? { kind: "markers" }
      : builtin == null ? null : { kind: "grammar", grammar: builtin };
    this.promptTokenizer = {
      encode: (text) => tokenizer.encode(text),
      tokenId: (content) => settings.addedTokens.get(content) ?? null,
      bosTokenId: settings.bosTokenId,
    };
  }

  /** Load the model `source` holds: a safetensors checkpoint (`config.json`, its safetensors and
   *  `tokenizer.json`, with the tokenizer and generation configs and a chat template when it has
   *  them) or a published MLC q4f32_1 repository (`mlc-chat-config.json`, `tensor-cache.json`, its
   *  `params_shard_*.bin`, `tokenizer.json` and `tokenizer_config.json`). */
  static async load(source: WeightSource, options: MelatoninLoadOptions): Promise<MelatoninRuntime> {
    if (!Number.isSafeInteger(options.maxSequence) || options.maxSequence < 2) {
      throw Object.assign(new Error("A melatonin session needs a context of at least two tokens"), {
        code: "INVALID_CONTEXT", status: 400, recoverable: false,
      });
    }
    if (!Number.isSafeInteger(options.prefillChunkSize) || options.prefillChunkSize < 1) {
      throw Object.assign(new Error("The prefill chunk must be a positive integer"), {
        code: "INVALID_PREFILL_CHUNK", status: 400, recoverable: false,
      });
    }
    const context = options.context ?? await melatoninContext();
    const optional = async (path: string) =>
      await (source.hasFile?.(path) ?? Promise.resolve(true)) ? source.readText(path).catch(() => null) : null;
    // An MLC repository has no config.json: its mlc-chat-config.json is the model's config (and
    // carries the EOS ids native drowse's mlc_q4_torch oracle reads), and melatonin shards its
    // embedding itself under a small binding limit.
    const mlc = await isMlcRepository(source);
    const config = await source.readText(mlc ? "mlc-chat-config.json" : "config.json");
    if (!mlc) assertAdapterLimits(context, config, options.weightDtype ?? "f16");
    const tokenizerJson = await source.readText("tokenizer.json");
    const tokenizerConfig = await optional("tokenizer_config.json");
    const settings = tokenizerSettings(
      tokenizerJson,
      tokenizerConfig,
      config,
      mlc ? null : await optional("generation_config.json"),
      await optional("chat_template.jinja"),
    );
    // The config's added_tokens_decoder joins tokenizer.json's added tokens, as AutoTokenizer
    // merges them (Qwen3.5's tokenizer.json lists 22 of its 33).
    const tokenizer = Tokenizer.fromJson(tokenizerJson, tokenizerConfig ?? undefined);
    const core = await loadDrowseCore();
    options.signal?.throwIfAborted();
    let model: MelatoninModel;
    try {
      model = await MelatoninModel.load(source, {
        context,
        weightDtype: options.weightDtype ?? "f16",
        onProgress: options.onProgress,
      });
    } catch (error) {
      throw melatoninFailure(error, "MODEL_LOAD_FAILED");
    }
    try {
      options.signal?.throwIfAborted();
      const maxSequence = Math.min(options.maxSequence, model.info.max_position_embeddings);
      const session = model.newSession(maxSequence);
      return new MelatoninRuntime(
        model,
        tokenizer,
        settings,
        session,
        maxSequence,
        Math.min(options.prefillChunkSize, maxSequence),
        context,
        core,
        options.baseModel ?? settings.baseModel,
        JSON.parse(config) as Record<string, unknown>,
      );
    } catch (error) {
      model.free();
      throw melatoninFailure(error, "MODEL_LOAD_FAILED");
    }
  }

  get info() {
    return this.model.info;
  }

  get layerCount(): number {
    return this.model.info.num_layers;
  }

  /** A generation's prompt ids, rendered by drowse-core (`promptIds.ts`). */
  renderPrompt(plan: PromptPlan): RenderedPrompt {
    if (plan.input.kind === "chat" && this.promptFormat === null) {
      throw Object.assign(
        new Error(`drowse-core has no turn grammar for ${this.model.info.model_type}; use raw completion`),
        { code: "PROMPT_RENDERER_UNAVAILABLE", status: 422, recoverable: false },
      );
    }
    return renderPromptIds(plan, this.promptFormat ?? { kind: "markers" }, this.renderer, this.promptTokenizer);
  }

  /** What generating into `plan`'s seat stops on: `stop`, and the user seat's close. */
  stopStrings(plan: PromptPlan, stop: readonly string[]): string[] {
    return this.promptFormat === null ? [...stop] : seatStops(plan, this.promptFormat, this.renderer, stop);
  }

  tokenize(text: string): number[] {
    return this.tokenizer.encode(text);
  }

  /** The family's think pair (its grammar's `think_open`/`think_close`), or null for a family
   *  that does not think. A generation starts in the state its rendered prompt ends in. */
  thinkingProfile(): ThinkingProfile | null {
    if (this.promptFormat?.kind !== "grammar") return null;
    const { think_open: start, think_close: end } = this.promptFormat.grammar;
    if (start == null || end == null) return null;
    const ids = (text: string) => {
      const id = this.settings.addedTokens.get(text);
      return id === undefined ? this.tokenizer.encode(text) : [id];
    };
    return { start, end, startTokenIds: ids(start), endTokenIds: ids(end), startsInThinking: false };
  }

  decode(tokenIds: readonly number[]): string {
    return this.tokenizer.decode(tokenIds);
  }

  tokenTexts(tokenIds: readonly number[]): string[] {
    return tokenIds.map((id) => this.tokenizer.decode([id]));
  }

  /** Reset the session, dropping the prefix a generation could reuse. */
  resetSession(): void {
    this.sessionPrefix.reset();
  }

  async forward(
    tokenIds: readonly number[],
    hooks: PreparedHooksPort | null,
    logits: "none" | "last",
  ): Promise<MelatoninForwardResult> {
    try {
      const out = await this.model.forward(Uint32Array.from(tokenIds), {
        session: this.session,
        ...(hooks === null ? {} : { hooks: hooks as PreparedHookProgram }),
        logits,
      });
      return { logits: logits === "none" ? null : out.logits, reads: out.reads };
    } catch (error) {
      throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
    }
  }

  /** Capture rows as native drowse renders them for fitting (`_render_capture_text`, then
   *  `last_content_index`): a closed transcript in the family's grammar with thinking off, or for a
   *  model without a chat template its directive, history and response one per line. */
  async prepareCaptureRows(rows: readonly CaptureRowInput[]): Promise<PreparedCaptureRow[]> {
    const grammar = this.settings.baseModel ? null : this.captureGrammar();
    const skip = this.contentSkipIds;
    const decode = (id: number) => this.tokenizer.decode([id]);
    return rows.map((row) => {
      const scene = captureScene(row);
      let inputIds = grammar === null
        ? this.tokenizer.encode(plainCaptureText(row))
        : segmentIds(this.renderer.renderPrompt(grammar, scene), this.promptTokenizer).ids;
      if (inputIds.length === 0) inputIds = [this.settings.bosTokenId ?? this.settings.eosTokenIds[0] ?? 0];
      if (inputIds.length > this.maxSequence) {
        throw Object.assign(new Error(`A capture row of ${inputIds.length} tokens exceeds the ${this.maxSequence}-token context`), {
          code: "CAPTURE_ROW_TOO_LONG", status: 422, recoverable: false,
        });
      }
      return { inputIds, position: lastContentIndex(inputIds, skip, decode) };
    });
  }

  async capturePreparedRow(row: PreparedCaptureRow): Promise<ResidualCapture> {
    return this.capturePreparedPositions(row, [row.position]);
  }

  /** Every layer's residual at `positions` (ascending, distinct, inside the row), read by one
   *  program of `read` actions over a prefill that stops after the last of them. */
  async capturePreparedPositions(row: PreparedCaptureRow, positions: readonly number[]): Promise<ResidualCapture> {
    if (
      positions.length === 0 ||
      positions.some((position, index) =>
        !Number.isSafeInteger(position) || position < 0 || position >= row.inputIds.length ||
        (index > 0 && position <= positions[index - 1]))
    ) {
      throw Object.assign(new Error("Capture positions must be ascending, distinct and inside the row"), {
        code: "INVALID_CAPTURE_ROW", status: 400, recoverable: false,
      });
    }
    const layers = this.layerCount;
    const hidden = this.model.info.hidden_size;
    const program = new HookProgram();
    for (let layer = 0; layer < layers; layer += 1) {
      program.read(`blocks.${layer}.resid_post`, { tag: `capture.${layer}`, positions: { absolute: [...positions] } });
    }
    const prepared = this.model.prepareHooks(program);
    const values = new Float32Array(layers * positions.length * hidden);
    const end = positions.at(-1)! + 1;
    try {
      this.resetSession();
      let filled = 0;
      for (let start = 0; start < end; start += this.prefillChunkSize) {
        const stop = Math.min(start + this.prefillChunkSize, end);
        const out = await this.model.forward(Uint32Array.from(row.inputIds.slice(start, stop)), {
          session: this.session, hooks: prepared, logits: "none",
        });
        const count = positions.filter((position) => position >= start && position < stop).length;
        if (count === 0) continue;
        for (let layer = 0; layer < layers; layer += 1) {
          const read = out.reads[`capture.${layer}`];
          if (read === undefined || read.data.length !== count * hidden) {
            throw new Error(`melatonin returned no ${count}-position read of layer ${layer}`);
          }
          values.set(read.data, (layer * positions.length + filled) * hidden);
        }
        filled += count;
      }
    } catch (error) {
      throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
    } finally {
      prepared.free();
      this.resetSession();
    }
    return { layerCount: layers, positionCount: positions.length, hiddenSize: hidden, positions: [...positions], values };
  }

  async tokenizeText(text: string): Promise<number[]> {
    return this.tokenizer.encode(text);
  }

  private captureGrammar() {
    const name = grammarName(this.model.info.model_type);
    const grammar = name === null ? null : this.renderer.builtinGrammar(name);
    if (grammar == null) {
      throw Object.assign(new Error(`drowse-core has no turn grammar for ${this.model.info.model_type} to render capture rows in`), {
        code: "PROMPT_RENDERER_UNAVAILABLE", status: 422, recoverable: false,
      });
    }
    return grammar;
  }

  /** The prepared program `compiled` runs as, with the instruments' `extraActions` appended (or
   *  those alone when nothing steers): prepared once and kept until another replaces it. */
  async prepareSteering(
    compiled: CompiledMelatoninSteering | null,
    extraActions: readonly WireAction[] = [],
  ): Promise<PreparedSteering | null> {
    const program = compiled?.program ?? null;
    if (program === null && extraActions.length === 0) return null;
    const actions = JSON.stringify(extraActions);
    if (this.prepared?.compiled === compiled && this.prepared.actions === actions) return this.prepared.steering;
    const steering = await PreparedSteering.prepare(
      this.model as unknown as SteeringModelPort,
      program,
      compiled?.gates ?? {},
      { extraReads: extraActions },
    );
    this.prepared?.steering.free();
    this.prepared = { compiled, actions, steering };
    return steering;
  }

  /** Each unit gate's reading on this model (native `generation.melatonin.unit_gates`): a neuron's
   *  tap over its pole scales; a head's write norm `sqrt(zᵀ G z)` over its scale, with `G = Oₕᵀ Oₕ`
   *  its write matrix's gram, through the mixer's output norm when one follows it. */
  async unitGates(
    specs: ReadonlyMap<string, { readonly unit: UnitRef; readonly scale: readonly number[] }>,
  ): Promise<Map<string, UnitGatePort>> {
    const gates = new Map<string, UnitGatePort>();
    if (specs.size === 0) return gates;
    const sites = melatoninSites(this.model as unknown as SteeringModelPort);
    for (const [name, { unit, scale }] of specs) {
      if (unit.kind === "neuron") {
        gates.set(name, new this.renderer.UnitGate("neuron", [...scale]));
        continue;
      }
      // Native reads the head's write as the residual sees it (`head_write_matrix`): centred
      // under LayerNorm, then times the mixer's output-norm gain where a norm sits between o_proj
      // and the residual add (Gemma 3's post-attention norm, its effective `1 + w`).
      // Behind a normed mixer output the gate also divides by that norm's RMS of the whole
      // `attn.proj` row (native passes the norm's `[dim, eps]`; the wire reads `attn.proj`).
      const mixerNorm = sites.layers[unit.layer]?.attnProj === true
        ? await this.model.normWeights(`blocks.${unit.layer}.attn.post_norm`)
        : null;
      const gain = mixerNorm?.weight ?? null;
      const weights = await this.model.headWeights(unit.layer, [unit.index]);
      const { headDim, dModel } = weights;
      const write = Float64Array.from(weights.o.subarray(0, headDim * dModel));
      const centred = LAYER_NORM_FAMILIES.has(this.model.info.model_type);
      for (let i = 0; i < headDim; i += 1) {
        const row = write.subarray(i * dModel, (i + 1) * dModel);
        if (centred) {
          const mean = row.reduce((sum, value) => sum + value, 0) / dModel;
          for (let d = 0; d < dModel; d += 1) row[d] -= mean;
        }
        if (gain !== null) for (let d = 0; d < dModel; d += 1) row[d] *= gain[d];
      }
      const gram = new Float64Array(headDim * headDim);
      for (let i = 0; i < headDim; i += 1) {
        for (let j = i; j < headDim; j += 1) {
          let sum = 0;
          for (let d = 0; d < dModel; d += 1) sum += write[i * dModel + d] * write[j * dModel + d];
          gram[i * headDim + j] = sum;
          gram[j * headDim + i] = sum;
        }
      }
      gates.set(name, new this.renderer.UnitGate("head", [...scale], gram, mixerNorm === null ? null : [dModel, mixerNorm.eps]));
    }
    return gates;
  }

  /** The unembedding rows `W_U[id]`, `[ids.length, hidden]` row-major, over the weights melatonin
   *  holds (a `jlens/` token's direction reads its row through each layer's R lens). */
  async unembeddingRows(tokenIds: readonly number[]): Promise<Float32Array> {
    return this.model.unembedRows(Uint32Array.from(tokenIds));
  }

  memoryStats(): MemoryStats {
    return this.model.memoryStats(this.session);
  }

  resetPoolPeak(): void {
    this.model.resetPoolPeak();
  }

  /** What the loom may ask of this runtime: forced replay and its scores (the host loop forces
   *  the prefix and scores under the sampler's support) and position-targeted steering. Named
   *  roles, user-seat generation and scene stitching are not ported. */
  capabilities(baseModel: boolean): RuntimeCapabilities {
    return {
      positionSpans: true,
      topK: true,
      forcedReplay: true,
      replayScoring: true,
      tokenizer: true,
      namedRoles: false,
      userSeatGeneration: false,
      sceneStitching: false,
      baseModel,
      defaultUserRole: null,
      defaultAssistantRole: null,
    };
  }

  free(): void {
    if (this.freed) return;
    this.freed = true;
    this.prepared?.steering.free();
    this.prepared = null;
    this.session.free();
    this.model.free();
  }
}

/** The families whose blocks read through LayerNorm, so a unit's write is centred as the
 *  residual sees it (native `units._centred`). */
const LAYER_NORM_FAMILIES = new Set(["gpt2", "gpt_neox"]);

/** Whether `source` holds a published MLC q4f32_1 repository (melatonin's own test). */
export async function isMlcRepository(source: WeightSource): Promise<boolean> {
  if (source.hasFile !== undefined) return source.hasFile("tensor-cache.json");
  try {
    await source.readText("tensor-cache.json");
    return true;
  } catch {
    return false;
  }
}

/**
 * Refuse a model whose largest tensor (its embedding, `vocab × hidden`) does not fit one storage
 * binding on this adapter, before streaming any weights.
 */
function assertAdapterLimits(context: MelatoninContext, configJson: string, dtype: WeightDtype): void {
  const config = JSON.parse(configJson) as {
    vocab_size?: number;
    hidden_size?: number;
    text_config?: { vocab_size?: number; hidden_size?: number };
  };
  const vocab = config.vocab_size ?? config.text_config?.vocab_size ?? 0;
  const hidden = config.hidden_size ?? config.text_config?.hidden_size ?? 0;
  const bytes = vocab * hidden * (dtype === "f16" ? 2 : 4);
  const limit = Math.min(context.maxStorageBufferBindingSize, context.maxBufferSize);
  if (bytes > limit) {
    throw Object.assign(
      new Error(
        `This GPU binds at most ${limit} bytes per buffer; the model's embedding needs ${bytes}`,
      ),
      { code: "WEBGPU_LIMIT_UNSUPPORTED", status: 409, recoverable: false },
    );
  }
}
