// One generation on melatonin: the host loop drowse's reference (`drowse/generation/melatonin.py`)
// runs, plus chunked prefill, the forced prefix, thinking, stop sequences and the stop flag, emitting
// the token stream the loom reads from every runtime (`GeneratedToken`s and a
// `GenerationResult`).
//
// The prompt prefills in chunks of the variant's prefill size: every chunk but the last computes no
// logits, the last computes the last position's. Each forward first evaluates the steering
// program's controls (`PreparedSteering.begin`): a prefill forward is `prefill`, whose frame
// ignores the thinking phase and every gate, so the prompt needs no split at a thinking delimiter.
// Each decode forward feeds the token the last one produced, its `genStep` the raw index of the
// token it will produce, its thinking phase the stream's state after the tokens so far, and its
// gates the scores the last forward's readbacks gave (the one-forward lag). A forced prefix token
// is emitted in place of the sampled one, at the same step, so the forced run steers exactly as
// the free one would. The instruments' reads (`instrumentReads.ts`) ride every forward, and a
// token's measurement envelope is the one the forward that sampled it read.

import type { MeasurementsEnvelopeJSON, WSSampling } from "@stdlogits/drowse/webui/lib/types";
import { normalizeSteeringPositions, type SteeringPositionSpan } from "@stdlogits/drowse/webui/lib/runtime/steeringPositions";
import {
  DrowseSampler,
  samplerLogprobForToken,
  type DrowseSamplerResult,
} from "./drowseSampler";
import type { PromptPlan, RenderedPrompt } from "./promptIds";
import type { PreparedHooksPort, PreparedSteering, SteeringGateBindings, SteeringProgramPort, TensorReadPort } from "./steering";
import { prefillEnd, prefillIdentity, type SessionPrefixPort } from "./sessionPrefix";
import type { GenerationMeasurementsPort, WireAction } from "./instrumentReads";
import {
  type CapturedGenerationRow,
  type ClassifiedGenerationRow,
  type GeneratedToken,
  type GenerationResult,
  type GenerationUsage,
  type ReplayScore,
  type ResponseLogprobRow,
  ResponseStopBuffer,
  type TerminalReason,
  ThinkingStreamState,
  applyOutputTokenLimit,
  emittedToken,
  finishReasonFor,
  rememberGenerationErrorUsage,
  responseContentLogprobs,
  validateGenerationSettings,
  validateInput,
  validateReplay,
  type GenerationPlan,
} from "../generationPlan";

/** A steering expression compiled to a drowse-core program, with what its gates read and what the
 *  loom and the term editor show of it. */
export interface CompiledMelatoninSteering {
  /** `null` when the expression is empty. */
  readonly program: SteeringProgramPort | null;
  readonly gates: SteeringGateBindings;
  activeRole?: string | null;
  steeringExpression?: string;
  steeringParts?: readonly unknown[];
  steeringTerms?: readonly unknown[];
  steeringDepth?: number;
}

export type MelatoninGenerationPlan = GenerationPlan<CompiledMelatoninSteering>;

export interface MelatoninForwardResult {
  /** The last position's logits (`logits: "last"`), or null (`"none"`). */
  logits: Float32Array | null;
  reads: Readonly<Record<string, TensorReadPort>>;
}

/** What the loop needs of a loaded model: its session, its tokenizer and its steering. */
export interface MelatoninGenerationEngine {
  readonly vocabSize: number;
  /** The session's `max_seq`: prompt and generated tokens together. */
  readonly maxSequence: number;
  readonly prefillChunkSize: number;
  /** Tokens that end a generation (the model's EOS ids). */
  readonly stopTokenIds: ReadonlySet<number>;
  /** The ids a reply's mean logprob leaves out. */
  readonly specialTokenIds: readonly number[];
  /** The prompt's ids and the thinking state decode starts in (drowse-core's render). */
  renderPrompt(plan: PromptPlan): RenderedPrompt;
  /** What generating into the plan's seat stops on, `stop` included. */
  stopStrings?(plan: PromptPlan, stop: readonly string[]): string[];
  decode(tokenIds: readonly number[]): string;
  resetSession(): void;
  /** The session's reusable prefix (`sessionPrefix.ts`); without it every generation resets. */
  readonly sessionPrefix?: SessionPrefixPort;
  forward(
    tokenIds: readonly number[],
    hooks: PreparedHooksPort | null,
    logits: "none" | "last",
  ): Promise<MelatoninForwardResult>;
  /** The prepared program a compiled steering runs as on this model, with the instruments'
   *  `extraActions` appended (or those alone without steering); the engine keeps it. */
  prepareSteering(
    compiled: CompiledMelatoninSteering | null,
    extraActions?: readonly WireAction[],
  ): Promise<PreparedSteering | null>;
  now?(): number;
}

export async function streamMelatoninGeneration(
  engine: MelatoninGenerationEngine,
  plan: MelatoninGenerationPlan,
  onToken: (token: GeneratedToken) => void | Promise<void>,
  stopRequested: () => boolean = () => false,
  /** What the instruments measure (`instrumentReads.ts`): each token's envelope from the forward
   *  that sampled it, and the reply's aggregate. */
  measurements: GenerationMeasurementsPort | null = null,
): Promise<GenerationResult> {
  const now = engine.now ?? (() => performance.now());
  validateInput(plan.input);
  validateReplay(plan.replay);
  const spans = normalizeSteeringPositions(plan) ?? null;
  if (spans !== null && !plan.hookProgram) {
    throw generationError("STEERING_PROGRAM_REQUIRED", "Position targeting requires a compiled steering program");
  }
  const sampling = applyOutputTokenLimit(
    plan,
    validateGenerationSettings(plan.sampling, plan.thinking),
  );
  if (plan.thinking && (plan.input.kind !== "chat" || plan.thinkingProfile == null)) {
    throw generationError(
      "THINKING_STREAM_UNAVAILABLE",
      "The selected browser model does not expose verified thinking delimiters",
    );
  }
  throwIfAborted(plan.signal);
  const rendered = engine.renderPrompt(plan);
  const promptIds = rendered.ids;
  if (promptIds.length === 0) {
    throw generationError("EMPTY_PROMPT", "A generation needs at least one prompt token");
  }
  const forced = plan.replay?.forcedPrefixTokenIds ?? [];
  const scoreIds = plan.replay?.scoreTokenIds ?? [];
  for (const tokenId of [...forced, ...scoreIds]) {
    if (tokenId >= engine.vocabSize) {
      throw generationError("INVALID_REPLAY_REQUEST", `Replay token ID ${tokenId} is outside the vocabulary`);
    }
  }
  const room = engine.maxSequence - promptIds.length;
  if (room < 1) {
    throw generationError(
      "CONTEXT_WINDOW_EXCEEDED",
      `The prompt is ${promptIds.length} tokens; this session holds ${engine.maxSequence}`,
    );
  }
  const maxTokens = Math.min(sampling.max_tokens ?? room, room);
  const replayRequested = plan.replay != null;
  const returnTopK = sampling.return_top_k ?? 0;
  const topLogprobCount = Math.max(returnTopK, replayRequested ? 32 : 0, 1);
  const sampler = new DrowseSampler(samplingParams(sampling), engine.vocabSize);
  const thinking = new ThinkingStreamState(plan.thinking && plan.thinkingProfile
    ? { ...plan.thinkingProfile, startsInThinking: rendered.thinking }
    : null);
  const stopBuffer = new ResponseStopBuffer(engine.stopStrings?.(plan, sampling.stop ?? []) ?? sampling.stop ?? []);
  const measuring = measurements !== null && measurements.actions.length > 0 ? measurements : null;
  const steering = plan.hookProgram?.program || measuring !== null
    ? await engine.prepareSteering(plan.hookProgram ?? null, measuring?.actions ?? [])
    : null;
  const hooks = steering?.hooks ?? null;

  const text: string[] = [];
  const thinkingText: string[] = [];
  const responseRows: ResponseLogprobRow[] = [];
  const decoder = new IncrementalDecoder(engine);
  let usage: GenerationUsage = {
    promptTokens: promptIds.length,
    completionTokens: 0,
    totalTokens: promptIds.length,
  };
  let terminal: TerminalReason | null = null;
  const emit = async (pieces: ClassifiedGenerationRow[]) => {
    for (const piece of pieces) {
      throwIfAborted(plan.signal);
      const token = emittedToken(
        piece.text,
        piece.thinking,
        piece.tokenId,
        piece.logprob,
        piece.samplerEntropy,
        piece.perplexity,
        piece.rawIndex,
        returnTopK > 0 ? piece.topAlts?.slice(0, returnTopK) ?? null : null,
        piece.measurements,
        undefined,
        piece.replayScore,
        undefined,
        piece.aggregateSource?.envelope,
      );
      (token.thinking ? thinkingText : text).push(token.text);
      if (token.text === "") continue;
      measuring?.observe(piece.aggregateSource, token.thinking);
      if (!token.thinking) {
        responseRows.push({ text: token.text, tokenId: token.tokenId, logprob: piece.logprob });
      }
      await onToken(token);
    }
  };

  try {
    // The session keeps what it can of the last prompt's prefill under the same program
    // (`sessionPrefix.ts`), and the prefill runs from there to the chunk grid and on it.
    const prefix = engine.sessionPrefix ?? null;
    const chunk = engine.prefillChunkSize;
    const reused = prefix === null ? (engine.resetSession(), 0) : prefix.begin(promptIds, prefillIdentity(plan), chunk);
    steering?.reset();
    // Prefill, in chunks split where a steering-position span starts or ends.
    const prefillStart = now();
    let forward: MelatoninForwardResult | null = null;
    for (const [start, end] of prefillPieces(promptIds.length, chunk, steering ? spans : null, reused)) {
      if (stopRequested()) break;
      throwIfAborted(plan.signal);
      const last = end === promptIds.length;
      // The last piece ends the prompt: its last row samples generated token 0, which a
      // generated-scope term steers.
      steering?.begin(
        { prefill: true, endsPrompt: last, rows: end - start, thinking: thinking.active, genStep: 0 },
        inSpans(spans, start),
      );
      forward = await engine.forward(promptIds.slice(start, end), hooks, last ? "last" : "none");
      prefix?.prefilled(promptIds, start, end);
      if (last && steering?.hasGates) await steering.score(forward.reads);
    }
    const prefillSeconds = (now() - prefillStart) / 1000;
    const decodeStart = now();
    let completion = 0;
    let decodeForwards = 0;
    if (forward === null || forward.logits === null || stopRequested()) {
      terminal = "external_stop";
    }
    for (let step = 0; terminal === null; step += 1) {
      throwIfAborted(plan.signal);
      if (stopRequested()) {
        terminal = "external_stop";
        break;
      }
      const forcedToken = step < forced.length ? forced[step] : null;
      const selected = forcedToken === null || scoreIds.includes(forcedToken)
        ? scoreIds
        : [...scoreIds, forcedToken];
      const result = sampler.sample(forward!.logits!, selected, topLogprobCount);
      const tokenId = forcedToken ?? result.sampledTokenId;
      if (engine.stopTokenIds.has(tokenId)) {
        terminal = "eos";
        break;
      }
      sampler.observe(tokenId);
      completion += 1;
      usage = {
        promptTokens: promptIds.length,
        completionTokens: completion,
        totalTokens: promptIds.length + completion,
      };
      if (plan.onRawTokenStart) await plan.onRawTokenStart(step);
      const measured = measuring === null ? {} : await measuring.token(forward!.reads, step, tokenId);
      const row: CapturedGenerationRow = {
        text: decoder.push(tokenId),
        tokenId,
        logprob: samplerLogprobForToken(result, tokenId),
        samplerEntropy: result.entropyNats,
        perplexity: result.perplexity,
        rawIndex: step,
        topAlts: result.topLogprobs.map((entry) => ({
          id: entry.tokenId,
          text: engine.decode([entry.tokenId]),
          logprob: entry.logprob,
        })),
        ...(replayRequested ? { replayScore: replayScore(result, tokenId, forcedToken, scoreIds) } : {}),
        ...measured,
      };
      if (plan.onRawToken) await plan.onRawToken(row);
      for (const classified of thinking.consume(row)) await emit(stopBuffer.consume(classified));
      if (stopBuffer.matched) {
        terminal = "stop_sequence";
        break;
      }
      if (completion >= maxTokens) {
        terminal = "length";
        break;
      }
      if (stopRequested()) {
        terminal = "external_stop";
        break;
      }
      steering?.begin(
        { prefill: false, rows: 1, thinking: thinking.active, genStep: step + 1 },
        inSpans(spans, promptIds.length + step),
      );
      forward = await engine.forward([tokenId], hooks, "last");
      decodeForwards += 1;
      if (steering?.hasGates) await steering.score(forward.reads);
    }
    const decodeSeconds = (now() - decodeStart) / 1000;
    const trailing = thinking.flush().flatMap((item) => stopBuffer.consume(item));
    await emit(trailing);
    const terminalReason: TerminalReason = stopBuffer.matched ? "stop_sequence" : terminal!;
    await emit(stopBuffer.flush(terminalReason));
    const logprobs = responseContentLogprobs(
      responseRows,
      plan.measurementSpecialTokenIds ?? engine.specialTokenIds,
    );
    const meanLogprob = logprobs.length === 0 || logprobs.some((value) => !Number.isFinite(value))
      ? null
      : logprobs.reduce((sum, value) => sum + value, 0) / logprobs.length;
    return {
      text: text.join(""),
      thinkingText: thinkingText.length === 0 ? null : thinkingText.join(""),
      tokens: completion,
      finishReason: finishReasonFor(terminalReason),
      terminalReason,
      usage,
      meanLogprob,
      meanSurprise: meanLogprob === null ? null : -meanLogprob,
      prefillTokensPerSecond: rate(promptIds.length - reused, prefillSeconds),
      decodeTokensPerSecond: rate(decodeForwards, decodeSeconds),
      ...await aggregate(measuring, terminalReason),
    };
  } catch (error) {
    rememberGenerationErrorUsage(error, usage);
    throw error;
  }
}

/** The prefill's forwards `[start, end)` from `from` (the position a reused prefix ends at): up
 *  to the chunk grid and on it, cut again at every span boundary so each forward lies wholly
 *  inside or outside the steering positions. (A generation with spans never reuses a prefix, so
 *  its prefill starts at 0.) */
export function prefillPieces(
  length: number,
  chunk: number,
  spans: readonly SteeringPositionSpan[] | null,
  from = 0,
): [number, number][] {
  const cuts = new Set<number>([from, length]);
  for (let at = prefillEnd(from, length, chunk); at < length; at += chunk) cuts.add(at);
  for (const [start, end] of spans ?? []) {
    if (start > from && start < length) cuts.add(start);
    if (end > from && end < length) cuts.add(end);
  }
  const points = [...cuts].sort((a, b) => a - b);
  const pieces: [number, number][] = [];
  for (let i = 0; i + 1 < points.length; i += 1) {
    // A piece longer than a chunk cannot arise: every chunk boundary is a cut.
    pieces.push([points[i], points[i + 1]]);
  }
  return pieces;
}

/** Whether absolute position `position` lies in the steering positions (everywhere without
 *  position targeting). */
function inSpans(spans: readonly SteeringPositionSpan[] | null, position: number): boolean {
  return spans === null || spans.some(([start, end]) => position >= start && position < end);
}

async function aggregate(
  measuring: GenerationMeasurementsPort | null,
  terminalReason: TerminalReason,
): Promise<{ measurements?: MeasurementsEnvelopeJSON }> {
  const envelope = await measuring?.finish({ stopSequence: terminalReason === "stop_sequence" });
  return envelope === undefined ? {} : { measurements: envelope };
}

function samplingParams(sampling: WSSampling) {
  return {
    temperature: sampling.temperature ?? 1,
    topP: sampling.top_p ?? 1,
    topK: sampling.top_k ?? 0,
    presencePenalty: sampling.presence_penalty ?? 0,
    frequencyPenalty: sampling.frequency_penalty ?? 0,
    logitBias: sampling.logit_bias ?? null,
    seed: sampling.seed ?? null,
  };
}

function replayScore(
  result: DrowseSamplerResult,
  emittedTokenId: number,
  forcedTokenId: number | null,
  scoreIds: readonly number[],
): ReplayScore {
  const requested = new Set(scoreIds);
  return {
    emittedTokenId,
    sampledTokenId: result.sampledTokenId,
    forcedTokenId,
    requestedLogprobs: result.selectedLogprobs.filter((row) => requested.has(row.tokenId)),
    argmax: result.argmax,
    topLogprobs: result.topLogprobs,
  };
}

/**
 * Each token's text as the stream's text grows: what decoding the tokens since the last complete
 * character adds. A token that ends inside a UTF-8 sequence holds the incomplete tail back until
 * the token that completes it, which carries the whole character; a tail the stream never
 * completes is dropped.
 */
class IncrementalDecoder {
  private window: number[] = [];
  private settled = "";

  constructor(private readonly tokenizer: Pick<MelatoninGenerationEngine, "decode">) {}

  push(tokenId: number): string {
    this.window.push(tokenId);
    const decoded = this.tokenizer.decode(this.window);
    const held = /\ufffd+$/u.exec(decoded);
    const visible = held === null ? decoded : decoded.slice(0, held.index);
    const delta = visible.startsWith(this.settled) ? visible.slice(this.settled.length) : visible;
    if (held === null) {
      this.window = [];
      this.settled = "";
    } else {
      this.settled = visible;
    }
    return delta;
  }
}

function rate(tokens: number, seconds: number): number | null {
  return tokens > 0 && seconds > 0 ? tokens / seconds : null;
}

function throwIfAborted(signal: AbortSignal | undefined): void {
  if (!signal?.aborted) return;
  throw signal.reason ?? new DOMException("Generation was cancelled", "AbortError");
}

function generationError(code: string, message: string): Error & { code: string } {
  return Object.assign(new Error(message), { code });
}
