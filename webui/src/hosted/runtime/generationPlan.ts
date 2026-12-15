// The generation surface every browser engine shares: a generation's plan, its tokens and
// result, the replay and capability shapes, and the validation, stop and thinking helpers the
// generation loops run. It knows no engine; `P` in a plan is the compiled steering the engine
// runs (melatonin's prepared program; a fixture's empty one).

import type {
  FinishReason,
  MeasurementsEnvelopeJSON,
  TokenAltJSON,
  WSSampling,
} from "@stdlogits/drowse/webui/lib/types";
import { BROWSER_RETURN_TOP_K_MAX, BROWSER_SAMPLING_TOP_K_MAX } from "@stdlogits/drowse/webui/lib/runtime/samplingCapabilities";
import { MAX_OUTPUT_TOKEN_COUNT } from "@stdlogits/drowse/webui/lib/runtime/outputTokenPolicy";
import { isRoleSlug } from "@stdlogits/drowse/webui/lib/roleSlug";
import { type SteeringPositionSelection } from "@stdlogits/drowse/webui/lib/runtime/steeringPositions";

/** The widest lens or SAE readout a token readout asks for (native's `top_k` in `[1, 256]`;
 *  melatonin's lens read and SAE top-k are exact up to 256). */
export const BROWSER_EXACT_READOUT_TOP_K_CAPACITY = 256;

export type ChatRole = "system" | "user" | "assistant";

export type GenerationInput =
  | {
      kind: "chat";
      messages: readonly {
        role: ChatRole;
        content: string;
        name?: string;
      }[];
    }
  | { kind: "raw"; prompt: string };

/** One generation: `P` is the compiled steering the engine runs. */
export interface GenerationPlan<P = unknown> extends SteeringPositionSelection {
  input: GenerationInput;
  sampling?: WSSampling | null;
  thinking?: boolean | null;
  thinkingProfile?: ThinkingProfile | null;
  generationSeat?: "user" | "assistant" | null;
  generationRoleName?: string | null;
  replay?: ReplayRequest | null;
  readoutTopK?: number;
  /** A token readout's replay: the family whose readout the target token carries, live or not. */
  readoutFamily?: "geometry" | "lens" | "sae";
  /** That readout's R-lens layers (every fitted layer when absent). */
  readoutLayers?: readonly number[];
  steeringExpression?: string | null;
  hookProgram?: P | null;
  measurementSpecialTokenIds?: readonly number[];
  measurementTargetRawIndex?: number;
  measurementStartRawIndex?: number;
  maxOutputTokens?: number;
  onRawTokenStart?: (rawIndex: number) => void | Promise<void>;
  onRawToken?: (token: RawToken) => void | Promise<void>;
  signal?: AbortSignal;
}

export interface RawToken {
  text: string;
  tokenId: number | null;
  logprob: number;
  samplerEntropy: number;
  perplexity: number;
  rawIndex: number;
  topAlts: TokenAltJSON[] | null;
  replayScore?: ReplayScore;
  measurements?: MeasurementsEnvelopeJSON;
  hookMeasurements?: Float32Array;
  /** The live unit tap of this token's forward (`[maxUnitTaps]` raw values in slot order, B1
   *  §2.2), when the program has a unit section. */
  hookUnitTaps?: Float32Array;
}

export interface GeneratedToken {
  text: string;
  thinking: boolean;
  tokenId: number | null;
  logprob: number | null;
  samplerEntropy: number | null;
  perplexity: number | null;
  rawIndex: number | null;
  topAlts?: TokenAltJSON[] | null;
  replayScore?: ReplayScore;
  measurements?: MeasurementsEnvelopeJSON;
  hookMeasurements?: Float32Array;
  /** The live unit tap of this token's forward (`[maxUnitTaps]` raw values in slot order, B1
   *  §2.2), when the program has a unit section. */
  hookUnitTaps?: Float32Array;
  /** What this token offers a reply's aggregate: `measurements` plus the readings of families
   *  whose live readout is off (they ride the aggregate only). A stopped reply pools from it.
   *  Absent when the plan's `return_probe_readings` is off: the reply then has no aggregate. */
  aggregateMeasurements?: MeasurementsEnvelopeJSON;
}

export interface GenerationUsage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
}

export interface ReplayRequest {
  forcedPrefixTokenIds?: readonly number[] | null;
  scoreTokenIds?: readonly number[] | null;
}

export interface SamplerLogprob {
  tokenId: number;
  logprob: number;
}

export interface ReplayScore {
  emittedTokenId: number;
  sampledTokenId: number;
  forcedTokenId: number | null;
  requestedLogprobs: SamplerLogprob[];
  argmax: SamplerLogprob;
  topLogprobs: SamplerLogprob[];
}

export interface RuntimeCapabilities {
  positionSpans?: boolean;
  topK: boolean;
  forcedReplay: boolean;
  replayScoring: boolean;
  tokenizer: boolean;
  namedRoles: boolean;
  userSeatGeneration: boolean;
  sceneStitching: boolean;
  /** Added by Drowse after validating the installed tokenizer configuration. */
  baseModel?: boolean;
  /** Visible labels emitted by the installed model's verified chat template. */
  defaultUserRole?: string | null;
  defaultAssistantRole?: string | null;
}

export interface GenerationResult {
  text: string;
  thinkingText: string | null;
  tokens: number;
  finishReason: FinishReason;
  terminalReason: TerminalReason;
  usage: GenerationUsage;
  meanLogprob: number | null;
  meanSurprise: number | null;
  prefillTokensPerSecond: number | null;
  decodeTokensPerSecond: number | null;
  measurements?: MeasurementsEnvelopeJSON;
}

export interface ThinkingProfile {
  start: string;
  end: string;
  startTokenIds: readonly number[];
  endTokenIds: readonly number[];
  startsInThinking: boolean;
}

export type TerminalReason =
  | "eos"
  | "stop_sequence"
  | "external_stop"
  | "length";

export interface CapturedGenerationRow {
  text: string;
  tokenId: number | null;
  logprob: number;
  samplerEntropy: number;
  perplexity: number;
  rawIndex: number;
  topAlts: TokenAltJSON[] | null;
  replayScore?: ReplayScore;
  measurements?: MeasurementsEnvelopeJSON;
  hookMeasurements?: Float32Array;
  /** The live unit tap of this token's forward (`[maxUnitTaps]` raw values in slot order, B1
   *  §2.2), when the program has a unit section. */
  hookUnitTaps?: Float32Array;
  /** The envelope this token offers the reply's aggregate (its token envelope plus the
   *  readings that ride the aggregate only), and the capture its deferred `slens/` reads take. */
  aggregateSource?: AggregateSource;
}

export interface AggregateSource {
  readonly envelope: MeasurementsEnvelopeJSON | undefined;
  readonly hidden?: Float32Array;
}

export interface ClassifiedGenerationRow extends CapturedGenerationRow {
  thinking: boolean;
}

const generationErrorUsage = new WeakMap<object, GenerationUsage>();

export function generationUsageOf(
  error: unknown,
): GenerationUsage | null {
  if ((typeof error !== "object" || error === null) && typeof error !== "function") {
    return null;
  }
  const usage = generationErrorUsage.get(error);
  return usage === undefined ? null : { ...usage };
}

export function validateGenerationSettings(
  value: WSSampling | null | undefined,
  thinking: boolean | null | undefined,
): WSSampling {
  const sampling = validateSampling(value);
  void thinking;
  return sampling;
}

export function applyOutputTokenLimit(
  plan: Pick<GenerationPlan, "maxOutputTokens" | "replay">,
  sampling: WSSampling,
): WSSampling {
  const limit = plan.maxOutputTokens;
  if (limit === undefined) return sampling;
  if (
    !Number.isSafeInteger(limit) || limit < 1 ||
    limit > MAX_OUTPUT_TOKEN_COUNT
  ) {
    throw generationError(
      "INVALID_OUTPUT_TOKEN_LIMIT",
      `The browser output token limit must be between 1 and ${MAX_OUTPUT_TOKEN_COUNT}`,
    );
  }
  const forcedTokens = plan.replay?.forcedPrefixTokenIds?.length ?? 0;
  const maximumCompletionTokens = Math.min(Number.MAX_SAFE_INTEGER, forcedTokens + limit);
  return {
    ...sampling,
    max_tokens: Math.min(
      sampling.max_tokens ?? maximumCompletionTokens,
      maximumCompletionTokens,
    ),
  };
}

export function validateInput(input: GenerationInput): void {
  if (input.kind === "chat") {
    if (!Array.isArray(input.messages) || input.messages.length === 0) {
      throw generationError("INVALID_GENERATION_INPUT", "Chat generation requires messages");
    }
    for (const message of input.messages) {
      if (
        !message ||
        !["system", "user", "assistant"].includes(message.role) ||
        typeof message.content !== "string" ||
        message.name !== undefined &&
          (message.role === "system" || !isRoleSlug(message.name))
      ) {
        throw generationError("INVALID_GENERATION_INPUT", "Invalid chat message");
      }
    }
    return;
  }
  if (input.kind !== "raw" || typeof input.prompt !== "string") {
    throw generationError("INVALID_GENERATION_INPUT", "Invalid raw generation prompt");
  }
}

export function validateReplay(replay: ReplayRequest | null | undefined): void {
  if (replay === null || replay === undefined) return;
  validateTokenIds(replay.forcedPrefixTokenIds, "forcedPrefixTokenIds");
  validateTokenIds(replay.scoreTokenIds, "scoreTokenIds");
  if (
    replay.forcedPrefixTokenIds == null &&
    replay.scoreTokenIds == null
  ) {
    throw generationError(
      "INVALID_REPLAY_REQUEST",
      "Replay requires forced-prefix token IDs or score token IDs",
    );
  }
}

export function validateTokenIds(
  value: readonly number[] | null | undefined,
  label: string,
): void {
  if (value === null || value === undefined) return;
  if (!Array.isArray(value) || value.some((tokenId) =>
    !Number.isSafeInteger(tokenId) || tokenId < 0
  )) {
    throw generationError(
      "INVALID_REPLAY_REQUEST",
      `${label} must be a list of nonnegative token IDs`,
    );
  }
}

function validateSampling(value: WSSampling | null | undefined): WSSampling {
  const sampling = value ?? {};
  optionalFinite(sampling.temperature, "temperature");
  optionalFiniteRange(sampling.top_p, "top_p", 0, 1);
  optionalInteger(sampling.top_k, "top_k", 0, BROWSER_SAMPLING_TOP_K_MAX);
  optionalInteger(sampling.max_tokens, "max_tokens", 1);
  optionalInteger(sampling.seed, "seed", 0, Number.MAX_SAFE_INTEGER);
  optionalInteger(
    sampling.return_top_k,
    "return_top_k",
    0,
    BROWSER_RETURN_TOP_K_MAX,
  );
  // Any finite penalty, as native's sampling params take (`FiniteFloat`).
  optionalFinite(sampling.presence_penalty, "presence_penalty");
  optionalFinite(sampling.frequency_penalty, "frequency_penalty");
  optionalBoolean(sampling.return_probe_readings, "return_probe_readings");
  optionalBoolean(sampling.persist_per_layer_scores, "persist_per_layer_scores");
  optionalBoolean(sampling.persist_subspace_coords, "persist_subspace_coords");
  if (
    sampling.stop !== null && sampling.stop !== undefined &&
    (!Array.isArray(sampling.stop) ||
      sampling.stop.some((item) => typeof item !== "string" || item.length === 0))
  ) {
    throw generationError("INVALID_SAMPLING", "stop must be a list of nonempty strings");
  }
  if (sampling.logit_bias !== null && sampling.logit_bias !== undefined) {
    if (!isPlainRecord(sampling.logit_bias)) {
      throw generationError("INVALID_SAMPLING", "logit_bias must be an object");
    }
    for (const bias of Object.values(sampling.logit_bias)) {
      if (typeof bias !== "number" || !Number.isFinite(bias)) {
        throw generationError("INVALID_SAMPLING", "logit_bias values must be finite");
      }
    }
  }
  return sampling;
}

export function emittedToken(
  text: string,
  thinking: boolean,
  tokenId: number | null,
  logprob: number | null,
  samplerEntropy: number | null,
  perplexity: number | null,
  rawIndex: number | null,
  topAlts: TokenAltJSON[] | null,
  measurements: MeasurementsEnvelopeJSON | undefined,
  hookMeasurements: Float32Array | undefined,
  replayScore: ReplayScore | undefined,
  hookUnitTaps?: Float32Array,
  aggregateMeasurements?: MeasurementsEnvelopeJSON,
): GeneratedToken {
  return {
    text,
    thinking,
    tokenId,
    // Forced replay can have zero sampler probability; raw callbacks retain -Infinity.
    logprob: Number.isFinite(logprob) ? logprob : null,
    samplerEntropy,
    perplexity,
    rawIndex,
    ...(topAlts === null ? {} : {
      topAlts: topAlts.filter((alternative) => Number.isFinite(alternative.logprob)),
    }),
    ...(replayScore === undefined ? {} : { replayScore }),
    ...(measurements === undefined ? {} : { measurements }),
    ...(hookMeasurements === undefined
      ? {}
      : { hookMeasurements: new Float32Array(hookMeasurements) }),
    ...(hookUnitTaps === undefined
      ? {}
      : { hookUnitTaps: new Float32Array(hookUnitTaps) }),
    ...(aggregateMeasurements === undefined ? {} : { aggregateMeasurements }),
  };
}

export interface ResponseLogprobRow {
  text: string;
  tokenId: number | null;
  logprob: number;
}

export function responseContentLogprobs(
  rows: readonly ResponseLogprobRow[],
  specialTokenIds: readonly number[] | undefined,
): number[] {
  const special = new Set(specialTokenIds ?? []);
  return rows
    .filter((row) =>
      row.text !== "" && (row.tokenId === null || !special.has(row.tokenId))
    )
    .map((row) => row.logprob);
}

export class ThinkingStreamState {
  private readonly pending: CapturedGenerationRow[] = [];
  private inside: boolean;

  constructor(private readonly profile: ThinkingProfile | null) {
    if (
      profile !== null &&
      (!profile.start ||
        !profile.end ||
        profile.start === profile.end ||
        !validDelimiterIds(profile.startTokenIds) ||
        !validDelimiterIds(profile.endTokenIds) ||
        sameTokenSequence(profile.startTokenIds, profile.endTokenIds))
    ) {
      throw generationError(
        "THINKING_PROFILE_INVALID",
        "The model thinking delimiters are invalid",
      );
    }
    this.inside = profile?.startsInThinking ?? false;
  }

  get active(): boolean {
    return this.inside;
  }

  consume(row: CapturedGenerationRow): ClassifiedGenerationRow[] {
    if (this.profile === null) return [{ ...row, thinking: false }];
    if (row.tokenId === null) {
      throw generationError(
        "THINKING_TOKEN_ID_UNAVAILABLE",
        "The browser runtime omitted a token ID required for verified thinking classification",
      );
    }
    this.pending.push(row);
    const output: ClassifiedGenerationRow[] = [];
    while (this.pending.length > 0) {
      const delimiter = this.inside
        ? this.profile.endTokenIds
        : this.profile.startTokenIds;
      const pendingIds = this.pending.map((item) => item.tokenId!);
      if (isTokenSequencePrefix(pendingIds, delimiter)) {
        if (pendingIds.length === delimiter.length) {
          this.pending.length = 0;
          this.inside = !this.inside;
          continue;
        }
        break;
      }
      output.push({ ...this.pending.shift()!, thinking: this.inside });
    }
    return output;
  }

  flush(): ClassifiedGenerationRow[] {
    const output = this.pending.map((row) => ({
      ...row,
      thinking: this.inside,
    }));
    this.pending.length = 0;
    return output;
  }
}

export class ResponseStopBuffer {
  private readonly pending: ClassifiedGenerationRow[] = [];
  private didMatch = false;

  constructor(private readonly stopStrings: readonly string[]) {}

  get matched(): boolean {
    return this.didMatch;
  }

  consume(row: ClassifiedGenerationRow): ClassifiedGenerationRow[] {
    if (row.text === "") return [];
    if (this.didMatch) {
      throw generationError(
        "TOKEN_AFTER_STOP_SEQUENCE",
        "The browser model runtime emitted content after Drowse matched a stop sequence",
      );
    }
    if (row.thinking) {
      return [...this.pending.splice(0), row];
    }
    if (this.stopStrings.length === 0) {
      return [row];
    }
    this.pending.push(row);
    const combined = this.pending.map((item) => item.text).join("");
    const matchIndex = earliestStopIndex(combined, this.stopStrings);
    if (matchIndex >= 0) {
      const visible = prefixRows(this.pending, matchIndex);
      this.pending.length = 0;
      this.didMatch = true;
      return visible;
    }
    const retainedCharacters = longestStopPrefixSuffix(
      combined,
      this.stopStrings,
    );
    const stableCharacters = combined.length - retainedCharacters;
    let stableRows = 0;
    let stableEnd = 0;
    for (const item of this.pending) {
      if (stableEnd + item.text.length > stableCharacters) break;
      stableEnd += item.text.length;
      stableRows += 1;
    }
    return this.pending.splice(0, stableRows);
  }

  flush(terminalReason: TerminalReason): ClassifiedGenerationRow[] {
    if (terminalReason === "stop_sequence") {
      if (!this.didMatch || this.pending.length > 0) {
        throw generationError(
          "STOP_SEQUENCE_METADATA_MISMATCH",
          "The browser runtime reported a stop sequence without an exact visible-text match",
        );
      }
      return [];
    }
    if (this.didMatch) {
      throw generationError(
        "STOP_SEQUENCE_METADATA_MISMATCH",
        "Drowse matched a stop sequence but the terminal metadata disagreed",
      );
    }
    return this.pending.splice(0);
  }
}

function validDelimiterIds(value: readonly number[]): boolean {
  return Array.isArray(value) &&
    value.length > 0 &&
    value.every((tokenId) => Number.isSafeInteger(tokenId) && tokenId >= 0);
}

function sameTokenSequence(
  left: readonly number[],
  right: readonly number[],
): boolean {
  return left.length === right.length &&
    left.every((tokenId, index) => tokenId === right[index]);
}

function isTokenSequencePrefix(
  value: readonly number[],
  sequence: readonly number[],
): boolean {
  if (value.length > sequence.length) return false;
  return value.every((tokenId, index) => tokenId === sequence[index]);
}

function earliestStopIndex(
  value: string,
  stopStrings: readonly string[],
): number {
  let earliest = -1;
  for (const stop of stopStrings) {
    const index = value.indexOf(stop);
    if (index >= 0 && (earliest < 0 || index < earliest)) earliest = index;
  }
  return earliest;
}

function longestStopPrefixSuffix(
  value: string,
  stopStrings: readonly string[],
): number {
  let longest = 0;
  for (const stop of stopStrings) {
    const maximum = Math.min(value.length, stop.length - 1);
    for (let length = maximum; length > longest; length -= 1) {
      if (value.endsWith(stop.slice(0, length))) {
        longest = length;
        break;
      }
    }
  }
  return longest;
}

function prefixRows(
  rows: readonly ClassifiedGenerationRow[],
  characterCount: number,
): ClassifiedGenerationRow[] {
  const output: ClassifiedGenerationRow[] = [];
  let remaining = characterCount;
  for (const row of rows) {
    if (remaining <= 0) break;
    if (row.text.length <= remaining) {
      output.push(row);
      remaining -= row.text.length;
      continue;
    }
    output.push({ ...row, text: row.text.slice(0, remaining) });
    remaining = 0;
  }
  return output;
}

/** drowse's closed `FinishReason` for a terminal reason (an external stop is `cancelled`). */
export function finishReasonFor(terminalReason: TerminalReason): FinishReason {
  if (terminalReason === "length") return "length";
  if (terminalReason === "stop_sequence") return "stop_sequence";
  if (terminalReason === "external_stop") return "cancelled";
  return "stop";
}

export function rememberGenerationErrorUsage(
  error: unknown,
  usage: GenerationUsage | null,
): void {
  if (
    usage === null ||
    ((typeof error !== "object" || error === null) && typeof error !== "function")
  ) return;
  generationErrorUsage.set(error, { ...usage });
}

function optionalFiniteRange(
  value: number | null | undefined,
  label: string,
  minimum: number,
  maximum: number,
): void {
  if (value === null || value === undefined) return;
  if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
    throw generationError("INVALID_SAMPLING", `${label} must be between ${minimum} and ${maximum}`);
  }
}

function optionalFinite(
  value: number | null | undefined,
  label: string,
): void {
  if (value === null || value === undefined) return;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw generationError("INVALID_SAMPLING", `${label} must be finite`);
  }
}

function optionalInteger(
  value: number | null | undefined,
  label: string,
  minimum: number,
  maximum = Number.MAX_SAFE_INTEGER,
): void {
  if (value === null || value === undefined) return;
  if (!Number.isSafeInteger(value) || value < minimum || value > maximum) {
    throw generationError("INVALID_SAMPLING", `${label} is outside its supported range`);
  }
}

function optionalBoolean(
  value: boolean | null | undefined,
  label: string,
): void {
  if (value === null || value === undefined) return;
  if (typeof value !== "boolean") {
    throw generationError("INVALID_SAMPLING", `${label} must be a boolean`);
  }
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

export function generationError(code: string, message: string): Error & { code: string } {
  return Object.assign(new Error(message), { code });
}

/** One turn of a fitting capture row. */
export interface CaptureMessage {
  role: "system" | "user" | "assistant";
  content: string;
  roleName?: string;
}

/** One fitting capture row: the length directive as `system`, the history, and the assistant's
 *  response last. */
export interface CaptureRow {
  system: string;
  messages: CaptureMessage[];
}

/** A capture row rendered to ids, and the position its residuals pool at. */
export interface PreparedCaptureRow {
  inputIds: number[];
  position: number;
}

/** Every layer's residual at the captured positions: `values[layer][position][d]`. */
export interface ResidualCapture {
  layerCount: number;
  positionCount: number;
  hiddenSize: number;
  positions: number[];
  values: Float32Array;
}
