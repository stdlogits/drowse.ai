// A generation's prompt as token ids, rendered by drowse-core: a chat model's scene through its
// family's turn grammar (`renderPrompt`), a base model's through the `Label: text` marker render
// (`renderMarkers`), a completion's text as it is.
//
// The renderer returns segments: a special one is exactly one token (looked up in the vocabulary,
// as Qwen3's `<think>` must be), the rest are tokenized one by one and concatenated. Each segment
// carries the thinking state after it; the last one's is the state decode starts in. Prefill is
// not split at a change of that state: a prefill forward's controls ignore the thinking phase
// (drowse-core's `Control::fires`), so the split would change no frame.

import type { Prompt, Scene, TurnGrammar } from "@stdlogits/drowse/core";
import {
  type GenerationInput,
} from "../generationPlan";
import type { GenerationPlan } from "../generationPlan";

export type PromptPlan = Pick<GenerationPlan, "input" | "thinking" | "generationSeat" | "generationRoleName">;

export interface PromptRenderer {
  builtinGrammar(name: string): TurnGrammar | null;
  renderPrompt(grammar: TurnGrammar, scene: Scene): Prompt;
  renderMarkers(scene: Scene): Prompt;
  seatStopStrings(grammar: TurnGrammar, stop: string[] | null | undefined, genSeat: string): string[] | null;
}

export interface PromptTokenizer {
  encode(text: string): number[];
  /** A special segment's id, or null when the vocabulary has no such token. */
  tokenId(content: string): number | null;
  /** The id the tokenizer's post-processor prepends (`addSpecialTokens`), if any. */
  readonly bosTokenId: number | null;
}

export interface RenderedPrompt {
  ids: number[];
  /** The thinking state decode starts in. */
  thinking: boolean;
}

/** How a model's prompts render: through a built-in turn grammar, or as markers (a base model). */
export type PromptFormat = { kind: "grammar"; grammar: TurnGrammar } | { kind: "markers" };

/** The built-in grammar for a checkpoint's `model_type`, or null when drowse-core has none. */
export function grammarName(modelType: string): string | null {
  switch (modelType) {
    case "gemma2":
      return "gemma2";
    case "gemma3":
    case "gemma3_text":
      return "gemma3";
    case "qwen3":
      return "qwen3";
    case "qwen3_5":
    case "qwen3_5_text":
      return "qwen3_5";
    default:
      return null;
  }
}

/** The scene a chat input describes: a leading system message is the scene's system prompt, the
 *  other messages its turns (a message's `name` is its cast label). */
export function chatScene(input: Extract<GenerationInput, { kind: "chat" }>, plan: Omit<PromptPlan, "input">): Scene {
  const messages = [...input.messages];
  let system: string | null = null;
  if (messages[0]?.role === "system") system = messages.shift()!.content;
  if (messages.some((message) => message.role === "system")) {
    throw promptError("SCENE_RENDER_UNSUPPORTED", "A system message renders only first in the conversation", 400);
  }
  return {
    system,
    turns: messages.map((message) => ({
      seat: message.role,
      text: message.content,
      label: message.name?.trim() || null,
    })),
    genSeat: plan.generationSeat ?? "assistant",
    genLabel: plan.generationRoleName?.trim() || null,
    genThinking: plan.thinking === true,
  };
}

export function renderPromptIds(
  plan: PromptPlan,
  format: PromptFormat,
  renderer: PromptRenderer,
  tokenizer: PromptTokenizer,
): RenderedPrompt {
  if (plan.input.kind === "raw") {
    const ids = tokenizer.encode(plan.input.prompt);
    return { ids: tokenizer.bosTokenId === null ? ids : [tokenizer.bosTokenId, ...ids], thinking: false };
  }
  const scene = chatScene(plan.input, plan);
  const prompt = format.kind === "grammar"
    ? renderer.renderPrompt(format.grammar, scene)
    : renderer.renderMarkers(scene);
  return segmentIds(prompt, tokenizer);
}

export function segmentIds(prompt: Prompt, tokenizer: PromptTokenizer): RenderedPrompt {
  const ids: number[] = [];
  if (prompt.addSpecialTokens && tokenizer.bosTokenId !== null) ids.push(tokenizer.bosTokenId);
  for (const segment of prompt.segments) {
    if (segment.special) {
      const id = tokenizer.tokenId(segment.text);
      if (id === null) {
        throw promptError(
          "PROMPT_SPECIAL_TOKEN_UNKNOWN",
          `The model's vocabulary has no ${JSON.stringify(segment.text)} token`,
          422,
        );
      }
      ids.push(id);
    } else if (segment.text !== "") {
      ids.push(...tokenizer.encode(segment.text));
    }
  }
  return { ids, thinking: prompt.segments.at(-1)?.thinking ?? false };
}

/** The stop strings generating into `plan`'s seat adds (the seat's close, for the user seat). */
export function seatStops(plan: PromptPlan, format: PromptFormat, renderer: PromptRenderer, stop: readonly string[]): string[] {
  if (plan.input.kind !== "chat" || format.kind !== "grammar") return [...stop];
  return renderer.seatStopStrings(format.grammar, [...stop], plan.generationSeat ?? "assistant") ?? [...stop];
}

function promptError(code: string, message: string, status: number): Error & { code: string; status: number; recoverable: boolean } {
  return Object.assign(new Error(message), { code, status, recoverable: status < 500 });
}

/** One capture row as fitting and the builders hand it over: the length directive as `system`,
 *  the history, and the assistant's response last. */
export interface CaptureRowInput {
  system: string;
  messages: readonly { role: "system" | "user" | "assistant"; content: string; roleName?: string }[];
}

/** A capture row's closed transcript (native `drowse.fit.capture._render_capture_text`): the
 *  system turn, the history, the response as the last assistant turn, no generation prompt and
 *  thinking off. */
export function captureScene(row: CaptureRowInput): Scene {
  const messages = [...row.messages];
  if (messages.at(-1)?.role !== "assistant") {
    throw promptError("CAPTURE_ROW_INVALID", "A capture row ends in the assistant's response", 400);
  }
  if (messages.some((message) => message.role === "system")) {
    throw promptError("SCENE_RENDER_UNSUPPORTED", "A capture row's system turn is its directive alone", 400);
  }
  return {
    system: row.system,
    turns: messages.map((message) => ({
      seat: message.role,
      text: message.content,
      label: message.roleName?.trim() || null,
    })),
    genSeat: null,
    genThinking: false,
  };
}

/** A template-less model's capture text: directive, history and response, one per line. */
export function plainCaptureText(row: CaptureRowInput): string {
  const history = row.messages.slice(0, -1).map((message) => message.content).join("\n");
  return `${row.system}\n${history}\n${row.messages.at(-1)!.content}`;
}

/** A template-less model's capture row as the model reads it in generation (native
 *  `drowse.fit.capture.encode_capture_text`): the plain text with the tokenizer's own special
 *  tokens, so its post-processor's BOS comes first when it has one (Gemma's `<bos>`; GPT-2's,
 *  Pythia's and Qwen's add none). */
export function plainCaptureIds(
  row: CaptureRowInput,
  tokenizer: Pick<PromptTokenizer, "encode" | "bosTokenId">,
): number[] {
  const ids = tokenizer.encode(plainCaptureText(row));
  return tokenizer.bosTokenId === null ? ids : [tokenizer.bosTokenId, ...ids];
}

/** The last token of the assistant's content (native `drowse.model.tokens.last_content_index`):
 *  whitespace the template appends after a closing id is trimmed, then structural ids (`skip`:
 *  every special and added token) are walked back over. Floors at 0. */
export function lastContentIndex(
  ids: readonly number[],
  skip: ReadonlySet<number>,
  decode: (id: number) => string,
): number {
  let index = ids.length - 1;
  if (index < 0) return 0;
  let suffixStart = index;
  while (suffixStart > 0) {
    const piece = decode(ids[suffixStart]);
    if (piece === "" || piece.trim() !== "") break;
    suffixStart -= 1;
  }
  if (skip.has(ids[suffixStart])) index = suffixStart;
  while (index > 0 && skip.has(ids[index])) index -= 1;
  return index;
}
