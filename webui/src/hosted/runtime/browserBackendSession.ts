// What a browser model backend tells the loom about its session, and the small helpers every
// backend's load and request paths share.

import type { InstrumentFamilyBlock, SessionInfo } from "@stdlogits/drowse/webui/lib/types";
import { defaultOutputTokenCount, outputTokenLimitForRuntime } from "@stdlogits/drowse/webui/lib/runtime/outputTokenPolicy";
import type { BrowserModelLoadRequest } from "./modelBackend";
import type { BrowserInstrumentRuntime } from "./browserInstrumentRuntime";
import type { WebLlmRuntimeCapabilities, WebLlmThinkingProfile } from "./webLlmGeneration";

/** The session a loaded model answers `GET /session` with. */
export function browserSession(
  request: BrowserModelLoadRequest,
  created?: number,
  instruments?: BrowserInstrumentRuntime,
  runtimeCapabilities?: WebLlmRuntimeCapabilities,
  thinkingProfile: WebLlmThinkingProfile | null = null,
): SessionInfo {
  const supportsThinking = thinkingProfile !== null;
  return {
    id: "default",
    model_id: request.model.id,
    device: "WebGPU",
    dtype: request.variant.runtimeIdentity.quantization,
    created: created ?? Date.now() / 1_000,
    config: {
      temperature: 1,
      top_p: 0.9,
      top_k: null,
      max_tokens: Math.min(
        defaultOutputTokenCount(request.runtimeClass),
        outputTokenLimitForRuntime(request.runtimeClass, request.contextTokens),
      ),
      system_prompt: null,
      thinking: null,
    },
    profiles: instruments?.profileNames() ?? [],
    probes: [],
    history_length: 0,
    supports_thinking: supportsThinking,
    thinking_is_optional: supportsThinking,
    is_base_model: runtimeCapabilities?.baseModel ?? false,
    jlens_fitted: instruments?.jlensFitted() ?? false,
    instruments: instruments?.blocks() ?? [
      instrument("geometry"),
      instrument("lens"),
      instrument("sae"),
    ],
    default_steering: null,
    role_substitution_supported:
      runtimeCapabilities?.baseModel === true ? false : runtimeCapabilities?.namedRoles ?? false,
    user_role_supported:
      runtimeCapabilities?.baseModel === true ? false : runtimeCapabilities?.userSeatGeneration ?? false,
    default_assistant_role:
      runtimeCapabilities?.baseModel === true
        ? null
        : runtimeCapabilities?.defaultAssistantRole ?? "assistant",
    default_user_role:
      runtimeCapabilities?.baseModel === true
        ? null
        : runtimeCapabilities?.defaultUserRole ?? "user",
    scene_mode:
      runtimeCapabilities?.baseModel === true ? false : runtimeCapabilities?.sceneStitching === true,
    thinking_input_supported: supportsThinking,
    strips_history_thinking: supportsThinking,
  };
}

function instrument(family: "geometry" | "lens" | "sae"): InstrumentFamilyBlock {
  const live = family === "geometry"
    ? { enabled: false }
    : family === "lens"
      ? { enabled: false, layers: [] }
      : { enabled: false, layer: null, source: null };
  return {
    family,
    live,
    source: null,
    probes: [],
    capabilities: {
      sources: false,
      preparations: [],
      token_readout: false,
      source_switch: false,
    },
  } as InstrumentFamilyBlock;
}

export function throwIfAborted(signal: AbortSignal): void {
  if (!signal.aborted) return;
  throw signal.reason ?? new DOMException("Browser model request was cancelled", "AbortError");
}

export function backendError(code: string, message: string): Error & {
  code: string;
  status: number;
  recoverable: boolean;
} {
  return Object.assign(new Error(message), { code, status: 409, recoverable: true });
}

export function backendCleanupError(loadError: unknown, cleanupError: unknown): Error & {
  code: string;
  status: number;
  recoverable: boolean;
  cause: unknown;
} {
  const message = `Browser model setup failed (${errorMessage(loadError)}) and runtime cleanup failed (${errorMessage(cleanupError)})`;
  return Object.assign(new Error(message), {
    code: "RUNTIME_CLEANUP_FAILED",
    status: 500,
    recoverable: false,
    cause: cleanupError,
  });
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function reportLoadProgress(
  request: BrowserModelLoadRequest,
  phase: string,
  message: string,
): void {
  request.onProgress?.({
    event: "progress",
    data: { kind: "model_load", phase, message },
  });
}
