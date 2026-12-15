// The residual capture (capture-hosted-residuals.mjs): the browser half of a cross-engine check of
// a converted model. On melatonin, as the app loads it: every layer's residual at the requested
// positions of a fixed input, the greedy continuation of a raw prompt, and optionally how a capture
// row with named roles renders.

import type { MelatoninRuntime } from "../src/hosted/runtime/melatonin/melatoninRuntime";
import { loadBuilderRuntime, type BuilderModel } from "./melatonin-builder-runtime";
import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";

interface CaptureRequest {
  type: "run";
  model: BuilderModel;
  modelIdentitySha256: string;
  contextTokens: number;
  inputIds: number[];
  positions: number[];
  greedyPrompt: string;
  greedyMaxTokens: number;
  namedRoleCheck?: {
    row: {
      system: string;
      messages: Array<{
        role: "system" | "user" | "assistant";
        content: string;
        roleName?: string;
      }>;
    };
  };
}

self.onmessage = async (event: MessageEvent<CaptureRequest>) => {
  // Only the page that started this worker posts to it.
  if (event.origin && event.origin !== self.location.origin) return;
  if (event.data?.type !== "run") return;
  let runtime: MelatoninRuntime | null = null;
  try {
    const request = event.data;
    runtime = await loadBuilderRuntime(request.model, request.contextTokens);
    const capture = await runtime.capturePreparedPositions({
      inputIds: request.inputIds,
      position: request.positions[request.positions.length - 1],
    }, request.positions);
    const greedyInputIds = await runtime.tokenizeText(request.greedyPrompt);
    const greedyTokenIds = await greedy(runtime, greedyInputIds, request.greedyMaxTokens);
    const namedRolePrepared = request.namedRoleCheck === undefined
      ? undefined
      : (await runtime.prepareCaptureRows([request.namedRoleCheck.row]))[0];
    const bytes = new Uint8Array(
      capture.values.buffer,
      capture.values.byteOffset,
      capture.values.byteLength,
    );
    const response = await fetch("/capture?kind=unsteered", {
      method: "POST",
      body: bytes as Uint8Array<ArrayBuffer>,
    });
    if (!response.ok) throw new Error(await response.text());
    const adapterName = runtime.context.adapterName;
    runtime.free();
    runtime = null;
    self.postMessage({
      type: "done",
      result: {
        modelIdentitySha256: request.modelIdentitySha256,
        adapterName,
        layerCount: capture.layerCount,
        positionCount: capture.positionCount,
        hiddenSize: capture.hiddenSize,
        positions: capture.positions,
        residualSha256: bytesToHex(sha256(bytes)),
        bytes: bytes.byteLength,
        greedyPrompt: request.greedyPrompt,
        greedyInputIds,
        greedyTokenIds,
        ...(namedRolePrepared === undefined ? {} : { namedRolePrepared }),
      },
    });
  } catch (error) {
    try { runtime?.free(); } catch {}
    self.postMessage({
      type: "error",
      message: error instanceof Error ? error.stack ?? error.message : String(error),
    });
  }
};
// Chromium drops a message posted to a module worker before its module graph has evaluated
// (melatonin's and drowse-core's wasm modules make the graph async), so the page waits for this.
self.postMessage({ type: "ready" });

/** Greedy decoding without steering: the prompt in prefill chunks, then one token per forward,
 *  the argmax (lowest id on a tie) until a stop token or `maxTokens`. */
async function greedy(runtime: MelatoninRuntime, inputIds: readonly number[], maxTokens: number): Promise<number[]> {
  runtime.resetSession();
  try {
    let logits: Float32Array | null = null;
    for (let start = 0; start < inputIds.length; start += runtime.prefillChunkSize) {
      const chunk = inputIds.slice(start, start + runtime.prefillChunkSize);
      const last = start + chunk.length >= inputIds.length;
      logits = (await runtime.forward(chunk, null, last ? "last" : "none")).logits;
    }
    const tokens: number[] = [];
    while (tokens.length < maxTokens) {
      if (logits === null) throw new Error("melatonin returned no logits for the greedy prompt");
      let best = 0;
      for (let id = 1; id < logits.length; id += 1) if (logits[id] > logits[best]) best = id;
      tokens.push(best);
      if (runtime.stopTokenIds.has(best) || tokens.length === maxTokens) break;
      logits = (await runtime.forward([best], null, "last")).logits;
    }
    return tokens;
  } finally {
    runtime.resetSession();
  }
}
