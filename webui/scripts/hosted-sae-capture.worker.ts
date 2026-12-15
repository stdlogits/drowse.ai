// The SAE builder's capture (build-hosted-sae.mjs): one layer's residuals over a corpus, on
// melatonin, streamed back to the builder in order. Each document renders as a capture row (the
// app's `prepareCaptureRows`), and the last `sequenceLength` positions up to its last content
// token are captured.

import type { MelatoninRuntime } from "../src/hosted/runtime/melatonin/melatoninRuntime";
import { loadBuilderRuntime, type BuilderModel } from "./melatonin-builder-runtime";
import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";

interface CaptureRequest {
  type: "run";
  model: BuilderModel;
  modelIdentitySha256: string;
  documents: string[];
  layer: number;
  tokenLimit: number;
  sequenceLength: number;
  contextTokens: number;
}

self.onmessage = async (event: MessageEvent<CaptureRequest>) => {
  // Only the page that started this worker posts to it.
  if (event.origin && event.origin !== self.location.origin) return;
  if (event.data?.type !== "run") return;
  let runtime: MelatoninRuntime | null = null;
  try {
    const request = event.data;
    runtime = await loadBuilderRuntime(request.model, request.contextTokens);
    const rows = request.documents.map((document) => ({
      system: "Read the following text.",
      messages: [{ role: "assistant" as const, content: document }],
    }));
    const prepared = await runtime.prepareCaptureRows(rows);
    const layerSlot = request.model.layerMap.indexOf(request.layer);
    if (layerSlot < 0) throw new Error(`SAE layer ${request.layer} is outside the model's layer map`);
    const width = request.model.hiddenSize;
    const activationDigest = sha256.create();
    const planDigest = sha256.create();
    let capturedTokens = 0;
    let capturedBytes = 0;
    for (let row = 0; row < prepared.length && capturedTokens < request.tokenLimit; row += 1) {
      const item = prepared[row];
      const end = Math.min(item.position, item.inputIds.length - 1);
      const start = Math.max(0, end - request.sequenceLength + 1);
      const count = Math.min(end - start + 1, request.tokenLimit - capturedTokens);
      if (count <= 0) continue;
      const positions = Array.from({ length: count }, (_value, index) => start + index);
      const capture = await runtime.capturePreparedPositions(item, positions);
      if (
        capture.layerCount !== request.model.layerMap.length ||
        capture.positionCount !== count || capture.hiddenSize !== width
      ) throw new Error("melatonin returned an incompatible SAE activation capture");
      // values[layer][position][d]: the layer's block of positions.
      const source = layerSlot * count * width;
      const selected = capture.values.slice(source, source + count * width);
      const bytes = new Uint8Array(selected.buffer, selected.byteOffset, selected.byteLength);
      activationDigest.update(bytes);
      planDigest.update(new TextEncoder().encode(JSON.stringify({
        inputIds: item.inputIds,
        positions,
      })));
      const response = await fetch(`/capture?start=${capturedBytes}`, {
        method: "POST",
        body: bytes,
      });
      if (!response.ok) throw new Error(await response.text());
      capturedTokens += count;
      capturedBytes += bytes.byteLength;
      self.postMessage({
        type: "progress",
        completed: capturedTokens,
        total: request.tokenLimit,
      });
    }
    if (capturedTokens !== request.tokenLimit) {
      throw new Error(
        `corpus yielded ${capturedTokens} capture tokens, fewer than the requested ${request.tokenLimit}`,
      );
    }
    runtime.free();
    runtime = null;
    self.postMessage({
      type: "done",
      result: {
        tokens: capturedTokens,
        bytes: capturedBytes,
        activationSha256: bytesToHex(activationDigest.digest()),
        capturePlanSha256: bytesToHex(planDigest.digest()),
        modelIdentitySha256: request.modelIdentitySha256,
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
