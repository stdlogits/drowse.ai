import {
  decodeNeutralRows,
  fitNeutralWhitener,
  type FittedNeutralWhitener,
} from "../src/hosted/fitting/neutralWhitener";
import {
  browserFittedPack,
  type BrowserFittedPackInput,
} from "../src/hosted/artifacts/fittedAuthoring";
import { BrowserActivationSpool } from "../src/hosted/fitting/activationSpool";
import {
  BrowserFittingCoordinator,
  FIT_POLICY_VERSION,
  type BrowserFittingCoordinatorProgress,
} from "../src/hosted/fitting/coordinator";
import { BrowserFittingWorkerClient } from "../src/hosted/fitting/fittingWorkerClient";
import { loadDrowseCore } from "../src/hosted/runtime/drowseCore";
import type { SerializedMahalanobisWhitener } from "../src/hosted/fitting/workerContracts";
import type { GeometryResult } from "../src/hosted/fitting/workerContracts";
import { contextBindingSha256 } from "../src/lib/runtime/catalog";
import type { MelatoninRuntime } from "../src/hosted/runtime/melatonin/melatoninRuntime";
import type { CaptureRow } from "../src/hosted/runtime/generationPlan";
import {
  prepareActivationCaptureRows,
  ActivationCaptureSource,
} from "../src/hosted/runtime/activationCapture";
import { loadBuilderRuntime, type BuilderModel } from "./melatonin-builder-runtime";
import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";

interface BuildRequest {
  type: "run";
  model: BuilderModel;
  /** The source repository the archives name as their model (`ModelIdentity.sourceModel`). */
  sourceModel: string;
  /** What every output binds: the lock model's identity digest (`modelIdentitySha256`). */
  modelIdentitySha256: string;
  baselinePrompts: string[];
  contexts: number[];
  /** The neutral statements, captured when there are no native neutral rows. */
  rows: CaptureRow[];
  /** The builder serves `build_hosted_packs.py`'s neutral rows at `/neutral-rows`. */
  nativeNeutralRows: boolean;
  artifactProducer: {
    drowseVersion: string;
    producerVersion: string;
  };
  /** The core concepts (drowse 6.0's default roster and the hosted starter), fitted in order. */
  manifolds: Array<{
    namespace: string;
    name: string;
    description: string;
    fitMode: "pca";
    hyperparams: Record<string, number>;
    source: { uri: string; repository: string | null; revision: string | null };
    tags: string[];
    nodes: Array<{
      label: string;
      role: string | null;
      kind: string | null;
      statements: string[];
    }>;
  }>;
}

self.onmessage = async (event: MessageEvent<BuildRequest>) => {
  // Only the page that started this worker posts to it.
  if (event.origin && event.origin !== self.location.origin) return;
  if (event.data?.type !== "run") return;
  let runtime: MelatoninRuntime | null = null;
  try {
    const request = event.data;
    const fitting = await loadDrowseCore();
    const identitySha256 = request.modelIdentitySha256;
    const contexts = request.contexts.map((contextTokens) => ({
      contextTokens,
      bindingSha256: contextBindingSha256(identitySha256, contextTokens),
    }));
    const columns = request.model.hiddenSize;
    const layerMap = request.model.layerMap;
    // Residuals do not depend on the session's length, so one load in the largest context
    // captures every context's rows: the contexts share the whitener and each concept's fit, and
    // differ only in the context binding their sidecars and archives carry.
    runtime = await loadBuilderRuntime(request.model, Math.max(...request.contexts));
    let fitted: FittedNeutralWhitener;
    if (request.nativeNeutralRows) {
      // The whitener's rows: the native neutral pass's (the units pack's write norms are measured
      // with drowse's whitener over the same rows).
      const response = await fetch("/neutral-rows", { cache: "no-store" });
      if (!response.ok) throw new Error("the native neutral rows could not be fetched");
      const native = decodeNeutralRows(new Uint8Array(await response.arrayBuffer()), layerMap, columns);
      fitted = fitNeutralWhitener(fitting, native.matrices, native.rows, columns, layerMap);
    } else {
      // A model drowse has no neutral pass for: the same statements captured here.
      const captured = await captureNeutralRows(runtime, request.rows, layerMap, columns);
      fitted = fitNeutralWhitener(fitting, captured.matrices, captured.rows, columns, layerMap);
    }
    const tensorPayload = fitted.tensorBytes as Uint8Array<ArrayBuffer>;
    const tensorsSha256 = bytesToHex(sha256(tensorPayload));
    const concepts = [];
    for (const [index, manifold] of request.manifolds.entries()) {
      concepts.push(await fitCoreManifold(runtime, request, manifold, index, contexts[0], fitted.whiteners));
    }
    runtime.free();
    runtime = null;
    const fittedContexts = [];
    for (const context of contexts) {
      const response = await fetch(`/output?context=${context.contextTokens}`, { method: "POST", body: tensorPayload });
      if (!response.ok) throw new Error("failed to return the fitted neutral whitener");
      const manifoldSha256: string[] = [];
      for (const [index, concept] of concepts.entries()) {
        manifoldSha256.push(await authorCoreManifold(request, concept, index, context));
      }
      fittedContexts.push({ ...context, ridgePerLayer: fitted.ridgePerLayer, tensorsSha256, manifoldSha256 });
    }
    self.postMessage({
      type: "done",
      result: {
        modelIdentitySha256: identitySha256,
        contexts: fittedContexts,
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

interface FittedConcept {
  manifold: BuildRequest["manifolds"][number];
  captureRenderSha256: string;
  geometry: GeometryResult;
}

/** One core concept's capture and fit. The fit is the context's (its spool binds the first
 *  context); the geometry is the same in every context. */
async function fitCoreManifold(
  runtime: MelatoninRuntime,
  request: BuildRequest,
  manifold: BuildRequest["manifolds"][number],
  manifoldIndex: number,
  context: { contextTokens: number; bindingSha256: string },
  whiteners: ReadonlyMap<number, SerializedMahalanobisWhitener>,
): Promise<FittedConcept> {
  const { baselinePrompts, model } = request;
  const rows: CaptureRow[] = [];
  const groupOffsets = new Uint32Array(manifold.nodes.length + 1);
  for (let nodeIndex = 0; nodeIndex < manifold.nodes.length; nodeIndex += 1) {
    const node = manifold.nodes[nodeIndex];
    for (let row = 0; row < node.statements.length; row += 1) {
      rows.push({
        system: "Answer in one short paragraph.",
        messages: [
          { role: "user", content: baselinePrompts[row % baselinePrompts.length] },
          {
            role: "assistant",
            content: node.statements[row],
            ...(node.role === null ? {} : { roleName: node.role }),
          },
        ],
      });
    }
    groupOffsets[nodeIndex + 1] = rows.length;
  }
  const rendered = await prepareActivationCaptureRows(runtime, rows, groupOffsets);
  const descriptor = {
    runtimeIdentitySha256: request.modelIdentitySha256,
    contextBindingSha256: context.bindingSha256,
    captureSha256: captureSha256(request, rendered.captureRenderSha256, context.bindingSha256),
    layers: model.layerMap.map((layer) => ({
      layer,
      rows: rows.length,
      width: model.hiddenSize,
      expectedBytes: rows.length * model.hiddenSize * 4,
    })),
  };
  const source = new ActivationCaptureSource(runtime, {
    descriptor,
    rows,
    preparedRows: rendered.preparedRows,
    layerMap: model.layerMap,
  });
  const fittingWorker = new BrowserFittingWorkerClient({ requestTimeoutMs: 30 * 60_000 });
  const coordinator = new BrowserFittingCoordinator(
    new BrowserActivationSpool(),
    fittingWorker,
  );
  const progress = {
    onProgress(progress: BrowserFittingCoordinatorProgress) {
      self.postMessage({
        type: "manifold-progress",
        manifold: manifoldIndex,
        stage: progress.stage,
        layer: progress.layer,
        completed: progress.completed,
        total: progress.total,
      });
    },
  };
  // drowse-core folds a one-node concept (6.0's deceptive, refusing, manipulative) against the
  // neutral baseline (`_fit_monopolar`) and fits the rest as flat pca layouts, as the in-app fit does.
  const fitted = await coordinator.fitGeometry({
    descriptor,
    groupOffsets,
    whiteners,
    request: {
      name: manifold.name,
      mode: "pca",
      node_labels: manifold.nodes.map((node) => node.label),
      node_roles: manifold.nodes.map((node) => node.role),
      node_kinds: manifold.nodes.map((node) => node.kind),
      max_dim: Number(manifold.hyperparams.max_dim ?? 1),
      var_threshold: Number(manifold.hyperparams.var_threshold ?? 0.7),
    },
    fitSigma: false,
  }, source, progress).finally(() => fittingWorker.dispose());
  return { manifold, captureRenderSha256: rendered.captureRenderSha256, geometry: fitted.geometry };
}

/** A fitted core concept's archive in one context, returned to the builder; its digest. */
async function authorCoreManifold(
  request: BuildRequest,
  concept: FittedConcept,
  manifoldIndex: number,
  context: { contextTokens: number; bindingSha256: string },
): Promise<string> {
  const { manifold } = concept;
  const packInput: BrowserFittedPackInput = {
    manifold,
    closure: {
      source: manifold.source,
      tags: manifold.tags,
      template: null,
    },
    modelId: request.sourceModel,
    producerVersion: request.artifactProducer.producerVersion,
    drowseVersion: request.artifactProducer.drowseVersion,
    identity: {
      runtimeIdentitySha256: request.modelIdentitySha256,
      contextBindingSha256: context.bindingSha256,
      modelSourceFingerprint: null,
      captureSha256: captureSha256(request, concept.captureRenderSha256, context.bindingSha256),
      captureVersion: 3,
      captureRenderSha256: concept.captureRenderSha256,
      baselinePromptsSha256: digest(request.baselinePrompts),
      fitPolicyVersion: FIT_POLICY_VERSION,
    },
    geometry: concept.geometry,
  };
  const archive = await browserFittedPack(packInput);
  const bytes = new Uint8Array(await archive.arrayBuffer());
  const archiveSha256 = bytesToHex(sha256(bytes));
  const response = await fetch(
    `/manifold-output?context=${context.contextTokens}&manifold=${manifoldIndex}`,
    { method: "POST", body: bytes },
  );
  if (!response.ok) throw new Error("failed to return the fitted core manifold");
  return archiveSha256;
}

function captureSha256(request: BuildRequest, captureRenderSha256: string, contextBindingSha256: string): string {
  return digest({
    captureRenderSha256,
    captureVersion: 3,
    contextBindingSha256,
    runtimeIdentitySha256: request.modelIdentitySha256,
  });
}

async function captureNeutralRows(
  runtime: MelatoninRuntime,
  captureRows: CaptureRow[],
  layerMap: readonly number[],
  columns: number,
): Promise<{ rows: number; matrices: Float64Array[] }> {
  const prepared = await runtime.prepareCaptureRows(captureRows);
  if (prepared.length !== captureRows.length) {
    throw new Error("capture renderer returned the wrong neutral row count");
  }
  const rows = captureRows.length;
  const matrices = layerMap.map(() => new Float64Array(rows * columns));
  for (let row = 0; row < prepared.length; row += 1) {
    const capture = await runtime.capturePreparedRow(prepared[row]);
    if (
      capture.layerCount !== layerMap.length || capture.hiddenSize !== columns ||
      capture.values.length !== layerMap.length * columns
    ) throw new Error("runtime returned an incompatible neutral activation row");
    for (let slot = 0; slot < layerMap.length; slot += 1) {
      const start = slot * columns;
      matrices[slot].set(capture.values.subarray(start, start + columns), row * columns);
    }
    self.postMessage({ type: "progress", completed: row + 1, total: rows });
  }
  return { rows, matrices };
}

function digest(value: unknown): string {
  return bytesToHex(sha256(new TextEncoder().encode(JSON.stringify(value))));
}
