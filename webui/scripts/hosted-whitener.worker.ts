import {
  decodeNeutralRows,
  fitNeutralWhitener,
  type FittedNeutralWhitener,
} from "../src/hosted/fitting/neutralWhitener";
import {
  browserFittedFlatDiscoverPack,
  type BrowserFittedFlatDiscoverPackInput,
} from "../src/hosted/artifacts/fittedAuthoring";
import { BrowserActivationSpool } from "../src/hosted/fitting/activationSpool";
import {
  BrowserFittingCoordinator,
  FIT_POLICY_VERSION,
  type BrowserFittingCoordinatorProgress,
} from "../src/hosted/fitting/coordinator";
import { monopolarFoundation } from "../src/hosted/fitting/monopolar";
import { BrowserFittingWorkerClient } from "../src/hosted/fitting/fittingWorkerClient";
import type { SerializedMahalanobisWhitener } from "../src/hosted/fitting/workerContracts";
import {
  contextBindingSha256,
  runtimeIdentitySha256,
} from "../src/lib/runtime/catalog";
import type { BlockSpec } from "../src/hosted/runtime/structuredHookProfile";
import type { ModelVariant, RuntimeIdentity } from "@stdlogits/drowse/webui/lib/runtime/contracts";
import {
  DrowseWebLlmRuntime,
  type DrowseCaptureRow,
  type DrowseWebLlmModule,
} from "../src/hosted/runtime/webLlmEngine";
import {
  prepareWebLlmActivationCaptureRows,
  WebLlmActivationCaptureSource,
} from "../src/hosted/runtime/webLlmActivationCapture";
import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";

interface ArtifactEntry {
  path: string;
  role: string;
  bytes: number;
  sha256: string;
}

interface BuildRequest {
  type: "run";
  modelId: string;
  modelType: "chat" | "base";
  artifacts: ArtifactEntry[];
  baselinePrompts: string[];
  contexts: number[];
  /** The neutral statements, captured when there are no native neutral rows. */
  rows: DrowseCaptureRow[];
  /** The builder serves `build_hosted_packs.py`'s neutral rows at `/neutral-rows`. */
  nativeNeutralRows: boolean;
  runtimeIdentity: RuntimeIdentity;
  quantization: "q4f16_1" | "q4f32_1" | "q0f32";
  requiredFeatures: GPUFeatureName[];
  structuredHookProfile: ModelVariant["structuredHookProfile"];
  /** The runtime lock's block spec (standard-v5) and unit refusal (standard-v5-residual). */
  blockSpec: BlockSpec | null;
  unitRefusal: string | null;
  prefillChunkSize: number;
  thinkingProfile: ModelVariant["thinkingProfile"];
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
  let runtime: DrowseWebLlmRuntime | null = null;
  try {
    const webLlmUrl = "/webllm.js";
    const fittingUrl = "/fitting.js";
    const webllm = await import(/* @vite-ignore */ webLlmUrl) as unknown as DrowseWebLlmModule;
    const fitting = await import(/* @vite-ignore */ fittingUrl);
    runtime = new DrowseWebLlmRuntime(webllm);
    await fitting.default({ module_or_path: "/fitting.wasm" });
    const root = await navigator.storage.getDirectory();
    const directory = await root.getDirectoryHandle("drowse-whitener-build", { create: true });
    const artifacts = [];
    const revision = "a".repeat(40);
    let stagedBytes = 0;
    for (const entry of event.data.artifacts) {
      try {
        const response = await fetch(
          `/model?path=${encodeURIComponent(entry.path)}`,
          { cache: "no-store" },
        );
        if (!response.ok) throw new Error(`artifact fetch failed for ${entry.path}`);
        const handle = await directory.getFileHandle(entry.path, { create: true });
        const writable = await handle.createWritable();
        await writable.write(await response.blob());
        await writable.close();
        stagedBytes += entry.bytes;
        artifacts.push({
          manifest: {
            ...entry,
            revision,
            url: `https://huggingface.co/drowse/local/resolve/${revision}/${entry.path}`,
          },
          file: await handle.getFile(),
        });
      } catch (error) {
        const estimate = await navigator.storage.estimate();
        throw new Error(
          `Could not stage ${entry.path} after ${stagedBytes} bytes ` +
          `(usage ${estimate.usage ?? "unknown"}, quota ${estimate.quota ?? "unknown"}): ` +
          `${error instanceof Error ? error.message : String(error)}`,
          { cause: error },
        );
      }
    }
    const identitySha256 = runtimeIdentitySha256(event.data.runtimeIdentity);
    const contexts = event.data.contexts.map((contextTokens) => ({
      contextTokens,
      bindingSha256: contextBindingSha256(identitySha256, contextTokens),
    }));
    const columns = event.data.runtimeIdentity.hiddenSize;
    const layerMap = event.data.runtimeIdentity.layerMap;
    let nativeWhitener: FittedNeutralWhitener | null = null;
    if (event.data.nativeNeutralRows) {
      const response = await fetch("/neutral-rows", { cache: "no-store" });
      if (!response.ok) throw new Error("the native neutral rows could not be fetched");
      const native = decodeNeutralRows(new Uint8Array(await response.arrayBuffer()), layerMap, columns);
      nativeWhitener = fitNeutralWhitener(fitting, native.matrices, native.rows, columns, layerMap);
    }
    const fittedContexts = [];
    for (const context of contexts) {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error("no WebGPU adapter was returned");
      await runtime.load({
        model: { id: event.data.modelId, modelType: event.data.modelType },
        variant: {
          id: `${event.data.modelId}-${event.data.quantization}`,
          structuredHookProfile: event.data.structuredHookProfile,
          thinkingProfile: event.data.thinkingProfile,
          runtimeIdentity: event.data.runtimeIdentity,
          runtimeIdentitySha256: identitySha256,
          contextProfiles: contexts,
          requirements: {
            features: event.data.requiredFeatures,
            limits: {
              maxStorageBufferBindingSize: 134217728,
              maxComputeWorkgroupSizeX: 256,
              maxComputeInvocationsPerWorkgroup: 256,
            },
          },
        },
        contextTokens: context.contextTokens,
        blockSpec: event.data.blockSpec,
        unitRefusal: event.data.unitRefusal,
        prefillChunkSize: event.data.prefillChunkSize,
        adapter,
        artifacts,
        signal: new AbortController().signal,
        onDeviceLost() {},
      } as never);
      // The whitener's rows: the native neutral pass's (the units pack's write norms are measured
      // with drowse's whitener over the same rows), or, for a model drowse has no neutral pass
      // for, the same statements captured here.
      let fitted = nativeWhitener;
      if (fitted === null) {
        const captured = await captureNeutralRows(runtime, event.data.rows, layerMap, columns);
        fitted = fitNeutralWhitener(fitting, captured.matrices, captured.rows, columns, layerMap);
      }
      const whiteners = fitted.whiteners;
      const ridgePerLayer = fitted.ridgePerLayer;
      const tensorBytes = fitted.tensorBytes;
      const tensorPayload = tensorBytes as Uint8Array<ArrayBuffer>;
      const tensorsSha256 = [...new Uint8Array(
        await crypto.subtle.digest("SHA-256", tensorPayload),
      )].map((byte) => byte.toString(16).padStart(2, "0")).join("");
      const response = await fetch(`/output?context=${context.contextTokens}`, { method: "POST", body: tensorPayload });
      if (!response.ok) throw new Error("failed to return the fitted neutral whitener");
      const manifoldSha256: string[] = [];
      for (const [index, manifold] of event.data.manifolds.entries()) {
        manifoldSha256.push(await fitCoreManifold(
          runtime,
          manifold,
          index,
          event.data.runtimeIdentity,
          identitySha256,
          context.bindingSha256,
          context.contextTokens,
          whiteners,
          event.data.baselinePrompts,
          event.data.artifactProducer,
        ));
      }
      await runtime.unload();
      fittedContexts.push({ ...context, ridgePerLayer, tensorsSha256, manifoldSha256 });
    }
    runtime = null;
    self.postMessage({
      type: "done",
      result: {
        runtimeIdentitySha256: identitySha256,
        contexts: fittedContexts,
      },
    });
  } catch (error) {
    try { await runtime?.unload(); } catch {}
    self.postMessage({
      type: "error",
      message: error instanceof Error ? error.stack ?? error.message : String(error),
    });
  }
};

async function fitCoreManifold(
  runtime: DrowseWebLlmRuntime,
  manifold: BuildRequest["manifolds"][number],
  manifoldIndex: number,
  runtimeIdentity: RuntimeIdentity,
  identitySha256: string,
  contextBindingSha256: string,
  contextTokens: number,
  whiteners: ReadonlyMap<number, SerializedMahalanobisWhitener>,
  baselinePrompts: string[],
  artifactProducer: BuildRequest["artifactProducer"],
): Promise<string> {
  const rows: DrowseCaptureRow[] = [];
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
  const rendered = await prepareWebLlmActivationCaptureRows(runtime, rows, groupOffsets);
  const captureSha256 = digest({
    captureRenderSha256: rendered.captureRenderSha256,
    captureVersion: 3,
    contextBindingSha256,
    runtimeIdentitySha256: identitySha256,
  });
  const descriptor = {
    runtimeIdentitySha256: identitySha256,
    contextBindingSha256,
    captureSha256,
    layers: runtimeIdentity.layerMap.map((layer) => ({
      layer,
      rows: rows.length,
      width: runtimeIdentity.hiddenSize,
      expectedBytes: rows.length * runtimeIdentity.hiddenSize * 4,
    })),
  };
  const source = new WebLlmActivationCaptureSource(runtime, {
    descriptor,
    rows,
    preparedRows: rendered.preparedRows,
    layerMap: runtimeIdentity.layerMap,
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
        stage: progress.stage,
        layer: progress.layer,
        completed: progress.completed,
        total: progress.total,
      });
    },
  };
  // drowse fits a one-node concept (6.0's deceptive, refusing, manipulative) against the
  // neutral baseline (`_fit_monopolar`), not through the affine Fisher fit, which needs two
  // nodes; the in-app fit takes the same branch.
  const foundation = await (manifold.nodes.length === 1
    ? coordinator.captureNodeCentroids({ descriptor, groupOffsets }, source, progress)
      .then((centroids) => monopolarFoundation(centroids, whiteners))
    : coordinator.captureTopologyFoundation({
      descriptor,
      groupOffsets,
      whiteners,
      fitMode: "pca",
      maxComponents: Math.min(64, runtimeIdentity.hiddenSize),
      maxDimensions: Number(manifold.hyperparams.max_dim ?? 1),
      varianceThreshold: Number(manifold.hyperparams.var_threshold ?? 0.7),
      persistenceFraction: 0.5,
    }, source, progress)
  ).finally(() => fittingWorker.dispose());
  if (foundation.finalAffineLayers === null || foundation.anchoredNodeCoordinates === null) {
    throw new Error("core PCA fitting returned incomplete geometry");
  }
  const packInput: BrowserFittedFlatDiscoverPackInput = {
    manifold,
    closure: {
      source: manifold.source,
      tags: manifold.tags,
      template: null,
    },
    modelId: runtimeIdentity.sourceModel,
    producerVersion: artifactProducer.producerVersion,
    drowseVersion: artifactProducer.drowseVersion,
    identity: {
      runtimeIdentitySha256: identitySha256,
      contextBindingSha256,
      modelSourceFingerprint: null,
      captureSha256,
      captureVersion: 3,
      captureRenderSha256: rendered.captureRenderSha256,
      baselinePromptsSha256: digest(baselinePrompts),
      fitPolicyVersion: FIT_POLICY_VERSION,
    },
    topology: foundation.topology,
    consensusGram: foundation.consensusGram,
    nodeCoordinates: foundation.anchoredNodeCoordinates,
    evaluatedLayers: foundation.layers,
    layers: foundation.finalAffineLayers,
  };
  const archive = await browserFittedFlatDiscoverPack(packInput);
  const bytes = new Uint8Array(await archive.arrayBuffer());
  const archiveSha256 = bytesToHex(sha256(bytes));
  const response = await fetch(
    `/manifold-output?context=${contextTokens}&manifold=${manifoldIndex}`,
    { method: "POST", body: bytes },
  );
  if (!response.ok) throw new Error("failed to return the fitted core manifold");
  return archiveSha256;
}

async function captureNeutralRows(
  runtime: DrowseWebLlmRuntime,
  captureRows: DrowseCaptureRow[],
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
