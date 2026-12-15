import type {
  ActivationLayerRecord,
  ActivationSpoolDescriptor,
  ActivationSpoolIdentity,
} from "./activationSpool";
import type {
  FittingWorkerJob,
  FittingWorkerResult,
  FittingWorkerStage,
  GeometryRequest,
  GeometryResult,
  GroupMeansResult,
  SerializedMahalanobisWhitener,
} from "./workerContracts";

/**
 * drowse's `MANIFOLD_FIT_POLICY_VERSION`, stamped on every browser fit and required of a cached
 * one. 2: typed frames (write rows Mahalanobis-orthonormal, their dual read rows beside them).
 */
export const FIT_POLICY_VERSION = 2;

export interface ActivationCaptureSink {
  appendRows(layer: number, startRow: number, values: Float32Array): Promise<void>;
}

export interface BrowserActivationCaptureSource {
  capture(
    sink: ActivationCaptureSink,
    signal: AbortSignal,
    onProgress: (completedRows: number, totalRows: number) => void,
  ): Promise<void>;
}

export interface BrowserFittingCapturePlan {
  descriptor: ActivationSpoolDescriptor;
  groupOffsets: Uint32Array;
  retainCapture?: boolean;
}

export type BrowserCentroidTransform = (
  layer: number,
  centroids: BrowserFittingLayerCentroids,
) => BrowserFittingLayerCentroids;

/**
 * One fit through drowse-core's geometry stage: the request is `fitGeometry`'s (Python's
 * `_core.fit_geometry` dict without the arrays), the whiteners the core pack's neutral factors.
 * `transformCentroids` maps a layer's raw centroids into the fit's feature space (an SAE
 * reconstruction); `fitSigma` keeps the capture for a curved raw fit's σ-field.
 */
export interface BrowserGeometryFittingPlan extends BrowserFittingCapturePlan {
  request: GeometryRequest;
  whiteners: ReadonlyMap<number, SerializedMahalanobisWhitener>;
  transformCentroids?: BrowserCentroidTransform;
  fitSigma: boolean;
}

export interface BrowserFittingCoordinatorProgress {
  /** The dashboard's fit stages (drowse's `manifoldProgress`); `fitting` is the geometry job. */
  stage: "capturing" | "committing" | "pooling" | "fitting";
  layer: number | null;
  completed: number;
  total: number;
  workerStage?: FittingWorkerStage;
}

export interface BrowserFittingCentroids {
  identity: ActivationSpoolIdentity;
  layers: ReadonlyMap<number, BrowserFittingLayerCentroids>;
  captureRetained: boolean;
}

export interface BrowserFittingLayerCentroids {
  rows: number;
  columns: number;
  values: Float64Array;
}

export interface BrowserFittedGeometry {
  identity: ActivationSpoolIdentity;
  captureRetained: boolean;
  geometry: GeometryResult;
}

interface CaptureWriterPort {
  readonly progress: ActivationLayerRecord[];
  appendRows(layer: number, startRow: number, values: Float32Array): Promise<unknown>;
  checkpoint(layer: number): Promise<unknown>;
  sealLayer(layer: number): Promise<unknown>;
  commit(): Promise<unknown>;
  rollback(): Promise<void>;
}

export interface FittingCoordinatorSpoolPort {
  begin(descriptor: ActivationSpoolDescriptor): Promise<CaptureWriterPort>;
  removeCommitted(identity: ActivationSpoolIdentity): Promise<boolean>;
}

export interface FittingCoordinatorWorkerPort {
  readonly parallelism?: number;
  run(
    job: FittingWorkerJob,
    options?: {
      signal?: AbortSignal;
      onProgress?: (stage: FittingWorkerStage) => void;
      transferOwnership?: readonly ArrayBufferView[];
    },
  ): Promise<FittingWorkerResult>;
}

/**
 * The browser's share of a manifold fit: capture the activation rows into the spool, pool each
 * node's centroid, and hand drowse-core's geometry stage one job. The geometry itself (frames,
 * topology, surfaces, σ-field, origins) is the core's, as it is for Python.
 */
export class BrowserFittingCoordinator {
  constructor(
    private readonly spool: FittingCoordinatorSpoolPort,
    private readonly worker: FittingCoordinatorWorkerPort,
  ) {}

  async fitGeometry(
    plan: BrowserGeometryFittingPlan,
    source: BrowserActivationCaptureSource,
    options: {
      signal?: AbortSignal;
      onProgress?: (progress: BrowserFittingCoordinatorProgress) => void;
    } = {},
  ): Promise<BrowserFittedGeometry> {
    validateGeometryPlan(plan);
    const retainCapture = plan.retainCapture === true;
    const centroids = await this.captureNodeCentroids(
      { ...plan, retainCapture: plan.fitSigma || retainCapture },
      source,
      options,
    );
    let removeTransientCapture = centroids.captureRetained && !retainCapture;
    try {
      const signal = options.signal ?? new AbortController().signal;
      signal.throwIfAborted();
      const nodeCount = plan.groupOffsets.length - 1;
      const layers = [...centroids.layers].map(([layer, pooled]) => {
        const fitCentroids = plan.transformCentroids?.(layer, {
          rows: pooled.rows,
          columns: pooled.columns,
          values: pooled.values.slice(),
        }) ?? pooled;
        if (
          fitCentroids.rows !== pooled.rows || fitCentroids.columns !== pooled.columns ||
          !(fitCentroids.values instanceof Float64Array) ||
          fitCentroids.values.length !== pooled.values.length ||
          fitCentroids.values.some((value) => !Number.isFinite(value))
        ) {
          throw new Error(`Browser centroid transform returned invalid layer ${layer}`);
        }
        return {
          layer,
          whitener: cloneWhitener(plan.whiteners.get(layer)!),
          centroids: fitCentroids.values.slice(),
        };
      });
      const offsets = plan.groupOffsets.slice();
      const result = await this.worker.run({
        operation: "geometry",
        request: structuredClone(plan.request),
        nodeCount,
        layers,
        sigma: plan.fitSigma ? { identity: identity(centroids.identity), offsets } : null,
      }, {
        signal,
        transferOwnership: [
          // The offsets travel only with a σ-field fit: a transfer outside the job is refused.
          ...(plan.fitSigma ? [offsets] : []),
          ...layers.flatMap((entry) => [entry.centroids, ...whitenerTransferViews(entry.whitener)]),
        ],
        onProgress: (workerStage) => options.onProgress?.({
          stage: "fitting",
          layer: null,
          completed: 0,
          total: 1,
          workerStage,
        }),
      });
      const geometry = requireGeometry(result, plan.request, nodeCount);
      options.onProgress?.({ stage: "fitting", layer: null, completed: 1, total: 1 });
      signal.throwIfAborted();
      if (removeTransientCapture) {
        await this.spool.removeCommitted(centroids.identity);
        removeTransientCapture = false;
      }
      return {
        identity: centroids.identity,
        captureRetained: retainCapture,
        geometry,
      };
    } catch (error) {
      if (removeTransientCapture) {
        await this.spool.removeCommitted(centroids.identity).catch(() => undefined);
      }
      throw error;
    }
  }

  async captureNodeCentroids(
    plan: BrowserFittingCapturePlan,
    source: BrowserActivationCaptureSource,
    options: {
      signal?: AbortSignal;
      onProgress?: (progress: BrowserFittingCoordinatorProgress) => void;
    } = {},
  ): Promise<BrowserFittingCentroids> {
    validatePlan(plan);
    const signal = options.signal ?? new AbortController().signal;
    signal.throwIfAborted();
    const descriptor = cloneDescriptor(plan.descriptor);
    const offsets = plan.groupOffsets.slice();
    let writer: CaptureWriterPort | null = await this.spool.begin(descriptor);
    let committed = false;
    try {
      await source.capture({
        appendRows: async (layer, startRow, values) => {
          signal.throwIfAborted();
          await writer!.appendRows(layer, startRow, values);
        },
      }, signal, (completed, total) => {
        options.onProgress?.({
          stage: "capturing",
          layer: null,
          completed,
          total,
        });
      });
      signal.throwIfAborted();
      for (const layer of descriptor.layers) {
        const progress = writer.progress.find((entry) => entry.layer === layer.layer);
        if (!progress || progress.writtenRows !== layer.rows) {
          throw new Error(
            `Activation capture layer ${layer.layer} wrote ${progress?.writtenRows ?? 0} of ${layer.rows} rows`,
          );
        }
        options.onProgress?.({
          stage: "committing",
          layer: layer.layer,
          completed: progress.writtenRows,
          total: layer.rows,
        });
        await writer.checkpoint(layer.layer);
        await writer.sealLayer(layer.layer);
      }
      await writer.commit();
      committed = true;
      writer = null;

      const layers = new Map<number, BrowserFittingLayerCentroids>();
      for (let index = 0; index < descriptor.layers.length; index += 1) {
        signal.throwIfAborted();
        const layer = descriptor.layers[index];
        const result = await this.worker.run({
          operation: "group_means",
          source: {
            kind: "activation_spool",
            identity: descriptor,
            layer: layer.layer,
          },
          offsets,
        }, {
          signal,
          onProgress: (workerStage) => options.onProgress?.({
            stage: "pooling",
            layer: layer.layer,
            completed: index,
            total: descriptor.layers.length,
            workerStage,
          }),
        });
        const pooled = requireGroupMeans(result, offsets.length - 1, layer.width);
        layers.set(layer.layer, {
          rows: pooled.rows,
          columns: pooled.columns,
          values: pooled.values.slice(),
        });
        options.onProgress?.({
          stage: "pooling",
          layer: layer.layer,
          completed: index + 1,
          total: descriptor.layers.length,
        });
      }
      signal.throwIfAborted();
      if (plan.retainCapture !== true) {
        await this.spool.removeCommitted(descriptor);
        committed = false;
      }
      return {
        identity: Object.freeze(identity(descriptor)),
        layers,
        captureRetained: plan.retainCapture === true,
      };
    } catch (error) {
      if (writer !== null) await writer.rollback().catch(() => undefined);
      else if (committed) await this.spool.removeCommitted(descriptor).catch(() => undefined);
      throw error;
    }
  }
}

function requireGroupMeans(
  result: FittingWorkerResult,
  rows: number,
  columns: number,
): GroupMeansResult {
  if (
    result.operation !== "group_means" || result.rows !== rows ||
    result.columns !== columns || result.values.length !== rows * columns
  ) {
    throw new Error("The browser fitting worker returned an invalid group-means result");
  }
  return result;
}

function requireGeometry(
  result: FittingWorkerResult,
  request: GeometryRequest,
  nodeCount: number,
): GeometryResult {
  if (
    result.operation !== "geometry" || result.name !== request.name ||
    result.nodeLabels.length !== nodeCount ||
    result.nodeLabels.some((label, index) => label !== request.node_labels[index])
  ) {
    throw new Error("The browser fitting worker returned an invalid geometry result");
  }
  return result;
}

function validatePlan(plan: BrowserFittingCapturePlan): void {
  if (!(plan.groupOffsets instanceof Uint32Array) || plan.groupOffsets.length < 2) {
    throw new TypeError("Browser fitting group offsets must contain at least one group");
  }
  if (plan.groupOffsets[0] !== 0) {
    throw new TypeError("Browser fitting group offsets must start at zero");
  }
  for (let index = 1; index < plan.groupOffsets.length; index += 1) {
    if (plan.groupOffsets[index] <= plan.groupOffsets[index - 1]) {
      throw new TypeError("Browser fitting group offsets must be strictly increasing");
    }
  }
  if (plan.descriptor.layers.length === 0) {
    throw new TypeError("Browser fitting capture needs at least one layer");
  }
  const expectedRows = plan.groupOffsets[plan.groupOffsets.length - 1];
  for (const layer of plan.descriptor.layers) {
    if (layer.rows !== expectedRows) {
      throw new TypeError(
        `Browser fitting layer ${layer.layer} row count does not match the group offsets`,
      );
    }
  }
}

function validateGeometryPlan(plan: BrowserGeometryFittingPlan): void {
  validatePlan(plan);
  const nodeCount = plan.groupOffsets.length - 1;
  if (
    !plan.request || typeof plan.request.name !== "string" ||
    !Array.isArray(plan.request.node_labels) || plan.request.node_labels.length !== nodeCount
  ) {
    throw new TypeError("Browser geometry fitting needs one node label per capture group");
  }
  for (const layer of plan.descriptor.layers) {
    const whitener = plan.whiteners.get(layer.layer);
    if (!whitener) {
      throw new TypeError(`Browser geometry fitting is missing a whitener for layer ${layer.layer}`);
    }
    validateWhitener(whitener, layer.width, layer.layer);
  }
}

function validateWhitener(
  whitener: SerializedMahalanobisWhitener,
  columns: number,
  layer: number,
): void {
  if (whitener.columns !== columns || !Number.isSafeInteger(whitener.rank) || whitener.rank < 0 ||
    !Number.isFinite(whitener.ridge) || whitener.ridge <= 0 ||
    whitener.mean.length !== columns || whitener.basis.length !== whitener.rank * columns ||
    whitener.eigenvalues.length !== whitener.rank ||
    whitener.inverseScales.length !== whitener.rank
  ) {
    throw new TypeError(`Browser geometry fitting whitener for layer ${layer} is invalid`);
  }
  for (const values of [
    whitener.mean,
    whitener.basis,
    whitener.eigenvalues,
    whitener.inverseScales,
  ]) {
    if (!(values instanceof Float64Array) || values.some((value) => !Number.isFinite(value))) {
      throw new TypeError(`Browser geometry fitting whitener for layer ${layer} is invalid`);
    }
  }
}

function cloneWhitener(
  whitener: SerializedMahalanobisWhitener,
): SerializedMahalanobisWhitener {
  return {
    columns: whitener.columns,
    rank: whitener.rank,
    ridge: whitener.ridge,
    mean: whitener.mean.slice(),
    basis: whitener.basis.slice(),
    eigenvalues: whitener.eigenvalues.slice(),
    inverseScales: whitener.inverseScales.slice(),
  };
}

function whitenerTransferViews(
  whitener: SerializedMahalanobisWhitener,
): ArrayBufferView[] {
  return [
    whitener.mean,
    whitener.basis,
    whitener.eigenvalues,
    whitener.inverseScales,
  ];
}

function cloneDescriptor(descriptor: ActivationSpoolDescriptor): ActivationSpoolDescriptor {
  return {
    ...identity(descriptor),
    layers: descriptor.layers.map((layer) => ({ ...layer })),
  };
}

function identity(value: ActivationSpoolIdentity): ActivationSpoolIdentity {
  return {
    runtimeIdentitySha256: value.runtimeIdentitySha256,
    contextBindingSha256: value.contextBindingSha256,
    captureSha256: value.captureSha256,
  };
}
