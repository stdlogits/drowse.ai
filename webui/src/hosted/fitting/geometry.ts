// The fitting worker's geometry job: drowse-core's geometry stage, as `drowse._core.fit_geometry`
// runs it for Python. The row source is the host's, so the worker streams the spool and the script
// tests stream memory through the same code.

import type { Manifold as CoreManifold, Whitener as CoreWhitener } from "@stdlogits/drowse/core";
import type { DrowseCore } from "../runtime/drowseCore";
import type {
  FittingWorkerJob,
  GeometryProvenance,
  GeometryResult,
} from "./workerContracts";

export type GeometryJob = Extract<FittingWorkerJob, { operation: "geometry" }>;

/** A retained capture's rows: every row of each layer, in order, in the source's own chunks. */
export interface GeometryRowSource {
  stream(
    layers: readonly number[],
    sink: (layer: number, values: Float32Array, startRow: number, rows: number) => void,
  ): Promise<void>;
}

/** A job whose arrays do not fit its own shapes. */
export class GeometryInputError extends Error {}

/**
 * Fit one manifold: the whitener from the core pack's low-rank factors, the centroids and neutral
 * means as the fit's inputs, and for a curved raw fit (`job.sigma`) the σ-field from the retained
 * capture, streamed through the core's covariance accumulator layer by layer.
 */
export async function runGeometryJob(
  core: DrowseCore,
  job: GeometryJob,
  rows: GeometryRowSource | null,
  onCompute: () => void = () => {},
): Promise<GeometryResult> {
  if (!Number.isSafeInteger(job.nodeCount) || job.nodeCount <= 0 || job.layers.length === 0) {
    throw new GeometryInputError("Geometry fitting requires node centroids for at least one layer");
  }
  const factors = new core.WhitenerFactors();
  const inputs = new core.FitInputs();
  let inputsOwned = true;
  let whitener: CoreWhitener | null = null;
  let manifold: CoreManifold | null = null;
  try {
    for (const entry of job.layers) {
      const columns = entry.whitener.columns;
      if (
        !(entry.centroids instanceof Float64Array) ||
        entry.centroids.length !== job.nodeCount * columns
      ) {
        throw new GeometryInputError(
          `Geometry layer ${entry.layer} centroids do not match ${job.nodeCount} × ${columns}`,
        );
      }
      const mean = Float32Array.from(entry.whitener.mean);
      factors.addLayer(
        entry.layer,
        mean,
        entry.whitener.basis,
        entry.whitener.eigenvalues,
        entry.whitener.ridge,
      );
      inputs.setStack(entry.layer, Float32Array.from(entry.centroids), job.nodeCount);
      inputs.setLayerMean(entry.layer, mean);
    }
    whitener = factors.finish();
    onCompute();
    // fitGeometry takes the inputs; their arrays go with them.
    inputsOwned = false;
    manifold = core.fitGeometry(job.request, inputs, whitener);
    const pending = manifold.sigmaLayers();
    if (job.sigma !== null && pending.length > 0) {
      if (rows === null) throw new GeometryInputError("A σ-field fit needs the retained capture");
      await fitSigmaField(manifold, [...pending], job.sigma.offsets, rows);
    }
    return serializeManifold(manifold);
  } finally {
    manifold?.free();
    whitener?.free();
    if (inputsOwned) inputs.free();
    factors.free();
  }
}

async function fitSigmaField(
  manifold: CoreManifold,
  layers: number[],
  offsets: Uint32Array,
  rows: GeometryRowSource,
): Promise<void> {
  const nodeSizes = Uint32Array.from(
    { length: offsets.length - 1 },
    (_, node) => offsets[node + 1] - offsets[node],
  );
  const accumulators = new Map(
    layers.map((layer) => [layer, manifold.covarianceAccumulator(layer, nodeSizes)]),
  );
  try {
    await rows.stream(layers, (layer, values, startRow, count) => {
      accumulators.get(layer)!.append(values, startRow, count);
    });
    const covariances = new Map<number, Float64Array>();
    for (const [layer, accumulator] of accumulators) covariances.set(layer, accumulator.finalize());
    manifold.fitSigmaField(covariances);
  } finally {
    for (const accumulator of accumulators.values()) accumulator.free();
  }
}

function serializeManifold(manifold: CoreManifold): GeometryResult {
  return {
    operation: "geometry",
    name: manifold.name,
    featureSpace: manifold.featureSpace,
    nodeLabels: manifold.nodeLabels,
    domain: manifold.domain as Record<string, unknown>,
    coordDim: manifold.coordDim,
    nodeCoords: manifold.nodeCoords(),
    layers: [...manifold.layers()].map((layer) => {
      const share = manifold.share(layer);
      if (share === undefined) throw new Error(`drowse-core reported no share for layer ${layer}`);
      return { ...manifold.layer(layer), layer, share, origin: manifold.origin(layer) ?? null };
    }),
    provenance: manifold.provenance as GeometryProvenance,
  };
}
