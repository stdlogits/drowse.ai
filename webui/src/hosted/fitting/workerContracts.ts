import type { GeometryRequest, ManifoldLayer } from "@stdlogits/drowse/core";
import type { ActivationSpoolIdentity } from "./activationSpool";

export type { GeometryRequest } from "@stdlogits/drowse/core";

export const FITTING_WORKER_PROTOCOL_VERSION = 1 as const;
export const FITTING_WORKER_MAX_MATRIX_ELEMENTS = 16 * 1024 * 1024;

export type FittingMatrixSource =
  | {
      kind: "inline";
      values: Float64Array;
      rows: number;
      columns: number;
    }
  | {
      kind: "activation_spool";
      identity: ActivationSpoolIdentity;
      layer: number;
    };

export type FittingWorkerJob =
  | { operation: "center"; source: FittingMatrixSource }
  | {
      operation: "group_means";
      source: FittingMatrixSource;
      offsets: Uint32Array;
    }
  | {
      operation: "whiten";
      source: FittingMatrixSource;
      ridgeScale: number;
      transform?: FittingMatrixSource;
    }
  | {
      operation: "pca";
      source: FittingMatrixSource;
      maxComponents: number;
      varianceThreshold: number;
    }
  | {
      operation: "position";
      mean: Float64Array;
      basis: Float64Array;
      components: number;
      coordinates: Float64Array;
    }
  | {
      operation: "project";
      source: FittingMatrixSource;
      mean: Float64Array;
      basis: Float64Array;
      components: number;
    }
  | {
      operation: "ablate";
      source: FittingMatrixSource;
      mean: Float64Array;
      basis: Float64Array;
      components: number;
      coefficients: Float64Array;
    }
  | { operation: "correlations"; source: FittingMatrixSource }
  | { operation: "pairwise"; source: FittingMatrixSource }
  | {
      operation: "spectral";
      gram: Float64Array;
      nodeCount: number;
      maxDimensions: number;
      minDimensions?: number;
      kNn?: number;
      bandwidth?: number;
    }
  | {
      operation: "template_scores";
      sumLogProbabilities: Float64Array;
      tokenCounts: Uint32Array;
    }
  | {
      /**
       * drowse-core's geometry stage over one capture's node centroids: the whitener is the
       * core pack's low-rank factors, and with `sigma` a curved raw fit streams the retained
       * capture through the core's covariance accumulator for its σ-field.
       */
      operation: "geometry";
      request: GeometryRequest;
      nodeCount: number;
      layers: GeometryLayerInput[];
      sigma: {
        identity: ActivationSpoolIdentity;
        offsets: Uint32Array;
      } | null;
    };

/** One layer of a geometry job: the neutral whitener's factors and the `K × D` centroids. */
export interface GeometryLayerInput {
  layer: number;
  whitener: SerializedMahalanobisWhitener;
  centroids: Float64Array;
}

export interface FittingWorkerRequest {
  protocolVersion: typeof FITTING_WORKER_PROTOCOL_VERSION;
  requestId: string;
  kind: "run";
  job: FittingWorkerJob;
}

export interface FittingWorkerFailure {
  code: string;
  message: string;
  recoverable: boolean;
}

export type FittingWorkerStage = "loading" | "reading" | "computing";

export type FittingWorkerResponse =
  | {
      protocolVersion: typeof FITTING_WORKER_PROTOCOL_VERSION;
      requestId: string;
      kind: "progress";
      stage: FittingWorkerStage;
    }
  | {
      protocolVersion: typeof FITTING_WORKER_PROTOCOL_VERSION;
      requestId: string;
      kind: "result";
      result: FittingWorkerResult;
    }
  | {
      protocolVersion: typeof FITTING_WORKER_PROTOCOL_VERSION;
      requestId: string;
      kind: "error";
      error: FittingWorkerFailure;
    };

export type FittingWorkerResult =
  | CenteringResult
  | WhiteningResult
  | PcaResult
  | MatrixResult
  | SpectralResult
  | TemplateScoreResult
  | GeometryResult;

export interface CenteringResult {
  operation: "center";
  rows: number;
  columns: number;
  mean: Float64Array;
  centered: Float64Array;
}

export interface WhiteningResult {
  operation: "whiten";
  columns: number;
  rank: number;
  ridge: number;
  mean: Float64Array;
  basis: Float64Array;
  eigenvalues: Float64Array;
  inverseScales: Float64Array;
  transformed: Float64Array | null;
  transformedRows: number | null;
}

export interface SerializedMahalanobisWhitener {
  columns: number;
  rank: number;
  ridge: number;
  mean: Float64Array;
  basis: Float64Array;
  eigenvalues: Float64Array;
  inverseScales: Float64Array;
}

export interface PcaResult {
  operation: "pca";
  rows: number;
  columns: number;
  components: number;
  mean: Float64Array;
  basis: Float64Array;
  eigenvalues: Float64Array;
  explainedVariance: Float64Array;
  cumulativeVariance: Float64Array;
  scores: Float64Array;
}

export interface MatrixResult {
  operation: "group_means" | "position" | "project" | "ablate" | "correlations" | "pairwise";
  rows: number;
  columns: number;
  values: Float64Array;
}

export interface SpectralResult {
  operation: "spectral";
  nodeCount: number;
  dimensions: number;
  heuristicDimensions: number;
  pinned: boolean;
  kNn: number;
  bandwidth: number;
  gapMagnitude: number;
  eigenvalues: Float64Array;
  coordinates: Float64Array;
}

export interface TemplateScoreResult {
  operation: "template_scores";
  sumProbabilities: Float64Array;
  meanLogProbabilities: Float64Array;
  meanProbabilities: Float64Array;
}

/** One fitted layer of a geometry result: the core's stored arrays, its share and origin. */
export interface GeometryLayerResult extends ManifoldLayer {
  layer: number;
  share: number;
  origin: Float32Array | null;
}

/** The fit's provenance as drowse-core reports it (layer keys as strings). */
export interface GeometryProvenance {
  effective_fit_mode: string;
  node_spread: Record<string, number>;
  rbf_smoothing: Record<string, { lambda: number; edf: number; gcv: number }>;
  sigma_field: Record<string, {
    sigma_mean: number;
    sigma_min: number;
    sigma_max: number;
    lambda: number;
  }>;
  topology_winner: string | null;
  topology_candidates: Array<{
    name: string;
    fit_mode: string;
    intrinsic_dimensions: number;
    score: number | null;
    viable: boolean;
    reason: string;
  }> | null;
  diagnostics:
    | {
        kind: "pca";
        per_component_variance: number[];
        cumulative_variance: number[];
        picked_k: number;
        threshold: number;
      }
    | {
        kind: "spectral";
        eigenvalues: number[];
        picked_k: number;
        gap_magnitude: number;
        bandwidth: number;
        k_nn: number;
        heuristic_k: number;
        min_dim: number | null;
        pinned: boolean;
      }
    | null;
  spectral_knobs: [number, number] | null;
}

/** A fitted manifold as drowse-core's geometry stage returns it, ready for one pack builder. */
export interface GeometryResult {
  operation: "geometry";
  name: string;
  featureSpace: string;
  nodeLabels: string[];
  domain: Record<string, unknown>;
  coordDim: number;
  nodeCoords: Float32Array;
  layers: GeometryLayerResult[];
  provenance: GeometryProvenance;
}

export function isFittingWorkerResponse(value: unknown): value is FittingWorkerResponse {
  if (!isRecord(value)) return false;
  if (value.protocolVersion !== FITTING_WORKER_PROTOCOL_VERSION) return false;
  if (typeof value.requestId !== "string" || value.requestId.length === 0) return false;
  if (value.kind === "progress") {
    return value.stage === "loading" || value.stage === "reading" || value.stage === "computing";
  }
  if (value.kind === "result") return isFittingWorkerResult(value.result);
  return value.kind === "error" && isFailure(value.error);
}

function isFittingWorkerResult(value: unknown): value is FittingWorkerResult {
  if (!isRecord(value) || typeof value.operation !== "string") return false;
  switch (value.operation) {
    case "center":
      return isPositiveInteger(value.rows) && isPositiveInteger(value.columns) &&
        isFloat64(value.mean) && isFloat64(value.centered) &&
        value.mean.length === value.columns &&
        value.centered.length === value.rows * value.columns;
    case "whiten":
      return isPositiveInteger(value.columns) && isNonNegativeInteger(value.rank) &&
        isFiniteNumber(value.ridge) && isFloat64(value.mean) &&
        isFloat64(value.basis) && isFloat64(value.eigenvalues) &&
        isFloat64(value.inverseScales) && value.mean.length === value.columns &&
        value.basis.length === value.columns * value.rank &&
        value.eigenvalues.length === value.rank && value.inverseScales.length === value.rank &&
        ((value.transformed === null && value.transformedRows === null) ||
          (isFloat64(value.transformed) && isPositiveInteger(value.transformedRows) &&
            value.transformed.length === value.transformedRows * value.columns));
    case "pca":
      return isPositiveInteger(value.rows) && isPositiveInteger(value.columns) &&
        isPositiveInteger(value.components) && isFloat64(value.mean) &&
        isFloat64(value.basis) && isFloat64(value.eigenvalues) &&
        isFloat64(value.explainedVariance) && isFloat64(value.cumulativeVariance) &&
        isFloat64(value.scores) && value.mean.length === value.columns &&
        value.basis.length === value.columns * value.components &&
        value.eigenvalues.length === value.components &&
        value.explainedVariance.length === value.components &&
        value.cumulativeVariance.length === value.components &&
        value.scores.length === value.rows * value.components;
    case "position":
    case "group_means":
    case "project":
    case "ablate":
    case "correlations":
    case "pairwise":
      return isPositiveInteger(value.rows) && isPositiveInteger(value.columns) &&
        isFloat64(value.values) && value.values.length === value.rows * value.columns;
    case "spectral":
      return isPositiveInteger(value.nodeCount) && isPositiveInteger(value.dimensions) &&
        isNonNegativeInteger(value.heuristicDimensions) && typeof value.pinned === "boolean" &&
        isPositiveInteger(value.kNn) && isFiniteNumber(value.bandwidth) &&
        isFiniteNumber(value.gapMagnitude) && isFloat64(value.eigenvalues) &&
        isFloat64(value.coordinates) && value.coordinates.length === value.nodeCount * value.dimensions;
    case "template_scores":
      return isFloat64(value.sumProbabilities) && isFloat64(value.meanLogProbabilities) &&
        isFloat64(value.meanProbabilities) &&
        value.sumProbabilities.length === value.meanLogProbabilities.length &&
        value.sumProbabilities.length === value.meanProbabilities.length;
    case "geometry":
      return isGeometryResult(value);
    default:
      return false;
  }
}

function isGeometryResult(value: Record<string, unknown>): boolean {
  if (
    typeof value.name !== "string" || typeof value.featureSpace !== "string" ||
    !Array.isArray(value.nodeLabels) || value.nodeLabels.length === 0 ||
    !value.nodeLabels.every((label) => typeof label === "string") ||
    !isRecord(value.domain) || !isPositiveInteger(value.coordDim) ||
    !isFloat32(value.nodeCoords) ||
    value.nodeCoords.length !== value.nodeLabels.length * value.coordDim ||
    !Array.isArray(value.layers) || value.layers.length === 0 ||
    !isRecord(value.provenance) || typeof value.provenance.effective_fit_mode !== "string"
  ) return false;
  const nodes = value.nodeLabels.length;
  return value.layers.every((layer: unknown) => {
    if (
      !isRecord(layer) || !isNonNegativeInteger(layer.layer) ||
      !isPositiveInteger(layer.rank) || !isPositiveInteger(layer.dim) ||
      !isFiniteNumber(layer.share) || !isFloat32(layer.mean) || !isFloat32(layer.basis) ||
      !isFloat32(layer.read) || layer.mean.length !== layer.dim ||
      layer.basis.length !== layer.rank * layer.dim || layer.read.length !== layer.rank * layer.dim ||
      (layer.origin !== null && !isFloat32(layer.origin))
    ) return false;
    if (layer.node_params === null) {
      return (layer.node_coords === null ||
          isFloat32(layer.node_coords) && layer.node_coords.length === nodes * layer.rank) &&
        (layer.affine_map === null || isFloat32(layer.affine_map) &&
          layer.affine_map.length === (value.coordDim as number) * layer.rank);
    }
    const inputs = isFloat32(layer.node_params) && layer.node_count === nodes
      ? layer.node_params.length / nodes
      : 0;
    return isPositiveInteger(inputs) && isFloat32(layer.rbf_weights) &&
      layer.rbf_weights.length === nodes * layer.rank && isFloat32(layer.poly_coeffs) &&
      layer.poly_coeffs.length === (inputs + 1) * layer.rank &&
      isFloat32(layer.coord_offset) && layer.coord_offset.length === inputs &&
      isFloat32(layer.coord_scale) && layer.coord_scale.length === inputs &&
      ((layer.sigma_rbf_weights === null && layer.sigma_poly_coeffs === null) ||
        (isFloat32(layer.sigma_rbf_weights) && layer.sigma_rbf_weights.length === nodes &&
          isFloat32(layer.sigma_poly_coeffs) && layer.sigma_poly_coeffs.length === inputs + 1));
  });
}

function isFloat32(value: unknown): value is Float32Array {
  return value instanceof Float32Array;
}

function isFloat64(value: unknown): value is Float64Array {
  return value instanceof Float64Array;
}

function isPositiveInteger(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) > 0;
}

function isNonNegativeInteger(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) >= 0;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isFailure(value: unknown): value is FittingWorkerFailure {
  return isRecord(value) && typeof value.code === "string" &&
    typeof value.message === "string" && typeof value.recoverable === "boolean";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
