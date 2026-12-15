export { BrowserFittingCoordinator } from "../fitting/coordinator";
export type {
  ActivationCaptureSink,
  BrowserActivationCaptureSource,
  BrowserFittedGeometry,
  BrowserFittingCapturePlan,
  BrowserFittingCentroids,
  BrowserFittingCoordinatorProgress,
  BrowserFittingLayerCentroids,
  BrowserGeometryFittingPlan,
} from "../fitting/coordinator";
export type {
  FittingMatrixSource,
  FittingWorkerJob,
  FittingWorkerResult,
  GeometryResult,
  SerializedMahalanobisWhitener,
} from "../fitting/workerContracts";

export {
  BROWSER_ARTIFACT_AUTHORING_INTEGRATED,
  BROWSER_AUTHORING_IMPLEMENTATION_INTEGRATED,
  BROWSER_AUTHORING_RELEASE_VERIFIED,
  BROWSER_AUTHORING_RUNTIME_INTEGRATED,
} from "./integrationFlags";

export {
  WebLlmActivationCaptureSource,
  type WebLlmActivationCapturePlan,
  type WebLlmCaptureRuntimePort,
} from "./webLlmActivationCapture";
export {
  BrowserManifoldFitting,
  type BrowserManifoldArtifactPort,
  type BrowserManifoldFittingContext,
} from "./browserManifoldFitting";

export {
  browserFittedPack,
  type BrowserFitIdentity,
  type BrowserFittedPackInput,
} from "../artifacts/fittedAuthoring";
