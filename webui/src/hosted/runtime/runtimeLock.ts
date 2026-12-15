import runtimeLock from "../../../../browser-runtime/runtime-lock.json";
import type {
  EngineIdentity,
  HookWireFormat,
  ModelIdentity,
  ModelThinkingProfile,
  WeightFormat,
} from "@stdlogits/drowse/webui/lib/runtime/contracts";
import type { CatalogRuntimeLock, CatalogRuntimeLockModel } from "../../lib/runtime/catalog";

export type BrowserRuntimeReleaseStatus = "feasibility-required" | "verified";

/** The engine build this deployment ships and the models it may load (lock schema 3). A model
 *  whose `convertedRevision` or `weightsSha256` is null is pending: `model` is null and it is not
 *  offered. */
export const BROWSER_RUNTIME_LOCK = Object.freeze({
  status: runtimeLock.status as BrowserRuntimeReleaseStatus,
  engine: Object.freeze({ ...runtimeLock.engine, engine: "melatonin" }) as Readonly<EngineIdentity>,
  wireFormat: runtimeLock.wireFormat as HookWireFormat,
  models: runtimeLock.models.map((entry) => Object.freeze({
    id: entry.id,
    modelType: "modelType" in entry && entry.modelType === "base" ? "base" as const : "chat" as const,
    architecture: entry.architecture,
    weightFormat: entry.weightFormat as WeightFormat,
    sourceRepository: entry.sourceRepository,
    sourceRevision: entry.sourceRevision,
    convertedRepository: entry.convertedRepository,
    convertedRevision: entry.convertedRevision as string | null,
    hiddenSize: entry.hiddenSize,
    layerMap: entry.layerMap,
    contextProfiles: entry.contextProfiles,
    // The most rows one melatonin forward carries.
    prefillChunkSize: entry.prefillChunkSize,
    thinkingProfile: entry.thinkingProfile as ModelThinkingProfile | null,
    model: lockedModelIdentity(entry, runtimeLock.wireFormat as HookWireFormat),
  })),
});

export const BROWSER_RUNTIME_RELEASE_VERIFIED =
  BROWSER_RUNTIME_LOCK.status === "verified";

/** The lock as the bundled catalog is checked against it: the engine, and the published models
 *  (a pending model is not offered). */
export const CATALOG_RUNTIME_LOCK: CatalogRuntimeLock = Object.freeze({
  engine: BROWSER_RUNTIME_LOCK.engine,
  models: BROWSER_RUNTIME_LOCK.models.flatMap((model) => {
    if (model.model === null || model.convertedRevision === null) return [];
    return [{
      modelType: model.modelType,
      model: { ...model.model, layerMap: [...model.model.layerMap] },
      thinkingProfile: model.thinkingProfile,
      convertedRepository: model.convertedRepository,
      convertedRevision: model.convertedRevision,
      contextProfiles: [...model.contextProfiles],
      prefillChunkSize: model.prefillChunkSize,
    } satisfies CatalogRuntimeLockModel];
  }),
});

function lockedModelIdentity(
  entry: (typeof runtimeLock.models)[number],
  wireFormat: HookWireFormat,
): Readonly<ModelIdentity> | null {
  if (entry.convertedRevision === null || entry.weightsSha256 === null) return null;
  return Object.freeze({
    sourceModel: entry.sourceRepository,
    sourceRevision: entry.sourceRevision,
    weightFormat: entry.weightFormat as WeightFormat,
    weightsSha256: entry.weightsSha256 as string,
    tokenizerSha256: entry.tokenizerSha256,
    tokenizerConfigSha256: entry.tokenizerConfigSha256,
    chatTemplateSha256: entry.chatTemplateSha256 as string | null,
    wireFormat,
    hiddenSize: entry.hiddenSize,
    layerMap: [...entry.layerMap],
  });
}
