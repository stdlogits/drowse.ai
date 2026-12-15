import distributionLock from "../../../../browser-runtime/distribution-lock.json";
import { BROWSER_RUNTIME_LOCK } from "./runtimeLock";
import type { CatalogRuntimeLockModel } from "../../lib/runtime/catalog";
import type { EngineIdentity } from "@stdlogits/drowse/webui/lib/runtime/contracts";

const publicKeys = distributionLock.publicKeys as Array<{
  keyId: string;
  ed25519PublicKeyBase64: string;
}>;

export interface HostedDistributionConfig {
  status: "feasibility-required" | "verified";
  catalogUrl: string;
  signatureUrl: string;
  minimumAcceptedSequence: number;
  expectedEngine: EngineIdentity;
  runtimeLockModels: readonly CatalogRuntimeLockModel[];
  publicKeys: ReadonlyMap<string, Uint8Array>;
  allowedCatalogRedirectOrigins: ReadonlySet<string>;
  allowedArtifactRedirectOrigins: ReadonlySet<string>;
}

export const HOSTED_DISTRIBUTION_CONFIG: HostedDistributionConfig = Object.freeze({
  status: distributionLock.status as HostedDistributionConfig["status"],
  catalogUrl: distributionLock.catalogUrl,
  signatureUrl: distributionLock.signatureUrl,
  minimumAcceptedSequence: distributionLock.minimumAcceptedSequence,
  expectedEngine: BROWSER_RUNTIME_LOCK.engine,
  // A pending model (no converted revision or weights digest yet) is not offered.
  runtimeLockModels: BROWSER_RUNTIME_LOCK.models.flatMap((model) => {
    if (model.model === null || model.convertedRevision === null) return [];
    return [{
      modelType: model.modelType,
      runtimeIdentity: {
        model: { ...model.model, layerMap: [...model.model.layerMap] },
        engine: { ...BROWSER_RUNTIME_LOCK.engine },
      },
      thinkingProfile: model.thinkingProfile,
      convertedRepository: model.convertedRepository,
      convertedRevision: model.convertedRevision,
      contextProfiles: [...model.contextProfiles],
      prefillChunkSize: model.prefillChunkSize,
      legacyRuntimeIdentitySha256: model.legacyRuntimeIdentitySha256,
    } satisfies CatalogRuntimeLockModel];
  }),
  publicKeys: new Map(
    publicKeys.map((key) => [
      key.keyId,
      decodeBase64(key.ed25519PublicKeyBase64),
    ]),
  ),
  allowedCatalogRedirectOrigins: new Set(
    distributionLock.allowedCatalogRedirectOrigins,
  ),
  allowedArtifactRedirectOrigins: new Set(
    distributionLock.allowedArtifactRedirectOrigins,
  ),
});

function decodeBase64(value: string): Uint8Array {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}
