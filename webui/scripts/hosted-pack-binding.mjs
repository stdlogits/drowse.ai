// What a lock model's packs bind, for the pack validators: the model identity
// (`modelIdentitySha256`) and its context bindings, as the app checks them
// (browserInstrumentPacks.ts `boundToModel`, browserCorePack.ts via packBindings.ts).

import {
  contextBindingSha256,
  digestCanonical,
  lockedModelIdentity,
} from "./hosted-runtime-identity.mjs";
import { pendingRuntimeModel } from "./runtime-lock-document.mjs";

/**
 * The bindings of `modelId`'s packs. A pending model (no converted revision or weights digest in
 * the lock) needs `weightsSha256`, its converted files' digest (convert_f16_artifacts.py's
 * lock-entry.json); for a resolved one it must be the lock's when given.
 */
export function lockPackBinding(runtimeLock, modelId, { weightsSha256 = null } = {}) {
  const lock = runtimeLock.models.find((entry) => entry.id === modelId);
  if (!lock) throw new Error(`unknown runtime-lock model ${modelId}`);
  const pending = pendingRuntimeModel(lock);
  if (pending && weightsSha256 === null) {
    throw new Error(`${modelId} is pending in the runtime lock: give its converted files' --weights-sha256`);
  }
  if (!pending && weightsSha256 !== null && weightsSha256 !== lock.weightsSha256) {
    throw new Error(`--weights-sha256 ${weightsSha256} is not the lock's ${lock.weightsSha256}`);
  }
  if (weightsSha256 !== null && !/^[0-9a-f]{64}$/u.test(weightsSha256)) {
    throw new Error("--weights-sha256 must be a SHA-256 hex digest");
  }
  // lockedModelIdentity is the one definition; a pending entry lends it the given digest (the
  // converted revision is not part of the identity).
  const modelIdentity = lockedModelIdentity(pending
    ? { ...runtimeLock, models: [{ ...lock, convertedRevision: "0".repeat(40), weightsSha256 }] }
    : runtimeLock, modelId);
  const modelIdentitySha256 = digestCanonical(modelIdentity);
  return {
    lock,
    pending,
    modelIdentity,
    runtimeIdentity: { model: modelIdentity, engine: { ...runtimeLock.engine } },
    modelIdentitySha256,
    /** The context binding a pack carries at `contextTokens`. */
    contextBinding(contextTokens) {
      return contextBindingSha256(modelIdentitySha256, contextTokens);
    },
    /** The variant the browser loaders take (`ModelVariant`), bound to the model identity. */
    variant() {
      return {
        id: `${modelId}-${lock.weightFormat === "safetensors-f16" ? "f16" : "q4f32_1"}`,
        thinkingProfile: lock.thinkingProfile,
        runtimeIdentity: { model: modelIdentity, engine: { ...runtimeLock.engine } },
        modelIdentitySha256,
        contextProfiles: lock.contextProfiles.map((contextTokens) => ({
          contextTokens,
          bindingSha256: contextBindingSha256(modelIdentitySha256, contextTokens),
        })),
      };
    },
  };
}
