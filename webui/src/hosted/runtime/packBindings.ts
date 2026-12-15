import { legacyContextBindingSha256 } from "../../lib/runtime/catalog";
import type { BrowserModelLoadRequest } from "./modelBackend";

/** One identity a pack or fitted artifact may be bound to, with its context binding. */
export interface ModelPackBinding {
  /** The digest the artifact's `runtime_identity_sha256` / model fingerprint carries. */
  readonly runtimeIdentitySha256: string;
  readonly contextBindingSha256: string;
}

/** The bindings a core pack, fitted manifold or neutral whitener may carry at `contextTokens`
 *  (none when the variant does not offer that context): the model identity with its context
 *  binding (`ModelContextProfile.bindingSha256`), and, for a model whose runtime lock names one,
 *  the block-sites-v6 runtime identity its packs were published against before melatonin, with
 *  that identity's context binding. Artifacts the browser writes bind the model identity. */
export function modelPackBindings(
  request: Pick<BrowserModelLoadRequest, "variant" | "legacyRuntimeIdentitySha256">,
  contextTokens: number,
): readonly ModelPackBinding[] {
  const profile = request.variant.contextProfiles?.find(
    (candidate) => candidate.contextTokens === contextTokens,
  );
  if (!profile) return [];
  const bindings: ModelPackBinding[] = [{
    runtimeIdentitySha256: request.variant.modelIdentitySha256,
    contextBindingSha256: profile.bindingSha256,
  }];
  const legacy = request.legacyRuntimeIdentitySha256;
  if (legacy != null) {
    bindings.push({
      runtimeIdentitySha256: legacy,
      contextBindingSha256: legacyContextBindingSha256(legacy, contextTokens),
    });
  }
  return bindings;
}
