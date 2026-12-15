import type { BrowserModelLoadRequest } from "./modelBackend";

/** The identity a pack or fitted artifact is bound to, with its context binding. */
export interface ModelPackBinding {
  /** The digest the artifact's `runtime_identity_sha256` / model fingerprint carries: the
   *  variant's `modelIdentitySha256`. */
  readonly runtimeIdentitySha256: string;
  readonly contextBindingSha256: string;
}

/** The binding a core pack, fitted manifold or neutral whitener carries at `contextTokens`: the
 *  model identity with its context binding (`ModelContextProfile.bindingSha256`), or null when
 *  the variant does not offer that context. */
export function modelPackBinding(
  request: Pick<BrowserModelLoadRequest, "variant">,
  contextTokens: number,
): ModelPackBinding | null {
  const profile = request.variant.contextProfiles?.find(
    (candidate) => candidate.contextTokens === contextTokens,
  );
  if (!profile) return null;
  return {
    runtimeIdentitySha256: request.variant.modelIdentitySha256,
    contextBindingSha256: profile.bindingSha256,
  };
}

/** Whether `artifact` carries `binding`. */
export function boundTo(
  binding: ModelPackBinding | null,
  runtimeIdentitySha256: unknown,
  contextBindingSha256: unknown,
): boolean {
  return binding !== null &&
    runtimeIdentitySha256 === binding.runtimeIdentitySha256 &&
    contextBindingSha256 === binding.contextBindingSha256;
}
