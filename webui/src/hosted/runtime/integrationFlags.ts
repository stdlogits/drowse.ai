// Which browser runtime pieces this build connects. A leaf module, so the page's capability check
// reads the flags without importing the stacks they describe: imported from browserAuthoring.ts and
// browserModelBackend.ts, they pulled the authoring and fitting code (and drowse-core's wasm, through
// its top-level await) onto the page, and the page's dead reference to the fitting worker led Vite's
// dead-worker filter to drop that worker from the hosted build although the runtime worker starts it.

export const BROWSER_ARTIFACT_AUTHORING_INTEGRATED = true;
export const BROWSER_AUTHORING_IMPLEMENTATION_INTEGRATED = true;
export const BROWSER_AUTHORING_RUNTIME_INTEGRATED = true;
export const BROWSER_AUTHORING_RELEASE_VERIFIED = BROWSER_AUTHORING_RUNTIME_INTEGRATED;
export const BROWSER_MODEL_BACKEND_INTEGRATED = true;
