// drowse-core, the Rust crate in drowse that holds the steering grammar and the whole fit and metric
// surface, built to wasm and taken as `@stdlogits/drowse/core`. Every context that needs it (the
// page and the runtime worker for the grammar, the fitting worker for the kernel and the geometry
// stage, the script tests) loads it through here, once.

import initCore, * as core from "@stdlogits/drowse/core";

export type DrowseCore = typeof core;

/** The two Node builtins the SSR branch reads the wasm with (the browser build has no Node types). */
interface NodeProcess {
  getBuiltinModule(id: "node:module"): { createRequire(from: string): { resolve(id: string): string } };
  getBuiltinModule(id: "node:fs"): { readFileSync(path: string): Uint8Array<ArrayBuffer> };
}

let loading: Promise<DrowseCore> | null = null;

export function loadDrowseCore(): Promise<DrowseCore> {
  loading ??= (async () => {
    if (import.meta.env.SSR) {
      // Node (Vite's SSR runner, which the script tests use) cannot fetch a file: hand it the bytes.
      const node = (globalThis as unknown as { process: NodeProcess }).process;
      const entry = node.getBuiltinModule("node:module").createRequire(import.meta.url).resolve("@stdlogits/drowse/core");
      core.initSync({ module: node.getBuiltinModule("node:fs").readFileSync(entry.replace(/[^/\\]+$/u, "drowse_core_wasm_bg.wasm")) });
    } else {
      // The page and the workers fetch the module's own wasm, which the build emits beside it.
      await initCore();
    }
    return core;
  })().catch((error: unknown) => {
    loading = null;
    throw error;
  });
  return loading;
}
