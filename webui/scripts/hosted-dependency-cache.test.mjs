// The hosted dev server must serve melatonin as installed, not a copy in Vite's optimized
// dependency cache: melatonin finds its wasm next to its own module (`new URL(..., import.meta.url)`),
// which prebundling would move, and a stale optimized copy would outlive an engine update.
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { createServer } from "vite";

const root = resolve(import.meta.dirname, "..");
const cacheDir = await mkdtemp(resolve(tmpdir(), "drowse-dependency-cache-"));
const server = await createServer({
  configFile: resolve(root, "vite.hosted.config.ts"),
  cacheDir,
  logLevel: "silent",
  server: { host: "127.0.0.1", port: 0, hmr: false, watch: null },
});
try {
  await server.listen();
  const origin = server.resolvedUrls.local[0];
  const fetchText = async (url) => {
    const response = await fetch(new URL(url, origin));
    assert.equal(response.status, 200, `${url} must be served`);
    return response.text();
  };
  // browser.worker → (lazy) melatoninBackend → melatoninRuntime → @stdlogits/melatonin.
  const worker = await fetchText(`/@fs${root}/src/hosted/runtime/browser.worker.ts?worker_file&type=module`);
  const backendImport = worker.match(/import\(\s*["']([^"'\n]+\/melatonin\/melatoninBackend\.ts[^"'\n]*)["']\s*\)/u);
  assert.ok(backendImport, "the runtime worker must import the melatonin backend lazily");
  const backend = await fetchText(backendImport[1]);
  const runtimeImport = backend.match(/from\s*["']([^"'\n]+\/melatonin\/melatoninRuntime\.ts[^"'\n]*)["']/u);
  assert.ok(runtimeImport, "the melatonin backend must import its runtime");
  const runtime = await fetchText(runtimeImport[1]);
  const engineImport = runtime.match(/from\s*["']([^"'\n]*@stdlogits\/melatonin[^"'\n]*)["']/u);
  assert.ok(engineImport, "the melatonin runtime must import the melatonin package");
  assert.doesNotMatch(engineImport[1], /\.vite\/deps|node_modules\/\.vite/u, "melatonin must not be served from the optimized dependency cache");
  assert.match(engineImport[1], /\/node_modules\/@stdlogits\/melatonin\/dist\/index\.js/u);
  const engine = await fetchText(engineImport[1]);
  const glueImport = engine.match(/from\s*["']([^"'\n]*melatonin_wasm\.js[^"'\n]*)["']/u);
  assert.ok(glueImport, "the melatonin package must import its wasm-bindgen glue");
  const glueUrl = new URL(glueImport[1], new URL(engineImport[1], origin));
  const glue = await fetchText(glueUrl);
  // Vite rewrites `new URL("melatonin_wasm_bg.wasm", import.meta.url)` to the file's served path.
  const wasmPath = glue.match(/["']([^"'\n]*melatonin_wasm_bg\.wasm)["']/u);
  assert.ok(wasmPath, "the glue must locate melatonin's wasm");
  const wasm = await fetch(new URL(wasmPath[1], glueUrl));
  assert.equal(wasm.status, 200, "melatonin's wasm must be served beside its glue");
  assert.match(wasm.headers.get("content-type") ?? "", /^application\/wasm\b/u);
  process.stdout.write("hosted worker serves the installed melatonin engine and its wasm without an optimized dependency cache\n");
} finally {
  await server.close();
  await rm(cacheDir, { recursive: true, force: true });
}
