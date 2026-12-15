#!/usr/bin/env node
// The browser app's model path on real published files, in headless Chromium (WebGPU):
//
//   node scripts/melatonin-app-check.mjs --spec RELEASE_SPEC.json --catalog CATALOG.json [--model ID]...
//
// CATALOG is build-hosted-catalog.mjs's output for RELEASE_SPEC (a local v4 catalog over the
// converted repos' snapshots). The check signs it with a throwaway Ed25519 key and admits it
// through catalog.ts's verifyCatalog against this checkout's runtime lock, as the worker would.
// Then, per model, the page loads the variant through the app's backend
// (createMelatoninBrowserModelBackend: melatonin, the core pack compiler, the instrument runtime)
// with the verified files, the required core pack and the R-lens pack, and drives the requests
// the UI sends: session, manifolds, profiles, a geometry probe, unsteered and steered greedy
// submits, a token fork, a position-spanned submit, the units room (token anatomy and unit
// activity, unsteered and steered; unit top and read), and the requests melatonin refuses (live
// lens). Needs the models on disk and a WebGPU adapter; it is not part of CI.
//
// --fit FOLDER --fit-out DIR fits a native manifold folder's corpus (FOLDER/manifold.json and its
// nodes/*.json, e.g. a bundled concept of the pinned drowse package) in the app instead: the
// backend's `manifolds.fit` as local/NAME over a real activation spool, writing each model's
// fitted archive to DIR/MODEL_ID/manifolds/CONTEXT/NAME.drowse and its sidecar's capture identity
// to the report. browser-runtime/melatonin_app_compile_reference.py then loads that archive in
// native drowse (its --core beside the model's core pack files) under the archive's
// model_fingerprint, and reports native's capture identity for it beside the recorded one.

import { generateKeyPairSync, sign } from "node:crypto";
import { createReadStream } from "node:fs";
import { mkdir, readdir, readFile, stat, writeFile } from "node:fs/promises";
import { createServer as createHttpServer } from "node:http";
import { dirname, extname, resolve, sep } from "node:path";
import { createServer as createViteServer } from "vite";
import { catalogRuntimeLockModels } from "./hosted-runtime-identity.mjs";
import { launchReleaseToolContext, releaseToolGpuArgs } from "./release-tool-storage-quota.mjs";

const webuiRoot = resolve(import.meta.dirname, "..");
const lock = JSON.parse(await readFile(resolve(webuiRoot, "../browser-runtime/runtime-lock.json"), "utf8"));
const options = parseArguments(process.argv.slice(2));
const spec = JSON.parse(await readFile(options.spec, "utf8"));
const specDirectory = dirname(options.spec);
const exactBytes = await readFile(options.catalog);
const fitDetail = options.fit === null ? null : await nativeManifoldDetail(options.fit);

// The provenance the app's backend stamps fitted artifacts with, as a preview build injects it.
const drowseVersion = JSON.parse(
  await readFile(resolve(webuiRoot, "../node_modules/@stdlogits/drowse/package.json"), "utf8"),
).version;
const vite = await createViteServer({
  root: webuiRoot,
  configFile: false,
  appType: "custom",
  logLevel: "warn",
  server: { middlewareMode: true, hmr: false, watch: null },
  define: {
    __DROWSE_VERSION__: JSON.stringify(drowseVersion),
    __DROWSE_ARTIFACT_SOURCE_REVISION__: JSON.stringify("0".repeat(40)),
    __DROWSE_RUNTIME_ENGINE__: JSON.stringify(`melatonin@${lock.engine.melatoninVersion}+drowse-core@${lock.engine.drowseCoreVersion}`),
    __DROWSE_WIRE_FORMAT__: JSON.stringify(lock.wireFormat),
    __DROWSE_HOSTED_CHANNEL__: JSON.stringify("preview"),
  },
  optimizeDeps: { exclude: ["@stdlogits/drowse", "@stdlogits/melatonin"] },
});

// Admission: the catalog as the worker admits it, under a throwaway key in place of the release keys.
const catalogModule = await vite.ssrLoadModule("/src/lib/runtime/catalog.ts");
const { privateKey, publicKey } = generateKeyPairSync("ed25519");
const signature = {
  schemaVersion: 1,
  algorithm: "Ed25519",
  keyId: "app-check-fixture",
  signature: sign(null, exactBytes, privateKey).toString("base64"),
};
const verifier = new catalogModule.WebCryptoEd25519Verifier(new Map([[
  "app-check-fixture",
  new Uint8Array(publicKey.export({ type: "spki", format: "der" }).subarray(-32)),
]]));
const lockModels = catalogRuntimeLockModels(lock);
const verified = await catalogModule.verifyCatalog(new Uint8Array(exactBytes), signature, verifier, {
  now: Date.now(),
  online: true,
  minimumSequence: 13,
  lastAcceptedSequence: null,
  expectedEngine: lock.engine,
  runtimeLockModels: lockModels,
});
console.log(`catalog admitted: sequence ${verified.document.sequence}, ${verified.document.models.length} models, downloads ${verified.allowDownloads ? "allowed" : "refused"}`);

const selected = (options.models.length ? options.models : verified.document.models.map((model) => model.id))
  .map((id) => {
    const model = verified.document.models.find((entry) => entry.id === id);
    const entry = spec.models.find((candidate) => candidate.id === id);
    if (!model || !entry) throw new Error(`${id} is not in both the catalog and the release spec`);
    const directory = (kind) => {
      const pack = entry.packs.find((candidate) => candidate.kind === kind);
      return pack === undefined ? null : resolve(specDirectory, pack.directory);
    };
    return {
      model,
      contract: catalogModule.lockedModelContract(lockModels, model.variants[0]),
      directories: { model: resolve(specDirectory, entry.modelDirectory), core: directory("core"), jlens: directory("jlens") },
    };
  });

const server = createHttpServer(async (request, response) => {
  try {
    const url = new URL(request.url ?? "/", "http://127.0.0.1");
    if (url.pathname === "/") {
      response.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      response.end("<!doctype html><meta charset=utf-8><link rel=icon href=data:,><title>app check</title>");
      return;
    }
    const match = /^\/m\/(\d+)\/(model|core|jlens)\/(.+)$/u.exec(url.pathname);
    if (match) {
      const root = selected[Number(match[1])]?.directories[match[2]];
      const path = root ? resolve(root, decodeURIComponent(match[3])) : null;
      if (path === null || !path.startsWith(`${root}${sep}`)) return void response.writeHead(404).end();
      return await serveFile(request, response, path);
    }
    vite.middlewares(request, response);
  } catch (error) {
    console.error(error);
    response.writeHead(500).end();
  }
});
await new Promise((done, fail) => {
  server.once("error", fail);
  server.listen(0, "127.0.0.1", done);
});
const origin = `http://127.0.0.1:${server.address().port}`;
const browser = await launchReleaseToolContext({ headless: true, channel: options.channel, args: releaseToolGpuArgs() });
const report = { browser: browser.version(), catalogSequence: verified.document.sequence, models: [] };
let failed = false;
try {
  const page = browser.page;
  page.setDefaultTimeout(options.timeoutMs);
  page.on("console", (message) => {
    if (message.type() === "error") process.stderr.write(`browser error: ${message.text()}\n`);
  });
  page.on("pageerror", (error) => process.stderr.write(`pageerror: ${error.message}\n`));
  for (const [index, { model, contract }] of selected.entries()) {
    // A fresh document per model: the previous model's heap and device go with it.
    await page.goto(origin, { waitUntil: "load" });
    let result;
    if (fitDetail !== null) {
      try {
        result = await page.evaluate(async (settings) => {
          await import("/@vite/env");
          const module = await import("/scripts/melatonin-app-check.page.ts");
          return module.fit(settings);
        }, {
          model,
          base: `${origin}/m/${index}`,
          prefillChunkSize: contract.prefillChunkSize,
          legacyRuntimeIdentitySha256: contract.legacyRuntimeIdentitySha256,
          maxTokens: options.maxTokens,
          prompt: options.prompt,
          expressions: [],
          detail: fitDetail,
        });
        const context = model.variants[0].contextProfiles[0].contextTokens;
        const directory = resolve(options.fitOut, model.id, "manifolds", String(context));
        await mkdir(directory, { recursive: true });
        result.archive = resolve(directory, `${fitDetail.name}.drowse`);
        await writeFile(result.archive, Buffer.from(result.archiveBase64, "base64"));
        delete result.archiveBase64;
        console.log(`${model.id}: fitted ${result.manifold} in ${result.fitMs} ms (${result.stages.join(" > ")}); ${JSON.stringify(result.sidecar)}`);
      } catch (error) {
        result = { model: model.id, error: String(error?.message ?? error).slice(0, 600) };
        console.log(`${model.id}: FIT ERROR ${result.error}`);
        failed = true;
      }
      report.models.push(result);
      continue;
    }
    if (options.compile) {
      // Compile only: the browser compiler's Program JSON per expression (no model, no device).
      result = await page.evaluate(async (settings) => {
        await import("/@vite/env");
        const module = await import("/scripts/melatonin-app-check.page.ts");
        return module.compile(settings);
      }, {
        model,
        base: `${origin}/m/${index}`,
        prefillChunkSize: contract.prefillChunkSize,
        legacyRuntimeIdentitySha256: contract.legacyRuntimeIdentitySha256,
        maxTokens: options.maxTokens,
        prompt: options.prompt,
        expressions: options.expressions,
        probe: options.probe,
      });
      report.models.push(result);
      for (const item of result.cases) {
        console.log(`${model.id} ${item.expr}: ${item.error ? `${item.error.code}: ${item.error.message}` : `${item.program_json?.length ?? 0} bytes of Program JSON`}`);
      }
      continue;
    }
    try {
      result = await page.evaluate(async (settings) => {
        // The build-time defines a dev server serves through its env module (no @vite/client here).
        await import("/@vite/env");
        const module = await import("/scripts/melatonin-app-check.page.ts");
        return module.check(settings);
      }, {
        model,
        base: `${origin}/m/${index}`,
        prefillChunkSize: contract.prefillChunkSize,
        legacyRuntimeIdentitySha256: contract.legacyRuntimeIdentitySha256,
        maxTokens: options.maxTokens,
        prompt: options.prompt,
        expressions: options.expressions,
        onlyExpressions: options.only,
        probe: options.probe,
      });
    } catch (error) {
      result = { model: model.id, error: String(error?.message ?? error).slice(0, 600) };
    }
    report.models.push(result);
    print(result);
    if (result.error || !result.unsteered?.ok || !result.steered?.some((item) => item.ok && item.differs)) failed = true;
    // A fork keeps its prefix and lands on its alternative; the spanned submit runs; on a model
    // with unit sites the units room answers (a model without them refuses as native does, and
    // a unit read without an S-lens pack asks for one).
    if (result.fork && !(result.fork.ok && result.fork.prefixKept && result.fork.altAt)) failed = true;
    if (result.spanned && !result.spanned.ok) failed = true;
    const unitsRefused = (outcome) => !outcome.ok && (
      (outcome.status === 422 && outcome.code === "UnsupportedBlockError") || outcome.code === "SLENS_PACK_UNAVAILABLE");
    if (result.units && Object.values(result.units).some((outcome) => outcome !== null && !outcome.ok && !unitsRefused(outcome))) failed = true;
  }
} finally {
  await browser.close();
  await vite.close();
  server.close();
}
if (options.out) await writeFile(options.out, `${JSON.stringify(report, null, 2)}\n`);
if (failed) {
  console.error("melatonin app check: FAILED");
  process.exit(1);
}
console.log("melatonin app check: ok");

function print(result) {
  if (result.error) {
    console.log(`${result.model}: ERROR ${result.error}`);
    return;
  }
  const rate = (value) => (value === null || value === undefined ? "—" : value.toFixed(1));
  console.log(
    `${result.model}: fetch ${result.fetchMs} ms, load ${result.loadMs} ms, ${result.manifolds} manifolds, ` +
    `${result.profiles} profiles, probe ${result.probe.attach === "ok" ? "attached" : JSON.stringify(result.probe.attach)}`,
  );
  console.log(`  unsteered ${rate(result.unsteered.decodeTokPerS)} tok/s: ${JSON.stringify(result.unsteered.text ?? result.unsteered.message)}`);
  for (const item of result.steered) {
    console.log(
      `  ${item.steering}: ${item.ok ? `${rate(item.decodeTokPerS)} tok/s, ${item.differs ? "differs" : "SAME"}: ${JSON.stringify(item.text)}` : `${item.code}: ${item.message}`}`,
    );
  }
  if (result.fork) {
    const fork = result.fork;
    console.log(
      `  fork at ${fork.at} onto ${fork.alt}: ${fork.ok ? `prefix ${fork.prefixKept ? "kept" : "LOST"}, alternative ${fork.altAt ? "placed" : "MISSING"}: ${JSON.stringify(fork.text)}` : `${fork.code}: ${fork.message}`}`,
    );
  }
  if (result.spanned) {
    const item = result.spanned;
    console.log(`  ${item.steering} over [0, 4): ${item.ok ? JSON.stringify(item.text) : `${item.code}: ${item.message}`}`);
  }
  for (const [name, outcome] of Object.entries(result.units ?? {})) {
    if (outcome === null) continue;
    if (!outcome.ok) {
      console.log(`  units ${name}: ${outcome.status} ${outcome.code}: ${outcome.message}`);
      continue;
    }
    const value = outcome.value === undefined ? outcome : outcome.value;
    console.log(`  units ${name}: ${JSON.stringify(value).slice(0, 360)}`);
  }
  for (const [name, outcome] of Object.entries(result.refusals)) {
    console.log(`  refusal ${name}: ${outcome.ok ? "ANSWERED" : `${outcome.status} ${outcome.code}: ${outcome.message}`}`);
  }
}

/** A native manifold folder as the app's manifold service details it, in the local namespace:
 *  what `manifolds.get` hands the fitter (its nodes' statements, roles and kinds, fit mode and
 *  hyperparameters, template reference). */
async function nativeManifoldDetail(folder) {
  const manifest = JSON.parse(await readFile(resolve(folder, "manifold.json"), "utf8"));
  const files = (await readdir(resolve(folder, "nodes"))).filter((name) => name.endsWith(".json")).sort();
  if (files.length !== manifest.nodes.length) throw new Error(`${folder}: ${files.length} node files for ${manifest.nodes.length} nodes`);
  const statements = await Promise.all(files.map(async (name) => JSON.parse(await readFile(resolve(folder, "nodes", name), "utf8"))));
  return {
    namespace: "local",
    name: manifest.name,
    description: manifest.description,
    source: "local",
    tags: manifest.tags ?? [],
    template_ref: manifest.template_ref ?? null,
    fit_mode: manifest.fit_mode,
    is_discover: manifest.fit_mode !== "authored",
    domain: manifest.domain ?? {},
    domain_label: "",
    intrinsic_dim: 0,
    min_nodes: null,
    node_count: manifest.nodes.length,
    node_labels: manifest.nodes.map((node) => node.label),
    node_coords: [],
    node_roles: manifest.nodes.map((node) => node.role ?? null),
    node_kinds: manifest.nodes.map((node) => node.kind ?? null),
    hyperparams: manifest.hyperparams ?? {},
    fitted_models: [],
    tensor_variants: {},
    fitted_for_session: false,
    stale: false,
    resolved_fit_mode: null,
    nodes: manifest.nodes.map((node, index) => ({
      label: node.label,
      coords: node.coords ?? null,
      statements: statements[index],
      role: node.role ?? null,
    })),
  };
}

async function serveFile(request, response, path) {
  let size;
  try {
    size = (await stat(path)).size;
  } catch {
    response.writeHead(404).end();
    return;
  }
  const type = extname(path) === ".json" ? "application/json" : "application/octet-stream";
  const range = /^bytes=(\d+)-(\d*)$/u.exec(request.headers.range ?? "");
  if (range) {
    const start = Number(range[1]);
    const end = range[2] === "" ? size - 1 : Math.min(Number(range[2]), size - 1);
    response.writeHead(206, {
      "Content-Type": type,
      "Content-Length": end - start + 1,
      "Content-Range": `bytes ${start}-${end}/${size}`,
      "Accept-Ranges": "bytes",
    });
    createReadStream(path, { start, end }).pipe(response);
    return;
  }
  response.writeHead(200, { "Content-Type": type, "Content-Length": size, "Accept-Ranges": "bytes" });
  createReadStream(path).pipe(response);
}

function parseArguments(argv) {
  const parsed = {
    spec: null, catalog: null, models: [], expressions: [], out: null, channel: "chromium", compile: false, only: false, probe: null,
    fit: null, fitOut: null,
    timeoutMs: 1_200_000, maxTokens: 24, prompt: "Write one sentence about the sea.",
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const value = argv[index + 1];
    if (flag === "--spec") parsed.spec = resolve(value);
    else if (flag === "--catalog") parsed.catalog = resolve(value);
    else if (flag === "--model") parsed.models.push(value);
    else if (flag === "--expression") parsed.expressions.push(value);
    else if (flag === "--only") {
      parsed.only = true;
      index -= 1;
    } else if (flag === "--compile") {
      parsed.compile = true;
      index -= 1;
    } else if (flag === "--probe") {
      const [selector, name] = value.split(":");
      parsed.probe = { selector, name: name ?? selector };
    }
    else if (flag === "--out") parsed.out = resolve(value);
    else if (flag === "--fit") parsed.fit = resolve(value);
    else if (flag === "--fit-out") parsed.fitOut = resolve(value);
    else if (flag === "--channel") parsed.channel = value;
    else if (flag === "--max-tokens") parsed.maxTokens = Number(value);
    else if (flag === "--prompt") parsed.prompt = value;
    else if (flag === "--timeout-ms") parsed.timeoutMs = Number(value);
    else throw new Error(`unknown argument ${flag}`);
    index += 1;
  }
  if ((parsed.fit === null) !== (parsed.fitOut === null)) throw new Error("--fit and --fit-out go together");
  if (!parsed.spec || !parsed.catalog) {
    throw new Error("usage: melatonin-app-check.mjs --spec RELEASE_SPEC.json --catalog CATALOG.json [--model ID]... [--expression EXPR]... [--out FILE]");
  }
  return parsed;
}
