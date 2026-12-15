// The browser runtime lock and the catalog the app ships: the lock's structure and each model's
// fields, its engine build against the installed melatonin and drowse-core packages, the committed
// browser-runtime/catalog.json parsed against it by the app's own parser, and the CSP's connect
// sources. A lock may carry pending models (published neither at a revision nor with a weights
// digest); the app does not offer them, so a catalog that lists one does not parse. `--release`
// also refuses an empty catalog. Run directly (`node scripts/check-runtime-lock.mjs [--release]`);
// the other exports serve the release tools.

import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import { thinkingProfile } from "./hosted-model-profiles.mjs";
import { pendingRuntimeModel, validateRuntimeLock } from "./runtime-lock-document.mjs";
import { hostedConnectOrigins } from "./hugging-face-origins.mjs";

const repositoryRoot = fileURLToPath(new URL("../../", import.meta.url));
/** Where the engine build's packages and wasm binaries are installed. */
export const ENGINE_PACKAGES = Object.freeze({
  melatonin: {
    manifest: "node_modules/@stdlogits/melatonin/package.json",
    wasm: "node_modules/@stdlogits/melatonin/dist/wasm/melatonin_wasm_bg.wasm",
  },
  drowseCore: {
    manifest: "node_modules/@stdlogits/drowse/package.json",
    wasm: "node_modules/@stdlogits/drowse/crates/drowse-core-wasm/dist/drowse_core_wasm_bg.wasm",
  },
});

/** The ids of the lock's pending models. */
export function pendingRuntimeModels(runtime) {
  return (runtime.models ?? []).filter(pendingRuntimeModel).map((model) => model.id);
}

/** The engine build installed in `root` (`node_modules` beside the workspace lock). */
export async function installedEngine(root = repositoryRoot) {
  const read = (path) => readFile(new URL(path, pathToFileURL(root.endsWith("/") ? root : `${root}/`)));
  const digest = async (path) => createHash("sha256").update(await read(path)).digest("hex");
  const [melatonin, drowse] = await Promise.all([
    read(ENGINE_PACKAGES.melatonin.manifest).then((bytes) => JSON.parse(bytes.toString("utf8"))),
    read(ENGINE_PACKAGES.drowseCore.manifest).then((bytes) => JSON.parse(bytes.toString("utf8"))),
  ]);
  return {
    engine: "melatonin",
    melatoninVersion: melatonin.version,
    melatoninWasmSha256: await digest(ENGINE_PACKAGES.melatonin.wasm),
    drowseCoreVersion: drowse.version,
    drowseCoreWasmSha256: await digest(ENGINE_PACKAGES.drowseCore.wasm),
  };
}

/** Throws when the lock's engine is not the installed build, naming each field that differs. */
export function validateInstalledEngine(locked, installed) {
  const differing = Object.keys(locked).filter((key) => locked[key] !== installed[key]);
  if (differing.length > 0) {
    throw new Error(`runtime lock engine differs from the installed build: ${
      differing.map((key) => `${key} locks ${locked[key]}, installed ${installed[key]}`).join("; ")
    }`);
  }
}

export function parseArguments(args) {
  if (args.some((argument) => argument !== "--release") || args.length > 1) {
    throw new Error("usage: node check-runtime-lock.mjs [--release]");
  }
  return { release: args.length === 1 };
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  const read = (path) => readFile(new URL(path, import.meta.url), "utf8");
  const lock = JSON.parse(await read("../../browser-runtime/runtime-lock.json"));
  const catalog = JSON.parse(await read("../../browser-runtime/catalog.json"));

  validateRuntimeLock(lock);
  for (const model of lock.models) {
    const expectedThinking = model.architecture === "qwen3"
      ? { start: "<think>", end: "</think>", startsInThinking: false, startTokenIds: [151667], endTokenIds: [151668] }
      : null;
    if (JSON.stringify(thinkingProfile(model.thinkingProfile)) !== JSON.stringify(expectedThinking)) {
      throw new Error(`${model.id} has an unexpected thinking-token profile`);
    }
    if (model.contextProfiles.some((profile, index) => index > 0 && profile <= model.contextProfiles[index - 1])) {
      throw new Error(`${model.id} context profiles must be unique and sorted`);
    }
  }
  validateInstalledEngine(lock.engine, await installedEngine());
  const pending = pendingRuntimeModels(lock);
  if (lock.status === "verified" && pending.length === lock.models.length) {
    throw new Error("verified browser runtime lock offers no model");
  }
  // Imported late: it starts Vite to load the app's parser.
  const { parseWithAppParser } = await import("./build-hosted-catalog.mjs");
  const parsed = await parseWithAppParser(catalog, lock);
  if (options.release && parsed.models.length === 0) {
    throw new Error("a release cannot ship an empty catalog: build it with build-hosted-catalog.mjs RELEASE_SPEC");
  }
  validateHostedConnectSources(await read("../public-hosted/_headers"));
  console.log(`Browser runtime lock: ${lock.status}, melatonin ${lock.engine.melatoninVersion}, drowse-core ${lock.engine.drowseCoreVersion}`);
  if (pending.length > 0) console.log(`Pending models (not offered): ${pending.join(", ")}`);
  console.log(`Catalog: ${parsed.models.map((model) => model.id).join(", ") || "empty"}`);
}

/** The CSP's connect-src is the app's own origin and exactly the origins it fetches from:
 *  Hugging Face and its download redirect, and Neuronpedia (hugging-face-origins.mjs). */
export function validateHostedConnectSources(headers) {
  const match = /(?:^|;)\s*connect-src\s+([^;\n]+)/m.exec(headers);
  if (!match) throw new Error("hosted CSP has no connect-src directive");
  const actual = new Set(match[1].trim().split(/\s+/));
  const expected = new Set(["'self'", ...hostedConnectOrigins()]);
  if (actual.size !== expected.size || [...actual].some((source) => !expected.has(source))) {
    throw new Error("hosted CSP connect-src does not match the download and description sources");
  }
}

export function runtimeLockIdentitySha256(runtime) {
  if (!runtime || typeof runtime !== "object" || Array.isArray(runtime)) {
    throw new Error("browser runtime lock identity must be an object");
  }
  const { status: _status, ...identity } = runtime;
  return digestCanonical(identity);
}

export function digestCanonical(value) {
  return createHash("sha256").update(canonicalJson(value)).digest("hex");
}

function canonicalJson(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  return `{${Object.entries(value)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([key, entry]) => `${JSON.stringify(key)}:${canonicalJson(entry)}`)
    .join(",")}}`;
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  await main();
}
