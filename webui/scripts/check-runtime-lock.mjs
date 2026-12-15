// The browser runtime lock and the distribution lock: their structure, each model's fields, the
// engine build against the installed melatonin and drowse-core packages, and the CSP's connect
// sources. A verified lock may carry pending models (published neither at a revision nor with a
// weights digest), which the app does not offer; `--release` refuses them. Run directly
// (`node scripts/check-runtime-lock.mjs [--release]`); the other exports serve the release tools.

import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import { thinkingProfile } from "./hosted-model-profiles.mjs";
import { pendingRuntimeModel, validateRuntimeLock } from "./runtime-lock-document.mjs";
import { CURRENT_CATALOG_URLS } from "./hosted-catalog-location.mjs";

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
  const distribution = JSON.parse(await read("../../browser-runtime/distribution-lock.json"));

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
  if (options.release && pending.length > 0) {
    throw new Error(`a release cannot ship pending models (publish them or remove them from the lock): ${pending.join(", ")}`);
  }
  validateDistribution(distribution);
  if (distribution.status === "verified" && lock.status !== "verified") {
    throw new Error("verified browser distribution requires a verified runtime");
  }
  validateHostedConnectSources(await read("../public-hosted/_headers"), distribution);
  console.log(`Browser runtime lock: ${lock.status}, melatonin ${lock.engine.melatoninVersion}, drowse-core ${lock.engine.drowseCoreVersion}`);
  if (pending.length > 0) console.log(`Pending models (not offered): ${pending.join(", ")}`);
  console.log(`Browser distribution lock: ${distribution.status}`);
}

function validateDistribution(value) {
  exactKeys(value, [
    "$schema",
    "schemaVersion",
    "status",
    "catalogUrl",
    "signatureUrl",
    "minimumAcceptedSequence",
    "publicKeys",
    "allowedCatalogRedirectOrigins",
    "allowedArtifactRedirectOrigins",
  ], "distribution lock");
  if (value.schemaVersion !== 1) throw new Error("unsupported distribution lock schema");
  if (!["feasibility-required", "verified"].includes(value.status)) {
    throw new Error("invalid browser distribution lock status");
  }
  // Each runtime generation reads its catalog at its own path (hosted-catalog-location.mjs).
  if (value.catalogUrl !== CURRENT_CATALOG_URLS.catalogUrl) throw new Error("unexpected browser catalog URL");
  if (value.signatureUrl !== CURRENT_CATALOG_URLS.signatureUrl) {
    throw new Error("unexpected browser catalog signature URL");
  }
  if (!Number.isSafeInteger(value.minimumAcceptedSequence) || value.minimumAcceptedSequence < 1) {
    throw new Error("invalid minimum accepted catalog sequence");
  }
  if (!Array.isArray(value.publicKeys) || value.publicKeys.length > 2) {
    throw new Error("browser catalog key ring must contain at most two keys");
  }
  const keyIds = new Set();
  for (const key of value.publicKeys) {
    exactKeys(key, ["keyId", "ed25519PublicKeyBase64"], "catalog public key");
    if (typeof key.keyId !== "string" || !key.keyId || keyIds.has(key.keyId)) {
      throw new Error("catalog public key IDs must be unique and non-empty");
    }
    keyIds.add(key.keyId);
    const decoded = Buffer.from(String(key.ed25519PublicKeyBase64), "base64");
    if (decoded.length !== 32 || decoded.toString("base64") !== key.ed25519PublicKeyBase64) {
      throw new Error(`catalog public key ${key.keyId} is invalid`);
    }
  }
  validateOrigins(value.allowedCatalogRedirectOrigins, "catalog redirect");
  validateOrigins(value.allowedArtifactRedirectOrigins, "artifact redirect");
  if (value.status === "verified") {
    if (value.publicKeys.length !== 2) throw new Error("verified distribution must embed current and next catalog keys");
    if (!value.allowedCatalogRedirectOrigins.some((origin) => origin === "https://huggingface.co")) {
      throw new Error("verified distribution must allow the catalog origin");
    }
    if (value.allowedArtifactRedirectOrigins.length === 0) {
      throw new Error("verified distribution must allow an artifact redirect origin");
    }
  }
}

function validateOrigins(values, label) {
  if (!Array.isArray(values) || new Set(values).size !== values.length) {
    throw new Error(`${label} origins must be a unique array`);
  }
  for (const value of values) {
    let url;
    try {
      url = new URL(value);
    } catch {
      throw new Error(`${label} origin is invalid`);
    }
    if (url.protocol !== "https:" || url.origin !== value) throw new Error(`${label} origin must be an HTTPS origin`);
  }
}

export function validateHostedConnectSources(headers, distributionLock) {
  const match = /(?:^|;)\s*connect-src\s+([^;\n]+)/m.exec(headers);
  if (!match) throw new Error("hosted CSP has no connect-src directive");
  const actual = new Set(match[1].trim().split(/\s+/));
  const expected = new Set([
    "'self'",
    "https://www.neuronpedia.org",
    ...distributionLock.allowedCatalogRedirectOrigins,
    ...distributionLock.allowedArtifactRedirectOrigins,
  ]);
  if (actual.size !== expected.size || [...actual].some((source) => !expected.has(source))) {
    throw new Error("hosted CSP connect-src does not match distribution and description sources");
  }
  if ([...actual].some((source) => source.includes("*"))) {
    throw new Error("hosted CSP connect-src must not contain wildcard origins");
  }
}

function exactKeys(value, keys, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} must be an object`);
  const actual = Object.keys(value).sort();
  const expected = [...keys].sort();
  if (actual.length !== expected.length || actual.some((key, index) => key !== expected[index])) {
    throw new Error(`${label} has unknown or missing fields`);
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
