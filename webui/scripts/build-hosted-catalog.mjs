#!/usr/bin/env node
// Builds the catalog the app ships, browser-runtime/catalog.json, from a release spec and the
// runtime lock:
//
//   node build-hosted-catalog.mjs RELEASE_SPEC.json
//
// The spec names each model's snapshot of its converted repository at the locked revision and its
// packs' directories; every file is read and digested, every pack validated, and the document is
// checked with the app's own parser (`parseCatalog`) before it replaces the committed file.

import { createHash, randomUUID } from "node:crypto";
import { execFile } from "node:child_process";
import { createReadStream } from "node:fs";
import {
  lstat,
  opendir,
  readFile,
  rename,
  rm,
  stat,
  writeFile,
} from "node:fs/promises";
import { dirname, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { createServer } from "vite";
import { RELEASE_POLICY_KINDS } from "./hosted-instrument-release-policy.mjs";
import { loadModelFileLayout, readModelDirectory } from "./hosted-model-directory.mjs";
import {
  catalogRuntimeLock,
  contextBindingSha256,
  digestCanonical,
  lockedModelIdentity,
} from "./hosted-runtime-identity.mjs";
import { pendingRuntimeModel } from "./runtime-lock-document.mjs";

const runtimeLockUrl = new URL("../../browser-runtime/runtime-lock.json", import.meta.url);
/** Where the catalog the app imports at build time lives. */
export const CATALOG_PATH = fileURLToPath(new URL("../../browser-runtime/catalog.json", import.meta.url));
/** The notice Gemma's terms ask to travel with the weights (the converted repository's NOTICE.txt). */
export const GEMMA_NOTICE =
  "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms";
const webuiRoot = fileURLToPath(new URL("..", import.meta.url));
const COMMIT = /^[0-9a-f]{40}$/;
const SHA256 = /^[0-9a-f]{64}$/;
const PACK_MANIFEST = "hosted-pack-artifacts.json";
const exec = promisify(execFile);
const coreValidatorUrl = new URL("./validate-hosted-core-pack.mjs", import.meta.url);
const instrumentValidatorUrl = new URL("./validate-hosted-instrument-pack.mjs", import.meta.url);

export function parseArguments(args) {
  if (args.length !== 1 || args[0].startsWith("--")) {
    throw new Error("usage: node build-hosted-catalog.mjs RELEASE_SPEC");
  }
  return { specPath: resolve(args[0]) };
}

export async function prepareCatalog(
  spec,
  runtimeLock,
  specDirectory,
  semanticValidator = validatePackSemantics,
) {
  exactKeys(spec, ["schemaVersion", "models"], "release spec");
  if (spec.schemaVersion !== 1) throw new Error("release spec schemaVersion must be 1");
  if (!Array.isArray(spec.models) || spec.models.length === 0) {
    throw new Error("release spec must contain models");
  }
  const models = [];
  const layout = await loadModelFileLayout();
  for (const entry of spec.models) {
    models.push(await prepareModel(entry, runtimeLock, specDirectory, semanticValidator, layout));
  }
  if (new Set(models.map((model) => model.id)).size !== models.length) {
    throw new Error("release spec repeats a model id");
  }
  return { models };
}

async function prepareModel(entry, runtimeLock, specDirectory, semanticValidator, layout) {
  exactKeys(entry, [
    "id", "variantId", "tier", "displayName", "description", "license",
    "languages", "modelDirectory", "contextProfiles", "requirements", "packs",
    ...("modelType" in entry ? ["modelType"] : []),
  ], "release model");
  const lock = runtimeLock.models?.find((candidate) => candidate.id === entry.id);
  if (!lock) throw new Error(`unknown runtime model ${String(entry.id)}`);
  if ((entry.modelType ?? "chat") !== (lock.modelType ?? "chat")) {
    throw new Error(`${lock.id} model type differs from its runtime lock`);
  }
  if (pendingRuntimeModel(lock)) {
    throw new Error(`${lock.id} is pending: it has no published converted revision and weights digest`);
  }
  // The directory is the converted repository at the locked revision (a snapshot holds its packs,
  // licenses and earlier formats too): the variant's files are the ones melatonin reads.
  const modelDirectory = resolvePortable(specDirectory, entry.modelDirectory, `${lock.id} modelDirectory`);
  const read = await readModelDirectory(modelDirectory, lock, layout);
  const modelIdentity = lockedModelIdentity(runtimeLock, lock.id);
  const modelIdentitySha256 = digestCanonical(modelIdentity);
  const license = await modelLicense(entry.license, lock, modelDirectory);
  const contextProfiles = prepareContextProfiles(entry.contextProfiles, lock, modelIdentitySha256);
  const requirements = prepareRequirements(entry.requirements, lock.id);
  // The binding is derived, not declared: melatonin binds each weight tensor whole, so admission
  // (adapter limits at least this) implies the weights upload.
  requirements.limits.maxBufferSize = read.largestWeightBindingBytes;
  requirements.limits.maxStorageBufferBindingSize = read.largestWeightBindingBytes;
  const baseUrl = `https://huggingface.co/${lock.convertedRepository}/resolve/${lock.convertedRevision}/`;
  const files = read.files.map((file) => catalogFile(file, lock.convertedRevision, baseUrl));
  if (!Array.isArray(entry.packs) || entry.packs.length === 0) {
    throw new Error(`${lock.id} has no required core pack`);
  }
  const packs = [];
  // A units pack validates through the R and S lens packs it binds, so they load beside it.
  const lensDirectories = entry.packs
    .filter((pack) => pack?.kind === "jlens" || pack?.kind === "slens")
    .map((pack) => resolvePortable(specDirectory, pack.directory, `${lock.id} pack directory`));
  const coreDirectory = entry.packs.find((pack) => pack?.kind === "core");
  for (const pack of entry.packs) {
    packs.push(await preparePack(
      pack,
      specDirectory,
      lock,
      modelIdentitySha256,
      contextProfiles,
      semanticValidator,
      pack?.kind === "units" ? lensDirectories : [],
      pack?.kind === "units" && coreDirectory !== undefined
        ? resolvePortable(specDirectory, coreDirectory.directory, `${lock.id} core pack directory`)
        : null,
    ));
  }
  const requiredCore = packs.filter((pack) => pack.kind === "core" && pack.required);
  if (requiredCore.length !== 1) {
    throw new Error(`${lock.id} must have exactly one required core pack`);
  }
  if (entry.modelType !== "base" && !packs.some((pack) => pack.kind === "jlens")) {
    throw new Error(`${lock.id} must include an existing compatible R-lens pack`);
  }
  if (entry.modelType !== undefined && !["chat", "base"].includes(entry.modelType)) {
    throw new Error(`${lock.id} modelType must be chat or base`);
  }
  for (const profile of contextProfiles) {
    const compatible = (kind) => packs.filter((pack) =>
      pack.kind === kind && pack.compatibleContextBindingSha256.includes(profile.bindingSha256)
    );
    for (const [kind, label] of [["sae", "SAE"], ["slens", "S-lens"], ["units", "units"]]) {
      if (compatible(kind).length > 1) {
        throw new Error(
          `${lock.id} context ${profile.contextTokens} has multiple compatible ${label} packs`,
        );
      }
    }
    if (compatible("units").length === 1 && (compatible("slens").length !== 1 || compatible("jlens").length === 0)) {
      throw new Error(`${lock.id} context ${profile.contextTokens} has a units pack without its R and S lens packs`);
    }
  }
  return {
    id: nonempty(entry.id, `${lock.id} id`),
    ...(entry.modelType !== undefined ? { modelType: entry.modelType } : {}),
    displayName: nonempty(entry.displayName, `${lock.id} displayName`),
    description: text(entry.description, `${lock.id} description`),
    sourceUrl: `https://huggingface.co/${lock.sourceRepository}`,
    license,
    languages: stringList(entry.languages, `${lock.id} languages`),
    variants: [{
      id: nonempty(entry.variantId, `${lock.id} variantId`),
      tier: tier(entry.tier, lock.id),
      thinkingProfile: lock.thinkingProfile,
      contextProfiles,
      downloadBytes: sumBytes(files),
      requiredCorePackBytes: requiredCore[0].bytes,
      requirements,
      modelIdentity,
      modelIdentitySha256,
      files,
      packs,
    }],
  };
}

/** The model's license as the app shows it: the spec's name, a link to the license text in the
 *  converted repository at the locked revision, and, for Gemma, the notice its terms ask to travel
 *  with the weights. The directory is that repository's snapshot, so the linked file and the
 *  notice are read from it. */
export async function modelLicense(name, lock, modelDirectory) {
  const gemma = nonempty(name, `${lock.id} license`) === "Gemma";
  const path = gemma ? "GEMMA-TERMS.html" : "LICENSE.model";
  await requireFile(resolve(modelDirectory, path), `${lock.id} ${path}`);
  if (gemma) {
    const notice = await readFile(resolve(modelDirectory, "NOTICE.txt"), "utf8");
    if (!notice.split(/\r?\n/u).some((line) => line.trim() === GEMMA_NOTICE)) {
      throw new Error(`${lock.id} NOTICE.txt does not carry the Gemma notice`);
    }
  }
  return {
    name,
    url: `https://huggingface.co/${lock.convertedRepository}/blob/${lock.convertedRevision}/${path}`,
    notice: gemma ? GEMMA_NOTICE : null,
  };
}

function prepareContextProfiles(value, lock, modelIdentitySha256) {
  if (!Array.isArray(value) || value.length === 0) {
    throw new Error(`${lock.id} has no context profiles`);
  }
  const profiles = value.map((profile) => {
    exactKeys(profile, [
      "contextTokens", "minimumCalibrationScore", "minimumDeviceMemoryGiB",
      "expectedPrefillTokensPerSecond", "expectedDecodeTokensPerSecond", "measuredDevices",
    ], `${lock.id} context profile`);
    if (!lock.contextProfiles.includes(profile.contextTokens)) {
      throw new Error(`${lock.id} context ${String(profile.contextTokens)} is not runtime-locked`);
    }
    return {
      ...profile,
      bindingSha256: contextBindingSha256(modelIdentitySha256, profile.contextTokens),
    };
  });
  if (
    new Set(profiles.map((profile) => profile.contextTokens)).size !== profiles.length ||
    profiles.length !== lock.contextProfiles.length ||
    lock.contextProfiles.some((tokens) => !profiles.some((profile) => profile.contextTokens === tokens))
  ) {
    throw new Error(`${lock.id} context profiles do not close the runtime lock`);
  }
  return profiles;
}

async function preparePack(
  entry,
  specDirectory,
  lock,
  modelIdentitySha256,
  contextProfiles,
  semanticValidator,
  companions = [],
  coreStatistics = null,
) {
  exactKeys(entry, [
    "id", "kind", "displayName", "license", "directory", "sourceRepository",
    "sourceRevision", "required", "compatibleContextTokens",
  ], `${lock.id} pack`);
  if (!["core", "jlens", "slens", "units", "sae"].includes(entry.kind)) {
    throw new Error(`${lock.id} pack kind is invalid`);
  }
  if (typeof entry.required !== "boolean" || (entry.kind === "core") !== entry.required) {
    throw new Error(`${lock.id} core packs must be required and instruments optional`);
  }
  if (
    entry.required &&
    (entry.sourceRepository !== lock.convertedRepository || entry.sourceRevision !== lock.convertedRevision)
  ) {
    throw new Error(`${lock.id} required core pack must share the immutable model revision`);
  }
  if (!entry.required && entry.sourceRepository !== `${lock.convertedRepository}-instruments`) {
    throw new Error(`${lock.id} optional instruments must use the provisioned instrument repository`);
  }
  if (!COMMIT.test(entry.sourceRevision ?? "")) {
    throw new Error(`${lock.id} pack has no immutable source revision`);
  }
  const directory = resolvePortable(specDirectory, entry.directory, `${lock.id} pack directory`);
  const manifest = await validatePackDirectory(directory);
  await semanticValidator(lock.id, entry.kind, directory, undefined, companions, coreStatistics);
  const baseUrl = `https://huggingface.co/${entry.sourceRepository}/resolve/${entry.sourceRevision}/`;
  const files = manifest.files.map((file) => catalogFile(
    { ...file, role: entry.kind === "core" ? "core_pack" : "instrument" },
    entry.sourceRevision,
    baseUrl,
  ));
  const compatibleContextBindingSha256 = contextTokens(entry.compatibleContextTokens, lock.id)
    .map((tokens) => {
      const profile = contextProfiles.find((candidate) => candidate.contextTokens === tokens);
      if (!profile) throw new Error(`${lock.id} pack names an unknown context ${tokens}`);
      return profile.bindingSha256;
    });
  return {
    id: nonempty(entry.id, `${lock.id} pack id`),
    kind: entry.kind,
    displayName: nonempty(entry.displayName, `${lock.id} pack displayName`),
    license: nonempty(entry.license, `${lock.id} pack license`),
    sourceRepository: nonempty(entry.sourceRepository, `${lock.id} pack sourceRepository`),
    sourceRevision: entry.sourceRevision,
    bytes: sumBytes(files),
    required: entry.required,
    modelIdentitySha256,
    compatibleContextBindingSha256,
    files,
  };
}

export async function validatePackSemantics(
  modelId, kind, directory, runner = exec, companions = [], coreStatistics = null,
) {
  const args = kind === "core"
    ? [fileURLToPath(coreValidatorUrl), modelId, directory]
    : [
        fileURLToPath(instrumentValidatorUrl), modelId, kind, directory,
        ...(RELEASE_POLICY_KINDS.includes(kind) ? ["--release"] : []),
        ...companions.flatMap((companion) => ["--with", companion]),
        ...(coreStatistics === null ? [] : ["--core-statistics", coreStatistics]),
      ];
  try {
    await runner(process.execPath, args, { encoding: "utf8" });
  } catch (error) {
    throw new Error(`${modelId} ${kind} pack failed semantic validation`, { cause: error });
  }
}

export async function validatePackDirectory(directory) {
  await requireDirectory(directory, "pack directory");
  const manifestInfo = await lstat(resolve(directory, PACK_MANIFEST));
  if (!manifestInfo.isFile() || manifestInfo.isSymbolicLink()) {
    throw new Error(`${PACK_MANIFEST} is not a regular file`);
  }
  const manifest = JSON.parse(await readFile(resolve(directory, PACK_MANIFEST), "utf8"));
  exactKeys(manifest, ["schemaVersion", "files"], PACK_MANIFEST);
  if (manifest.schemaVersion !== 1 || !Array.isArray(manifest.files) || manifest.files.length === 0) {
    throw new Error(`${PACK_MANIFEST} is invalid`);
  }
  const files = [];
  for (const file of manifest.files) {
    exactKeys(file, ["path", "bytes", "sha256"], "pack artifact");
    const path = portablePath(file.path, "pack artifact path");
    if (!positiveInteger(file.bytes)) throw new Error(`pack artifact byte count is invalid for ${path}`);
    const absolute = resolve(directory, path);
    const info = await lstat(absolute);
    if (!info.isFile() || info.isSymbolicLink() || info.size !== file.bytes) {
      throw new Error(`pack artifact size differs for ${path}`);
    }
    const digest = await sha256(absolute);
    if (!SHA256.test(file.sha256 ?? "") || digest !== file.sha256) {
      throw new Error(`pack artifact digest differs for ${path}`);
    }
    files.push({ path, bytes: file.bytes, sha256: file.sha256 });
  }
  if (new Set(files.map((file) => file.path)).size !== files.length) {
    throw new Error(`${PACK_MANIFEST} repeats a file path`);
  }
  const actual = [];
  await collectRegularFiles(directory, directory, actual);
  actual.sort((left, right) => left.localeCompare(right));
  const declared = files.map((file) => file.path).sort((left, right) => left.localeCompare(right));
  if (
    actual.length !== declared.length ||
    actual.some((path, index) => path !== declared[index])
  ) throw new Error(`${PACK_MANIFEST} does not exactly close the pack directory`);
  return { schemaVersion: 1, files };
}

async function collectRegularFiles(root, directory, result) {
  for await (const entry of await opendir(directory)) {
    if (directory === root && entry.name === PACK_MANIFEST) continue;
    const absolute = resolve(directory, entry.name);
    const info = await lstat(absolute);
    if (info.isSymbolicLink()) throw new Error(`pack directory contains a symbolic link: ${entry.name}`);
    if (info.isDirectory()) {
      await collectRegularFiles(root, absolute, result);
      continue;
    }
    if (!info.isFile()) throw new Error(`pack directory contains a special file: ${entry.name}`);
    result.push(relative(root, absolute).split(sep).join("/"));
  }
}

function catalogFile(file, revision, baseUrl) {
  const path = portablePath(file.path, "catalog file path");
  return {
    path,
    role: file.role,
    url: `${baseUrl}${path.split("/").map(encodeURIComponent).join("/")}`,
    revision,
    bytes: file.bytes,
    sha256: file.sha256,
  };
}

export function prepareRequirements(value, modelId) {
  exactKeys(value, ["features", "limits"], `${modelId} requirements`);
  if (!Array.isArray(value.features) || value.features.some((entry) => typeof entry !== "string")) {
    throw new Error(`${modelId} required features are invalid`);
  }
  if (!value.limits || typeof value.limits !== "object" || Array.isArray(value.limits)) {
    throw new Error(`${modelId} required limits are invalid`);
  }
  // The buffer limits are the model's derived weight binding, never declared.
  for (const name of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
    if (Object.hasOwn(value.limits, name)) {
      throw new Error(`${modelId} ${name} is derived from its weights and cannot be declared`);
    }
  }
  for (const [name, minimum] of Object.entries(value.limits)) {
    if (!Number.isSafeInteger(minimum) || minimum < 0) {
      throw new Error(`${modelId} ${name} must be a non-negative integer`);
    }
  }
  return { features: [...value.features], limits: { ...value.limits } };
}

/** Parses `document` against `runtimeLock` with the app's own parser (`parseCatalog` in
 *  src/lib/runtime/catalog.ts), as the app does when it loads; throws what the app would. */
export async function parseWithAppParser(document, runtimeLock) {
  const server = await createServer({
    root: webuiRoot,
    configFile: false,
    appType: "custom",
    logLevel: "silent",
    server: { middlewareMode: true, watch: null },
  });
  try {
    const { parseCatalog } = await server.ssrLoadModule("/src/lib/runtime/catalog.ts");
    return parseCatalog(document, catalogRuntimeLock(runtimeLock));
  } finally {
    await server.close();
  }
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  const [runtimeLock, spec] = await Promise.all([
    readFile(runtimeLockUrl, "utf8").then(JSON.parse),
    readFile(options.specPath, "utf8").then(JSON.parse),
  ]);
  const document = await prepareCatalog(spec, runtimeLock, dirname(options.specPath));
  await parseWithAppParser(document, runtimeLock);
  const stage = `${CATALOG_PATH}.partial-${randomUUID()}`;
  try {
    await writeFile(stage, `${JSON.stringify(document, null, 2)}\n`, { flag: "wx" });
    await rename(stage, CATALOG_PATH);
  } catch (error) {
    await rm(stage, { force: true });
    throw error;
  }
  console.log(JSON.stringify({
    output: CATALOG_PATH,
    models: document.models.length,
    files: document.models.flatMap((model) => model.variants.flatMap((variant) => [
      ...variant.files,
      ...variant.packs.flatMap((pack) => pack.files),
    ])).length,
  }));
}

function exactKeys(value, expected, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${label} must be an object`);
  }
  const actual = Object.keys(value).sort();
  const wanted = [...expected].sort();
  if (actual.length !== wanted.length || actual.some((key, index) => key !== wanted[index])) {
    throw new Error(`${label} has unknown or missing fields`);
  }
}

function portablePath(value, label) {
  const result = nonempty(value, label);
  const parts = result.split("/");
  if (
    result.startsWith("/") || result.includes("\\") || result.includes("\0") ||
    /^[A-Za-z]:/.test(result) || parts.some((part) => !part || part === "." || part === "..")
  ) throw new Error(`${label} is unsafe`);
  return result;
}

function resolvePortable(root, value, label) {
  const relative = portablePath(value, label);
  const result = resolve(root, relative);
  const prefix = root.endsWith("/") ? root : `${root}/`;
  if (!result.startsWith(prefix)) throw new Error(`${label} escapes the release spec directory`);
  return result;
}

function contextTokens(value, label) {
  if (
    !Array.isArray(value) || value.length === 0 ||
    value.some((entry) => !positiveInteger(entry)) || new Set(value).size !== value.length
  ) throw new Error(`${label} pack context list is invalid`);
  return value;
}

function stringList(value, label) {
  if (!Array.isArray(value) || value.length === 0 || value.some((entry) => !nonempty(entry, label))) {
    throw new Error(`${label} must be a non-empty string list`);
  }
  return [...value];
}

function tier(value, label) {
  if (!["fastest", "balanced", "quality"].includes(value)) {
    throw new Error(`${label} tier is invalid`);
  }
  return value;
}

function sumBytes(files) {
  const total = files.reduce((sum, file) => sum + file.bytes, 0);
  if (!Number.isSafeInteger(total) || total < 1) throw new Error("catalog byte total is invalid");
  return total;
}

function positiveInteger(value) {
  return Number.isSafeInteger(value) && value > 0;
}

function text(value, label) {
  if (typeof value !== "string") throw new Error(`${label} must be a string`);
  return value;
}

function nonempty(value, label) {
  const result = text(value, label);
  if (!result) throw new Error(`${label} must not be empty`);
  return result;
}

async function sha256(path) {
  const digest = createHash("sha256");
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest("hex");
}

async function requireDirectory(path, label) {
  const info = await lstat(path);
  if (!info.isDirectory() || info.isSymbolicLink()) throw new Error(`${label} is not a regular directory`);
}

/** A file of a model directory, which may be a Hugging Face cache snapshot of links to blobs. */
async function requireFile(path, label) {
  let info;
  try {
    info = await stat(path);
  } catch (error) {
    if (error?.code === "ENOENT") throw new Error(`${label} is missing from the model directory`);
    throw error;
  }
  if (!info.isFile()) throw new Error(`${label} is not a regular file`);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().catch((error) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  });
}
