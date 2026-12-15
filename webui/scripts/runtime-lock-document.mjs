// The browser runtime lock (schema 3): the engine build drowse.ai ships (melatonin and
// drowse-core, by version and wasm sha256) and every model it may load, by the identity melatonin
// reads. A model whose convertedRevision or weightsSha256 is null is pending: the app does not
// offer it, so a catalog that lists it does not parse. `publish-hosted-model.mjs --upload` fills
// both from the revision it publishes.

import { randomUUID } from "node:crypto";
import { readFile, rename, rm, writeFile } from "node:fs/promises";

export const RUNTIME_LOCK_SCHEMA_VERSION = 3;
export const WIRE_FORMAT = "melatonin-hook-program-v1";
export const WEIGHT_FORMATS = Object.freeze(["safetensors-f16", "mlc-q4f32_1"]);
export const LOCK_ARCHITECTURES = Object.freeze(["gemma3_text", "qwen3", "gpt2", "gpt_neox", "qwen3_5"]);
const BASE_ARCHITECTURES = ["gpt2", "gpt_neox", "qwen3_5"];
const SHA256 = /^[0-9a-f]{64}$/;
const COMMIT = /^[0-9a-f]{40}$/;
const VERSION = /^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$/;

export async function readRuntimeLock(path) {
  const bytes = await readFile(path);
  if (bytes.byteLength > 1024 * 1024) throw new Error("runtime lock exceeds 1048576 bytes");
  let value;
  try {
    value = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch (error) {
    throw new Error("runtime lock is not valid UTF-8 JSON", { cause: error });
  }
  validateRuntimeLock(value);
  return { bytes, value };
}

export function validateRuntimeLock(value) {
  exactKeys(value, ["$schema", "schemaVersion", "status", "engine", "wireFormat", "models"], "runtime lock");
  if (
    value.$schema !== "./runtime-lock.schema.json" ||
    value.schemaVersion !== RUNTIME_LOCK_SCHEMA_VERSION ||
    !["feasibility-required", "verified"].includes(value.status) ||
    value.wireFormat !== WIRE_FORMAT
  ) throw new Error("runtime lock has an unsupported schema or wire format");
  validateEngine(value.engine);
  if (!Array.isArray(value.models) || value.models.length < 1) {
    throw new Error("runtime lock must contain at least one model");
  }
  const modelIds = new Set();
  for (const model of value.models) {
    validateRuntimeModel(model);
    if (modelIds.has(model.id)) throw new Error(`runtime lock repeats model ${model.id}`);
    modelIds.add(model.id);
  }
}

export function validateEngine(value) {
  exactKeys(
    value,
    ["engine", "melatoninVersion", "melatoninWasmSha256", "drowseCoreVersion", "drowseCoreWasmSha256"],
    "runtime lock engine",
  );
  if (
    value.engine !== "melatonin" ||
    typeof value.melatoninVersion !== "string" || !VERSION.test(value.melatoninVersion) ||
    typeof value.drowseCoreVersion !== "string" || !VERSION.test(value.drowseCoreVersion) ||
    !isSha256(value.melatoninWasmSha256) || !isSha256(value.drowseCoreWasmSha256)
  ) throw new Error("runtime lock engine is invalid");
}

/** `runtimeLock` with `modelId` published: its converted revision and the weights digest of the
 *  files at that revision. Returns a new, validated lock. */
export function publishedRuntimeLock(runtimeLock, modelId, { convertedRevision, weightsSha256 }) {
  validateRuntimeLock(runtimeLock);
  const published = structuredClone(runtimeLock);
  const model = published.models.find((entry) => entry.id === modelId);
  if (!model) throw new Error(`unknown runtime-lock model ${String(modelId)}`);
  model.convertedRevision = convertedRevision;
  model.weightsSha256 = weightsSha256;
  validateRuntimeLock(published);
  return published;
}

/** The lock file's text: two-space JSON with arrays of numbers on one line, as it is committed. */
export function formatRuntimeLock(runtimeLock) {
  return `${JSON.stringify(runtimeLock, null, 2).replace(
    /\[\n\s+([-\d.,\s]+?)\n\s+\]/g,
    (_, items) => `[${items.trim().split(/,\s*/).join(", ")}]`,
  )}\n`;
}

/** Replaces the lock file at `path` with `runtimeLock` (validated), atomically. */
export async function writeRuntimeLock(path, runtimeLock) {
  validateRuntimeLock(runtimeLock);
  const stage = `${path}.partial-${randomUUID()}`;
  try {
    await writeFile(stage, formatRuntimeLock(runtimeLock), { flag: "wx" });
    await rename(stage, path);
  } catch (error) {
    await rm(stage, { force: true });
    throw error;
  }
}

/** Whether a lock model is pending: converted, but not yet published at a revision. */
export function pendingRuntimeModel(model) {
  return model.convertedRevision === null || model.weightsSha256 === null;
}

function validateRuntimeModel(value) {
  exactKeys(value, [
    "id",
    "architecture",
    "weightFormat",
    "thinkingProfile",
    "sourceRepository",
    "sourceRevision",
    "convertedRepository",
    "convertedRevision",
    "weightsSha256",
    "tokenizerSha256",
    "tokenizerConfigSha256",
    "chatTemplateSha256",
    "hiddenSize",
    "layerMap",
    "contextProfiles",
    "prefillChunkSize",
    ...("modelType" in value ? ["modelType"] : []),
  ], `runtime lock model ${String(value?.id)}`);
  if (
    typeof value.id !== "string" || !/^[a-z0-9][a-z0-9._-]{0,63}$/.test(value.id) ||
    !LOCK_ARCHITECTURES.includes(value.architecture) ||
    !WEIGHT_FORMATS.includes(value.weightFormat) ||
    (value.modelType !== undefined && !["chat", "base"].includes(value.modelType)) ||
    (BASE_ARCHITECTURES.includes(value.architecture) && value.modelType !== "base") ||
    !/^[^/\s]+\/[^/\s]+$/.test(value.sourceRepository) ||
    !COMMIT.test(value.sourceRevision) ||
    typeof value.convertedRepository !== "string" ||
    !/^[^/\s]+\/drowse-web-[^/\s]+$/.test(value.convertedRepository) ||
    !nullablePattern(value.convertedRevision, COMMIT) ||
    !nullablePattern(value.weightsSha256, SHA256) ||
    (value.convertedRevision === null) !== (value.weightsSha256 === null) ||
    !isSha256(value.tokenizerSha256) ||
    !isSha256(value.tokenizerConfigSha256) ||
    !nullablePattern(value.chatTemplateSha256, SHA256) ||
    !Number.isSafeInteger(value.hiddenSize) || value.hiddenSize < 1
  ) throw new Error(`runtime lock model ${String(value.id)} is invalid`);
  if (value.thinkingProfile !== null) {
    exactKeys(value.thinkingProfile, [
      "start",
      "end",
      "startsInThinking",
      "startTokenIds",
      "endTokenIds",
    ], `runtime lock model ${value.id} thinking profile`);
    if (
      !boundedText(value.thinkingProfile.start, 1, 256) ||
      !boundedText(value.thinkingProfile.end, 1, 256) ||
      typeof value.thinkingProfile.startsInThinking !== "boolean" ||
      !tokenIds(value.thinkingProfile.startTokenIds) ||
      !tokenIds(value.thinkingProfile.endTokenIds)
    ) throw new Error(`runtime lock model ${value.id} thinking profile is invalid`);
  }
  if (
    !Array.isArray(value.layerMap) || value.layerMap.length === 0 ||
    value.layerMap.some((layer, index) =>
      !Number.isSafeInteger(layer) || layer < 0 || (index > 0 && layer <= value.layerMap[index - 1]))
  ) throw new Error(`runtime lock model ${value.id} layer map is invalid`);
  if (
    !Array.isArray(value.contextProfiles) || value.contextProfiles.length < 1 ||
    value.contextProfiles.some((context) => ![1024, 2048, 4096].includes(context)) ||
    (value.architecture === "gpt2" && value.contextProfiles.some((context) => context > 1024)) ||
    new Set(value.contextProfiles).size !== value.contextProfiles.length
  ) throw new Error(`runtime lock model ${value.id} context profiles are invalid`);
  // No melatonin forward carries more rows than the smallest context the model is offered at.
  if (
    !Number.isSafeInteger(value.prefillChunkSize) || value.prefillChunkSize < 1 ||
    value.prefillChunkSize > Math.min(...value.contextProfiles)
  ) throw new Error(`runtime lock model ${value.id} prefill chunk size is invalid`);
}

function exactKeys(value, expected, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${label} must be an object`);
  }
  const actual = Object.keys(value).sort();
  const wanted = [...expected].sort();
  if (
    actual.length !== wanted.length ||
    actual.some((key, index) => key !== wanted[index])
  ) throw new Error(`${label} has unknown or missing fields`);
}

function nullablePattern(value, pattern) {
  return value === null || (typeof value === "string" && pattern.test(value));
}

function isSha256(value) {
  return typeof value === "string" && SHA256.test(value);
}

function boundedText(value, minimum, maximum) {
  return typeof value === "string" &&
    value.length >= minimum && value.length <= maximum;
}

function tokenIds(value) {
  return Array.isArray(value) && value.length >= 1 && value.length <= 32 &&
    value.every((tokenId) => Number.isSafeInteger(tokenId) && tokenId >= 0);
}
