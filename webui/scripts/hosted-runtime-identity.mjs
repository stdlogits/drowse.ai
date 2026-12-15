#!/usr/bin/env node
// A lock model's identities, as the catalog carries them: the model identity packs, context
// profiles and saved sessions bind (`modelIdentitySha256`), and the runtime identity (model and
// engine) device load records bind. `MODEL_ID` prints the record pack builders read
// (`browser-runtime/build_hosted_packs.py --runtime-identity`): the model identity and its digest.

import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { WIRE_FORMAT, pendingRuntimeModel } from "./runtime-lock-document.mjs";

/** The model identity of a lock entry (contracts.ts `ModelIdentity`); throws while it is
 *  pending (no converted revision or weights digest yet). */
export function lockedModelIdentity(runtimeLock, modelId) {
  const lock = runtimeLock?.models?.find((entry) => entry.id === modelId);
  if (!lock) throw new Error(`unknown runtime-lock model ${String(modelId)}`);
  if (pendingRuntimeModel(lock)) {
    throw new Error(`${modelId}'s model identity is pending (no converted revision or weights digest)`);
  }
  return {
    sourceModel: lock.sourceRepository,
    sourceRevision: lock.sourceRevision,
    weightFormat: lock.weightFormat,
    weightsSha256: lock.weightsSha256,
    tokenizerSha256: lock.tokenizerSha256,
    tokenizerConfigSha256: lock.tokenizerConfigSha256,
    chatTemplateSha256: lock.chatTemplateSha256,
    wireFormat: runtimeLock.wireFormat ?? WIRE_FORMAT,
    hiddenSize: lock.hiddenSize,
    layerMap: [...lock.layerMap],
  };
}

/** The whole runtime identity of a lock entry on the lock's engine. */
export function lockedRuntimeIdentity(runtimeLock, modelId) {
  return { model: lockedModelIdentity(runtimeLock, modelId), engine: { ...runtimeLock.engine } };
}

/** The catalog's digest (`modelIdentitySha256`, `runtimeIdentitySha256` in
 *  `src/lib/runtime/catalog.ts`). */
export function digestCanonical(value) {
  return createHash("sha256").update(canonicalJson(value)).digest("hex");
}

/** A model identity bound to a context size (`ModelContextProfile.bindingSha256`). */
export function contextBindingSha256(modelIdentitySha256, contextTokens) {
  return digestCanonical({ contextTokens, modelIdentitySha256 });
}

/** The context binding packs published before melatonin carry (the MLC runtime identity). */
export function legacyContextBindingSha256(legacyRuntimeIdentitySha256, contextTokens) {
  return digestCanonical({ contextTokens, runtimeIdentitySha256: legacyRuntimeIdentitySha256 });
}

/** `weightsSha256` of a model's files (`{path, role, sha256}`): the digest of the sorted
 *  `{path, sha256}` list of its configuration, weight_manifest and weight files. */
export function weightsSha256(files) {
  return digestCanonical(
    files
      .filter((file) => ["configuration", "weight_manifest", "weight"].includes(file.role))
      .map((file) => ({ path: file.path, sha256: file.sha256 }))
      .sort((left, right) => (left.path < right.path ? -1 : left.path > right.path ? 1 : 0)),
  );
}

function canonicalJson(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  return `{${Object.entries(value)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([key, entry]) => `${JSON.stringify(key)}:${canonicalJson(entry)}`)
    .join(",")}}`;
}

/** The lock's offered models as the catalog verifier takes them (`CatalogRuntimeLockModel`, as
 *  `src/hosted/runtime/distributionConfig.ts` builds them for the app): pending models are left
 *  out, since they are not offered. */
export function catalogRuntimeLockModels(runtimeLock) {
  if (!Array.isArray(runtimeLock?.models) || runtimeLock.models.length === 0) {
    throw new Error("runtime lock has no catalog models");
  }
  return runtimeLock.models.filter((model) => !pendingRuntimeModel(model)).map((model) => ({
    modelType: model.modelType === "base" ? "base" : "chat",
    runtimeIdentity: lockedRuntimeIdentity(runtimeLock, model.id),
    thinkingProfile: model.thinkingProfile,
    convertedRepository: model.convertedRepository,
    convertedRevision: model.convertedRevision,
    contextProfiles: [...model.contextProfiles],
    prefillChunkSize: model.prefillChunkSize,
    legacyRuntimeIdentitySha256: model.legacyRuntimeIdentitySha256,
  }));
}

/** What pack builders bind: `{modelId, runtimeIdentity, runtimeIdentitySha256}`, where the
 *  identity is the model identity and the digest its `modelIdentitySha256` (the record keeps the
 *  field names the Python builder reads). */
export function runtimeIdentityRecord(runtimeLock, modelId) {
  const runtimeIdentity = lockedModelIdentity(runtimeLock, modelId);
  return { modelId, runtimeIdentity, runtimeIdentitySha256: digestCanonical(runtimeIdentity) };
}

async function main(args) {
  const positional = [];
  let lockPath = fileURLToPath(new URL("../../browser-runtime/runtime-lock.json", import.meta.url));
  let output = null;
  for (let index = 0; index < args.length; index += 1) {
    if (args[index] === "--runtime-lock" || args[index] === "--output") {
      const value = args[index + 1];
      if (!value || value.startsWith("--")) throw new Error(`${args[index]} requires a path`);
      if (args[index] === "--runtime-lock") lockPath = resolve(value);
      else output = resolve(value);
      index += 1;
    } else {
      positional.push(args[index]);
    }
  }
  if (positional.length !== 1) {
    throw new Error("usage: hosted-runtime-identity.mjs MODEL_ID [--runtime-lock PATH] [--output FILE]");
  }
  const runtimeLock = JSON.parse(await readFile(lockPath, "utf8"));
  const text = `${JSON.stringify(runtimeIdentityRecord(runtimeLock, positional[0]), null, 2)}\n`;
  if (output === null) process.stdout.write(text);
  else await writeFile(output, text);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  main(process.argv.slice(2)).catch((error) => {
    process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
    process.exitCode = 1;
  });
}
