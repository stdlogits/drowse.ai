#!/usr/bin/env node
// A lock model's identity, as the catalog carries it: the model identity packs, context profiles
// and saved sessions bind (`modelIdentitySha256`). The app pairs it with the engine it ships for
// the runtime identity device load records bind. `MODEL_ID` prints the record pack builders read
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

/** The catalog's digest (`modelIdentitySha256`, `runtimeIdentitySha256` in
 *  `src/lib/runtime/catalog.ts`). */
export function digestCanonical(value) {
  return createHash("sha256").update(canonicalJson(value)).digest("hex");
}

/** A model identity bound to a context size (`ModelContextProfile.bindingSha256`). */
export function contextBindingSha256(modelIdentitySha256, contextTokens) {
  return digestCanonical({ contextTokens, modelIdentitySha256 });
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

/** The lock as the catalog parser checks a catalog against it (`CatalogRuntimeLock`, as
 *  `src/hosted/runtime/runtimeLock.ts` builds it for the app): the engine, and the published
 *  models (a pending model is not offered, so a catalog that lists it is refused). */
export function catalogRuntimeLock(runtimeLock) {
  if (!Array.isArray(runtimeLock?.models) || runtimeLock.models.length === 0) {
    throw new Error("runtime lock has no models");
  }
  return {
    engine: { ...runtimeLock.engine },
    models: runtimeLock.models.filter((model) => !pendingRuntimeModel(model)).map((model) => ({
      modelType: model.modelType === "base" ? "base" : "chat",
      model: lockedModelIdentity(runtimeLock, model.id),
      thinkingProfile: model.thinkingProfile,
      convertedRepository: model.convertedRepository,
      convertedRevision: model.convertedRevision,
      contextProfiles: [...model.contextProfiles],
      prefillChunkSize: model.prefillChunkSize,
    })),
  };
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
