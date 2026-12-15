#!/usr/bin/env node
// Fills a runtime-lock model from its converted files. The lock carries every value a conversion
// does not produce (architecture, weight format, source pin, tokenizer side, shape, contexts,
// prefill chunk, legacy alias); a pending model has a null `convertedRevision` and
// `weightsSha256` until its files are published:
//
//   node prepare-hosted-candidate-lock.mjs MODEL_ID MODEL_DIR OUTPUT.json \
//     [--base LOCK.json] [--converted-revision SHA]
//
// reads MODEL_DIR (the directory `publish-hosted-model.mjs` uploaded, or a snapshot of the
// converted repository at the revision), refuses it when its tokenizer side or shape differ from
// the lock, and writes a candidate with `weightsSha256` and, once the publisher returns it,
// `convertedRevision` filled. `--base` chains models into one candidate; the output must not exist.
//
//   node prepare-hosted-candidate-lock.mjs --adopt CANDIDATE.json
//
// writes the candidate to browser-runtime/runtime-lock.json as `verified`. A verified lock may
// still carry pending models (not offered); `check-runtime-lock.mjs --release` refuses them.

import { randomUUID } from "node:crypto";
import { access, link, mkdir, rename, rm, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { pendingRuntimeModels, runtimeLockIdentitySha256 } from "./check-runtime-lock.mjs";
import { loadModelFileLayout, readModelDirectory } from "./hosted-model-directory.mjs";
import { readRuntimeLock, validateRuntimeLock } from "./runtime-lock-document.mjs";

const repositoryRoot = fileURLToPath(new URL("../../", import.meta.url));
const repositoryRuntimeLockPath = resolve(repositoryRoot, "browser-runtime/runtime-lock.json");

const USAGE =
  "usage: node prepare-hosted-candidate-lock.mjs MODEL_ID MODEL_DIR OUTPUT.json " +
  "[--base LOCK.json] [--converted-revision SHA] | --adopt CANDIDATE.json";

export function parseArguments(args) {
  if (args[0] === "--adopt") {
    if (args.length !== 2 || args[1].startsWith("--")) throw new Error(USAGE);
    return { adopt: resolve(args[1]) };
  }
  const positional = [];
  const options = { basePath: repositoryRuntimeLockPath, convertedRevision: null };
  for (let index = 0; index < args.length; index += 1) {
    const argument = args[index];
    if (argument === "--base" || argument === "--converted-revision") {
      const value = args[++index];
      if (!value || value.startsWith("--")) throw new Error(USAGE);
      if (argument === "--base") options.basePath = resolve(value);
      else options.convertedRevision = value;
    } else if (argument.startsWith("--")) {
      throw new Error(USAGE);
    } else {
      positional.push(argument);
    }
  }
  if (positional.length !== 3) throw new Error(USAGE);
  if (options.convertedRevision !== null && !/^[0-9a-f]{40}$/.test(options.convertedRevision)) {
    throw new Error("--converted-revision must be a 40-character commit");
  }
  return {
    modelId: positional[0],
    modelDirectory: resolve(positional[1]),
    outputPath: resolve(positional[2]),
    ...options,
  };
}

/** `modelId` filled from its read model files (`readModelDirectory`): `weightsSha256`, and
 *  `convertedRevision` when given. New weights at an unnamed revision leave the model pending
 *  (the old revision does not hold them). Returns a new, validated lock. */
export function deriveCandidateRuntimeLock(runtimeLock, modelId, { weightsSha256, convertedRevision = null }) {
  validateRuntimeLock(runtimeLock);
  const candidate = structuredClone(runtimeLock);
  const pin = candidate.models.find((model) => model.id === modelId);
  if (!pin) throw new Error(`unknown runtime-lock model ${modelId}`);
  if (!/^[0-9a-f]{64}$/.test(weightsSha256 ?? "")) throw new Error(`${modelId} weights digest is invalid`);
  if (convertedRevision !== null) {
    pin.convertedRevision = convertedRevision;
    pin.weightsSha256 = weightsSha256;
  } else if (weightsSha256 !== pin.weightsSha256) {
    pin.convertedRevision = null;
    pin.weightsSha256 = null;
  }
  candidate.status = "feasibility-required";
  validateRuntimeLock(candidate);
  return candidate;
}

/** The lock `--adopt` writes: the candidate as `verified`. */
export function adoptedRuntimeLock(candidate) {
  validateRuntimeLock(candidate);
  const adopted = { ...structuredClone(candidate), status: "verified" };
  validateRuntimeLock(adopted);
  return adopted;
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  if (options.adopt) {
    const { value } = await readRuntimeLock(options.adopt);
    const adopted = adoptedRuntimeLock(value);
    await replaceFile(repositoryRuntimeLockPath, `${JSON.stringify(adopted, null, 2)}\n`);
    console.log(JSON.stringify({
      adopted: repositoryRuntimeLockPath,
      runtimeLockIdentitySha256: runtimeLockIdentitySha256(adopted),
      pending: pendingRuntimeModels(adopted),
    }));
    return;
  }
  await requireMissing(options.outputPath);
  const { value: base } = await readRuntimeLock(options.basePath);
  const pin = base.models.find((entry) => entry.id === options.modelId);
  if (!pin) throw new Error(`unknown runtime-lock model ${options.modelId}`);
  const read = await readModelDirectory(options.modelDirectory, pin, await loadModelFileLayout(), { fill: true });
  const candidate = deriveCandidateRuntimeLock(base, options.modelId, {
    weightsSha256: read.weightsSha256,
    convertedRevision: options.convertedRevision,
  });
  const model = candidate.models.find((entry) => entry.id === options.modelId);
  const bytes = `${JSON.stringify(candidate, null, 2)}\n`;
  const temporary = `${options.outputPath}.partial-${randomUUID()}`;
  await mkdir(dirname(options.outputPath), { recursive: true });
  try {
    await writeFile(temporary, bytes, { flag: "wx" });
    await link(temporary, options.outputPath);
    await rm(temporary);
  } catch (error) {
    await rm(temporary, { force: true });
    throw error;
  }
  console.log(JSON.stringify({
    modelId: options.modelId,
    outputPath: options.outputPath,
    weightsSha256: read.weightsSha256,
    convertedRevision: model.convertedRevision,
    pending: pendingRuntimeModels(candidate),
  }));
}

async function replaceFile(path, text) {
  const temporary = `${path}.partial-${randomUUID()}`;
  await writeFile(temporary, text, { flag: "wx" });
  await rename(temporary, path);
}

async function requireMissing(path) {
  try {
    await access(path);
  } catch (error) {
    if (error?.code === "ENOENT") return;
    throw error;
  }
  throw new Error(`candidate runtime-lock output already exists: ${path}`);
}

if (
  process.argv[1] &&
  pathToFileURL(process.argv[1]).href === import.meta.url
) {
  main().catch((error) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  });
}
