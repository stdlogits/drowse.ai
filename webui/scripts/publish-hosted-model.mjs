#!/usr/bin/env node
// Publishes one converted model (an f16 directory from `browser-runtime/convert_f16_artifacts.py`)
// to its converted repository at a new revision. The directory holds exactly the model's files as
// melatonin reads them (`MODEL_FILE_LAYOUT`) and the converter's `lock-entry.json`, which is not
// uploaded; its tokenizer side and shape must be the lock's. Without `--upload` it checks the
// directory and the repository and prints the digest the lock will carry.
//
//   node publish-hosted-model.mjs MODEL_ID DIRECTORY [--runtime-lock LOCK.json] [--upload]
//   node publish-hosted-model.mjs MODEL_ID SNAPSHOT --record REVISION [--runtime-lock LOCK.json]
//
// With `--upload` it writes the revision it published and the directory's weights digest into the
// lock it read (browser-runtime/runtime-lock.json unless `--runtime-lock` names another).
// `--record` does the same for a model published some other way: SNAPSHOT is the converted
// repository at REVISION (it may hold licenses and packs beside the model files), and the
// repository must serve every model file at that commit.

import { publishedRuntimeLock, readRuntimeLock, writeRuntimeLock } from "./runtime-lock-document.mjs";
import { execFile } from "node:child_process";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { uploadCommitRevision } from "./hugging-face-upload.mjs";
import { loadModelFileLayout, readModelDirectory } from "./hosted-model-directory.mjs";

const exec = promisify(execFile);
const runtimeLockUrl = new URL("../../browser-runtime/runtime-lock.json", import.meta.url);
/** The converter's record of what it wrote; kept beside the model files, not published. */
export const PUBLISH_SIDECARS = Object.freeze(["lock-entry.json"]);

const USAGE = "usage: node publish-hosted-model.mjs MODEL_ID DIRECTORY [--runtime-lock LOCK.json] [--upload | --record REVISION]";
const COMMIT = /^[0-9a-f]{40}$/u;

/** `--runtime-lock` names the lock to read and, after an upload or a record, write. */
export function parseArguments(args) {
  const values = [];
  let upload = false;
  let runtimeLock = null;
  let record = null;
  for (let index = 0; index < args.length; index += 1) {
    if (args[index] === "--upload") upload = true;
    else if (args[index] === "--runtime-lock" || args[index] === "--record") {
      const flag = args[index];
      const value = args[++index];
      if (!value || value.startsWith("--")) throw new Error(USAGE);
      if (flag === "--runtime-lock") {
        if (runtimeLock !== null) throw new Error(USAGE);
        runtimeLock = resolve(value);
      } else {
        if (record !== null || !COMMIT.test(value)) throw new Error(USAGE);
        record = value;
      }
    } else if (args[index].startsWith("--")) throw new Error(USAGE);
    else values.push(args[index]);
  }
  if (values.length !== 2 || (upload && record !== null)) throw new Error(USAGE);
  return { modelId: values[0], directory: resolve(values[1]), upload, record, runtimeLock };
}

/** The checked model files of a directory about to be published (`readModelDirectory`, strict):
 *  a pending lock entry takes whatever weights the directory holds, a published one only its own. */
export async function validatePublishDirectory(directory, model, layout) {
  return readModelDirectory(directory, model, layout ?? await loadModelFileLayout(), {
    strict: true,
    sidecars: PUBLISH_SIDECARS,
  });
}

/**
 * Records `modelId` as published at `revision` in the lock at `lockPath`: its converted revision,
 * and the weights digest of `snapshot`, the converted repository at that revision (read as a
 * snapshot: licenses, packs and links to blobs are fine). The tokenizer side and shape must be the
 * lock's; the weights may be new. When `servedPaths` is given (the repository's files at that
 * revision), every model file must be among them. Nothing is written if a check fails. Returns the
 * snapshot's model files and weights digest.
 */
export async function recordPublishedModel(lockPath, modelId, snapshot, revision, { servedPaths = null, layout } = {}) {
  if (!COMMIT.test(revision)) throw new Error(`${modelId} revision ${String(revision)} is not a commit`);
  const { value: runtimeLock } = await readRuntimeLock(lockPath);
  const model = runtimeLock.models?.find((candidate) => candidate.id === modelId);
  if (!model) throw new Error(`unknown runtime model: ${modelId}`);
  const read = await readModelDirectory(snapshot, model, layout ?? await loadModelFileLayout(), { fill: true });
  const unserved = servedPaths === null ? [] : read.files.filter((file) => !servedPaths.has(file.path));
  if (unserved.length > 0) {
    throw new Error(`${model.convertedRepository} at ${revision} does not serve ${unserved.map((file) => file.path).join(", ")}`);
  }
  await writeRuntimeLock(lockPath, publishedRuntimeLock(runtimeLock, modelId, {
    convertedRevision: revision,
    weightsSha256: read.weightsSha256,
  }));
  return { files: read.files, weightsSha256: read.weightsSha256 };
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  const lockPath = options.runtimeLock ?? fileURLToPath(runtimeLockUrl);
  const { value: runtimeLock } = await readRuntimeLock(lockPath);
  const model = runtimeLock.models?.find((candidate) => candidate.id === options.modelId);
  if (!model) throw new Error(`unknown runtime model: ${options.modelId}`);
  if (options.record !== null) {
    const info = publicRepository(await modelInfo(model.convertedRepository, options.record), model);
    if (info.sha !== options.record) {
      throw new Error(`${model.convertedRepository} has no commit ${options.record}`);
    }
    const servedPaths = new Set((info.siblings ?? []).map((sibling) => sibling.rfilename));
    const recorded = await recordPublishedModel(lockPath, options.modelId, options.directory, options.record, { servedPaths });
    console.log(JSON.stringify({
      repository: model.convertedRepository,
      revision: options.record,
      files: recorded.files.length,
      weightsSha256: recorded.weightsSha256,
      runtimeLock: lockPath,
    }));
    return;
  }
  const checked = await validatePublishDirectory(options.directory, model);
  const info = publicRepository(await modelInfo(model.convertedRepository), model);
  const summary = {
    repository: model.convertedRepository,
    weightFormat: model.weightFormat,
    files: checked.files.length,
    bytes: checked.files.reduce((sum, file) => sum + file.bytes, 0),
    weightsSha256: checked.weightsSha256,
  };
  if (!options.upload) {
    console.log(JSON.stringify({ ...summary, checked: true, currentRevision: info.sha }));
    return;
  }
  // The upload adds this format's files; earlier revisions keep serving what they published to the
  // builds that read them there. The catalog lists only this format's files.
  const uploaded = await exec("hf", [
    "upload",
    model.convertedRepository,
    options.directory,
    ".",
    "--type",
    "model",
    ...PUBLISH_SIDECARS.flatMap((name) => ["--exclude", name]),
    "--commit-message",
    `publish ${options.modelId} ${model.weightFormat} weights`,
    "--format",
    "json",
  ], { encoding: "utf8" });
  const revision = uploadCommitRevision(uploaded.stdout, model.convertedRepository);
  await writeRuntimeLock(lockPath, publishedRuntimeLock(runtimeLock, options.modelId, {
    convertedRevision: revision,
    weightsSha256: checked.weightsSha256,
  }));
  console.log(JSON.stringify({ ...summary, revision, runtimeLock: lockPath }));
}

async function modelInfo(repository, revision = null) {
  const response = await exec("hf", [
    "models", "info", repository,
    ...(revision === null ? [] : ["--revision", revision]),
    "--expand", "sha,private,gated,siblings", "--format", "json",
  ], { encoding: "utf8" });
  return JSON.parse(response.stdout);
}

function publicRepository(info, model) {
  if (info.private === true || info.gated === true || info.gated === "auto" || info.gated === "manual") {
    throw new Error(`hosted repository must be public and ungated: ${model.convertedRepository}`);
  }
  return info;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().catch((error) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  });
}
