#!/usr/bin/env node
// Publishes one converted model (an f16 directory from `browser-runtime/convert_f16_artifacts.py`)
// to its converted repository at a new revision. The directory holds exactly the model's files as
// melatonin reads them (`MODEL_FILE_LAYOUT`) and the converter's `lock-entry.json`, which is not
// uploaded; its tokenizer side and shape must be the lock's. Without `--upload` it checks the
// directory and the repository and prints the digest the lock will carry.
//
//   node publish-hosted-model.mjs MODEL_ID DIRECTORY [--runtime-lock CANDIDATE.json] [--upload]
//
// After uploading, `prepare-hosted-candidate-lock.mjs` fills the lock entry from the same
// directory and the revision printed here.

import { readRuntimeLock } from "./runtime-lock-document.mjs";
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

const USAGE = "usage: node publish-hosted-model.mjs MODEL_ID DIRECTORY [--runtime-lock CANDIDATE.json] [--upload]";

/** `--runtime-lock` names a candidate lock (prepare-hosted-candidate-lock.mjs). */
export function parseArguments(args) {
  const values = [];
  let upload = false;
  let runtimeLock = null;
  for (let index = 0; index < args.length; index += 1) {
    if (args[index] === "--upload") upload = true;
    else if (args[index] === "--runtime-lock") {
      const value = args[++index];
      if (!value || value.startsWith("--") || runtimeLock !== null) throw new Error(USAGE);
      runtimeLock = resolve(value);
    } else if (args[index].startsWith("--")) throw new Error(USAGE);
    else values.push(args[index]);
  }
  if (values.length !== 2) throw new Error(USAGE);
  return { modelId: values[0], directory: resolve(values[1]), upload, runtimeLock };
}

/** The checked model files of a directory about to be published (`readModelDirectory`, strict):
 *  a pending lock entry takes whatever weights the directory holds, a published one only its own. */
export async function validatePublishDirectory(directory, model, layout) {
  return readModelDirectory(directory, model, layout ?? await loadModelFileLayout(), {
    strict: true,
    sidecars: PUBLISH_SIDECARS,
  });
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  const { value: runtimeLock } = await readRuntimeLock(options.runtimeLock ?? fileURLToPath(runtimeLockUrl));
  const model = runtimeLock.models?.find((candidate) => candidate.id === options.modelId);
  if (!model) throw new Error(`unknown runtime model: ${options.modelId}`);
  const checked = await validatePublishDirectory(options.directory, model);
  const info = await modelInfo(model.convertedRepository);
  if (info.private === true || info.gated === true || info.gated === "auto" || info.gated === "manual") {
    throw new Error(`hosted repository must be public and ungated: ${model.convertedRepository}`);
  }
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
  // The repository keeps what earlier revisions published (the MLC files, the core pack), which
  // deployed builds still read at those revisions; the catalog lists only this format's files.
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
  console.log(JSON.stringify({ ...summary, revision }));
}

async function modelInfo(repository) {
  const response = await exec("hf", [
    "models", "info", repository,
    "--expand", "sha,private,gated", "--format", "json",
  ], { encoding: "utf8" });
  return JSON.parse(response.stdout);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().catch((error) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  });
}
