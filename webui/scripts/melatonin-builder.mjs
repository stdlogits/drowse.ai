// The node side of the pack builders that run a model on melatonin in headless Chromium
// (build-hosted-whitener, build-hosted-sae, capture-hosted-residuals): the model directory checked
// against the runtime lock, the model identity the outputs bind, and the server route the worker's
// `HttpRangeWeightSource` reads the files through (melatonin-builder-runtime.ts).

import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { extname, resolve } from "node:path";
import { loadModelFileLayout, readModelDirectory } from "./hosted-model-directory.mjs";
import { lockedModelExecutionProfiles } from "./hosted-model-profiles.mjs";
import { digestCanonical, lockedModelIdentity } from "./hosted-runtime-identity.mjs";
import { pendingRuntimeModel } from "./runtime-lock-document.mjs";

/** Where the worker's weight source reads the model's files. */
export const BUILDER_MODEL_ROUTE = "/model/";
// melatonin and drowse-core find their wasm beside their module (`new URL(…, import.meta.url)`),
// which vite's dependency prebundle would move away from.
// A function: vite writes into the options it is given.
export function builderOptimizeDeps() {
  return { exclude: ["@stdlogits/drowse", "@stdlogits/melatonin"] };
}

/**
 * The lock model `modelId` and its files in `modelDirectory` (a publish directory, or a snapshot of
 * the published repository: files the weight format's layout does not name are ignored), checked
 * against the lock. A pending model (no converted revision or weights digest yet) is built from the
 * directory's own weights digest, so packs can be built from a converted model before it is
 * uploaded; its model identity does not name the converted revision.
 *
 * Returns `{lock, files, weightsSha256, modelIdentity, modelIdentitySha256, executionProfiles,
 * model}`, where `model` is what the worker loads (`BuilderModel` in melatonin-builder-runtime.ts).
 */
export async function prepareBuilderModel(runtimeLock, modelId, modelDirectory) {
  const lock = runtimeLock.models.find((entry) => entry.id === modelId);
  if (!lock) throw new Error(`unknown runtime-lock model ${modelId}`);
  const directory = resolve(modelDirectory);
  const { files, weightsSha256 } = await readModelDirectory(directory, lock, await loadModelFileLayout());
  const pending = pendingRuntimeModel(lock);
  // lockedModelIdentity is the one definition of a model identity; a pending entry lends it the
  // directory's weights digest (the converted revision is not part of the identity).
  const modelIdentity = lockedModelIdentity(pending
    ? { ...runtimeLock, models: [{ ...lock, convertedRevision: "0".repeat(40), weightsSha256 }] }
    : runtimeLock, modelId);
  const executionProfiles = lockedModelExecutionProfiles(lock);
  return {
    lock,
    directory,
    pending,
    files,
    weightsSha256,
    modelIdentity,
    modelIdentitySha256: digestCanonical(modelIdentity),
    executionProfiles,
    model: {
      modelId,
      modelType: lock.modelType === "base" ? "base" : "chat",
      weightFormat: lock.weightFormat,
      prefillChunkSize: executionProfiles.prefillChunkSize,
      hiddenSize: lock.hiddenSize,
      layerMap: [...lock.layerMap],
    },
  };
}

/** Serve `GET`/`HEAD` `/model/<path>` for one of `files` from `directory`, honouring a single
 *  `Range`; anything else under the route is a 404 (melatonin probes optional files with HEAD).
 *  Returns false when `pathname` is not under the route. */
export async function serveBuilderModelFile(request, response, pathname, directory, files) {
  if (!pathname.startsWith(BUILDER_MODEL_ROUTE)) return false;
  const requested = decodeURIComponent(pathname.slice(BUILDER_MODEL_ROUTE.length));
  const file = files.find((candidate) => candidate.path === requested);
  if (file === undefined || (request.method !== "GET" && request.method !== "HEAD")) {
    response.writeHead(404).end();
    return true;
  }
  const path = resolve(directory, file.path);
  const size = (await stat(path)).size;
  if (size !== file.bytes) throw new Error(`${file.path} changed size since it was verified`);
  const type = extname(path) === ".json" ? "application/json" : "application/octet-stream";
  const range = /^bytes=(\d+)-(\d*)$/u.exec(request.headers.range ?? "");
  if (range) {
    const start = Number(range[1]);
    const end = range[2] === "" ? size - 1 : Math.min(Number(range[2]), size - 1);
    if (start > end) {
      response.writeHead(416, { "Content-Range": `bytes */${size}` }).end();
      return true;
    }
    response.writeHead(206, {
      "Content-Type": type,
      "Content-Length": end - start + 1,
      "Content-Range": `bytes ${start}-${end}/${size}`,
      "Accept-Ranges": "bytes",
    });
    if (request.method === "HEAD") response.end();
    else createReadStream(path, { start, end }).pipe(response);
    return true;
  }
  response.writeHead(200, { "Content-Type": type, "Content-Length": size, "Accept-Ranges": "bytes" });
  if (request.method === "HEAD") response.end();
  else createReadStream(path).pipe(response);
  return true;
}

/** Cross-origin isolation for the builder page (the fitting worker's shared memory). */
export function isolateResponse(response) {
  for (const [name, value] of Object.entries({
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
  })) response.setHeader(name, value);
}
