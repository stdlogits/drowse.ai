#!/usr/bin/env node
// The browser half of a cross-engine check of a converted model (capture schema 6): on melatonin,
// as the app loads it, every layer's residual at the requested positions of a fixed input, the
// greedy continuation of a raw prompt, and optionally how a capture row with named roles renders.
// The other half is a native reference over the same weights (for a q4f32_1 model, drowse on
// `browser-runtime/mlc_q4_torch.py`'s dequantized weights).

import { createHash } from "node:crypto";
import { createServer as createHttpServer } from "node:http";
import {
  access,
  mkdtemp,
  readFile,
  rename,
  rm,
  writeFile,
} from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { createServer as createViteServer } from "vite";
import { runtimeLockIdentitySha256 } from "./check-runtime-lock.mjs";
import {
  builderOptimizeDeps,
  isolateResponse,
  prepareBuilderModel,
  serveBuilderModelFile,
} from "./melatonin-builder.mjs";
import { launchReleaseToolContext, releaseToolGpuArgs } from "./release-tool-storage-quota.mjs";
import { readRuntimeLock } from "./runtime-lock-document.mjs";
import {
  CAPTURE_SCHEMA_VERSION,
  captureEnvelopeFailures,
  validNamedRoleCheck,
} from "./hosted-residual-capture-envelope.mjs";

const options = parseArguments(process.argv.slice(2));
if (options.help) {
  process.stdout.write(
    "Usage: npm run capture:hosted:residuals -- MODEL_ID MODEL_DIR INPUT.json OUTPUT_DIR\n" +
    "       [--browser-channel chromium] [--timeout-ms 600000] [--runtime-lock PATH]\n" +
    "MODEL_DIR holds the converted model's files (checked against the runtime lock, run on melatonin).\n" +
    "INPUT.json contains inputIds, positions, greedyPrompt, greedyMaxTokens and optionally namedRoleCheck.\n",
  );
  process.exit(0);
}
const webuiRoot = resolve(import.meta.dirname, "..");
const repositoryRoot = resolve(webuiRoot, "..");
const runtimeLockPath = options.runtimeLock
  ? resolve(options.runtimeLock)
  : resolve(repositoryRoot, "browser-runtime/runtime-lock.json");
const { bytes: runtimeLockBytes, value: runtimeLock } = await readRuntimeLock(runtimeLockPath);
const runtimeLockProvenance = {
  source: options.runtimeLock ? "override" : "repository",
  sha256: sha256(runtimeLockBytes),
  identity_sha256: runtimeLockIdentitySha256(runtimeLock),
};
const outputDirectory = resolve(options.outputDirectory);
await requireMissing(outputDirectory, "output directory");
const builder = await prepareBuilderModel(runtimeLock, options.modelId, options.modelDirectory);
const { lock } = builder;
const input = JSON.parse(await readFile(resolve(options.inputPath), "utf8"));
if (
  !Array.isArray(input.inputIds) || input.inputIds.length === 0 ||
  input.inputIds.some((value) => !Number.isSafeInteger(value) || value < 0) ||
  !Array.isArray(input.positions) || input.positions.length === 0 ||
  input.positions.some((value, index) =>
    !Number.isSafeInteger(value) || value < 0 || value >= input.inputIds.length ||
    (index > 0 && value <= input.positions[index - 1])
  ) || typeof input.greedyPrompt !== "string" || input.greedyPrompt.length === 0 ||
  !Number.isSafeInteger(input.greedyMaxTokens) || input.greedyMaxTokens < 1 ||
  input.greedyMaxTokens > 32 ||
  (input.namedRoleCheck !== undefined && !validNamedRoleCheck(input.namedRoleCheck))
) throw new Error("residual capture input IDs or positions are invalid");
let residualBytes;
const vite = await createViteServer({
  root: webuiRoot,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: builderOptimizeDeps(),
});
const server = createHttpServer(async (request, response) => {
  isolateResponse(response);
  try {
    const url = new URL(request.url ?? "/", "http://127.0.0.1");
    if (await serveBuilderModelFile(request, response, url.pathname, builder.directory, builder.files)) return;
    if (request.method === "GET" && url.pathname === "/") {
      return send(response, "<!doctype html><meta charset=utf-8><link rel=icon href=data:,>", "text/html");
    }
    if (request.method === "GET" && url.pathname === "/worker.js") {
      const transformed = await vite.transformRequest("/scripts/hosted-residual-capture.worker.ts");
      return send(response, transformed?.code ?? "worker transform failed", "text/javascript", transformed ? 200 : 500);
    }
    if (request.method === "POST" && url.pathname === "/capture") {
      if (url.searchParams.get("kind") !== "unsteered") {
        return send(response, "unknown capture kind", "text/plain", 400);
      }
      if (residualBytes !== undefined) return send(response, "capture already received", "text/plain", 409);
      residualBytes = await readBoundedBody(request, 512 * 1024 * 1024);
      return send(response, "ok", "text/plain");
    }
    vite.middlewares(request, response);
  } catch (error) {
    console.error(error);
    send(response, "Internal server error", "text/plain", 500);
  }
});
await new Promise((resolvePromise, reject) => {
  server.once("error", reject);
  server.listen(0, "127.0.0.1", resolvePromise);
});
const address = server.address();
if (!address || typeof address === "string") throw new Error("failed to bind residual capture server");
const origin = `http://127.0.0.1:${address.port}`;
const browser = await launchReleaseToolContext({
  headless: true,
  channel: options.browserChannel,
  args: releaseToolGpuArgs(),
});
let result;
try {
  const page = browser.page;
  page.setDefaultTimeout(options.timeoutMs);
  page.on("console", (message) => process.stderr.write(`browser ${message.type()}: ${message.text()}\n`));
  page.on("pageerror", (error) => process.stderr.write(`browser pageerror: ${error.message}\n`));
  page.on("worker", (worker) => {
    worker.on("console", (message) => process.stderr.write(`worker ${message.type()}: ${message.text()}\n`));
  });
  await page.goto(origin, { waitUntil: "load" });
  result = await page.evaluate(async ({ timeoutMs, payload }) => {
    const worker = new Worker("/worker.js", { type: "module" });
    return await new Promise((resolvePromise, reject) => {
      const timeout = setTimeout(() => {
        worker.terminate();
        reject(new Error(`residual capture timed out after ${timeoutMs} ms`));
      }, timeoutMs);
      worker.onerror = (event) => {
        clearTimeout(timeout);
        worker.terminate();
        reject(new Error(event.message || "residual capture worker failed"));
      };
      worker.onmessage = (event) => {
        if (event.data.type === "ready") {
          worker.postMessage(payload);
          return;
        }
        clearTimeout(timeout);
        worker.terminate();
        if (event.data.type === "error") reject(new Error(event.data.message));
        else resolvePromise(event.data.result);
      };
    });
  }, {
    timeoutMs: options.timeoutMs,
    payload: {
      type: "run",
      model: builder.model,
      modelIdentitySha256: builder.modelIdentitySha256,
      contextTokens: Math.max(...lock.contextProfiles),
      inputIds: input.inputIds,
      positions: input.positions,
      greedyPrompt: input.greedyPrompt,
      greedyMaxTokens: input.greedyMaxTokens,
      ...(input.namedRoleCheck === undefined
        ? {}
        : { namedRoleCheck: { row: input.namedRoleCheck.row } }),
    },
  });
} finally {
  await browser.close();
  await vite.close();
  await new Promise((resolvePromise) => server.close(resolvePromise));
}
const envelopeFailures = captureEnvelopeFailures({
  result,
  residualBytes,
  lock,
  input,
  expectedModelIdentitySha256: builder.modelIdentitySha256,
});
if (envelopeFailures.length > 0) {
  throw new Error(
    `browser residual capture returned an incompatible envelope:\n- ${envelopeFailures.join("\n- ")}`,
  );
}
const stage = await mkdtemp(join(dirname(outputDirectory), ".drowse-residual-"));
try {
  await writeFile(resolve(stage, "residuals.f32"), residualBytes);
  await writeFile(resolve(stage, "capture.json"), `${JSON.stringify({
    schema_version: CAPTURE_SCHEMA_VERSION,
    produced_at: new Date().toISOString(),
    model_id: options.modelId,
    model_identity_sha256: result.modelIdentitySha256,
    weights_sha256: builder.weightsSha256,
    engine: runtimeLock.engine,
    adapter: result.adapterName,
    runtime_lock: runtimeLockProvenance,
    layer_map: lock.layerMap,
    hidden_size: result.hiddenSize,
    input_ids: input.inputIds,
    positions: result.positions,
    residual_sha256: result.residualSha256,
    greedy: {
      prompt: result.greedyPrompt,
      input_ids: result.greedyInputIds,
      token_ids: result.greedyTokenIds,
      max_tokens: input.greedyMaxTokens,
    },
    ...(result.namedRolePrepared === undefined
      ? {}
      : {
          named_role_capture: {
            input_ids: result.namedRolePrepared.inputIds,
            position: result.namedRolePrepared.position,
          },
        }),
  }, null, 2)}\n`);
  await rename(stage, outputDirectory);
} catch (error) {
  await rm(stage, { recursive: true, force: true });
  throw error;
}
process.stdout.write(`${JSON.stringify({
  modelId: options.modelId,
  outputDirectory,
  layers: result.layerCount,
  positions: result.positions,
  hiddenSize: result.hiddenSize,
  residualSha256: result.residualSha256,
  greedyTokenIds: result.greedyTokenIds,
  adapter: result.adapterName,
  runtimeLock: runtimeLockProvenance,
}, null, 2)}\n`);

function parseArguments(args) {
  if (args.includes("--help")) return { help: true };
  const positional = [];
  const result = {
    browserChannel: "chromium",
    timeoutMs: 600_000,
    runtimeLock: null,
  };
  for (let index = 0; index < args.length; index += 1) {
    const argument = args[index];
    if (!argument.startsWith("--")) {
      positional.push(argument);
      continue;
    }
    if (argument !== "--browser-channel" && argument !== "--timeout-ms" && argument !== "--runtime-lock") {
      throw new Error(`unexpected argument ${argument}`);
    }
    const value = args[++index];
    if (!value || value.startsWith("--")) throw new Error(`missing value for ${argument}`);
    if (argument === "--browser-channel") result.browserChannel = value;
    else if (argument === "--timeout-ms") result.timeoutMs = Number(value);
    else result.runtimeLock = value;
  }
  if (positional.length !== 4) {
    throw new Error("expected MODEL_ID MODEL_DIR INPUT.json OUTPUT_DIR");
  }
  if (!Number.isSafeInteger(result.timeoutMs) || result.timeoutMs < 10_000) {
    throw new Error("timeout must be an integer of at least 10000 ms");
  }
  [result.modelId, result.modelDirectory, result.inputPath, result.outputDirectory] = positional;
  return result;
}

async function requireMissing(path, label) {
  try {
    await access(path);
  } catch (error) {
    if (error?.code === "ENOENT") return;
    throw error;
  }
  throw new Error(`${label} already exists: ${path}`);
}

async function readBoundedBody(request, limit) {
  const chunks = [];
  let bytes = 0;
  for await (const chunk of request) {
    bytes += chunk.byteLength;
    if (bytes > limit) throw new Error("residual capture exceeded the release-tool limit");
    chunks.push(chunk);
  }
  return Buffer.concat(chunks, bytes);
}

function send(response, body, type, status = 200) {
  response.writeHead(status, { "Content-Type": type });
  response.end(body);
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}
