import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createHash } from "node:crypto";
import { promisify } from "node:util";
import {
  CAPTURE_SCHEMA_VERSION,
  captureEnvelopeFailures,
  validNamedRoleCheck,
} from "./hosted-residual-capture-envelope.mjs";

const exec = promisify(execFile);
const repositoryRoot = resolve(import.meta.dirname, "../..");
const script = resolve(import.meta.dirname, "capture-hosted-residuals.mjs");
const runtimeLockPath = resolve(repositoryRoot, "browser-runtime/runtime-lock.json");

const help = await exec(process.execPath, [script, "--help"]);
assert.match(help.stdout, /MODEL_ID MODEL_DIR INPUT\.json OUTPUT_DIR/);
assert.match(help.stdout, /--runtime-lock PATH/);
assert.doesNotMatch(help.stdout, /WEBLLM|\.wasm/);

const root = await mkdtemp(join(tmpdir(), "drowse-capture-lock-"));
try {
  const runtimeLock = JSON.parse(await readFile(runtimeLockPath, "utf8"));
  const unexpectedPath = join(root, "unexpected.json");
  await writeFile(
    unexpectedPath,
    JSON.stringify({ ...runtimeLock, unexpected: true }),
  );
  await assert.rejects(runWithLock(unexpectedPath), /runtime lock has unknown or missing fields/);

  const invalidModelPath = join(root, "invalid-model.json");
  runtimeLock.models[0].contextProfiles = [2048, 2048];
  await writeFile(invalidModelPath, JSON.stringify(runtimeLock));
  await assert.rejects(runWithLock(invalidModelPath), /context profiles are invalid/);

  // A valid lock and a directory that is not the model: the directory check refuses it before
  // any browser starts.
  await assert.rejects(runWithLock(runtimeLockPath), /missing-model-directory|ENOENT|not a directory/);
} finally {
  await rm(root, { recursive: true, force: true });
}

// Capture schema 6: the unsteered residuals, the greedy run and the named-role render.
{
  assert.equal(CAPTURE_SCHEMA_VERSION, 6);
  const lock = { hiddenSize: 4, layerMap: [0, 1] };
  const input = {
    inputIds: [5, 6, 7, 8, 9],
    positions: [1, 3, 4],
    greedyPrompt: "Hello",
    greedyMaxTokens: 4,
    namedRoleCheck: {
      row: { system: "s", messages: [{ role: "assistant", content: "x", roleName: "Narrator" }] },
      expectedInputIds: [1, 2, 3],
      expectedPosition: 2,
    },
  };
  assert.ok(validNamedRoleCheck(input.namedRoleCheck));
  assert.ok(!validNamedRoleCheck({ ...input.namedRoleCheck, expectedPosition: 3 }));
  const values = new Float32Array(input.positions.length * lock.layerMap.length * lock.hiddenSize)
    .map((_, index) => index / 7);
  const residualBytes = Buffer.from(values.buffer);
  const result = {
    modelIdentitySha256: "a".repeat(64),
    layerCount: 2,
    positionCount: 3,
    hiddenSize: 4,
    positions: input.positions,
    bytes: residualBytes.length,
    residualSha256: createHash("sha256").update(residualBytes).digest("hex"),
    greedyPrompt: "Hello",
    greedyInputIds: [7, 8],
    greedyTokenIds: [1, 2, 3],
    namedRolePrepared: { inputIds: [1, 2, 3], position: 2 },
  };
  const check = (overrides = {}, body = { bytes: residualBytes }) => captureEnvelopeFailures({
    result: { ...result, ...overrides },
    residualBytes: body.bytes,
    lock,
    input,
    expectedModelIdentitySha256: "a".repeat(64),
  }).join("\n");
  assert.equal(check(), "");
  assert.match(check({}, { bytes: undefined }), /capture body is missing/);
  assert.match(check({}, { bytes: residualBytes.subarray(4) }), /byte count/);
  assert.match(check({ residualSha256: "0".repeat(64) }), /SHA-256/);
  assert.match(check({ layerCount: 3 }), /layer count/);
  assert.match(check({ hiddenSize: 8 }), /hidden size/);
  assert.match(check({ positionCount: 2 }), /position count/);
  assert.match(check({ modelIdentitySha256: "b".repeat(64) }), /model identity/);
  assert.match(check({ greedyPrompt: "Hi" }), /greedy prompt/);
  assert.match(check({ greedyInputIds: [] }), /greedy input/);
  assert.match(check({ greedyTokenIds: [1, 2, 3, 4, 5] }), /maximum is 4/);
  assert.match(check({ namedRolePrepared: { inputIds: [1, 2], position: 2 } }), /named-role token IDs differ/);
  assert.match(check({ namedRolePrepared: { inputIds: [1, 2, 3], position: 1 } }), /named-role position/);
}

// The worker runs the model on melatonin (the app's MelatoninRuntime), not a WebLLM bundle.
{
  const worker = await readFile(resolve(import.meta.dirname, "hosted-residual-capture.worker.ts"), "utf8");
  assert.match(worker, /loadBuilderRuntime\(request\.model, request\.contextTokens\)/);
  assert.match(worker, /capturePreparedPositions/);
  assert.doesNotMatch(worker, /webLlm|WebLlm|structuredHook/);
}

console.log("Hosted residual capture checks passed");

async function runWithLock(path) {
  return await exec(process.execPath, [
    script,
    "qwen3-1.7b",
    "missing-model-directory",
    "missing-input.json",
    "missing-output",
    "--runtime-lock",
    path,
  ]);
}
