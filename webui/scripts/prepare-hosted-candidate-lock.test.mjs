import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { promisify } from "node:util";
import {
  adoptedRuntimeLock,
  deriveCandidateRuntimeLock,
  parseArguments,
} from "./prepare-hosted-candidate-lock.mjs";
import { pendingRuntimeModels, runtimeLockIdentitySha256 } from "./check-runtime-lock.mjs";
import { loadModelFileLayout, readModelDirectory } from "./hosted-model-directory.mjs";
import { lockedModelExecutionProfiles } from "./hosted-model-profiles.mjs";
import { pendingRuntimeModel, validateRuntimeLock } from "./runtime-lock-document.mjs";
import {
  expectedWeightsSha256,
  f16ModelFiles,
  sha256Hex,
  writeModelDirectory,
} from "./hosted-model-fixture.mjs";

const exec = promisify(execFile);
const repositoryRoot = resolve(import.meta.dirname, "../..");
const repositoryLockPath = resolve(repositoryRoot, "browser-runtime/runtime-lock.json");
const repositoryLockBytes = await readFile(repositoryLockPath);
const runtimeLock = JSON.parse(repositoryLockBytes.toString("utf8"));
const model = (lock, id) => lock.models.find((entry) => entry.id === id);
let checks = 0;
const check = async (label, body) => {
  try {
    await body();
  } catch (error) {
    console.error(`check failed: ${label}`);
    throw error;
  }
  checks += 1;
};

const PENDING = ["gemma3-270m-instruct", "gpt2-base", "pythia-70m-base"];
const weights = (character) => character.repeat(64);
const revision = (character) => character.repeat(40);

await check("the repository lock is schema 3 with its f16 models pending", () => {
  assert.doesNotThrow(() => validateRuntimeLock(runtimeLock));
  assert.equal(runtimeLock.schemaVersion, 3);
  assert.equal(runtimeLock.engine.engine, "melatonin");
  assert.deepEqual(pendingRuntimeModels(runtimeLock), PENDING);
  for (const id of PENDING) assert.equal(model(runtimeLock, id).weightFormat, "safetensors-f16");
  assert.equal(runtimeLock.models.filter((entry) => !pendingRuntimeModel(entry)).length, 6);
  assert.equal(
    runtimeLock.models.filter((entry) => !pendingRuntimeModel(entry)).every((entry) => entry.weightFormat === "mlc-q4f32_1"),
    true,
  );
});

await check("filling a pending model with weights and revision changes nothing else", () => {
  const before = structuredClone(runtimeLock);
  const candidate = deriveCandidateRuntimeLock(runtimeLock, "gpt2-base", {
    weightsSha256: weights("1"),
    convertedRevision: revision("2"),
  });
  assert.deepEqual(runtimeLock, before, "the base lock is not mutated");
  const filled = model(candidate, "gpt2-base");
  assert.equal(filled.weightsSha256, weights("1"));
  assert.equal(filled.convertedRevision, revision("2"));
  assert.equal(pendingRuntimeModel(filled), false);
  assert.equal(candidate.status, "feasibility-required");
  assert.deepEqual(pendingRuntimeModels(candidate), ["gemma3-270m-instruct", "pythia-70m-base"]);
  const normalized = structuredClone(candidate);
  Object.assign(model(normalized, "gpt2-base"), { weightsSha256: null, convertedRevision: null });
  normalized.status = runtimeLock.status;
  assert.deepEqual(normalized, runtimeLock);
});

await check("new weights without a revision leave the model pending", () => {
  // A pending model's converted files, not yet published: still pending, nothing recorded.
  const unpublished = deriveCandidateRuntimeLock(runtimeLock, "gpt2-base", { weightsSha256: weights("1") });
  assert.equal(model(unpublished, "gpt2-base").weightsSha256, null);
  assert.equal(model(unpublished, "gpt2-base").convertedRevision, null);
  assert.equal(unpublished.status, "feasibility-required");
  // A published model reconverted: its old revision does not hold the new weights.
  const qwen = model(runtimeLock, "qwen3-1.7b");
  const reconverted = deriveCandidateRuntimeLock(runtimeLock, "qwen3-1.7b", { weightsSha256: weights("3") });
  assert.equal(pendingRuntimeModel(model(reconverted, "qwen3-1.7b")), true);
  assert.equal(model(reconverted, "qwen3-1.7b").weightsSha256, null);
  assert.ok(pendingRuntimeModels(reconverted).includes("qwen3-1.7b"));
  // The same weights read back keep their revision.
  const unchanged = deriveCandidateRuntimeLock(runtimeLock, "qwen3-1.7b", { weightsSha256: qwen.weightsSha256 });
  assert.deepEqual(model(unchanged, "qwen3-1.7b"), qwen);
  // Republished at a new revision.
  const republished = deriveCandidateRuntimeLock(runtimeLock, "qwen3-1.7b", {
    weightsSha256: weights("3"),
    convertedRevision: revision("4"),
  });
  assert.equal(model(republished, "qwen3-1.7b").convertedRevision, revision("4"));
  assert.equal(model(republished, "qwen3-1.7b").weightsSha256, weights("3"));
});

await check("candidate refusals", () => {
  assert.throws(
    () => deriveCandidateRuntimeLock(runtimeLock, "missing", { weightsSha256: weights("1") }),
    /unknown runtime-lock model missing/,
  );
  for (const value of [undefined, null, "abc", weights("A"), `${weights("1")}0`]) {
    assert.throws(
      () => deriveCandidateRuntimeLock(runtimeLock, "gpt2-base", { weightsSha256: value }),
      /gpt2-base weights digest is invalid/,
    );
  }
  // The revision must be a commit; the lock validator refuses the candidate.
  assert.throws(
    () => deriveCandidateRuntimeLock(runtimeLock, "gpt2-base", { weightsSha256: weights("1"), convertedRevision: "main" }),
    /runtime lock model gpt2-base is invalid/,
  );
  // An invalid base lock is refused before anything is filled.
  assert.throws(
    () => deriveCandidateRuntimeLock({ ...runtimeLock, wireFormat: "block-sites-v6" }, "gpt2-base", { weightsSha256: weights("1") }),
    /unsupported schema or wire format/,
  );
});

await check("adopt writes the candidate as verified, pending models and all", () => {
  const candidate = deriveCandidateRuntimeLock(runtimeLock, "gpt2-base", {
    weightsSha256: weights("1"),
    convertedRevision: revision("2"),
  });
  const adopted = adoptedRuntimeLock(candidate);
  assert.equal(adopted.status, "verified");
  assert.equal(candidate.status, "feasibility-required", "the candidate is not mutated");
  assert.deepEqual({ ...adopted, status: candidate.status }, candidate);
  // The lock identity leaves out the status.
  assert.equal(runtimeLockIdentitySha256(adopted), runtimeLockIdentitySha256(candidate));
  assert.deepEqual(pendingRuntimeModels(adopted), ["gemma3-270m-instruct", "pythia-70m-base"]);
  assert.throws(() => adoptedRuntimeLock({ ...candidate, schemaVersion: 2 }), /unsupported schema/);
  // Chained over every pending model, then adopted with none pending.
  let chained = runtimeLock;
  for (const [index, id] of PENDING.entries()) {
    chained = deriveCandidateRuntimeLock(chained, id, {
      weightsSha256: weights(String(index + 5)),
      convertedRevision: revision(String(index + 5)),
    });
  }
  const complete = adoptedRuntimeLock(chained);
  assert.deepEqual(pendingRuntimeModels(complete), []);
  assert.equal(complete.models.every((entry) => entry.weightsSha256 && entry.convertedRevision), true);
});

await check("the lock's own refusals and execution profiles", () => {
  const mutate = (id, change) => {
    const copy = structuredClone(runtimeLock);
    change(model(copy, id));
    return copy;
  };
  // Prefill above the smallest context, or none.
  assert.throws(() => validateRuntimeLock(mutate("qwen3-1.7b", (entry) => { entry.prefillChunkSize = 4096; })),
    /qwen3-1\.7b prefill chunk size is invalid/);
  assert.throws(() => validateRuntimeLock(mutate("qwen3-1.7b", (entry) => { delete entry.prefillChunkSize; })),
    /unknown or missing fields/);
  // A half-published model: revision and weights digest come together.
  assert.throws(() => validateRuntimeLock(mutate("gpt2-base", (entry) => { entry.weightsSha256 = weights("1"); })),
    /gpt2-base is invalid/);
  assert.throws(() => validateRuntimeLock(mutate("qwen3-1.7b", (entry) => { entry.convertedRevision = null; })),
    /qwen3-1\.7b is invalid/);
  assert.throws(() => validateRuntimeLock(mutate("qwen3-1.7b", (entry) => { entry.weightFormat = "mlc-q4f16_1"; })),
    /qwen3-1\.7b is invalid/);
  assert.throws(() => validateRuntimeLock(mutate("qwen3-1.7b", (entry) => { entry.librarySha256 = weights("1"); })),
    /unknown or missing fields/);
  // Base architectures say so; GPT-2 stays within 1024 tokens.
  for (const id of ["gpt2-base", "pythia-70m-base", "qwen35-2b-base"]) {
    assert.throws(() => validateRuntimeLock(mutate(id, (entry) => { delete entry.modelType; })), /invalid|unknown or missing/);
  }
  assert.throws(() => validateRuntimeLock(mutate("gpt2-base", (entry) => { entry.contextProfiles = [2048]; entry.prefillChunkSize = 2048; })),
    /context profiles/);
  assert.throws(() => validateRuntimeLock({ ...runtimeLock, engine: { ...runtimeLock.engine, melatoninVersion: "latest" } }),
    /engine is invalid/);
  for (const pin of runtimeLock.models) {
    const profile = lockedModelExecutionProfiles(pin);
    assert.equal(profile.weightFormat, pin.weightFormat);
    assert.equal(profile.prefillChunkSize, pin.prefillChunkSize);
    assert.deepEqual(profile.requiredFeatures, []);
    assert.deepEqual(profile.thinkingProfile, pin.thinkingProfile);
  }
  assert.throws(() => lockedModelExecutionProfiles({ ...model(runtimeLock, "gpt2-base"), weightFormat: "mlc-q4f16_1" }),
    /not allow-listed/);
});

await check("argument parsing", () => {
  assert.throws(() => parseArguments(["gpt2-base", "model"]), /MODEL_ID MODEL_DIR OUTPUT\.json/);
  assert.throws(() => parseArguments(["gpt2-base", "model", "out.json", "--force"]), /usage/);
  assert.throws(() => parseArguments(["gpt2-base", "model", "out.json", "--base"]), /usage/);
  assert.throws(() => parseArguments(["gpt2-base", "model", "out.json", "--converted-revision", "abc"]), /40-character/);
  assert.throws(() => parseArguments(["--adopt"]), /usage/);
  assert.throws(() => parseArguments(["--adopt", "a.json", "b.json"]), /usage/);
  assert.deepEqual(
    parseArguments(["gpt2-base", "model", "candidate.json", "--base", "base.json", "--converted-revision", revision("f")]),
    {
      modelId: "gpt2-base",
      modelDirectory: resolve("model"),
      outputPath: resolve("candidate.json"),
      basePath: resolve("base.json"),
      convertedRevision: revision("f"),
    },
  );
  assert.equal(parseArguments(["gpt2-base", "model", "candidate.json"]).basePath, repositoryLockPath);
  assert.equal(parseArguments(["gpt2-base", "model", "candidate.json"]).convertedRevision, null);
  assert.deepEqual(parseArguments(["--adopt", "candidate.json"]), { adopt: resolve("candidate.json") });
});

// The tool end to end: a converted f16 model directory fills its pending lock entry. The base lock
// is the repository's with gpt2-base's tokenizer side and shape set to the fixture's.
const root = await mkdtemp(join(tmpdir(), "drowse-candidate-lock-"));
try {
  const tool = resolve(import.meta.dirname, "prepare-hosted-candidate-lock.mjs");
  const run = (args) => exec(process.execPath, [tool, ...args], { encoding: "utf8", cwd: root });
  const files = f16ModelFiles();
  const expectedWeights = expectedWeightsSha256(files);
  const directory = join(root, "gpt2-base");
  // A snapshot may hold more than the model files (the converter's sidecar, a README): ignored.
  await writeModelDirectory(directory, { ...files, "lock-entry.json": "{}", "README.md": "# gpt2\n" });
  const base = structuredClone(runtimeLock);
  Object.assign(model(base, "gpt2-base"), {
    tokenizerSha256: sha256Hex(files["tokenizer.json"]),
    tokenizerConfigSha256: sha256Hex(files["tokenizer_config.json"]),
    hiddenSize: 4,
    layerMap: [0, 1],
  });
  validateRuntimeLock(base);
  const basePath = join(root, "base.json");
  await writeFile(basePath, JSON.stringify(base));

  await check("the tool fills weightsSha256 and convertedRevision from a model directory", async () => {
    const output = join(root, "candidate.json");
    const { stdout } = await run(["gpt2-base", directory, output, "--base", basePath, "--converted-revision", revision("9")]);
    assert.deepEqual(JSON.parse(stdout), {
      modelId: "gpt2-base",
      outputPath: output,
      weightsSha256: expectedWeights,
      convertedRevision: revision("9"),
      pending: ["gemma3-270m-instruct", "pythia-70m-base"],
    });
    const candidate = JSON.parse(await readFile(output, "utf8"));
    assert.equal(candidate.status, "feasibility-required");
    assert.equal(model(candidate, "gpt2-base").weightsSha256, expectedWeights);
    assert.equal(model(candidate, "gpt2-base").convertedRevision, revision("9"));
    const expected = structuredClone(base);
    Object.assign(model(expected, "gpt2-base"), { weightsSha256: expectedWeights, convertedRevision: revision("9") });
    expected.status = "feasibility-required";
    assert.deepEqual(candidate, expected);
    // The output is never overwritten.
    await assert.rejects(
      () => run(["gpt2-base", directory, output, "--base", basePath, "--converted-revision", revision("9")]),
      (error) => /candidate runtime-lock output already exists/.test(error.stderr),
    );
    // Before the upload returns a revision: the digest is printed, the model stays pending.
    const unpublished = join(root, "unpublished.json");
    const printed = JSON.parse((await run(["gpt2-base", directory, unpublished, "--base", basePath])).stdout);
    assert.equal(printed.weightsSha256, expectedWeights);
    assert.equal(printed.convertedRevision, null);
    assert.deepEqual(printed.pending, PENDING);
    assert.equal(pendingRuntimeModel(model(JSON.parse(await readFile(unpublished, "utf8")), "gpt2-base")), true);
    // Reconverted after publication (fill reads past the lock's digest): pending again.
    const reconverted = join(root, "reconverted.json");
    const changed = join(root, "gpt2-base-reconverted");
    await writeModelDirectory(changed, f16ModelFiles({ seed: 7 }));
    const reread = JSON.parse((await run(["gpt2-base", changed, reconverted, "--base", output])).stdout);
    assert.notEqual(reread.weightsSha256, expectedWeights);
    assert.equal(reread.convertedRevision, null);
    assert.ok(reread.pending.includes("gpt2-base"));
    // The same directory read back keeps the published revision.
    const same = JSON.parse((await run(["gpt2-base", directory, join(root, "same.json"), "--base", output])).stdout);
    assert.equal(same.convertedRevision, revision("9"));
  });

  await check("the tool refuses a directory whose tokenizer side or shape differs from the lock", async () => {
    const drifted = join(root, "drifted");
    await writeModelDirectory(drifted, f16ModelFiles({ tokenizer: "{\"other\":true}" }));
    await assert.rejects(
      () => run(["gpt2-base", drifted, join(root, "drifted.json"), "--base", basePath]),
      (error) => /gpt2-base tokenizer digest [0-9a-f]{64} differs from the lock's tokenizerSha256/.test(error.stderr),
    );
    const deeper = join(root, "deeper");
    await writeModelDirectory(deeper, f16ModelFiles({ layers: 3 }));
    await assert.rejects(
      () => run(["gpt2-base", deeper, join(root, "deeper.json"), "--base", basePath]),
      (error) => /config\.json shape \(hidden 4, 3 layers\) differs from the lock/.test(error.stderr),
    );
    await assert.rejects(
      () => run(["missing-model", directory, join(root, "missing.json"), "--base", basePath]),
      (error) => /unknown runtime-lock model missing-model/.test(error.stderr),
    );
  });

  await check("fill reads past a published digest; a plain read does not", async () => {
    const layout = await loadModelFileLayout();
    const published = { ...model(base, "gpt2-base"), weightsSha256: weights("e"), convertedRevision: revision("e") };
    await assert.rejects(() => readModelDirectory(directory, published, layout), /weights digest .* differs/);
    assert.equal((await readModelDirectory(directory, published, layout, { fill: true })).weightsSha256, expectedWeights);
  });

  assert.deepEqual(await readFile(repositoryLockPath), repositoryLockBytes, "the repository lock is untouched");
} finally {
  await rm(root, { recursive: true, force: true });
}

console.log(`Hosted candidate runtime-lock checks passed (${checks} groups)`);
