import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { promisify } from "node:util";
import { createServer } from "vite";
import { verifyArtifactFile } from "./verify-artifact-file.mjs";
import { lockPackBinding } from "./hosted-pack-binding.mjs";

const exec = promisify(execFile);
const webuiRoot = resolve(import.meta.dirname, "..");
const repositoryRoot = resolve(webuiRoot, "..");
// The repository lock: qwen3-1.7b is resolved (packs bind its model identity, or the legacy
// identity its packs were published under); gpt2-base is pending until its f16 upload.
const runtimeLock = JSON.parse(
  await readFile(
    resolve(repositoryRoot, "browser-runtime/runtime-lock.json"),
    "utf8",
  ),
);
const lock = runtimeLock.models.find(
  (entry) => entry.id === "qwen3-1.7b",
);
const binding = lockPackBinding(runtimeLock, lock.id);
const fingerprint = binding.modelIdentitySha256;
assert.match(lock.legacyRuntimeIdentitySha256, /^[0-9a-f]{64}$/);
assert.equal(binding.boundAs(fingerprint), "model");
assert.equal(binding.boundAs(lock.legacyRuntimeIdentitySha256), "legacy");
assert.equal(binding.boundAs("0".repeat(64)), null);
assert.notEqual(binding.contextBinding("model", 2048), binding.contextBinding("legacy", 2048));
assert.throws(() => lockPackBinding(runtimeLock, "gpt2-base"), /pending in the runtime lock/);
assert.equal(lockPackBinding(runtimeLock, "gpt2-base", { weightsSha256: "e".repeat(64) }).pending, true);
assert.throws(
  () => lockPackBinding(runtimeLock, lock.id, { weightsSha256: "e".repeat(64) }),
  /is not the lock's/,
);
const vite = await createServer({
  root: webuiRoot,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});
let encodeFp32Safetensors;
try {
  ({ encodeFp32Safetensors } = await vite.ssrLoadModule(
    "/src/hosted/artifacts/safetensors.ts",
  ));
  const { modelIdentitySha256 } = await vite.ssrLoadModule("/src/lib/runtime/catalog.ts");
  // The tools' digest is the app's.
  assert.equal(modelIdentitySha256(binding.modelIdentity), fingerprint);
} finally {
  await vite.close();
}

const root = await mkdtemp(join(tmpdir(), "drowse-instrument-validator-"));
const candidateLock = join(root, "candidate-runtime-lock.json");
await writeFile(candidateLock, JSON.stringify(runtimeLock));
const integrityFixture = join(root, "integrity.bin");
const integrityBytes = Buffer.from("verified instrument artifact");
await writeFile(integrityFixture, integrityBytes);
await verifyArtifactFile(
  integrityFixture,
  { bytes: integrityBytes.byteLength, sha256: sha256(integrityBytes) },
  "integrity fixture",
);
await assert.rejects(
  verifyArtifactFile(
    integrityFixture,
    { bytes: integrityBytes.byteLength + 1, sha256: sha256(integrityBytes) },
    "integrity fixture",
  ),
  /byte count differs/,
);
await assert.rejects(
  verifyArtifactFile(
    integrityFixture,
    { bytes: integrityBytes.byteLength, sha256: "0".repeat(64) },
    "integrity fixture",
  ),
  /SHA-256 differs/,
);
const sae = join(root, "sae-pack");
const saeRoot = join(sae, "packs", "sae");
await mkdir(saeRoot, { recursive: true });
const saeTensor = encodeFp32Safetensors({
  W_enc: {
    shape: [lock.hiddenSize, 2],
    data: new Float32Array(lock.hiddenSize * 2),
  },
  W_dec: {
    shape: [2, lock.hiddenSize],
    data: new Float32Array(lock.hiddenSize * 2),
  },
  b_enc: { shape: [2], data: new Float32Array(2) },
  b_dec: { shape: [lock.hiddenSize], data: new Float32Array(lock.hiddenSize) },
});
const saeTensorName = "packs/sae/layer-16.safetensors";
const saeTensorSha = sha256(saeTensor);
const saeManifest = Buffer.from(
  `${JSON.stringify(
    {
      format_version: 1,
      kind: "local",
      name: "fixture",
      release: "local:fixture",
      model_id: lock.sourceRepository,
      model_fingerprint: fingerprint,
      model_source_fingerprint: lock.sourceRevision,
      layer: 16,
      d_model: lock.hiddenSize,
      d_sae: 2,
      activation: "relu",
      tensor_file: "layer-16.safetensors",
      tensor_sha256: saeTensorSha,
      corpus_spec: "fixture",
      corpus_sha256: "b".repeat(64),
      tokens_trained: 2,
      seq_len: 2,
      batch_size: 1,
      learning_rate: 0.001,
      l1_coefficient: 0.001,
      dead_feature_threshold: 0,
    },
    null,
    2,
  )}\n`,
);
const saeFeatures = Buffer.from(
  `${JSON.stringify(
    {
      format_version: 1,
      model_id: lock.sourceRepository,
      release: "local:fixture",
      features: {
        0: { label: "opening delimiters", max_act: 4.5 },
        1: { label: null, max_act: null },
      },
    },
    null,
    2,
  )}\n`,
);
await Promise.all([
  writeFile(join(sae, saeTensorName), saeTensor),
  writeFile(join(saeRoot, "manifest.json"), saeManifest),
  writeFile(join(saeRoot, "features.json"), saeFeatures),
]);
await writePackManifest(sae, [
  ["packs/sae/manifest.json", saeManifest],
  ["packs/sae/features.json", saeFeatures],
  [saeTensorName, saeTensor],
]);

const script = resolve(
  import.meta.dirname,
  "validate-hosted-instrument-pack.mjs",
);
const valid = await exec(process.execPath, [script, lock.id, "sae", sae, "--runtime-lock", candidateLock]);
const result = JSON.parse(valid.stdout);
assert.equal(result.descriptor.features, 2);
assert.equal(result.descriptor.layer, 16);
assert.equal(result.modelIdentitySha256, fingerprint);

// The same pack as published before melatonin, bound to the lock's legacy identity, and one
// bound to neither.
for (const [name, modelFingerprint, accepted] of [
  ["legacy-sae-pack", lock.legacyRuntimeIdentitySha256, true],
  ["foreign-sae-pack", "f".repeat(64), false],
]) {
  const directory = join(root, name);
  await mkdir(join(directory, "packs", "sae"), { recursive: true });
  const manifest = Buffer.from(saeManifest.toString("utf8").replace(fingerprint, modelFingerprint));
  await Promise.all([
    writeFile(join(directory, saeTensorName), saeTensor),
    writeFile(join(directory, "packs/sae/manifest.json"), manifest),
    writeFile(join(directory, "packs/sae/features.json"), saeFeatures),
  ]);
  await writePackManifest(directory, [
    ["packs/sae/manifest.json", manifest],
    ["packs/sae/features.json", saeFeatures],
    [saeTensorName, saeTensor],
  ]);
  const run = exec(process.execPath, [script, lock.id, "sae", directory, "--runtime-lock", candidateLock]);
  if (accepted) assert.equal(JSON.parse((await run).stdout).descriptor.features, 2);
  else await assert.rejects(run, /SAE_PACK_INVALID|does not match/);
}

const jlens = join(root, "jlens-pack");
const jlensRoot = join(jlens, "packs", "jlens");
await mkdir(jlensRoot, { recursive: true });
const jlensTensor = encodeFp32Safetensors({
  layer_0: {
    shape: [lock.hiddenSize, lock.hiddenSize],
    data: new Float32Array(lock.hiddenSize * lock.hiddenSize),
  },
});
const jlensTensorName = "packs/jlens/layer-0.safetensors";
const jlensTensorSha = sha256(jlensTensor);
const jlensManifest = Buffer.from(
  `${JSON.stringify(
    {
      format_version: 7,
      kind: "J",
      sites: {
        out: {
          layers: [0],
          tensor_files: { 0: "layer-0.safetensors" },
          tensor_sha256: { 0: jlensTensorSha },
        },
      },
      estimator_policy: { direction: "output", rules: null, skip_first_positions: 0 },
      n_prompts: 1,
      checkpoint: false,
      dtype: "float32",
      d_model: lock.hiddenSize,
      corpus_spec: "fixture",
      corpus_sha256: "c".repeat(64),
      corpus_hash_kind: "text_v1",
      seq_len: 4,
      dim_batch: 1,
      raw_corpus_sha256: null,
      raw_prompt_count: null,
      usable_prompt_count: null,
      model_layer_count: lock.layerMap.length,
      model_fingerprint: fingerprint,
      model_source_fingerprint: lock.sourceRevision,
      consumed_prefix_sha256: null,
    },
    null,
    2,
  )}\n`,
);
const vocabularyTensor = encodeFp32Safetensors({
  unembedding: {
    shape: [1, lock.hiddenSize],
    data: new Float32Array(lock.hiddenSize),
  },
});
const vocabularyTensorName = "packs/jlens/browser-vocabulary.safetensors";
const vocabularyTensorSha = sha256(vocabularyTensor);
const vocabularyManifest = Buffer.from(
  `${JSON.stringify(
    {
      format: "drowse-jlens-vocabulary-v2",
      hidden_size: lock.hiddenSize,
      tensor_file: "browser-vocabulary.safetensors",
      tensor_sha256: vocabularyTensorSha,
      words: [{ word: "hello", row: 0, token_id: 1 }],
    },
    null,
    2,
  )}\n`,
);
await Promise.all([
  writeFile(join(jlens, jlensTensorName), jlensTensor),
  writeFile(join(jlensRoot, "manifest.json"), jlensManifest),
  writeFile(join(jlens, vocabularyTensorName), vocabularyTensor),
  writeFile(join(jlensRoot, "browser-vocabulary.json"), vocabularyManifest),
]);
await writePackManifest(jlens, [
  ["packs/jlens/manifest.json", jlensManifest],
  [jlensTensorName, jlensTensor],
  ["packs/jlens/browser-vocabulary.json", vocabularyManifest],
  [vocabularyTensorName, vocabularyTensor],
]);
const validJlens = await exec(process.execPath, [
  script,
  lock.id,
  "jlens",
  jlens,
  "--runtime-lock",
  candidateLock,
]);
const jlensResult = JSON.parse(validJlens.stdout);
assert.deepEqual(jlensResult.descriptor.layers, [0]);
assert.deepEqual(jlensResult.descriptor.words, [{ word: "hello", tokenId: 1 }]);

const invalid = join(root, "invalid-pack");
await mkdir(invalid, { recursive: true });
await writeFile(join(invalid, "manifest.json"), saeManifest);
await writePackManifest(invalid, [["manifest.json", saeManifest]]);
await assert.rejects(
  exec(process.execPath, [script, lock.id, "sae", invalid, "--runtime-lock", candidateLock]),
  /nested sae\/ closure/,
);

console.log("Hosted instrument-pack release-tool checks passed");

async function writePackManifest(directory, entries) {
  const files = entries.map(([path, bytes]) => ({
    path,
    bytes: bytes.byteLength,
    sha256: sha256(bytes),
  }));
  await writeFile(
    join(directory, "hosted-pack-artifacts.json"),
    `${JSON.stringify({ schemaVersion: 1, files }, null, 2)}\n`,
  );
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}
