import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import {
  PUBLISH_SIDECARS,
  parseArguments,
  recordPublishedModel,
  validatePublishDirectory,
} from "./publish-hosted-model.mjs";
import { FIXTURE_ENGINE } from "./catalog-fixture.mjs";
import { formatRuntimeLock } from "./runtime-lock-document.mjs";
import { loadModelFileLayout, readModelDirectory } from "./hosted-model-directory.mjs";
import { thinkingProfile } from "./hosted-model-profiles.mjs";
import {
  F16_LARGEST_BINDING,
  Q4_LARGEST_BINDING,
  expectedWeightsSha256,
  f16ModelFiles,
  lockModelFor,
  q4ModelFiles,
  safetensorsBytes,
  sha256Hex,
  writeModelDirectory,
} from "./hosted-model-fixture.mjs";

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

await check("thinking profiles", () => {
  assert.equal(thinkingProfile(null), null);
  const verified = {
    start: "<think>",
    end: "</think>",
    startsInThinking: false,
    startTokenIds: [151667],
    endTokenIds: [151668],
  };
  assert.deepEqual(thinkingProfile(verified), verified);
  assert.throws(() => thinkingProfile({ ...verified, startTokenIds: [] }), /1-32 non-negative token IDs/);
  assert.throws(() => thinkingProfile({ ...verified, end: "<think>" }), /delimiters must differ/);
  assert.throws(() => thinkingProfile({ ...verified, extra: true }), /unexpected fields/);
});

await check("argument parsing", () => {
  assert.deepEqual(parseArguments(["gpt2-base", "./candidate"]), {
    modelId: "gpt2-base",
    directory: join(process.cwd(), "candidate"),
    upload: false,
    record: null,
    runtimeLock: null,
  });
  assert.equal(parseArguments(["gpt2-base", "./candidate", "--upload"]).upload, true);
  assert.equal(parseArguments(["gpt2-base", "./snapshot", "--record", "e".repeat(40)]).record, "e".repeat(40));
  for (const revision of ["main", "E".repeat(40), "e".repeat(39)]) {
    assert.throws(() => parseArguments(["gpt2-base", "./snapshot", "--record", revision]), /usage/);
  }
  assert.throws(() => parseArguments(["gpt2-base", "./snapshot", "--record"]), /usage/);
  assert.throws(() => parseArguments(["gpt2-base", "./snapshot", "--upload", "--record", "e".repeat(40)]), /usage/);
  assert.throws(() => parseArguments(["gpt2-base"]), /usage/);
  assert.throws(() => parseArguments(["gpt2-base", "./candidate", "--force"]), /usage/);
  assert.throws(() => parseArguments(["gpt2-base", "./candidate", "--runtime-lock"]), /usage/);
  assert.throws(
    () => parseArguments(["gpt2-base", "./candidate", "--runtime-lock", "a.json", "--runtime-lock", "b.json"]),
    /usage/,
  );
  assert.equal(
    parseArguments(["gpt2-base", "./candidate", "--runtime-lock", "candidate-lock.json"]).runtimeLock,
    join(process.cwd(), "candidate-lock.json"),
  );
  // The converter's lock entry stays beside the files; nothing else is a sidecar.
  assert.deepEqual([...PUBLISH_SIDECARS], ["lock-entry.json"]);
});

const layout = await loadModelFileLayout();
const root = await mkdtemp(join(tmpdir(), "drowse-publish-test-"));
try {
  const directory = join(root, "gpt2-f16");
  const f16 = f16ModelFiles();
  const f16Weights = expectedWeightsSha256(f16);
  const pending = lockModelFor(f16, {
    id: "gpt2-base", modelType: "base", architecture: "gpt2", weightFormat: "safetensors-f16",
    published: false, contextProfiles: [1024],
  });
  const published = { ...pending, convertedRevision: "c".repeat(40), weightsSha256: f16Weights };
  const reset = async (files = f16) => {
    await writeModelDirectory(directory, files);
    await writeFile(join(directory, "lock-entry.json"), JSON.stringify(published));
  };

  await check("an f16 directory publishes with its weights digest and largest binding", async () => {
    await reset();
    // A pending entry takes whatever weights the directory holds.
    const read = await validatePublishDirectory(directory, pending, layout);
    assert.deepEqual(
      read.files.map(({ path, role, bytes }) => [path, role, bytes]),
      [
        ["config.json", "configuration", f16["config.json"].length],
        ["model.safetensors", "weight", f16["model.safetensors"].length],
        ["tokenizer.json", "tokenizer", f16["tokenizer.json"].length],
        ["tokenizer_config.json", "tokenizer_config", f16["tokenizer_config.json"].length],
      ],
      "files are the layout's, sorted, without the lock-entry.json sidecar",
    );
    for (const file of read.files) assert.equal(file.sha256, sha256Hex(f16[file.path]));
    assert.equal(read.weightsSha256, f16Weights);
    assert.equal(read.largestWeightBindingBytes, F16_LARGEST_BINDING);
    // A published entry only its own.
    assert.equal((await validatePublishDirectory(directory, published, layout)).weightsSha256, f16Weights);
    // The layout loads by itself when not given.
    assert.equal((await validatePublishDirectory(directory, published)).weightsSha256, f16Weights);
  });

  await check("a published entry refuses other weights", async () => {
    await reset();
    await assert.rejects(
      () => validatePublishDirectory(directory, { ...published, weightsSha256: "0".repeat(64) }, layout),
      new RegExp(`gpt2-base weights digest ${f16Weights} differs from the lock's 0{64}`),
    );
    // New weights under the published entry: a retrained tensor changes the digest.
    await reset(f16ModelFiles({ seed: 2 }));
    await assert.rejects(() => validatePublishDirectory(directory, published, layout), /weights digest .* differs/);
    assert.notEqual((await validatePublishDirectory(directory, pending, layout)).weightsSha256, f16Weights);
    // The configuration is part of the weights digest too.
    await reset({ ...f16, "config.json": Buffer.from(JSON.stringify({ model_type: "gpt2", n_embd: 4, n_layer: 2, vocab_size: 9 })) });
    await assert.rejects(() => validatePublishDirectory(directory, published, layout), /weights digest .* differs/);
  });

  await check("strict mode refuses an extra file but allows lock-entry.json", async () => {
    await reset();
    await writeFile(join(directory, "README.md"), "# not a model file\n");
    await assert.rejects(
      () => validatePublishDirectory(directory, published, layout),
      /gpt2-base publish directory holds README\.md, which is not a safetensors-f16 model file/,
    );
    // A snapshot read (not strict) ignores it.
    assert.equal(
      (await readModelDirectory(directory, published, layout)).weightsSha256,
      f16Weights,
    );
    await reset();
    // An MLC file is not an f16 model's.
    await writeFile(join(directory, "mlc-chat-config.json"), "{}");
    await assert.rejects(() => validatePublishDirectory(directory, published, layout), /holds mlc-chat-config\.json/);
    await reset();
    await mkdir(join(directory, "packs"));
    await assert.rejects(() => validatePublishDirectory(directory, published, layout), /holds packs/);
    await reset();
    // A linked file, the sidecar included, is not published.
    await rm(join(directory, "lock-entry.json"));
    await writeFile(join(root, "lock-entry.json"), "{}");
    await symlink(join(root, "lock-entry.json"), join(directory, "lock-entry.json"));
    await assert.rejects(() => validatePublishDirectory(directory, published, layout), /holds lock-entry\.json/);
    await reset();
    await rm(join(directory, "tokenizer.json"));
    await writeFile(join(root, "tokenizer.json"), f16["tokenizer.json"]);
    await symlink(join(root, "tokenizer.json"), join(directory, "tokenizer.json"));
    await assert.rejects(() => validatePublishDirectory(directory, published, layout), /holds tokenizer\.json/);
  });

  await check("tokenizer-side digests are the lock's", async () => {
    await reset();
    for (const field of ["tokenizerSha256", "tokenizerConfigSha256"]) {
      await assert.rejects(
        () => validatePublishDirectory(directory, { ...published, [field]: "d".repeat(64) }, layout),
        new RegExp(`differs from the lock's ${field} d{64}`),
      );
    }
    await reset({ ...f16, "tokenizer.json": Buffer.from("{\"changed\":true}") });
    await assert.rejects(
      () => validatePublishDirectory(directory, published, layout),
      /gpt2-base tokenizer digest [0-9a-f]{64} differs from the lock's tokenizerSha256/,
    );
    // A chat template the lock does not name, and one it names that is absent.
    await reset({ ...f16, "chat_template.jinja": Buffer.from("{{ messages }}") });
    await assert.rejects(
      () => validatePublishDirectory(directory, published, layout),
      /chat_template digest [0-9a-f]{64} differs from the lock's chatTemplateSha256 null/,
    );
    const templated = { ...published, chatTemplateSha256: sha256Hex("{{ messages }}") };
    assert.equal((await validatePublishDirectory(directory, templated, layout)).files.length, 5);
    await reset();
    await assert.rejects(
      () => validatePublishDirectory(directory, templated, layout),
      /chat_template digest null differs/,
    );
    // generation_config.json is an optional model file outside the weights digest.
    await reset({ ...f16, "generation_config.json": Buffer.from("{}") });
    const withGeneration = await validatePublishDirectory(directory, published, layout);
    assert.equal(withGeneration.files.find((file) => file.path === "generation_config.json").role, "generation_config");
    assert.equal(withGeneration.weightsSha256, f16Weights);
  });

  await check("the layout's required files and shard rules", async () => {
    const { "tokenizer_config.json": _config, ...withoutConfig } = f16;
    await reset(withoutConfig);
    await assert.rejects(
      () => validatePublishDirectory(directory, published, layout),
      /files do not match the safetensors-f16 layout: missing tokenizer_config/,
    );
    const { "model.safetensors": _weights, ...withoutWeights } = f16;
    await reset(withoutWeights);
    await assert.rejects(() => validatePublishDirectory(directory, published, layout), /missing weight/);
    // Index-named shards come with their index, which the weights digest covers.
    const sharded = f16ModelFiles({ sharded: true });
    await reset(sharded);
    const read = await validatePublishDirectory(directory, pending, layout);
    assert.equal(read.weightsSha256, expectedWeightsSha256(sharded));
    assert.notEqual(read.weightsSha256, f16Weights);
    assert.equal(read.files.find((file) => file.path === "model.safetensors.index.json").role, "weight_manifest");
    assert.equal(read.largestWeightBindingBytes, F16_LARGEST_BINDING);
    const { "model.safetensors.index.json": _index, ...shardsWithoutIndex } = sharded;
    await reset(shardsWithoutIndex);
    await assert.rejects(
      () => validatePublishDirectory(directory, pending, layout),
      /sharded weights come with model\.safetensors\.index\.json/,
    );
    await reset({ ...sharded, "model.safetensors": f16["model.safetensors"] });
    await assert.rejects(() => validatePublishDirectory(directory, pending, layout), /model\.safetensors and shards together/);
  });

  await check("every f16 tensor is F16 and the shape is the lock's", async () => {
    await reset(f16ModelFiles({
      tensors: [["transformer.wte.weight", "F16", [8, 4]], ["transformer.ln_f.weight", "F32", [4]]],
    }));
    await assert.rejects(
      () => validatePublishDirectory(directory, pending, layout),
      /gpt2-base model\.safetensors tensor transformer\.ln_f\.weight is F32, not F16/,
    );
    await reset(f16ModelFiles({ tensors: [["transformer.wte.weight", "BF16", [8, 4]]] }));
    await assert.rejects(() => validatePublishDirectory(directory, pending, layout), /is BF16, not F16/);
    await reset({ ...f16, "model.safetensors": Buffer.concat([Buffer.from([0xff, 0, 0, 0, 0, 0, 0, 0]), Buffer.from("{}")]) });
    await assert.rejects(() => validatePublishDirectory(directory, pending, layout), /invalid safetensors header length/);
    // A truncated (or padded) file whose header survives is not the model.
    await reset({ ...f16, "model.safetensors": f16["model.safetensors"].subarray(0, f16["model.safetensors"].length - 2) });
    await assert.rejects(() => validatePublishDirectory(directory, pending, layout), /but its tensors end at/);
    await reset({ ...f16, "model.safetensors": Buffer.concat([f16["model.safetensors"], Buffer.alloc(2)]) });
    await assert.rejects(() => validatePublishDirectory(directory, pending, layout), /but its tensors end at/);
    await reset({ ...f16, "model.safetensors": safetensorsBytes([]) });
    await assert.rejects(() => validatePublishDirectory(directory, pending, layout), /has no weight tensors/);
    await reset();
    await assert.rejects(
      () => validatePublishDirectory(directory, { ...pending, hiddenSize: 8 }, layout),
      /config\.json shape \(hidden 4, 2 layers\) differs from the lock/,
    );
    await assert.rejects(
      () => validatePublishDirectory(directory, { ...pending, layerMap: [0, 1, 2] }, layout),
      /shape .* differs from the lock/,
    );
    await assert.rejects(
      () => validatePublishDirectory(directory, { ...pending, architecture: "gpt_neox" }, layout),
      /config\.json model_type gpt2 is not gpt_neox/,
    );
    await assert.rejects(
      () => validatePublishDirectory(directory, { ...pending, weightFormat: "mlc-q4f16_1" }, layout),
      /unsupported weight format mlc-q4f16_1/,
    );
    // A Gemma-style config nests its shape under text_config.
    const gemma = f16ModelFiles({ modelType: "gemma3_text", hidden: 4, layers: 2 });
    const nested = { model_type: "gemma3", text_config: { model_type: "gemma3_text", hidden_size: 4, num_hidden_layers: 2 } };
    gemma["config.json"] = Buffer.from(JSON.stringify(nested));
    await reset(gemma);
    const gemmaEntry = { ...pending, id: "gemma-fixture", architecture: "gemma3_text", modelType: undefined };
    delete gemmaEntry.modelType;
    assert.equal((await validatePublishDirectory(directory, gemmaEntry, layout)).weightsSha256, expectedWeightsSha256(gemma));
  });

  await check("a model published elsewhere is recorded in the lock from its snapshot", async () => {
    // The snapshot of the repository at the new revision: new weights, and a license beside them.
    const retrained = f16ModelFiles({ seed: 2 });
    await reset(retrained);
    await writeFile(join(directory, "LICENSE.model"), "MIT License\n");
    const lockPath = join(root, "runtime-lock.json");
    const lock = {
      $schema: "./runtime-lock.schema.json",
      schemaVersion: 3,
      status: "verified",
      engine: { ...FIXTURE_ENGINE },
      wireFormat: "melatonin-hook-program-v1",
      models: [published],
    };
    await writeFile(lockPath, formatRuntimeLock(lock));
    const revision = "e".repeat(40);
    // A repository that does not serve a model file at that commit records nothing.
    await assert.rejects(
      () => recordPublishedModel(lockPath, "gpt2-base", directory, revision, {
        servedPaths: new Set(["config.json", "model.safetensors", "tokenizer.json"]),
        layout,
      }),
      /stdlogits\/drowse-web-gpt2-base at e{40} does not serve tokenizer_config\.json/,
    );
    await assert.rejects(() => recordPublishedModel(lockPath, "gpt2-base", directory, "main", { layout }), /is not a commit/);
    assert.equal(await readFile(lockPath, "utf8"), formatRuntimeLock(lock));
    const recorded = await recordPublishedModel(lockPath, "gpt2-base", directory, revision, {
      servedPaths: new Set([...Object.keys(retrained), "LICENSE.model"]),
      layout,
    });
    assert.equal(recorded.weightsSha256, expectedWeightsSha256(retrained));
    const written = await readFile(lockPath, "utf8");
    assert.equal(written, formatRuntimeLock({
      ...lock,
      models: [{ ...published, convertedRevision: revision, weightsSha256: expectedWeightsSha256(retrained) }],
    }));
    // The tokenizer side and shape stay the lock's.
    await reset({ ...retrained, "tokenizer.json": Buffer.from("{\"changed\":true}") });
    await assert.rejects(
      () => recordPublishedModel(lockPath, "gpt2-base", directory, revision, { layout }),
      /tokenizer digest [0-9a-f]{64} differs from the lock's tokenizerSha256/,
    );
    assert.equal(await readFile(lockPath, "utf8"), written);
  });

  const q4Directory = join(root, "qwen3-q4");
  const q4 = q4ModelFiles();
  const q4Entry = lockModelFor(q4, { id: "qwen3-fixture", architecture: "qwen3", weightFormat: "mlc-q4f32_1" });
  const resetQ4 = (files = q4) => writeModelDirectory(q4Directory, files);

  await check("a q4f32_1 directory publishes with tensor-cache closing its shards", async () => {
    await resetQ4();
    const read = await validatePublishDirectory(q4Directory, q4Entry, layout);
    assert.deepEqual(read.files.map(({ path, role }) => [path, role]), [
      ["mlc-chat-config.json", "configuration"],
      ["params_shard_0.bin", "weight"],
      ["params_shard_1.bin", "weight"],
      ["tensor-cache.json", "weight_manifest"],
      ["tokenizer.json", "tokenizer"],
      ["tokenizer_config.json", "tokenizer_config"],
    ]);
    assert.equal(read.weightsSha256, q4Entry.weightsSha256);
    assert.equal(read.weightsSha256, expectedWeightsSha256(q4));
    assert.equal(read.largestWeightBindingBytes, Q4_LARGEST_BINDING);
    // text_config shapes (Gemma 3) read the same.
    const nested = q4ModelFiles({ modelType: "gemma3_text", textConfig: true });
    await resetQ4(nested);
    const nestedEntry = lockModelFor(nested, { id: "gemma-q4", architecture: "gemma3_text", weightFormat: "mlc-q4f32_1" });
    assert.equal((await validatePublishDirectory(q4Directory, nestedEntry, layout)).largestWeightBindingBytes, Q4_LARGEST_BINDING);
  });

  await check("q4 refusals: quantization, shape, unclosed shards", async () => {
    await resetQ4(q4ModelFiles({ quantization: "q4f16_1" }));
    await assert.rejects(
      () => validatePublishDirectory(q4Directory, { ...q4Entry, weightsSha256: null, convertedRevision: null }, layout),
      /qwen3-fixture mlc-chat-config\.json is not a q4f32_1 qwen3 model/,
    );
    await resetQ4();
    await assert.rejects(
      () => validatePublishDirectory(q4Directory, { ...q4Entry, hiddenSize: 8 }, layout),
      /mlc-chat-config\.json shape \(hidden 4, 2 layers\) differs from the lock/,
    );
    const pendingQ4 = { ...q4Entry, weightsSha256: null, convertedRevision: null };
    const cache = JSON.parse(q4["tensor-cache.json"]);
    const unclosed = [
      // A shard tensor-cache.json does not name.
      { ...cache, records: cache.records.slice(0, 1) },
      // A shard whose size differs from its record.
      { ...cache, records: cache.records.map((record, index) => (index === 0 ? { ...record, nbytes: record.nbytes + 1 } : record)) },
      // One shard named twice.
      { ...cache, records: [cache.records[0], { ...cache.records[1], dataPath: "params_shard_0.bin" }] },
    ];
    for (const value of unclosed) {
      await resetQ4({ ...q4, "tensor-cache.json": Buffer.from(JSON.stringify(value)) });
      await assert.rejects(
        () => validatePublishDirectory(q4Directory, pendingQ4, layout),
        /qwen3-fixture tensor-cache\.json does not close its params shards/,
      );
    }
    await resetQ4({ ...q4, "tensor-cache.json": Buffer.from(JSON.stringify({
      ...cache,
      records: cache.records.map((record) => ({ ...record, records: [{ ...record.records[0], nbytes: 0 }] })),
    })) });
    await assert.rejects(() => validatePublishDirectory(q4Directory, pendingQ4, layout), /invalid tensor/);
    const { "tensor-cache.json": _cache, ...withoutCache } = q4;
    await resetQ4(withoutCache);
    await assert.rejects(() => validatePublishDirectory(q4Directory, pendingQ4, layout), /missing weight_manifest/);
    // An f16 file in a q4 directory is not published with it.
    await resetQ4({ ...q4, "model.safetensors": Buffer.from("x") });
    await assert.rejects(() => validatePublishDirectory(q4Directory, pendingQ4, layout), /holds model\.safetensors, which is not a mlc-q4f32_1 model file/);
  });
} finally {
  await rm(root, { recursive: true, force: true });
}

console.log(`hosted model publisher checks passed (${checks} groups)`);
