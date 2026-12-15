import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer } from "vite";
import {
  CATALOG_PATH,
  GEMMA_NOTICE,
  modelLicense,
  parseArguments,
  parseWithAppParser,
  prepareCatalog,
  prepareRequirements,
  validatePackDirectory,
  validatePackSemantics,
} from "./build-hosted-catalog.mjs";
import { FIXTURE_ENGINE } from "./catalog-fixture.mjs";
import {
  catalogRuntimeLock,
  contextBindingSha256,
  digestCanonical,
  lockedModelIdentity,
} from "./hosted-runtime-identity.mjs";
import { validateRuntimeLock } from "./runtime-lock-document.mjs";
import {
  F16_LARGEST_BINDING,
  Q4_LARGEST_BINDING,
  expectedWeightsSha256,
  f16ModelFiles,
  lockModelFor,
  q4ModelFiles,
  sha256Hex,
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

await check("argument parsing and semantic validator commands", async () => {
  // The release spec is the only argument; the catalog always lands where the app imports it.
  assert.deepEqual(parseArguments(["release.json"]), { specPath: join(process.cwd(), "release.json") });
  assert.equal(CATALOG_PATH, join(import.meta.dirname, "..", "..", "browser-runtime", "catalog.json"));
  assert.throws(() => parseArguments([]), /usage/);
  assert.throws(() => parseArguments(["release.json", "catalog.json"]), /usage/);
  assert.throws(() => parseArguments(["--force"]), /usage/);
  const commands = [];
  const runner = async (...args) => commands.push(args);
  await validatePackSemantics("fixture", "core", "/tmp/core", runner);
  await validatePackSemantics("fixture", "sae", "/tmp/sae", runner);
  await validatePackSemantics("fixture", "jlens", "/tmp/jlens", runner);
  await validatePackSemantics("fixture", "units", "/tmp/units", runner, ["/tmp/jlens", "/tmp/slens"], "/tmp/core");
  assert.deepEqual(commands.map(([, args]) => args.slice(1)), [
    ["fixture", "/tmp/core"],
    ["fixture", "sae", "/tmp/sae"],
    ["fixture", "jlens", "/tmp/jlens", "--release"],
    ["fixture", "units", "/tmp/units", "--release", "--with", "/tmp/jlens", "--with", "/tmp/slens", "--core-statistics", "/tmp/core"],
  ]);
  assert.match(commands[0][1][0], /validate-hosted-core-pack\.mjs$/);
  assert.match(commands[1][1][0], /validate-hosted-instrument-pack\.mjs$/);
  await assert.rejects(
    () => validatePackSemantics("fixture", "sae", "/tmp/sae", async () => { throw new Error("exit 1"); }),
    /fixture sae pack failed semantic validation/,
  );
});

await check("requirements: declared limits kept, buffer limits never declared", () => {
  const value = { features: ["subgroups"], limits: { maxComputeInvocationsPerWorkgroup: 256, maxStorageBuffersPerShaderStage: 10 } };
  const prepared = prepareRequirements(value, "fixture");
  assert.deepEqual(prepared, value);
  assert.notEqual(prepared.limits, value.limits, "a copy");
  // No minimum is required of the spec any more.
  assert.deepEqual(prepareRequirements({ features: [], limits: {} }, "fixture"), { features: [], limits: {} });
  for (const name of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
    assert.throws(
      () => prepareRequirements({ features: [], limits: { [name]: 1 } }, "fixture"),
      new RegExp(`fixture ${name} is derived from its weights and cannot be declared`),
    );
  }
  for (const minimum of [-1, 1.5, "256", null]) {
    assert.throws(
      () => prepareRequirements({ features: [], limits: { maxComputeWorkgroupSizeX: minimum } }, "fixture"),
      /maxComputeWorkgroupSizeX must be a non-negative integer/,
    );
  }
  assert.throws(() => prepareRequirements({ features: [1], limits: {} }, "fixture"), /required features are invalid/);
  assert.throws(() => prepareRequirements({ features: [], limits: [] }, "fixture"), /required limits are invalid/);
  assert.throws(() => prepareRequirements({ features: [], limits: {}, extra: 1 }, "fixture"), /unknown or missing fields/);
});

const root = await mkdtemp(join(tmpdir(), "drowse-catalog-builder-"));
const server = await createServer({
  root: join(import.meta.dirname, ".."),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});
try {
  const browser = await server.ssrLoadModule("/src/lib/runtime/catalog.ts");
  const chatThinking = {
    start: "<think>",
    end: "</think>",
    startsInThinking: false,
    startTokenIds: [151667],
    endTokenIds: [151668],
  };

  // A q4 chat model, published at its converted revision, as a snapshot: the converted repository
  // also holds a README, the converter's sidecar and a packs directory, none of them model files.
  const qwenFiles = q4ModelFiles({ chatTemplate: "{% for message in messages %}{{ message.content }}{% endfor %}" });
  const qwenDirectory = join(root, "models", "qwen3");
  await mkdir(join(qwenDirectory, "packs"), { recursive: true });
  for (const [path, bytes] of Object.entries(qwenFiles)) await writeFile(join(qwenDirectory, path), bytes);
  await writeFile(join(qwenDirectory, "README.md"), "# fixture\n");
  await writeFile(join(qwenDirectory, "LICENSE.model"), "Apache License 2.0\n");
  await writeFile(join(qwenDirectory, "lock-entry.json"), "{}");
  await writeFile(join(qwenDirectory, "packs", "core.drowse"), "old core");
  const qwen = lockModelFor(qwenFiles, {
    id: "qwen3-fixture",
    architecture: "qwen3",
    weightFormat: "mlc-q4f32_1",
    thinkingProfile: chatThinking,
    sourceRepository: "Qwen/Qwen3-Fixture",
    convertedRevision: "b".repeat(40),
  });

  // An f16 base model as a Hugging Face cache snapshot: every file a link to its blob, and the MLC
  // files an earlier revision published still in the repository (not part of this format).
  const gpt2Files = f16ModelFiles();
  const earlierMlc = q4ModelFiles({ modelType: "gpt2" });
  const gpt2Directory = join(root, "models", "gpt2");
  await mkdir(gpt2Directory, { recursive: true });
  await mkdir(join(root, "blobs"), { recursive: true });
  const gpt2License = { "LICENSE.model": "MIT License\n" };
  for (const [path, bytes] of Object.entries({ ...earlierMlc, ...gpt2Files, ...gpt2License })) {
    const blob = join(root, "blobs", sha256Hex(bytes));
    await writeFile(blob, bytes);
    await symlink(blob, join(gpt2Directory, path));
  }
  const gpt2 = lockModelFor(gpt2Files, {
    id: "gpt2-fixture",
    modelType: "base",
    architecture: "gpt2",
    weightFormat: "safetensors-f16",
    contextProfiles: [1024],
    sourceRepository: "openai-community/gpt2",
    convertedRevision: "d".repeat(40),
  });
  const pythia = lockModelFor(f16ModelFiles({ modelType: "gpt_neox", seed: 3 }), {
    id: "pythia-fixture",
    modelType: "base",
    architecture: "gpt_neox",
    weightFormat: "safetensors-f16",
    contextProfiles: [2048],
    published: false,
  });
  const runtimeLock = {
    $schema: "./runtime-lock.schema.json",
    schemaVersion: 3,
    status: "verified",
    engine: { ...FIXTURE_ENGINE },
    wireFormat: "melatonin-hook-program-v1",
    models: [qwen, gpt2, pythia],
  };
  validateRuntimeLock(runtimeLock);
  assert.equal(qwen.weightsSha256, expectedWeightsSha256(qwenFiles));

  const packDirectories = {};
  const packs = {};
  for (const [name, entries] of Object.entries({
    core: [["packs/core.drowse", "core pack"]],
    jlens: [["packs/jlens/manifest.json", "jlens manifest"], ["packs/jlens/layer-1.safetensors", "jlens tensors"]],
    slens: [["packs/slens/manifest.json", "slens manifest"], ["packs/slens/out.layer-0.safetensors", "slens tensors"]],
    units: [["packs/units/units.json", "units record"], ["packs/units/reads.layer-0.safetensors", "units tensors"]],
    sae: [["packs/sae/manifest.json", "sae manifest"], ["packs/sae/layer-1.safetensors", "sae tensors"]],
    "gpt2-core": [["packs/core.drowse", "gpt2 core pack"]],
  })) {
    packDirectories[name] = join(root, name);
    packs[name] = await packArtifactSet(packDirectories[name], entries);
  }
  const instrumentRevision = "c".repeat(40);
  const pack = (model, kind, directory, contextTokens, extra = {}) => ({
    id: `${model.id}-${kind}`,
    kind,
    displayName: kind,
    license: kind === "core" ? "AGPL-3.0-or-later" : "Apache-2.0",
    directory,
    sourceRepository: kind === "core" ? model.convertedRepository : `${model.convertedRepository}-instruments`,
    sourceRevision: kind === "core" ? model.convertedRevision : instrumentRevision,
    required: kind === "core",
    compatibleContextTokens: contextTokens,
    ...extra,
  });
  const contextProfile = (contextTokens) => ({
    contextTokens,
    minimumCalibrationScore: 1,
    minimumDeviceMemoryGiB: 4,
    expectedPrefillTokensPerSecond: [1, 2],
    expectedDecodeTokensPerSecond: [3, 4],
    measuredDevices: 1,
  });
  const declaredLimits = { maxComputeWorkgroupStorageSize: 16_384, maxComputeInvocationsPerWorkgroup: 256 };
  const spec = {
    schemaVersion: 1,
    models: [{
      id: qwen.id,
      variantId: `${qwen.id}-q4f32`,
      tier: "balanced",
      displayName: "Qwen3 fixture",
      description: "Catalog builder fixture",
      license: "Apache-2.0",
      languages: ["en", "zh"],
      modelDirectory: "models/qwen3",
      contextProfiles: [2048, 4096].map(contextProfile),
      requirements: { features: [], limits: { ...declaredLimits } },
      packs: [
        pack(qwen, "core", "core", [2048, 4096]),
        pack(qwen, "jlens", "jlens", [2048, 4096]),
        pack(qwen, "slens", "slens", [2048, 4096]),
        pack(qwen, "units", "units", [2048, 4096]),
        pack(qwen, "sae", "sae", [2048]),
      ],
    }, {
      id: gpt2.id,
      modelType: "base",
      variantId: `${gpt2.id}-f16`,
      tier: "fastest",
      displayName: "GPT-2 fixture",
      description: "",
      license: "MIT",
      languages: ["en"],
      modelDirectory: "models/gpt2",
      contextProfiles: [contextProfile(1024)],
      requirements: { features: [], limits: {} },
      packs: [pack(gpt2, "core", "gpt2-core", [1024])],
    }],
  };
  const semanticCalls = [];
  const validateSemantics = async (...args) => semanticCalls.push(args);
  const build = (value = spec, lock = runtimeLock) => prepareCatalog(value, lock, root, validateSemantics);
  const catalog = await build();
  const [qwenVariant, gpt2Variant] = catalog.models.map((model) => model.variants[0]);

  await check("the catalog is its models, each variant naming its model identity", async () => {
    assert.deepEqual(Object.keys(catalog), ["models"]);
    for (const variant of [qwenVariant, gpt2Variant]) {
      assert.deepEqual(Object.keys(variant).sort(), [
        "contextProfiles", "downloadBytes", "files", "id", "modelIdentity", "modelIdentitySha256",
        "packs", "requiredCorePackBytes", "requirements", "thinkingProfile", "tier",
      ]);
    }
    // The signed catalog's sequence and validity window are gone from the spec too.
    for (const field of ["sequence", "issuedAt", "expiresAt"]) {
      await assert.rejects(
        () => prepareCatalog({ ...spec, [field]: 1 }, runtimeLock, root, async () => {}),
        /release spec has unknown or missing fields/,
      );
    }
    assert.equal(catalog.models[0].sourceUrl, "https://huggingface.co/Qwen/Qwen3-Fixture");
    assert.equal("modelType" in catalog.models[0], false);
    assert.equal(catalog.models[1].modelType, "base");
    assert.deepEqual(qwenVariant.thinkingProfile, chatThinking);
    assert.equal(gpt2Variant.thinkingProfile, null);
  });

  // The catalog as the app holds it: each variant's runtime identity is its model on the lock's engine.
  const parsed = browser.parseCatalog(catalog, catalogRuntimeLock(runtimeLock));
  const [qwenParsed, gpt2Parsed] = parsed.models.map((model) => model.variants[0]);

  await check("variants carry the lock's model identity; the app pairs it with its engine", () => {
    for (const [variant, parsedVariant, lock, files] of [
      [qwenVariant, qwenParsed, qwen, qwenFiles],
      [gpt2Variant, gpt2Parsed, gpt2, gpt2Files],
    ]) {
      const model = lockedModelIdentity(runtimeLock, lock.id);
      assert.deepEqual(variant.modelIdentity, model);
      assert.deepEqual(parsedVariant.runtimeIdentity, { model, engine: FIXTURE_ENGINE });
      assert.equal(model.weightsSha256, expectedWeightsSha256(files));
      assert.equal(model.wireFormat, "melatonin-hook-program-v1");
      // The tools' digests agree with the browser's.
      assert.equal(variant.modelIdentitySha256, browser.modelIdentitySha256(model));
      assert.equal(variant.modelIdentitySha256, digestCanonical(model));
      assert.equal(parsedVariant.runtimeIdentitySha256, browser.runtimeIdentitySha256(parsedVariant.runtimeIdentity));
      assert.notEqual(variant.modelIdentitySha256, parsedVariant.runtimeIdentitySha256);
    }
    assert.notEqual(qwenVariant.modelIdentitySha256, gpt2Variant.modelIdentitySha256);
  });

  await check("licenses link their text in the converted repository at the locked revision", async () => {
    assert.deepEqual(catalog.models.map((model) => model.license), [
      {
        name: "Apache-2.0",
        url: `https://huggingface.co/${qwen.convertedRepository}/blob/${qwen.convertedRevision}/LICENSE.model`,
        notice: null,
      },
      {
        name: "MIT",
        url: `https://huggingface.co/${gpt2.convertedRepository}/blob/${gpt2.convertedRevision}/LICENSE.model`,
        notice: null,
      },
    ]);
    // Gemma links its terms and carries the notice its NOTICE.txt gives.
    const gemmaDirectory = join(root, "models", "gemma");
    await mkdir(gemmaDirectory, { recursive: true });
    await writeFile(join(gemmaDirectory, "GEMMA-TERMS.html"), "<p>terms</p>\n");
    await writeFile(join(gemmaDirectory, "NOTICE.txt"), `${GEMMA_NOTICE}\n`);
    const gemmaLock = { id: "gemma-fixture", convertedRepository: "stdlogits/drowse-web-gemma", convertedRevision: "f".repeat(40) };
    assert.deepEqual(await modelLicense("Gemma", gemmaLock, gemmaDirectory), {
      name: "Gemma",
      url: `https://huggingface.co/stdlogits/drowse-web-gemma/blob/${"f".repeat(40)}/GEMMA-TERMS.html`,
      notice: GEMMA_NOTICE,
    });
    await writeFile(join(gemmaDirectory, "NOTICE.txt"), "Some other notice\n");
    await assert.rejects(() => modelLicense("Gemma", gemmaLock, gemmaDirectory), /gemma-fixture NOTICE\.txt does not carry the Gemma notice/);
    await rm(join(gemmaDirectory, "GEMMA-TERMS.html"));
    await assert.rejects(() => modelLicense("Gemma", gemmaLock, gemmaDirectory), /gemma-fixture GEMMA-TERMS\.html is missing/);
    await assert.rejects(() => modelLicense("Apache-2.0", gemmaLock, gemmaDirectory), /gemma-fixture LICENSE\.model is missing/);
    await assert.rejects(() => modelLicense("", gemmaLock, gemmaDirectory), /gemma-fixture license/);
  });

  await check("context bindings and packs bind the model identity, not the runtime identity", () => {
    for (const [variant, parsedVariant] of [[qwenVariant, qwenParsed], [gpt2Variant, gpt2Parsed]]) {
      for (const profile of variant.contextProfiles) {
        assert.notEqual(profile.bindingSha256, contextBindingSha256(parsedVariant.runtimeIdentitySha256, profile.contextTokens));
        const expected = contextBindingSha256(variant.modelIdentitySha256, profile.contextTokens);
        assert.equal(profile.bindingSha256, expected);
        assert.equal(profile.bindingSha256, browser.contextBindingSha256(variant.modelIdentitySha256, profile.contextTokens));
      }
      for (const entry of variant.packs) assert.equal(entry.modelIdentitySha256, variant.modelIdentitySha256);
    }
    const binding = (tokens) => contextBindingSha256(qwenVariant.modelIdentitySha256, tokens);
    assert.deepEqual(qwenVariant.contextProfiles.map((profile) => profile.contextTokens), [2048, 4096]);
    assert.deepEqual(
      Object.fromEntries(qwenVariant.packs.map((entry) => [entry.kind, entry.compatibleContextBindingSha256])),
      {
        core: [binding(2048), binding(4096)],
        jlens: [binding(2048), binding(4096)],
        slens: [binding(2048), binding(4096)],
        units: [binding(2048), binding(4096)],
        sae: [binding(2048)],
      },
    );
    assert.deepEqual(gpt2Variant.packs[0].compatibleContextBindingSha256, [contextBindingSha256(gpt2Variant.modelIdentitySha256, 1024)]);
  });

  await check("variant files are exactly the format's model files at the locked revision", () => {
    for (const [variant, lock, files] of [[qwenVariant, qwen, qwenFiles], [gpt2Variant, gpt2, gpt2Files]]) {
      assert.deepEqual(variant.files.map((file) => file.path), Object.keys(files).sort());
      for (const file of variant.files) {
        assert.equal(file.revision, lock.convertedRevision);
        assert.equal(file.url, `https://huggingface.co/${lock.convertedRepository}/resolve/${lock.convertedRevision}/${file.path}`);
        assert.equal(file.bytes, files[file.path].length);
        assert.equal(file.sha256, sha256Hex(files[file.path]));
      }
      assert.equal(variant.downloadBytes, sum(variant.files));
      assert.equal(browser.weightsSha256(variant.files), lock.weightsSha256);
    }
    assert.deepEqual(
      qwenVariant.files.map((file) => [file.path, file.role]),
      [
        ["chat_template.jinja", "chat_template"],
        ["mlc-chat-config.json", "configuration"],
        ["params_shard_0.bin", "weight"],
        ["params_shard_1.bin", "weight"],
        ["tensor-cache.json", "weight_manifest"],
        ["tokenizer.json", "tokenizer"],
        ["tokenizer_config.json", "tokenizer_config"],
      ],
    );
    assert.deepEqual(gpt2Variant.files.map((file) => file.role), ["configuration", "weight", "tokenizer", "tokenizer_config"]);
  });

  await check("buffer limits are the largest weight binding, other limits as declared", () => {
    assert.deepEqual(qwenVariant.requirements, {
      features: [],
      limits: { ...declaredLimits, maxBufferSize: Q4_LARGEST_BINDING, maxStorageBufferBindingSize: Q4_LARGEST_BINDING },
    });
    assert.deepEqual(gpt2Variant.requirements, {
      features: [],
      limits: { maxBufferSize: F16_LARGEST_BINDING, maxStorageBufferBindingSize: F16_LARGEST_BINDING },
    });
    assert.deepEqual(spec.models[0].requirements.limits, declaredLimits, "the spec is not mutated");
  });

  await check("packs: bytes, files, source revisions and semantic validation", () => {
    assert.equal(qwenVariant.requiredCorePackBytes, sum(packs.core));
    assert.equal(gpt2Variant.requiredCorePackBytes, sum(packs["gpt2-core"]));
    for (const entry of qwenVariant.packs) {
      const name = entry.kind;
      assert.equal(entry.bytes, sum(packs[name]));
      const repository = entry.kind === "core" ? qwen.convertedRepository : `${qwen.convertedRepository}-instruments`;
      const revision = entry.kind === "core" ? qwen.convertedRevision : instrumentRevision;
      assert.equal(entry.sourceRepository, repository);
      assert.equal(entry.sourceRevision, revision);
      assert.deepEqual(entry.files.map((file) => [file.path, file.role, file.url]), packs[name].map((file) => [
        file.path,
        entry.kind === "core" ? "core_pack" : "instrument",
        `https://huggingface.co/${repository}/resolve/${revision}/${file.path}`,
      ]));
    }
    // A units pack validates through the R and S lens packs and the core pack beside it.
    assert.deepEqual(semanticCalls.map(([modelId, kind, directory, runner, companions, core]) =>
      [modelId, kind, directory, runner, companions, core]), [
      [qwen.id, "core", packDirectories.core, undefined, [], null],
      [qwen.id, "jlens", packDirectories.jlens, undefined, [], null],
      [qwen.id, "slens", packDirectories.slens, undefined, [], null],
      [qwen.id, "units", packDirectories.units, undefined, [packDirectories.jlens, packDirectories.slens], packDirectories.core],
      [qwen.id, "sae", packDirectories.sae, undefined, [], null],
      [gpt2.id, "core", packDirectories["gpt2-core"], undefined, [], null],
    ]);
  });

  await check("the app's parser accepts the catalog against the lock's published models", async () => {
    const lock = catalogRuntimeLock(runtimeLock);
    // The pending model is not published, so it is not in the lock the app checks against.
    assert.deepEqual(lock.models.map((model) => model.model.sourceModel), [qwen.sourceRepository, gpt2.sourceRepository]);
    assert.deepEqual(await parseWithAppParser(catalog, runtimeLock), parsed);
    // A lock with other weights does not publish the variant.
    const otherWeights = structuredClone(runtimeLock);
    otherWeights.models[0].weightsSha256 = "9".repeat(64);
    await assert.rejects(
      () => parseWithAppParser(catalog, otherWeights),
      /qwen3-fixture-q4f32 is not a published model of the runtime lock/,
    );
    const parses = (document) => browser.parseCatalog(document, lock);
    const tampered = structuredClone(catalog);
    tampered.models[0].variants[0].packs[1].modelIdentitySha256 = tampered.models[1].variants[0].modelIdentitySha256;
    assert.throws(() => parses(tampered), /pack qwen3-fixture-jlens has a different model identity/);
    // A context binds the model identity, never the runtime identity.
    const engineBound = structuredClone(catalog);
    engineBound.models[0].variants[0].contextProfiles[0].bindingSha256 =
      contextBindingSha256(qwenParsed.runtimeIdentitySha256, 2048);
    assert.throws(() => parses(engineBound), /context 2048 binding digest is invalid/);
  });

  await check("the instrument rules that remain", async () => {
    const withPacks = (index, change) => {
      const value = structuredClone(spec);
      value.models[index].packs = change(value.models[index].packs);
      return value;
    };
    // Units-capable chat models no longer must ship R, S and units packs: core and an R lens do.
    const lean = await build(withPacks(0, (list) => list.filter((entry) => ["core", "jlens"].includes(entry.kind))));
    assert.deepEqual(lean.models[0].variants[0].packs.map((entry) => entry.kind), ["core", "jlens"]);
    assert.doesNotThrow(() => browser.parseCatalog(lean, catalogRuntimeLock(runtimeLock)));
    // Several R lenses at one context are allowed.
    const twoLenses = await build(withPacks(0, (list) => [...list, { ...list[1], id: `${qwen.id}-jlens-2` }]));
    assert.equal(twoLenses.models[0].variants[0].packs.filter((entry) => entry.kind === "jlens").length, 2);
    assert.doesNotThrow(() => browser.parseCatalog(twoLenses, catalogRuntimeLock(runtimeLock)));
    // At most one SAE, S lens and units pack per context.
    for (const [kind, label] of [["sae", "SAE"], ["slens", "S-lens"], ["units", "units"]]) {
      await assert.rejects(
        () => build(withPacks(0, (list) => [...list, { ...list.find((entry) => entry.kind === kind), id: `${qwen.id}-${kind}-2` }])),
        new RegExp(`qwen3-fixture context 2048 has multiple compatible ${label} packs`),
      );
    }
    // A units pack needs its R and S lenses at the same context.
    await assert.rejects(
      () => build(withPacks(0, (list) => list.filter((entry) => entry.kind !== "slens"))),
      /qwen3-fixture context 2048 has a units pack without its R and S lens packs/,
    );
    await assert.rejects(
      () => build(withPacks(0, (list) => list.map((entry) =>
        entry.kind === "slens" ? { ...entry, compatibleContextTokens: [2048] } : entry))),
      /qwen3-fixture context 4096 has a units pack without its R and S lens packs/,
    );
    await assert.rejects(
      () => build(withPacks(1, (list) => [
        ...list,
        pack(gpt2, "slens", "slens", [1024]),
        pack(gpt2, "units", "units", [1024]),
      ])),
      /gpt2-fixture context 1024 has a units pack without its R and S lens packs/,
    );
    // A chat model needs an R lens; a base model does not.
    await assert.rejects(
      () => build(withPacks(0, (list) => list.filter((entry) => !["jlens", "units"].includes(entry.kind)))),
      /qwen3-fixture must include an existing compatible R-lens pack/,
    );
  });

  await check("model refusals: pending, unknown, model type, weights and tokenizer drift", async () => {
    const pendingSpec = structuredClone(spec);
    pendingSpec.models[1] = { ...pendingSpec.models[1], id: pythia.id, contextProfiles: [contextProfile(2048)] };
    await assert.rejects(() => build(pendingSpec), /pythia-fixture is pending: it has no published converted revision/);
    const unknown = structuredClone(spec);
    unknown.models[0].id = "missing";
    await assert.rejects(() => build(unknown), /unknown runtime model missing/);
    const asBase = structuredClone(spec);
    asBase.models[0].modelType = "base";
    await assert.rejects(() => build(asBase), /qwen3-fixture model type differs from its runtime lock/);
    const asChat = structuredClone(spec);
    delete asChat.models[1].modelType;
    await assert.rejects(() => build(asChat), /gpt2-fixture model type differs from its runtime lock/);
    const repeated = structuredClone(spec);
    repeated.models.push(structuredClone(repeated.models[0]));
    await assert.rejects(() => build(repeated), /release spec repeats a model id/);
    // The directory's weights are the lock's.
    const otherWeights = structuredClone(runtimeLock);
    otherWeights.models[0].weightsSha256 = "9".repeat(64);
    await assert.rejects(() => build(spec, otherWeights), /qwen3-fixture weights digest [0-9a-f]{64} differs from the lock's 9{64}/);
    const otherTokenizer = structuredClone(runtimeLock);
    otherTokenizer.models[1].tokenizerConfigSha256 = "8".repeat(64);
    await assert.rejects(() => build(spec, otherTokenizer), /gpt2-fixture tokenizer_config digest [0-9a-f]{64} differs from the lock's tokenizerConfigSha256/);
    const otherShape = structuredClone(runtimeLock);
    otherShape.models[0].layerMap = [0, 1, 2];
    await assert.rejects(() => build(spec, otherShape), /qwen3-fixture mlc-chat-config\.json shape .* differs from the lock/);
    for (const name of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
      const declared = structuredClone(spec);
      declared.models[0].requirements.limits[name] = 1 << 30;
      await assert.rejects(() => build(declared), new RegExp(`${name} is derived from its weights and cannot be declared`));
    }
    const escaping = structuredClone(spec);
    escaping.models[0].modelDirectory = "../outside";
    await assert.rejects(() => build(escaping), /qwen3-fixture modelDirectory is unsafe/);
    const extraField = structuredClone(spec);
    extraField.models[0].structuredHookProfile = "standard-v5";
    await assert.rejects(() => build(extraField), /release model has unknown or missing fields/);
  });

  await check("context and pack refusals", async () => {
    const mutated = (change) => {
      const value = structuredClone(spec);
      change(value.models[0]);
      return value;
    };
    await assert.rejects(() => build(mutated((model) => model.contextProfiles.pop())), /do not close the runtime lock/);
    await assert.rejects(
      () => build(mutated((model) => model.contextProfiles.push(contextProfile(1024)))),
      /qwen3-fixture context 1024 is not runtime-locked/,
    );
    await assert.rejects(
      () => build(mutated((model) => { model.packs[4].compatibleContextTokens = [1024]; })),
      /qwen3-fixture pack names an unknown context 1024/,
    );
    await assert.rejects(
      () => build(mutated((model) => { model.packs[0].sourceRepository = "stdlogits/drowse-web-wrong"; })),
      /must share the immutable model revision/,
    );
    await assert.rejects(
      () => build(mutated((model) => { model.packs[0].sourceRevision = "e".repeat(40); })),
      /must share the immutable model revision/,
    );
    await assert.rejects(
      () => build(mutated((model) => { model.packs[1].sourceRepository = "stdlogits/drowse-web-other-instruments"; })),
      /must use the provisioned instrument repository/,
    );
    await assert.rejects(
      () => build(mutated((model) => { model.packs[1].sourceRevision = "main"; })),
      /pack has no immutable source revision/,
    );
    await assert.rejects(
      () => build(mutated((model) => { model.packs[1].required = true; })),
      /core packs must be required and instruments optional/,
    );
    await assert.rejects(() => build(mutated((model) => { model.packs = []; })), /has no required core pack/);
    await assert.rejects(
      () => build(mutated((model) => { model.packs = model.packs.slice(1); })),
      /must have exactly one required core pack/,
    );
    await assert.rejects(
      () => build(mutated((model) => { model.packs[1].kind = "probe"; })),
      /pack kind is invalid/,
    );
    const failing = async (modelId, kind) => {
      if (kind === "slens") throw new Error(`${modelId} ${kind} pack failed semantic validation`);
    };
    await assert.rejects(() => prepareCatalog(spec, runtimeLock, root, failing), /qwen3-fixture slens pack failed semantic validation/);
  });

  await check("pack directories close their manifest", async () => {
    const core = packDirectories.core;
    assert.deepEqual(await validatePackDirectory(core), { schemaVersion: 1, files: packs.core });
    await writeFile(join(core, "undeclared.bin"), "undeclared");
    await assert.rejects(() => validatePackDirectory(core), /does not exactly close the pack directory/);
    await rm(join(core, "undeclared.bin"));
    await symlink(join(root, "blobs"), join(core, "linked"));
    await assert.rejects(() => validatePackDirectory(core), /symbolic link: linked/);
    await rm(join(core, "linked"));
    await writeFile(join(core, "packs/core.drowse"), "changed!!");
    await assert.rejects(() => validatePackDirectory(core), /size differs|digest differs/);
    await writeFile(join(core, "packs/core.drowse"), "core pacK");
    await assert.rejects(() => validatePackDirectory(core), /pack artifact digest differs for packs\/core\.drowse/);
    await writeFile(join(core, "packs/core.drowse"), "core pack");
    await writeFile(join(core, "hosted-pack-artifacts.json"), JSON.stringify({ schemaVersion: 1, files: [...packs.core, ...packs.core] }));
    await assert.rejects(() => validatePackDirectory(core), /repeats a file path/);
    await writeFile(join(core, "hosted-pack-artifacts.json"), JSON.stringify({ schemaVersion: 1, files: [{ ...packs.core[0], path: "../core.drowse" }] }));
    await assert.rejects(() => validatePackDirectory(core), /pack artifact path is unsafe/);
    await writeFile(join(core, "hosted-pack-artifacts.json"), JSON.stringify({ schemaVersion: 1, files: packs.core }));
    assert.deepEqual(await validatePackDirectory(core), { schemaVersion: 1, files: packs.core });
  });
} finally {
  await server.close();
  await rm(root, { recursive: true, force: true });
}

console.log(`hosted catalog builder checks passed (${checks} groups)`);

async function packArtifactSet(directory, entries) {
  const files = [];
  for (const [path, contents] of entries) {
    await mkdir(join(directory, path, ".."), { recursive: true });
    await writeFile(join(directory, path), contents);
    files.push({ path, bytes: Buffer.byteLength(contents), sha256: sha256Hex(contents) });
  }
  await writeFile(join(directory, "hosted-pack-artifacts.json"), JSON.stringify({ schemaVersion: 1, files }));
  return files;
}

function sum(files) {
  return files.reduce((total, file) => total + file.bytes, 0);
}
