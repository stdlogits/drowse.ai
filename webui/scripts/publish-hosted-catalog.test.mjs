import assert from "node:assert/strict";
import { generateKeyPairSync, sign } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  lockedCatalogModels,
  parseArguments,
  uploadCommitRevision,
  validateCatalogBundle,
  validateCatalogAdvance,
  validatePublishedAdvance,
} from "./publish-hosted-catalog.mjs";
import {
  CATALOG_DIRECTORIES,
  CURRENT_CATALOG_URLS,
  catalogLocation,
  catalogUrls,
  previousCatalogDirectory,
} from "./hosted-catalog-location.mjs";
import {
  FIXTURE_ENGINE,
  FIXTURE_REVISION,
  catalogFixture,
  catalogRuntimeLockModels,
} from "./catalog-fixture.mjs";
import { lockedRuntimeIdentity } from "./hosted-runtime-identity.mjs";
import { pendingRuntimeModel, validateRuntimeLock } from "./runtime-lock-document.mjs";

assert.deepEqual(parseArguments(["catalog.json", "catalog.sig.json"]), {
  catalogPath: join(process.cwd(), "catalog.json"),
  signaturePath: join(process.cwd(), "catalog.sig.json"),
  previousLockPath: null,
  upload: false,
});
assert.equal(parseArguments(["catalog.json", "catalog.sig.json", "--upload"]).upload, true);
assert.equal(
  parseArguments(["--previous-lock", "old.json", "catalog.json", "catalog.sig.json"]).previousLockPath,
  join(process.cwd(), "old.json"),
);
assert.throws(() => parseArguments(["catalog.json"]), /usage/);
assert.throws(() => parseArguments(["catalog.json", "catalog.sig.json", "--previous-lock"]), /usage/);
assert.throws(
  () => parseArguments(["catalog.json", "catalog.sig.json", "--previous-lock", "--upload"]),
  /usage/,
);
assert.throws(
  () => parseArguments(["catalog.json", "catalog.sig.json", "--upload", "--upload"]),
  /usage/,
);

// The catalog publishes the lock's offered models: pending ones (no converted revision or weights
// digest yet) are left out, each offered one by its runtime identity on the lock's engine.
const runtimeLock = JSON.parse(await readFile(new URL("../../browser-runtime/runtime-lock.json", import.meta.url), "utf8"));
const offered = runtimeLock.models.filter((model) => !pendingRuntimeModel(model));
assert.deepEqual(
  runtimeLock.models.filter(pendingRuntimeModel).map((model) => model.id),
  ["gemma3-270m-instruct", "gpt2-base", "pythia-70m-base"],
);
const lockedModels = lockedCatalogModels(runtimeLock);
assert.equal(lockedModels.length, 6);
assert.deepEqual(lockedModels, offered.map((model) => ({
  modelType: model.modelType === "base" ? "base" : "chat",
  runtimeIdentity: lockedRuntimeIdentity(runtimeLock, model.id),
  thinkingProfile: model.thinkingProfile,
  convertedRepository: model.convertedRepository,
  convertedRevision: model.convertedRevision,
  contextProfiles: model.contextProfiles,
  prefillChunkSize: model.prefillChunkSize,
  legacyRuntimeIdentitySha256: model.legacyRuntimeIdentitySha256,
})));
assert.deepEqual(
  lockedModels.map((model) => [model.runtimeIdentity.model.sourceModel, model.modelType]),
  [
    ["unsloth/gemma-3-1b-it", "chat"],
    ["unsloth/gemma-3-4b-it", "chat"],
    ["Qwen/Qwen3-4B", "chat"],
    ["Qwen/Qwen3-1.7B", "chat"],
    ["google/gemma-3-1b-pt", "base"],
    ["Qwen/Qwen3.5-2B-Base", "base"],
  ],
);
for (const model of lockedModels) {
  assert.deepEqual(model.runtimeIdentity.engine, runtimeLock.engine);
  assert.equal(model.runtimeIdentity.model.weightFormat, "mlc-q4f32_1");
  assert.match(model.legacyRuntimeIdentitySha256, /^[0-9a-f]{64}$/);
}
// The entries are copies: changing one does not change the lock.
lockedModels[0].runtimeIdentity.model.layerMap.push(99);
lockedModels[0].contextProfiles.push(99);
assert.equal(runtimeLock.models.find((model) => model.id === "gemma3-1b-instruct").layerMap.includes(99), false);
assert.equal(runtimeLock.models.find((model) => model.id === "gemma3-1b-instruct").contextProfiles.includes(99), false);
// A lock offering nothing has nothing to publish.
const allPending = structuredClone(runtimeLock);
for (const model of allPending.models) Object.assign(model, { convertedRevision: null, weightsSha256: null });
validateRuntimeLock(allPending);
assert.throws(() => lockedCatalogModels(allPending), /runtime lock offers no model to publish/);
assert.throws(() => lockedCatalogModels({ ...runtimeLock, models: [] }), /runtime lock has no catalog models/);
assert.throws(() => lockedCatalogModels({}), /runtime lock has no catalog models/);

const repository = "stdlogits/drowse-web-catalog";
const distribution = {
  ...catalogUrls("v2/"),
  minimumAcceptedSequence: 7,
  publicKeys: [],
};
// Each runtime generation publishes at its own directory, which the distribution lock names (v4:
// melatonin, an engine in place of the runtime ABI, from sequence 13); earlier directories keep
// what deployed builds of their runtime read.
assert.deepEqual(CATALOG_DIRECTORIES, ["", "v2/", "v3/", "v4/"]);
const lockFile = JSON.parse(await readFile(new URL("../../browser-runtime/distribution-lock.json", import.meta.url), "utf8"));
assert.equal(lockFile.catalogUrl, CURRENT_CATALOG_URLS.catalogUrl);
assert.equal(lockFile.signatureUrl, CURRENT_CATALOG_URLS.signatureUrl);
assert.equal(lockFile.minimumAcceptedSequence, 13);
assert.equal(CURRENT_CATALOG_URLS.catalogUrl, `https://huggingface.co/${repository}/resolve/main/v4/catalog.json`);
assert.equal(CURRENT_CATALOG_URLS.signatureUrl, `https://huggingface.co/${repository}/resolve/main/v4/catalog.sig.json`);
assert.deepEqual(catalogLocation(lockFile), { repository, directory: "v4/" });
assert.deepEqual(catalogLocation(distribution), { repository, directory: "v2/" });
assert.deepEqual(catalogLocation(catalogUrls("")), { repository, directory: "" });
assert.equal(previousCatalogDirectory("v2/"), "");
assert.equal(previousCatalogDirectory("v3/"), "v2/");
assert.equal(previousCatalogDirectory("v4/"), "v3/");
assert.equal(previousCatalogDirectory(""), null);
assert.throws(() => previousCatalogDirectory("v5/"), /not a published catalog path/);
assert.throws(
  () => catalogLocation({
    ...distribution,
    signatureUrl: "https://huggingface.co/other/repo/resolve/main/v2/catalog.sig.json",
  }),
  /one directory of one repository/,
);
assert.throws(
  () => catalogLocation({ ...distribution, signatureUrl: catalogUrls("").signatureUrl }),
  /one directory of one repository/,
);
assert.throws(() => catalogLocation(catalogUrls("v5/")), /not a published catalog path/);
assert.throws(
  () => catalogLocation({ ...distribution, catalogUrl: `https://huggingface.co/${repository}/resolve/dev/v2/catalog.json` }),
  /main-branch URL/,
);
assert.throws(
  () => catalogLocation({ ...distribution, catalogUrl: `https://huggingface.co/${repository}/resolve/main/v2/../catalog.json` }),
  /catalog and signature|main-branch URL/,
);
const uploadedRevision = "b".repeat(40);
assert.equal(
  uploadCommitRevision(
    JSON.stringify({ url: `https://huggingface.co/${repository}/commit/${uploadedRevision}` }),
    repository,
  ),
  uploadedRevision,
);
for (const output of [
  "not-json",
  JSON.stringify({ url: `https://huggingface.co/${repository}/commit/${uploadedRevision}`, extra: true }),
  JSON.stringify({ url: `https://huggingface.co/other/repo/commit/${uploadedRevision}` }),
  JSON.stringify({ url: `https://huggingface.co/${repository}/resolve/main/catalog.json` }),
  JSON.stringify({ url: `https://huggingface.co/${repository}/commit/${uploadedRevision}?mutable=1` }),
]) {
  assert.throws(() => uploadCommitRevision(output, repository), /Hugging Face upload/);
}

const root = await mkdtemp(join(tmpdir(), "drowse-catalog-publisher-"));
try {
  const catalogPath = join(root, "catalog.json");
  const signaturePath = join(root, "catalog.sig.json");
  const document = catalogFixture();
  const exactBytes = Buffer.from(`${JSON.stringify(document)}\n`);
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const rawPublicKey = publicKey.export({ type: "spki", format: "der" }).subarray(-32);
  distribution.publicKeys = [{
    keyId: "fixture-key",
    ed25519PublicKeyBase64: rawPublicKey.toString("base64"),
  }];
  const envelope = {
    schemaVersion: 1,
    algorithm: "Ed25519",
    keyId: "fixture-key",
    signature: sign(null, exactBytes, privateKey).toString("base64"),
  };
  const publishedBytes = Buffer.from(JSON.stringify({ ...document, sequence: 6 }));
  const publishedSignature = Buffer.from(JSON.stringify({
    ...envelope,
    signature: sign(null, publishedBytes, privateKey).toString("base64"),
  }));
  assert.equal(validateCatalogAdvance(7, publishedBytes, publishedSignature, distribution.publicKeys), 6);
  for (const sequence of [3, 6, NaN]) {
    assert.throws(
      () => validateCatalogAdvance(sequence, publishedBytes, publishedSignature, distribution.publicKeys),
      /must advance the published sequence/,
    );
  }
  assert.equal(validateCatalogAdvance(7, null, null, distribution.publicKeys), null);
  assert.throws(
    () => validateCatalogAdvance(7, publishedBytes, null, distribution.publicKeys),
    /must both exist/,
  );
  assert.throws(
    () => validateCatalogAdvance(7, publishedBytes, publishedSignature, []),
    /not trusted/,
  );
  assert.throws(
    () => validateCatalogAdvance(7, Buffer.from("{}"), publishedSignature, distribution.publicKeys),
    /signature is invalid/,
  );
  const malformedBytes = Buffer.from(JSON.stringify({ sequence: "6" }));
  assert.throws(
    () => validateCatalogAdvance(7, malformedBytes, Buffer.from(JSON.stringify({
      ...envelope,
      signature: sign(null, malformedBytes, privateKey).toString("base64"),
    })), distribution.publicKeys),
    /sequence is invalid/,
  );
  // The first catalog at a new directory advances the sequence the previous directory published
  // (deployed builds still read it), verified with the published keys; later ones advance their
  // own directory's.
  const published = new Map([["", [publishedBytes, publishedSignature]]]);
  const fetchPair = async (directory) => published.get(directory) ?? [null, null];
  assert.deepEqual(
    await validatePublishedAdvance(7, "v2/", fetchPair, distribution.publicKeys),
    { directory: "", previousSequence: 6 },
  );
  for (const sequence of [5, 6]) {
    await assert.rejects(
      () => validatePublishedAdvance(sequence, "v2/", fetchPair, distribution.publicKeys),
      /must advance the published sequence 6/,
    );
  }
  const { publicKey: strangerKey } = generateKeyPairSync("ed25519");
  const strangerKeys = [{
    keyId: "fixture-key",
    ed25519PublicKeyBase64: strangerKey.export({ type: "spki", format: "der" }).subarray(-32).toString("base64"),
  }];
  await assert.rejects(
    () => validatePublishedAdvance(7, "v2/", fetchPair, strangerKeys),
    /signature is invalid/,
  );
  await assert.rejects(
    () => validatePublishedAdvance(7, "v2/", fetchPair, []),
    /not trusted/,
  );
  published.set("", [publishedBytes, null]);
  await assert.rejects(
    () => validatePublishedAdvance(7, "v2/", fetchPair, distribution.publicKeys),
    /must both exist/,
  );
  published.set("", [publishedBytes, publishedSignature]);
  const v2Bytes = Buffer.from(JSON.stringify({ ...document, sequence: 11 }));
  published.set("v2/", [v2Bytes, Buffer.from(JSON.stringify({
    ...envelope,
    signature: sign(null, v2Bytes, privateKey).toString("base64"),
  }))]);
  assert.deepEqual(
    await validatePublishedAdvance(12, "v2/", fetchPair, distribution.publicKeys),
    { directory: "v2/", previousSequence: 11 },
  );
  await assert.rejects(
    () => validatePublishedAdvance(11, "v2/", fetchPair, distribution.publicKeys),
    /must advance the published sequence 11/,
  );
  // Nothing published before it: only the root directory may start a lineage; a new directory
  // with no verified predecessor is refused.
  assert.deepEqual(
    await validatePublishedAdvance(1, "", async () => [null, null], distribution.publicKeys),
    { directory: null, previousSequence: null },
  );
  await assert.rejects(
    () => validatePublishedAdvance(11, "v2/", async () => [null, null], distribution.publicKeys),
    /first catalog at v2\/ must advance a published catalog at the root/,
  );
  await assert.rejects(
    () => validatePublishedAdvance(1, "v5/", fetchPair, distribution.publicKeys),
    /not a published catalog path/,
  );
  // The first melatonin catalog (v4/) advances the last one runtime v3 builds read (v3/, 12), not
  // the older directories'.
  const v3Bytes = Buffer.from(JSON.stringify({ ...document, sequence: 12 }));
  published.set("v3/", [v3Bytes, Buffer.from(JSON.stringify({
    ...envelope,
    signature: sign(null, v3Bytes, privateKey).toString("base64"),
  }))]);
  assert.deepEqual(
    await validatePublishedAdvance(lockFile.minimumAcceptedSequence, "v4/", fetchPair, distribution.publicKeys),
    { directory: "v3/", previousSequence: 12 },
  );
  await assert.rejects(
    () => validatePublishedAdvance(12, "v4/", fetchPair, distribution.publicKeys),
    /catalog sequence 12 must advance the published sequence 12/,
  );
  const v4Bytes = Buffer.from(JSON.stringify({ ...document, sequence: 13 }));
  published.set("v4/", [v4Bytes, Buffer.from(JSON.stringify({
    ...envelope,
    signature: sign(null, v4Bytes, privateKey).toString("base64"),
  }))]);
  assert.deepEqual(
    await validatePublishedAdvance(14, "v4/", fetchPair, distribution.publicKeys),
    { directory: "v4/", previousSequence: 13 },
  );
  published.delete("v3/");
  published.delete("v4/");
  await assert.rejects(
    () => validatePublishedAdvance(13, "v4/", fetchPair, distribution.publicKeys),
    /first catalog at v4\/ must advance a published catalog at v3\//,
  );

  await Promise.all([
    writeFile(catalogPath, exactBytes),
    writeFile(signaturePath, `${JSON.stringify(envelope)}\n`),
  ]);
  const checked = await validateCatalogBundle(
    catalogPath,
    signaturePath,
    distribution,
    catalogRuntimeLockModels(document),
  );
  assert.equal(checked.sequence, 7);
  assert.equal(checked.keyId, "fixture-key");

  const missingModel = structuredClone(catalogRuntimeLockModels(document)[0]);
  missingModel.runtimeIdentity.model.sourceModel = "fixture/missing-chat-model";
  await assert.rejects(
    () => validateCatalogBundle(catalogPath, signaturePath, distribution, [
      ...catalogRuntimeLockModels(document), missingModel,
    ]),
    /catalog is missing locked models: fixture\/missing-chat-model/,
  );
  missingModel.modelType = "base";
  missingModel.runtimeIdentity.model.sourceModel = "fixture/missing-base-model";
  await assert.rejects(
    () => validateCatalogBundle(catalogPath, signaturePath, distribution, [
      ...catalogRuntimeLockModels(document), missingModel,
    ]),
    /catalog is missing locked models: fixture\/missing-base-model/,
  );
  // The engine the catalog must name is the lock's: a catalog for another build is refused whole.
  const otherEngine = catalogRuntimeLockModels(document).map((model) => ({
    ...model,
    runtimeIdentity: { ...model.runtimeIdentity, engine: { ...FIXTURE_ENGINE, drowseCoreVersion: "6.2.0" } },
  }));
  await assert.rejects(
    () => validateCatalogBundle(catalogPath, signaturePath, distribution, otherEngine),
    /Catalog engine .* is incompatible with melatonin 0\.4\.1 .* drowse-core 6\.2\.0/,
  );
  // A variant the lock does not hold (other weights) is refused.
  const otherWeights = catalogRuntimeLockModels(document);
  otherWeights[0].runtimeIdentity.model.weightsSha256 = "9".repeat(64);
  await assert.rejects(
    () => validateCatalogBundle(catalogPath, signaturePath, distribution, otherWeights),
    /not present in the embedded browser runtime lock/,
  );
  await assert.rejects(
    () => validateCatalogBundle(catalogPath, signaturePath, { ...distribution, minimumAcceptedSequence: 8 },
      catalogRuntimeLockModels(document)),
    /older than the last accepted release/,
  );
  await assert.rejects(
    () => validateCatalogBundle(catalogPath, signaturePath, { ...distribution, publicKeys: [] },
      catalogRuntimeLockModels(document)),
    /Unknown catalog signing key fixture-key/,
  );
  await assert.rejects(
    () => validateCatalogBundle(join(root, "other.json"), signaturePath, distribution, catalogRuntimeLockModels(document)),
    /canonical published filenames/,
  );

  // End to end from a schema-3 lock: the fixture's variant as a published lock entry beside a
  // pending one. The pending model is not required of the catalog; once published, it is.
  const variant = document.models[0].variants[0];
  const identity = variant.runtimeIdentity.model;
  const fixtureLock = {
    $schema: "./runtime-lock.schema.json",
    schemaVersion: 3,
    status: "verified",
    engine: { ...FIXTURE_ENGINE },
    wireFormat: identity.wireFormat,
    models: [{
      id: "smollm2-360m",
      architecture: "qwen3",
      weightFormat: identity.weightFormat,
      thinkingProfile: null,
      sourceRepository: identity.sourceModel,
      sourceRevision: identity.sourceRevision,
      convertedRepository: "a9lim/drowse-web-fixture",
      convertedRevision: FIXTURE_REVISION,
      weightsSha256: identity.weightsSha256,
      tokenizerSha256: identity.tokenizerSha256,
      tokenizerConfigSha256: identity.tokenizerConfigSha256,
      chatTemplateSha256: identity.chatTemplateSha256,
      hiddenSize: identity.hiddenSize,
      layerMap: identity.layerMap,
      contextProfiles: [2048],
      prefillChunkSize: 2048,
      legacyRuntimeIdentitySha256: null,
    }, {
      id: "gpt2-fixture",
      modelType: "base",
      architecture: "gpt2",
      weightFormat: "safetensors-f16",
      thinkingProfile: null,
      sourceRepository: "openai-community/gpt2",
      sourceRevision: "b".repeat(40),
      convertedRepository: "a9lim/drowse-web-gpt2-fixture",
      convertedRevision: null,
      weightsSha256: null,
      tokenizerSha256: "c".repeat(64),
      tokenizerConfigSha256: "d".repeat(64),
      chatTemplateSha256: null,
      hiddenSize: 4,
      layerMap: [0, 1],
      contextProfiles: [1024],
      prefillChunkSize: 1024,
      legacyRuntimeIdentitySha256: null,
    }],
  };
  validateRuntimeLock(fixtureLock);
  const fixtureLockModels = lockedCatalogModels(fixtureLock);
  assert.equal(fixtureLockModels.length, 1);
  assert.deepEqual(fixtureLockModels[0].runtimeIdentity, variant.runtimeIdentity);
  assert.equal(fixtureLockModels[0].modelType, "chat");
  assert.equal(
    (await validateCatalogBundle(catalogPath, signaturePath, distribution, fixtureLockModels)).models,
    1,
  );
  const allOffered = structuredClone(fixtureLock);
  Object.assign(allOffered.models[1], { convertedRevision: "e".repeat(40), weightsSha256: "f".repeat(64) });
  await assert.rejects(
    () => validateCatalogBundle(catalogPath, signaturePath, distribution, lockedCatalogModels(allOffered)),
    /catalog is missing locked models: openai-community\/gpt2/,
  );

  await writeFile(catalogPath, Buffer.from(`${JSON.stringify({ ...document, sequence: 8 })}\n`));
  await assert.rejects(
    () => validateCatalogBundle(
      catalogPath,
      signaturePath,
      distribution,
      catalogRuntimeLockModels(document),
    ),
    /signature is invalid/,
  );
  const nextBytes = Buffer.from(`${JSON.stringify({ ...document, sequence: 8 })}\n`);
  await Promise.all([
    writeFile(catalogPath, nextBytes),
    writeFile(signaturePath, `${JSON.stringify({
      ...envelope,
      signature: sign(null, nextBytes, privateKey).toString("base64"),
    })}\n`),
  ]);
  const advanced = await validateCatalogBundle(
    catalogPath,
    signaturePath,
    distribution,
    catalogRuntimeLockModels(document),
  );
  assert.equal(advanced.sequence, 8);

} finally {
  await rm(root, { recursive: true, force: true });
}

console.log("hosted catalog publisher checks passed");
