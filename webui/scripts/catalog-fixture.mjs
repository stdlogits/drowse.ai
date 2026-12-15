import { createHash } from "node:crypto";

/** The engine build the fixture catalog and its lock name. */
export const FIXTURE_ENGINE = Object.freeze({
  engine: "melatonin",
  melatoninVersion: "0.4.1",
  melatoninWasmSha256: "1".repeat(64),
  drowseCoreVersion: "6.1.4",
  drowseCoreWasmSha256: "2".repeat(64),
});
export const FIXTURE_REVISION = "a".repeat(40);
export const FIXTURE_SIGNATURE = {
  schemaVersion: 1,
  algorithm: "Ed25519",
  keyId: "fixture-key",
  signature: Buffer.alloc(64).toString("base64"),
};

export function catalogFixture(overrides = {}) {
  const file = (path, role, bytes, sha256) => ({
    path,
    role,
    url: `https://huggingface.co/a9lim/drowse-web-fixture/resolve/${FIXTURE_REVISION}/${path}`,
    revision: FIXTURE_REVISION,
    bytes,
    sha256,
  });
  const files = [
    file("mlc-chat-config.json", "configuration", 100, "a".repeat(64)),
    file("tensor-cache.json", "weight_manifest", 100, "5".repeat(64)),
    file("params_shard_0.bin", "weight", 700, "3".repeat(64)),
    file("tokenizer.json", "tokenizer", 700, "6".repeat(64)),
    file("tokenizer_config.json", "tokenizer_config", 100, "7".repeat(64)),
  ];
  const model = {
    sourceModel: "HuggingFaceTB/SmolLM2-360M-Instruct",
    sourceRevision: FIXTURE_REVISION,
    weightFormat: "mlc-q4f32_1",
    weightsSha256: weightsSha256(files),
    tokenizerSha256: "6".repeat(64),
    tokenizerConfigSha256: "7".repeat(64),
    chatTemplateSha256: null,
    wireFormat: "melatonin-hook-program-v1",
    hiddenSize: 960,
    layerMap: [0, 1],
  };
  const runtimeIdentity = { model, engine: { ...FIXTURE_ENGINE } };
  const runtimeIdentitySha256 = digestCanonical(runtimeIdentity);
  const modelIdentitySha256 = digestCanonical(model);
  const bindingSha256 = digestCanonical({ contextTokens: 2048, modelIdentitySha256 });
  const document = {
    schemaVersion: 1,
    sequence: 7,
    issuedAt: "2026-01-01T00:00:00.000Z",
    expiresAt: "2027-01-01T00:00:00.000Z",
    engine: { ...FIXTURE_ENGINE },
    models: [{
      id: "smollm2-360m",
      displayName: "SmolLM2 360M",
      description: "Deterministic catalog fixture",
      sourceUrl: "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct",
      license: "Apache-2.0",
      languages: ["en"],
      variants: [{
        id: "smollm2-360m-q4f32",
        tier: "fastest",
        thinkingProfile: null,
        contextProfiles: [{
          contextTokens: 2048,
          bindingSha256,
          minimumCalibrationScore: 5,
          minimumDeviceMemoryGiB: 4,
          expectedPrefillTokensPerSecond: [20, 40],
          expectedDecodeTokensPerSecond: [8, 16],
          measuredDevices: 2,
        }],
        downloadBytes: files.reduce((sum, artifact) => sum + artifact.bytes, 0),
        requiredCorePackBytes: 250,
        requirements: {
          features: [],
          limits: {
            maxBufferSize: 737_280,
            maxStorageBufferBindingSize: 737_280,
            maxComputeWorkgroupSizeX: 256,
            maxComputeInvocationsPerWorkgroup: 256,
          },
        },
        runtimeIdentity,
        runtimeIdentitySha256,
        modelIdentitySha256,
        files,
        packs: [{
          id: "smollm2-core",
          kind: "core",
          displayName: "Core geometry",
          license: "AGPL-3.0-or-later",
          sourceRepository: "a9lim/drowse-web-fixture",
          sourceRevision: FIXTURE_REVISION,
          bytes: 250,
          required: true,
          modelIdentitySha256,
          compatibleContextBindingSha256: [bindingSha256],
          files: [file("packs/core.safetensors", "core_pack", 250, "4".repeat(64))],
        }, {
          id: "smollm2-jlens",
          kind: "jlens",
          displayName: "SmolLM2 J-lens",
          license: "Apache-2.0",
          sourceRepository: "a9lim/drowse-web-fixture-instruments",
          sourceRevision: FIXTURE_REVISION,
          bytes: 40,
          required: false,
          modelIdentitySha256,
          compatibleContextBindingSha256: [bindingSha256],
          files: [{
            ...file("packs/jlens.safetensors", "instrument", 40, "9".repeat(64)),
            url: `https://huggingface.co/a9lim/drowse-web-fixture-instruments/resolve/${FIXTURE_REVISION}/packs/jlens.safetensors`,
          }],
        }],
      }],
    }],
  };
  return Object.assign(document, overrides);
}

export function catalogBytes(overrides = {}) {
  return new TextEncoder().encode(JSON.stringify(catalogFixture(overrides)));
}

/** What the fixture lock records about a variant beyond its identity: its prefill chunk (the
 *  variant's smallest context) and its legacy MLC identity (none). */
export function fixtureModelContract(variant) {
  const prefillChunkSize = Math.min(...variant.contextProfiles.map((profile) => profile.contextTokens));
  return { prefillChunkSize, legacyRuntimeIdentitySha256: null };
}

export function catalogRuntimeLockModels(document = catalogFixture()) {
  return document.models.flatMap((model) => model.variants.map((variant) => ({
    runtimeIdentity: structuredClone(variant.runtimeIdentity),
    thinkingProfile: structuredClone(variant.thinkingProfile),
    convertedRepository: "a9lim/drowse-web-fixture",
    convertedRevision: FIXTURE_REVISION,
    contextProfiles: variant.contextProfiles.map((profile) => profile.contextTokens),
    ...fixtureModelContract(variant),
  })));
}

/** `weightsSha256` of catalog files (the configuration, weight manifest and weights). */
export function weightsSha256(files) {
  return digestCanonical(files
    .filter((file) => ["configuration", "weight_manifest", "weight"].includes(file.role))
    .map((file) => ({ path: file.path, sha256: file.sha256 }))
    .sort((left, right) => (left.path < right.path ? -1 : left.path > right.path ? 1 : 0)));
}

export function digestCanonical(value) {
  return createHash("sha256").update(canonicalJson(value)).digest("hex");
}
function canonicalJson(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  return `{${Object.entries(value)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([key, entry]) => `${JSON.stringify(key)}:${canonicalJson(entry)}`)
    .join(",")}}`;
}
