#!/usr/bin/env node

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, readdir, stat } from "node:fs/promises";
import { resolve } from "node:path";
import { createServer } from "vite";
import { readRuntimeLock } from "./runtime-lock-document.mjs";
import { collectPackArtifacts } from "./assemble-hosted-pack.mjs";
import { readCoreManifoldSource } from "./hosted-core-manifold-source.mjs";
import { nativeFitModel } from "./hosted-native-models.mjs";
import { fitNativeNeutralWhitener } from "./neutral-whitener-node.mjs";
import { lockPackBinding } from "./hosted-pack-binding.mjs";

const options = parseArguments(process.argv.slice(2));
if (!options) {
  throw new Error(
    "usage: validate-hosted-core-pack.mjs MODEL_ID PACK_DIR [--runtime-lock PATH] [--neutral-rows FILE]\n" +
    "       [--weights-sha256 HEX]\n" +
    "  --neutral-rows    build_hosted_packs.py's core/neutral-rows.safetensors: refit the whitener from it\n" +
    "  --weights-sha256  a pending lock model's converted files' digest (convert_f16_artifacts.py lock-entry.json)\n" +
    "A pack binds the model identity, or (published before melatonin) the lock's legacy runtime identity.",
  );
}
const { modelId, input } = options;
const webuiRoot = resolve(import.meta.dirname, "..");
const repositoryRoot = resolve(webuiRoot, "..");
const directory = resolve(input);
if (!(await stat(directory)).isDirectory()) throw new Error("core pack path is not a directory");
const runtimeLockPath = options.runtimeLock
  ? resolve(options.runtimeLock)
  : resolve(repositoryRoot, "browser-runtime/runtime-lock.json");
const { value: runtimeLock } = await readRuntimeLock(runtimeLockPath);
const runtimeLockSource = options.runtimeLock ? "override" : "repository";
const binding = lockPackBinding(runtimeLock, modelId, { weightsSha256: options.weightsSha256 });
const { lock } = binding;
// Every sidecar and archive of one pack names the same identity: the model's or the legacy one.
let boundAs = null;
function requireBinding(identitySha256, contextBindingSha256OrNull, contextTokens, label) {
  const as = binding.boundAs(identitySha256);
  assert.ok(as !== null, `${label} binds ${identitySha256}, neither the model identity nor the lock's legacy identity`);
  assert.ok(boundAs === null || boundAs === as, `${label} binds the ${as} identity, the rest of the pack the ${boundAs}`);
  boundAs = as;
  if (contextBindingSha256OrNull !== null) {
    assert.equal(contextBindingSha256OrNull, binding.contextBinding(as, contextTokens), `${label}'s context binding`);
  }
}

const vite = await createServer({
  root: webuiRoot,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});
try {
  const [{
    decodeFp32Safetensors,
  }, {
    validateDrowseArchive,
  }, {
    BrowserFeasibilityCorePackCompiler,
  }] = await Promise.all([
    vite.ssrLoadModule("/src/hosted/artifacts/safetensors.ts"),
    vite.ssrLoadModule("/src/hosted/artifacts/drowseArchive.ts"),
    vite.ssrLoadModule("/src/hosted/runtime/browserCorePack.ts"),
  ]);
  const tensorSha256ByContext = {};
  const sidecarSha256ByContext = {};
  const ridgeByContext = {};
  const whitenerMeansByContext = {};
  const coreArtifacts = [];
  for (const contextTokens of lock.contextProfiles) {
    const contextDirectory = resolve(directory, String(contextTokens));
    const [tensorBytes, sidecarBytes] = await Promise.all([
      readFile(resolve(contextDirectory, "neutral-whitener.safetensors")),
      readFile(resolve(contextDirectory, "neutral-whitener.json")),
    ]);
    const currentTensorSha256 = sha256(tensorBytes);
    tensorSha256ByContext[contextTokens] = currentTensorSha256;
    sidecarSha256ByContext[contextTokens] = sha256(sidecarBytes);
    const sidecar = JSON.parse(sidecarBytes);
    ridgeByContext[contextTokens] = sidecar.ridge_per_layer;
    assert.deepEqual(Object.keys(sidecar).sort(), [
      "context_binding_sha256",
      "format_version",
      "hidden_size",
      "layer_map",
      "ridge_per_layer",
      "runtime_identity_sha256",
      "tensors_sha256",
    ]);
    assert.equal(sidecar.format_version, 1);
    requireBinding(
      sidecar.runtime_identity_sha256,
      sidecar.context_binding_sha256,
      contextTokens,
      `${contextTokens}/neutral-whitener.json`,
    );
    assert.equal(sidecar.hidden_size, lock.hiddenSize);
    assert.deepEqual(sidecar.layer_map, lock.layerMap);
    assert.equal(sidecar.tensors_sha256, currentTensorSha256);
    assert.deepEqual(Object.keys(sidecar.ridge_per_layer).map(Number), lock.layerMap);
    assert.ok(
      Object.values(sidecar.ridge_per_layer).every(
        (value) => typeof value === "number" && Number.isFinite(value) && value > 0,
      ),
    );
    const tensors = decodeFp32Safetensors(new Uint8Array(tensorBytes), "neutral-whitener.safetensors");
    const expectedKeys = [];
    for (const layer of lock.layerMap) {
      const prefix = `layer_${layer}`;
      const basisShape = tensors.description.shapes.get(`${prefix}.basis`);
      assert.ok(basisShape && basisShape.length === 2 && basisShape[1] === lock.hiddenSize);
      const rank = basisShape[0];
      expectedKeys.push(
        `${prefix}.basis`,
        `${prefix}.eigenvalues`,
        `${prefix}.inverse_scales`,
        `${prefix}.mean`,
      );
      (whitenerMeansByContext[contextTokens] ??= []).push(tensors.tensor(`${prefix}.mean`, [lock.hiddenSize]).data);
      const eigenvalues = tensors.tensor(`${prefix}.eigenvalues`, [rank]).data;
      const inverseScales = tensors.tensor(`${prefix}.inverse_scales`, [rank]).data;
      assert.ok(eigenvalues.every((value) => value > 0));
      assert.ok(inverseScales.every((value) => value > 0));
    }
    assert.deepEqual(tensors.keys, expectedKeys.sort());
    coreArtifacts.push(
      artifact(`${contextTokens}/neutral-whitener.safetensors`, tensorBytes),
      artifact(`${contextTokens}/neutral-whitener.json`, sidecarBytes),
    );
  }
  const manifoldDirectory = resolve(directory, "manifolds");
  const archives = (await readdir(manifoldDirectory, { recursive: true }))
    .filter((name) => name.endsWith(".drowse"));
  assert.ok(archives.length > 0, "core pack must contain a Drowse manifold archive");
  const manifoldSha256ByPath = {};
  const identitiesByContext = new Map();
  for (const path of archives) {
    const archiveBytes = await readFile(resolve(manifoldDirectory, path));
    const verified = await validateDrowseArchive(new Blob([archiveBytes]));
    assert.equal(verified.fittedArtifacts.length, 1);
    assert.equal(verified.fittedArtifacts[0].modelId, lock.sourceRepository);
    const context = path.split("/")[0];
    requireBinding(
      verified.fittedArtifacts[0].modelFingerprint,
      verified.fittedArtifacts[0].contextBindingSha256,
      Number(context),
      `manifolds/${path}`,
    );
    assert.equal(verified.fittedArtifacts[0].variant, "raw");
    const identity = verified.primaryIdentity.join("/");
    const identities = identitiesByContext.get(context) ?? new Set();
    assert.ok(!identities.has(identity), `context ${context} repeats ${identity}`);
    identities.add(identity);
    identitiesByContext.set(context, identities);
    manifoldSha256ByPath[path] = sha256(archiveBytes);
    coreArtifacts.push(artifact(`manifolds/${path}`, archiveBytes));
  }
  // Every context carries exactly the core roster: drowse 6.0's default concepts and the hosted
  // starter, the sources in browser-runtime/release-inputs/core-manifolds.
  const rosterDirectory = resolve(repositoryRoot, "browser-runtime/release-inputs/core-manifolds");
  const roster = [];
  for (const name of (await readdir(rosterDirectory)).sort()) {
    const source = await readCoreManifoldSource(resolve(rosterDirectory, name));
    roster.push(`${source.namespace}/${source.name}`);
  }
  const manifoldIdentities = new Set(roster);
  assert.deepEqual([...identitiesByContext.keys()].sort(), lock.contextProfiles.map(String).sort());
  for (const [context, identities] of identitiesByContext) {
    assert.deepEqual([...identities].sort(), [...roster].sort(), `context ${context} does not carry the core roster`);
  }
  // The neutral statistics (`build_hosted_packs.py` core/): unit statistics and the out and mid
  // means of the neutral pass. A model drowse fits natively must carry them (units read them),
  // with its whitener fitted from the same pass's rows in every context; a refused model has none.
  let neutralStatistics = null;
  let recordBytes = null;
  try {
    recordBytes = await readFile(resolve(directory, "neutral-statistics.json"));
  } catch (error) {
    if (error?.code !== "ENOENT") throw error;
  }
  assert.equal(recordBytes !== null, nativeFitModel(lock),
    nativeFitModel(lock)
      ? `${modelId} is fitted natively: its core pack must carry neutral-statistics.json`
      : `${modelId} has no native neutral pass: its core pack carries no neutral statistics`);
  if (recordBytes !== null) {
    const record = JSON.parse(recordBytes.toString("utf8"));
    requireBinding(record.runtime_identity_sha256, null, null, "neutral-statistics.json");
    coreArtifacts.push(
      artifact("neutral-statistics.json", recordBytes),
      artifact(record.tensor_file, await readFile(resolve(directory, record.tensor_file))),
    );
    assert.match(record.neutral?.rows_sha256 ?? "", /^[0-9a-f]{64}$/u, "the neutral pass names its rows");
    assert.equal(record.whitener?.rows_sha256, record.neutral.rows_sha256, "the whitener is fitted from the pass's rows");
    assert.deepEqual(record.whitener?.tensors_sha256, Object.fromEntries(
      lock.contextProfiles.map((contextTokens) => [String(contextTokens), tensorSha256ByContext[contextTokens]]),
    ), "the neutral statistics name each context's whitener");
    assert.deepEqual(record.whitener?.sidecars_sha256, Object.fromEntries(
      lock.contextProfiles.map((contextTokens) => [String(contextTokens), sidecarSha256ByContext[contextTokens]]),
    ), "the neutral statistics name each context's whitener sidecar (its ridge)");
    if (options.neutralRows !== null) {
      const rowsBytes = await readFile(resolve(options.neutralRows));
      assert.equal(sha256(rowsBytes), record.neutral.rows_sha256, "--neutral-rows are not this pass's rows");
      const refit = await fitNativeNeutralWhitener(vite, rowsBytes, lock);
      for (const contextTokens of lock.contextProfiles) {
        assert.equal(tensorSha256ByContext[contextTokens], sha256(refit.tensorBytes),
          `context ${contextTokens}'s whitener is not the one the neutral rows give`);
        assert.deepEqual(ridgeByContext[contextTokens], refit.ridgePerLayer,
          `context ${contextTokens}'s whitener ridge is not the one the neutral rows give`);
      }
    }
    neutralStatistics = {
      tensorSha256: record.tensor_sha256,
      nDocuments: record.n_documents,
      rowsSha256: record.neutral.rows_sha256,
      whitenerRefit: options.neutralRows !== null,
    };
  } else if (options.neutralRows !== null) {
    throw new Error("--neutral-rows given for a core pack without neutral statistics");
  }
  const actualArtifacts = await collectPackArtifacts(directory);
  assert.deepEqual(actualArtifacts.files.map((file) => file.path).sort(),
    coreArtifacts.map((entry) => entry.manifest.path).sort(),
    "core pack contains files outside the validated artifact closure");
  const requiredCorePack = {
    files: coreArtifacts.map((entry) => entry.manifest),
  };
  for (const contextTokens of lock.contextProfiles) {
    // The app's loader, as a load of this model reads the pack (it accepts the same two
    // identities: the variant's and the load request's legacy one).
    const compiler = await BrowserFeasibilityCorePackCompiler.load({
      model: { id: modelId, modelType: lock.modelType === "base" ? "base" : "chat" },
      variant: binding.variant(),
      legacyRuntimeIdentitySha256: binding.legacyRuntimeIdentitySha256,
      prefillChunkSize: lock.prefillChunkSize,
      requiredCorePack,
      contextTokens,
      artifacts: coreArtifacts,
      optionalPacks: [],
      signal: new AbortController().signal,
    });
    assert.equal(compiler.fittingWhiteners().size, lock.layerMap.length);
    const statistics = await compiler.neutralStatistics(new AbortController().signal);
    assert.equal(statistics === null, neutralStatistics === null);
    if (statistics !== null) {
      for (const [name, tensor] of statistics.tensors) {
        assert.equal(tensor.shape[0], lock.layerMap.length, `${name} covers every layer`);
      }
      // Without the rows (a catalog or publish check), the whitener's centring mean must still be
      // the neutral pass's `out` mean: a whitener fitted from other rows is refused.
      const outMean = statistics.tensors.get("out_mean").data;
      for (const [slot, mean] of whitenerMeansByContext[contextTokens].entries()) {
        const expected = outMean.subarray(slot * lock.hiddenSize, (slot + 1) * lock.hiddenSize);
        const scale = expected.reduce((largest, value) => Math.max(largest, Math.abs(value)), 0);
        const worst = mean.reduce((largest, value, index) => Math.max(largest, Math.abs(value - expected[index])), 0);
        assert.ok(worst <= 2e-6 * scale + 1e-7,
          `context ${contextTokens} layer ${lock.layerMap[slot]}: the whitener mean is not the neutral pass's (${worst})`);
      }
    }
  }
  process.stdout.write(`${JSON.stringify({
    modelId,
    runtimeLockSource,
    modelIdentitySha256: binding.modelIdentitySha256,
    boundAs,
    boundIdentitySha256: boundAs === "legacy" ? binding.legacyRuntimeIdentitySha256 : binding.modelIdentitySha256,
    tensorSha256ByContext,
    manifoldSha256ByPath,
    manifolds: [...manifoldIdentities].sort(),
    neutralStatistics,
    contexts: lock.contextProfiles,
    layers: lock.layerMap.length,
  }, null, 2)}\n`);
} finally {
  await vite.close();
}

function parseArguments(args) {
  const positional = [];
  const flags = { "--runtime-lock": null, "--neutral-rows": null, "--weights-sha256": null };
  for (let index = 0; index < args.length; index += 1) {
    const argument = args[index];
    if (!(argument in flags)) {
      positional.push(argument);
      continue;
    }
    const value = args[index + 1];
    if (!value || value.startsWith("--")) return null;
    flags[argument] = value;
    index += 1;
  }
  if (positional.length !== 2) return null;
  return {
    modelId: positional[0],
    input: positional[1],
    runtimeLock: flags["--runtime-lock"],
    neutralRows: flags["--neutral-rows"],
    weightsSha256: flags["--weights-sha256"],
  };
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function artifact(path, bytes) {
  const manifest = {
    path,
    role: "core_pack",
    url: `https://huggingface.co/drowse/local/resolve/${"a".repeat(40)}/${path}`,
    revision: "a".repeat(40),
    bytes: bytes.byteLength,
    sha256: sha256(bytes),
  };
  return {
    manifest,
    file: new File([bytes], path.split("/").at(-1)),
  };
}
