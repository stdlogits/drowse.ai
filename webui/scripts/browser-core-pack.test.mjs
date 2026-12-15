import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const server = await createServer({
  root,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});

const tests = [];
const test = (name, run) => tests.push({ name, run });
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
// A fitted frame's read rows beside its write rows. These hand-built bases are orthonormal, so
// each frame reads with its own rows (the Euclidean case of a typed frame).
const withReads = (tensors) => Object.fromEntries(Object.entries(tensors).flatMap(([key, value]) =>
  /^layer_\d+\.basis$/u.test(key)
    ? [[key, value], [key.replace(/\.basis$/u, ".read"), { shape: value.shape, data: value.data.slice() }]]
    : [[key, value]]
));
try {
  const { BrowserFeasibilityCorePackCompiler } = await server.ssrLoadModule(
    "/src/hosted/runtime/browserCorePack.ts",
  );
  const { BrowserInstrumentRuntime } = await server.ssrLoadModule(
    "/src/hosted/runtime/browserInstrumentRuntime.ts",
  );
  const {
    buildDrowseArchive,
    encodeFp32Safetensors,
    jsonBytes,
  } = await server.ssrLoadModule("/src/hosted/artifacts/index.ts");

  async function fixture(options = {}) {
    const fingerprint = options.fingerprint ?? "a".repeat(64);
    const contextBindingSha256 = options.contextBindingSha256 ?? "b".repeat(64);
    const fittedContextBindingSha256 = Object.hasOwn(options, "fittedContextBindingSha256")
      ? options.fittedContextBindingSha256 : contextBindingSha256;
    const secondContextBindingSha256 = "c".repeat(64);
    const sphere = options.sphere === true;
    const curved = options.curved === true || sphere;
    const fitMode = options.auto ? "auto" : curved ? "spectral" : "pca";
    const curveOrigin = options.curveOrigin ?? 0;
    const affineRank2 = options.affineRank2 === true || options.nonPoised === true;
    const saeFit = options.saeFit === true;
    const nodeRole = options.role ?? null;
    const oneNode = options.oneNode === true;
    const labels = affineRank2 ? ["center", "east", "north"]
      : oneNode ? ["deceptive"] : ["calm", "alert"];
    const nodeRoles = options.nodeRoles ?? labels.map(() => nodeRole);
    const tensorName = saeFit
      ? "_zdGVzdC9tb2RlbA_sae-_zojswyzlbonss2yi.safetensors"
      : "_zdGVzdC9tb2RlbA.safetensors";
    const sidecarName = tensorName.replace(".safetensors", ".json");
    const nodeFiles = Object.fromEntries(labels.map((label, index) => [
      `manifolds/local/demo/nodes/${String(index).padStart(2, "0")}_${label}.json`,
      jsonBytes([label]),
    ]));
    const tensors = encodeFp32Safetensors(withReads(curved ? {
      node_coords: sphere
        ? { shape: [2, 2], data: new Float32Array([Math.PI / 2, 0, Math.PI / 2, Math.PI / 2]) }
        : { shape: [2, 1], data: new Float32Array([0, 1]) },
      "layer_0.mean": { shape: [2], data: new Float32Array([0.1, 0.2]) },
      "layer_0.basis": { shape: [2, 2], data: new Float32Array([1, 0, 0, 1]) },
      "layer_0.node_params": sphere
        ? { shape: [2, 3], data: new Float32Array([0, 1, 0, 0, 0, 1]) }
        : options.periodic === true
        ? { shape: [2, 2], data: new Float32Array([0, 1, 0, -1]) }
        : { shape: [2, 1], data: new Float32Array([0, 1]) },
      "layer_0.rbf_weights": { shape: [2, 2], data: new Float32Array(4) },
      "layer_0.poly_coeffs": sphere
        ? { shape: [4, 2], data: new Float32Array([0, 0, 0, 0, 1, 0, 0, 1]) }
        : options.periodic === true
        ? { shape: [3, 2], data: new Float32Array([0, 0, 1, 0, 0, 1]) }
        : { shape: [2, 2], data: new Float32Array([0, 0, 1, 0]) },
      "layer_0.coord_offset": sphere
        ? { shape: [3], data: new Float32Array(3) }
        : options.periodic === true
        ? { shape: [2], data: new Float32Array([0, 0]) }
        : { shape: [1], data: new Float32Array([0]) },
      "layer_0.coord_scale": sphere
        ? { shape: [3], data: new Float32Array([1, 1, 1]) }
        : options.periodic === true
        ? { shape: [2], data: new Float32Array([1, 1]) }
        : { shape: [1], data: new Float32Array([1]) },
      "layer_0.sigma_rbf_weights": { shape: [2, 1], data: new Float32Array(2) },
      "layer_0.sigma_poly_coeffs": sphere
        ? { shape: [4, 1], data: new Float32Array([-20, 0, 0, 0]) }
        : options.periodic === true
        ? { shape: [3, 1], data: new Float32Array([-20, 0, 0]) }
        : { shape: [2, 1], data: new Float32Array([-20, 0]) },
      "layer_1.mean": { shape: [2], data: new Float32Array([0.3, 0.4]) },
      "layer_1.basis": options.mixedRank
        ? { shape: [1, 2], data: new Float32Array([1, 0]) }
        : { shape: [2, 2], data: new Float32Array([1, 0, 0, 1]) },
      "layer_1.node_params": sphere
        ? { shape: [2, 3], data: new Float32Array([0, 1, 0, 0, 0, 1]) }
        : options.periodic === true
        ? { shape: [2, 2], data: new Float32Array([0, 1, 0, -1]) }
        : { shape: [2, 1], data: new Float32Array([0, 1]) },
      "layer_1.rbf_weights": options.mixedRank
        ? { shape: [2, 1], data: new Float32Array(2) }
        : { shape: [2, 2], data: new Float32Array(4) },
      "layer_1.poly_coeffs": options.mixedRank
        ? sphere
          ? { shape: [4, 1], data: new Float32Array([0, 0, 1, 0]) }
          : options.periodic === true
          ? { shape: [3, 1], data: new Float32Array([0, 1, 0]) }
          : { shape: [2, 1], data: new Float32Array([0, 1]) }
        : sphere
        ? { shape: [4, 2], data: new Float32Array([0, 0, 0, 0, 1, 0, 0, 1]) }
        : options.periodic === true
        ? { shape: [3, 2], data: new Float32Array([0, 0, 1, 0, 0, 1]) }
        : { shape: [2, 2], data: new Float32Array([0, 0, 1, 0]) },
      "layer_1.coord_offset": sphere
        ? { shape: [3], data: new Float32Array(3) }
        : options.periodic === true
        ? { shape: [2], data: new Float32Array([0, 0]) }
        : { shape: [1], data: new Float32Array([0]) },
      "layer_1.coord_scale": sphere
        ? { shape: [3], data: new Float32Array([1, 1, 1]) }
        : options.periodic === true
        ? { shape: [2], data: new Float32Array([1, 1]) }
        : { shape: [1], data: new Float32Array([1]) },
      "layer_1.sigma_rbf_weights": { shape: [2, 1], data: new Float32Array(2) },
      "layer_1.sigma_poly_coeffs": sphere
        ? { shape: [4, 1], data: new Float32Array([-20, 0, 0, 0]) }
        : options.periodic === true
        ? { shape: [3, 1], data: new Float32Array([-20, 0, 0]) }
        : { shape: [2, 1], data: new Float32Array([-20, 0]) },
    } : affineRank2 ? {
      node_coords: {
        shape: [3, 2],
        data: options.nonPoised
          ? new Float32Array([0, 0, 1, 1, 2, 2])
          : new Float32Array([0, 0, 1, 0, 0, 1]),
      },
      "layer_0.mean": { shape: [2], data: new Float32Array([0.1, 0.2]) },
      "layer_0.basis": { shape: [2, 2], data: new Float32Array([1, 0, 0, 1]) },
      "layer_0.node_coords": {
        shape: [3, 2],
        data: new Float32Array([0, 0, 2, 0, 0, 4]),
      },
      "layer_1.mean": { shape: [2], data: new Float32Array([0.3, 0.4]) },
      "layer_1.basis": { shape: [2, 2], data: new Float32Array([1, 0, 0, 1]) },
      "layer_1.node_coords": {
        shape: [3, 2],
        data: new Float32Array([0, 0, 0, 3, 5, 0]),
      },
    } : oneNode ? {
      node_coords: { shape: [1, 1], data: new Float32Array([1]) },
      "layer_0.mean": { shape: [2], data: new Float32Array([0.1, 0.2]) },
      "layer_0.basis": { shape: [1, 2], data: new Float32Array([1, 0]) },
      "layer_0.node_coords": { shape: [1, 1], data: new Float32Array([1]) },
      "layer_1.mean": { shape: [2], data: new Float32Array([0.3, 0.4]) },
      "layer_1.basis": { shape: [1, 2], data: new Float32Array([0, 1]) },
      "layer_1.node_coords": { shape: [1, 1], data: new Float32Array([2]) },
    } : {
      node_coords: { shape: [2, 1], data: new Float32Array([-1, 1]) },
      "layer_0.mean": { shape: [2], data: new Float32Array([0.1, 0.2]) },
      "layer_0.basis": { shape: [1, 2], data: new Float32Array([1, 0]) },
      "layer_0.node_coords": { shape: [2, 1], data: new Float32Array([-1, 1]) },
      "layer_1.mean": { shape: [2], data: new Float32Array([0.3, 0.4]) },
      "layer_1.basis": { shape: [1, 2], data: new Float32Array([0, 1]) },
      "layer_1.node_coords": { shape: [2, 1], data: new Float32Array([-2, 2]) },
    }));
    const sidecar = jsonBytes({
      format_version: 10,
      name: "demo",
      method: saeFit
        ? "manifold_discover_sae"
        : options.auto ? "manifold_discover_auto"
        : curved ? "manifold_discover_spectral" : "manifold_discover_pca",
      drowse_version: "test",
      fit_mode: fitMode,
      hyperparams: {},
      diagnostics: options.diagnostics ?? {},
      node_count: labels.length,
      node_labels: labels,
      node_roles: nodeRoles,
      node_kinds: labels.map(() => "abstract"),
      domain: sphere
        ? { type: "sphere", dim: 2 }
        : curved
        ? {
            type: "box",
            axes: [{
              name: "u",
              periodic: options.periodic === true,
              period: options.periodic === true ? 2 : 1,
              lo: 0,
              hi: options.periodic === true ? 2 : 1,
            }],
          }
        : { type: "custom", embed_dim: affineRank2 ? 2 : 1, bounds: null },
      node_spread_per_layer: {},
      fitted_layers: [0, 1],
      mahalanobis_share_per_layer: { "0": Math.SQRT2, "1": 2 * Math.SQRT2 },
      origin_per_layer: sphere
        ? { "0": [Math.PI / 2, 0], "1": [Math.PI / 2, 0] }
        : curved ? { "0": [curveOrigin], "1": [curveOrigin] } : {},
      feature_space: saeFit ? "sae-release-a" : "raw",
      nodes_sha256: discoverNodesHash(
        labels,
        Object.values(nodeFiles),
        fitMode,
        nodeRoles,
      ),
      sae_release: saeFit ? "release-a" : null,
      sae_revision: null,
      sae_fingerprint: null,
      sae_ids_by_layer: saeFit ? { "0": "feature-0", "1": "feature-1" } : {},
      sae_full_coverage: false,
      model_fingerprint: fingerprint,
      context_binding_sha256: fittedContextBindingSha256,
      model_source_fingerprint: null,
      capture_sha256: null,
      capture_version: null,
      capture_render_sha256: null,
      baseline_prompts_sha256: null,
      fit_policy_version: 2,
      rbf_smoothing_per_layer: curved ? {
        "0": { lambda: 0, edf: 2, gcv: 0 },
        "1": { lambda: 0, edf: 2, gcv: 0 },
      } : {},
      sigma_field_per_layer: curved ? {
        "0": { sigma_mean: 0, sigma_min: 0, sigma_max: 0, lambda: 0 },
        "1": { sigma_mean: 0, sigma_min: 0, sigma_max: 0, lambda: 0 },
      } : {},
      resolved_fit_mode: options.auto ? curved ? "spectral" : "pca" : null,
      topology_winner: options.auto ? "fixture" : null,
      topology_candidates: options.auto ? [{
        name: "fixture", fit_mode: curved ? "spectral" : "pca", intrinsic_dim: 1,
        score: 0.5, viable: true, reason: null,
      }] : [],
      components: null,
      bake_policy: null,
      source_model_id: null,
      source_model_fingerprint: null,
      transfer_quality_estimate: null,
    });
    const manifold = jsonBytes({
      format_version: 10,
      name: "demo",
      description: "core-pack fixture",
      fit_mode: fitMode,
      hyperparams: {},
      nodes: labels.map((label, index) => ({
        label,
        role: nodeRoles[index],
        kind: "abstract",
      })),
      files: {
        [tensorName]: sha256(tensors),
        [sidecarName]: sha256(sidecar),
      },
      source: "local",
      tags: [],
      template_ref: null,
    });
    const archive = await buildDrowseArchive({
      primary: "manifolds/local/demo",
      template: null,
      producerVersion: "browser-core-test",
      source: { uri: "local", repository: null, revision: null },
      files: {
        "manifolds/local/demo/manifold.json": manifold,
        ...nodeFiles,
        [`manifolds/local/demo/${tensorName}`]: tensors,
        [`manifolds/local/demo/${sidecarName}`]: sidecar,
      },
    });
    const bytes = new Uint8Array(await archive.arrayBuffer());
    const archiveName = options.archiveName ?? "demo.drowse";
    const manifest = {
      path: `core/${archiveName}`,
      role: "core_pack",
      url: `https://example.test/core/${archiveName}`,
      revision: "1".repeat(40),
      bytes: bytes.length,
      sha256: sha256(bytes),
    };
    const runtimeIdentity = {
      model: {
        sourceModel: "test/model",
        sourceRevision: "2".repeat(40),
        weightFormat: "mlc-q4f32_1",
        weightsSha256: "3".repeat(64),
        tokenizerSha256: "4".repeat(64),
        tokenizerConfigSha256: "5".repeat(64),
        chatTemplateSha256: null,
        wireFormat: "melatonin-hook-program-v1",
        hiddenSize: 2,
        layerMap: [0, 1],
      },
      engine: {
        engine: "melatonin",
        melatoninVersion: "0.4.2",
        melatoninWasmSha256: "6".repeat(64),
        drowseCoreVersion: "6.1.4",
        drowseCoreWasmSha256: "8".repeat(64),
      },
    };
    const manifests = [manifest];
    const artifacts = [{ manifest, file: new File([bytes], manifest.path) }];
    if (options.withSecondManifold) {
      const labels = ["soft", "sharp"];
      const secondRole = options.secondRole ?? null;
      const focusTensorName = "_zdGVzdC9tb2RlbA.safetensors";
      const focusSidecarName = focusTensorName.replace(".safetensors", ".json");
      const focusNodeFiles = {
        "manifolds/local/focus/nodes/00_soft.json": jsonBytes(["soft"]),
        "manifolds/local/focus/nodes/01_sharp.json": jsonBytes(["sharp"]),
      };
      const focusTensors = encodeFp32Safetensors(withReads({
        node_coords: { shape: [2, 1], data: new Float32Array([-1, 1]) },
        "layer_0.mean": { shape: [2], data: new Float32Array([0.2, 0.1]) },
        "layer_0.basis": { shape: [1, 2], data: new Float32Array([0.6, 0.8]) },
        "layer_0.node_coords": { shape: [2, 1], data: new Float32Array([-1.5, 1.5]) },
        "layer_1.mean": { shape: [2], data: new Float32Array([0.4, 0.3]) },
        "layer_1.basis": { shape: [1, 2], data: new Float32Array([0.8, 0.6]) },
        "layer_1.node_coords": { shape: [2, 1], data: new Float32Array([-0.5, 0.5]) },
      }));
      const focusSidecar = jsonBytes({
        format_version: 10,
        name: "focus",
        method: "manifold_discover_pca",
        drowse_version: "test",
        fit_mode: "pca",
        hyperparams: {},
        diagnostics: {},
        node_count: 2,
        node_labels: labels,
        node_roles: [secondRole, secondRole],
        node_kinds: ["abstract", "abstract"],
        domain: { type: "custom", embed_dim: 1, bounds: null },
        node_spread_per_layer: {},
        fitted_layers: [0, 1],
        mahalanobis_share_per_layer: {
          "0": 3.4985713086386614,
          "1": 0.8315218588478542,
        },
        origin_per_layer: {},
        feature_space: "raw",
        nodes_sha256: discoverNodesHash(
          labels,
          Object.values(focusNodeFiles),
          "pca",
          [secondRole, secondRole],
        ),
        sae_release: null,
        sae_revision: null,
        sae_fingerprint: null,
        sae_ids_by_layer: {},
        sae_full_coverage: false,
        model_fingerprint: fingerprint,
        context_binding_sha256: fittedContextBindingSha256,
        model_source_fingerprint: "2".repeat(40),
        capture_sha256: null,
        capture_version: null,
        capture_render_sha256: null,
        baseline_prompts_sha256: null,
        fit_policy_version: 2,
        rbf_smoothing_per_layer: {},
        sigma_field_per_layer: {},
        resolved_fit_mode: null,
        topology_winner: null,
        topology_candidates: [],
        components: null,
        bake_policy: null,
        source_model_id: null,
        source_model_fingerprint: null,
        transfer_quality_estimate: null,
      });
      const focusManifold = jsonBytes({
        format_version: 10,
        name: "focus",
        description: "second core-pack fixture",
        fit_mode: "pca",
        hyperparams: {},
        nodes: labels.map((label) => ({ label, role: secondRole, kind: "abstract" })),
        files: {
          [focusTensorName]: sha256(focusTensors),
          [focusSidecarName]: sha256(focusSidecar),
        },
        source: "local",
        tags: [],
        template_ref: null,
      });
      const focusArchive = await buildDrowseArchive({
        primary: "manifolds/local/focus",
        template: null,
        producerVersion: "browser-core-test",
        source: { uri: "local", repository: null, revision: null },
        files: {
          "manifolds/local/focus/manifold.json": focusManifold,
          ...focusNodeFiles,
          [`manifolds/local/focus/${focusTensorName}`]: focusTensors,
          [`manifolds/local/focus/${focusSidecarName}`]: focusSidecar,
        },
      });
      const focusBytes = new Uint8Array(await focusArchive.arrayBuffer());
      const focusManifest = {
        path: "core/focus.drowse",
        role: "core_pack",
        url: "https://example.test/core/focus.polythetic",
        revision: "1".repeat(40),
        bytes: focusBytes.length,
        sha256: sha256(focusBytes),
      };
      manifests.push(focusManifest);
      artifacts.push({
        manifest: focusManifest,
        file: new File([focusBytes], focusManifest.path),
      });
    }
    if (options.isotropicWhitener) {
      // Native's `isotropic_whitener`: zero means and the identity metric (λ + ridge = 1 on a
      // full basis).
      const identityLayer = (layer) => ({
        [`layer_${layer}.mean`]: { shape: [2], data: new Float32Array([0, 0]) },
        [`layer_${layer}.basis`]: { shape: [2, 2], data: new Float32Array([1, 0, 0, 1]) },
        [`layer_${layer}.eigenvalues`]: { shape: [2], data: new Float32Array([0.5, 0.5]) },
        [`layer_${layer}.inverse_scales`]: { shape: [2], data: new Float32Array([1, 1]) },
      });
      const whitenerTensors = encodeFp32Safetensors({ ...identityLayer(0), ...identityLayer(1) });
      const tensorManifest = {
        path: "core/neutral-whitener.safetensors",
        role: "core_pack",
        url: "https://example.test/core/neutral-whitener.safetensors",
        revision: "1".repeat(40),
        bytes: whitenerTensors.length,
        sha256: sha256(whitenerTensors),
      };
      const whitenerSidecar = jsonBytes({
        format_version: 1,
        runtime_identity_sha256: fingerprint,
        context_binding_sha256: contextBindingSha256,
        hidden_size: 2,
        layer_map: [0, 1],
        tensors_sha256: tensorManifest.sha256,
        ridge_per_layer: { "0": 0.5, "1": 0.5 },
      });
      const sidecarManifest = {
        path: "core/neutral-whitener.json",
        role: "core_pack",
        url: "https://example.test/core/neutral-whitener.json",
        revision: "1".repeat(40),
        bytes: whitenerSidecar.length,
        sha256: sha256(whitenerSidecar),
      };
      manifests.push(tensorManifest, sidecarManifest);
      artifacts.push(
        { manifest: tensorManifest, file: new File([whitenerTensors], tensorManifest.path) },
        { manifest: sidecarManifest, file: new File([whitenerSidecar], sidecarManifest.path) },
      );
    } else if (options.withWhitener) {
      const whitenerTensors = encodeFp32Safetensors({
        "layer_0.mean": { shape: [2], data: new Float32Array([0.5, -0.5]) },
        "layer_0.basis": { shape: [1, 2], data: new Float32Array([1, 0]) },
        "layer_0.eigenvalues": { shape: [1], data: new Float32Array([2]) },
        "layer_0.inverse_scales": { shape: [1], data: new Float32Array([0.5]) },
        "layer_1.mean": { shape: [2], data: new Float32Array([1.5, -1.5]) },
        "layer_1.basis": { shape: [1, 2], data: new Float32Array([0, 1]) },
        "layer_1.eigenvalues": { shape: [1], data: new Float32Array([3]) },
        "layer_1.inverse_scales": { shape: [1], data: new Float32Array([0.25]) },
      });
      const tensorManifest = {
        path: "core/neutral-whitener.safetensors",
        role: "core_pack",
        url: "https://example.test/core/neutral-whitener.safetensors",
        revision: "1".repeat(40),
        bytes: whitenerTensors.length,
        sha256: sha256(whitenerTensors),
      };
      const whitenerSidecar = jsonBytes({
        format_version: 1,
        runtime_identity_sha256: fingerprint,
        context_binding_sha256: options.whitenerContextBindingSha256 ?? contextBindingSha256,
        hidden_size: 2,
        layer_map: [0, 1],
        tensors_sha256: tensorManifest.sha256,
        ridge_per_layer: { "0": 0.25, "1": 0.5 },
      });
      const sidecarManifest = {
        path: "core/neutral-whitener.json",
        role: "core_pack",
        url: "https://example.test/core/neutral-whitener.json",
        revision: "1".repeat(40),
        bytes: whitenerSidecar.length,
        sha256: sha256(whitenerSidecar),
      };
      manifests.push(tensorManifest, sidecarManifest);
      artifacts.push(
        { manifest: tensorManifest, file: new File([whitenerTensors], tensorManifest.path) },
        { manifest: sidecarManifest, file: new File([whitenerSidecar], sidecarManifest.path) },
      );
      if (options.withSecondWhitener) {
        const secondTensorManifest = {
          ...tensorManifest,
          path: "core/4096/neutral-whitener.safetensors",
          url: "https://example.test/core/4096/neutral-whitener.safetensors",
        };
        const secondWhitenerSidecar = jsonBytes({
          format_version: 1,
          runtime_identity_sha256: fingerprint,
          context_binding_sha256: secondContextBindingSha256,
          hidden_size: 2,
          layer_map: [0, 1],
          tensors_sha256: secondTensorManifest.sha256,
          ridge_per_layer: { "0": 0.25, "1": 0.5 },
        });
        const secondSidecarManifest = {
          path: "core/4096/neutral-whitener.json",
          role: "core_pack",
          url: "https://example.test/core/4096/neutral-whitener.json",
          revision: "1".repeat(40),
          bytes: secondWhitenerSidecar.length,
          sha256: sha256(secondWhitenerSidecar),
        };
        manifests.push(secondTensorManifest, secondSidecarManifest);
        artifacts.push(
          {
            manifest: secondTensorManifest,
            file: new File([whitenerTensors], secondTensorManifest.path),
          },
          {
            manifest: secondSidecarManifest,
            file: new File([secondWhitenerSidecar], secondSidecarManifest.path),
          },
        );
      }
    }
    const optionalPacks = [];
    if (options.withSae) {
      const saeTensors = encodeFp32Safetensors({
        W_enc: { shape: [2, 2], data: new Float32Array([1, 0, 0, 2]) },
        W_dec: { shape: [2, 2], data: new Float32Array([1, 0, 0, 1]) },
        b_enc: { shape: [2], data: new Float32Array([0.5, -1]) },
        b_dec: { shape: [2], data: new Float32Array([0.25, 0.5]) },
        ...(options.saeFormatVersion === 2 ? {
          threshold: { shape: [2], data: new Float32Array([1.25, 2.5]) },
        } : {}),
      });
      const tensorFile = instrumentFile("packs/sae/layer-1.safetensors", saeTensors);
      const saeManifest = jsonBytes({
        format_version: options.saeFormatVersion ?? 1,
        kind: "local",
        name: "fixture",
        release: "local:fixture",
        model_id: "test/model",
        model_fingerprint: options.instrumentModelFingerprint ?? fingerprint,
        model_source_fingerprint: "2".repeat(40),
        activation: options.saeActivation ?? "relu",
        layer: 1,
        d_model: 2,
        d_sae: 2,
        tensor_file: "layer-1.safetensors",
        tensor_sha256: tensorFile.sha256,
        corpus_spec: "fixture",
        corpus_sha256: "8".repeat(64),
        tokens_trained: 2,
        seq_len: 2,
        batch_size: 1,
        learning_rate: 0.001,
        l1_coefficient: 0.01,
        dead_feature_threshold: 0,
        ...options.saeManifestOverrides,
      });
      const manifestFile = instrumentFile("packs/sae/manifest.json", saeManifest);
      const saeFiles = [manifestFile, tensorFile];
      if (options.withSaeMetadata) {
        const metadata = jsonBytes({
          format_version: 1,
          model_id: "test/model",
          release: "local:fixture",
          features: options.invalidSaeMetadata
            ? { "2": { label: "outside width", max_act: 2.5 } }
            : {
                "0": { label: "opening delimiters", max_act: 2.5 },
                "1": { label: null, max_act: null },
              },
        });
        saeFiles.push(instrumentFile("packs/sae/features.json", metadata));
      }
      optionalPacks.push(instrumentPack("fixture-sae", "sae", saeFiles, fingerprint));
    }
    if (options.withJlens) {
      const jlensLayers = options.partialJlens ? [1] : [0, 1];
      const lensTensors = encodeFp32Safetensors(Object.fromEntries(
        jlensLayers.map((layer) => [
          `layer_${layer}`,
          {
            shape: [2, 2],
            data: layer === 0
              ? new Float32Array([1, 0, 0, 1])
              : new Float32Array([1, 2, 0, 1]),
          },
        ]),
      ));
      const lensFile = instrumentFile("packs/jlens/layers.safetensors", lensTensors);
      const lensSite = (sha256) => ({
        out: {
          layers: jlensLayers,
          tensor_files: Object.fromEntries(
            jlensLayers.map((layer) => [String(layer), "layers.safetensors"]),
          ),
          tensor_sha256: Object.fromEntries(
            jlensLayers.map((layer) => [String(layer), sha256]),
          ),
        },
      });
      const lensManifestBody = {
        format_version: 7,
        kind: "J",
        sites: lensSite(lensFile.sha256),
        estimator_policy: { direction: "output", rules: null, skip_first_positions: 0 },
        n_prompts: 1,
        checkpoint: false,
        dtype: "float32",
        d_model: 2,
        corpus_spec: "fixture",
        corpus_sha256: "9".repeat(64),
        corpus_hash_kind: "text_v1",
        seq_len: 2,
        dim_batch: 1,
        raw_corpus_sha256: null,
        raw_prompt_count: null,
        usable_prompt_count: null,
        model_layer_count: 2,
        model_fingerprint: options.instrumentModelFingerprint ?? fingerprint,
        model_source_fingerprint: "2".repeat(40),
        consumed_prefix_sha256: null,
        ...options.jlensManifestOverrides,
      };
      const lensManifest = jsonBytes(lensManifestBody);
      const manifestFile = instrumentFile("packs/jlens/manifest.json", lensManifest);
      const vocabularyTensors = encodeFp32Safetensors({
        unembedding: { shape: [2, 2], data: new Float32Array([2, 3, -1, 4]) },
      });
      const vocabularyTensorFile = instrumentFile(
        "packs/jlens/browser-vocabulary.safetensors",
        vocabularyTensors,
      );
      const vocabularyManifest = jsonBytes({
        format: options.jlensVocabularyFormat ?? "drowse-jlens-vocabulary-v2",
        hidden_size: 2,
        tensor_file: "browser-vocabulary.safetensors",
        tensor_sha256: vocabularyTensorFile.sha256,
        words: [
          { word: "hello", row: 0, token_id: 0 },
          { word: "world", row: 1, token_id: 1 },
        ],
      });
      const vocabularyFile = instrumentFile(
        "packs/jlens/browser-vocabulary.json",
        vocabularyManifest,
      );
      optionalPacks.push(instrumentPack(
        "fixture-jlens",
        "jlens",
        [manifestFile, lensFile, vocabularyFile, vocabularyTensorFile],
        fingerprint,
      ));
      if (options.withSecondJlens) {
        const rLensFile = instrumentFile("packs/rlens/layers.safetensors", lensTensors);
        const rLensManifest = jsonBytes({
          ...lensManifestBody,
          kind: "R",
          estimator_policy: { direction: "output", rules: { half_rule: true }, skip_first_positions: 0 },
          n_prompts: 64,
          sites: {
            out: {
              ...lensSite(rLensFile.sha256).out,
              split_half: Object.fromEntries(
                [...jlensLayers].reverse().map((layer) => [String(layer), 0.01 * (layer + 1)]),
              ),
            },
          },
        });
        const rLensManifestFile = instrumentFile("packs/rlens/manifest.json", rLensManifest);
        const rVocabularyTensorFile = instrumentFile(
          "packs/rlens/browser-vocabulary.safetensors",
          vocabularyTensors,
        );
        const rVocabularyManifest = jsonBytes({
          format: "drowse-jlens-vocabulary-v2",
          hidden_size: 2,
          tensor_file: "browser-vocabulary.safetensors",
          tensor_sha256: rVocabularyTensorFile.sha256,
          words: [
            { word: "hello", row: 0, token_id: 0 },
            { word: "world", row: 1, token_id: 1 },
          ],
        });
        const rVocabularyFile = instrumentFile(
          "packs/rlens/browser-vocabulary.json",
          rVocabularyManifest,
        );
        optionalPacks.push(instrumentPack(
          "fixture-rlens",
          "jlens",
          [rLensManifestFile, rLensFile, rVocabularyFile, rVocabularyTensorFile],
          fingerprint,
        ));
      }
    }
    const request = {
      model: { id: "fixture-model" },
      variant: {
        runtimeIdentity,
        runtimeIdentitySha256: "9".repeat(64),
        modelIdentitySha256: fingerprint,
        contextProfiles: [
          { contextTokens: 2048, bindingSha256: contextBindingSha256 },
          ...(options.withSecondWhitener
            ? [{ contextTokens: 4096, bindingSha256: secondContextBindingSha256 }]
            : []),
        ],
      },
      requiredCorePack: { files: manifests },
      artifacts,
      optionalPacks,
      contextTokens: 2048,
      legacyRuntimeIdentitySha256: options.legacyRuntimeIdentitySha256 ?? null,
      signal: new AbortController().signal,
    };
    return { request, manifest, artifacts };
  }

  function instrumentFile(path, bytes) {
    const manifest = {
      path,
      role: "instrument",
      url: `https://example.test/${path}`,
      revision: "7".repeat(40),
      bytes: bytes.length,
      sha256: sha256(bytes),
    };
    return { ...manifest, manifest, file: new File([bytes], path) };
  }

  function instrumentPack(id, kind, files, fingerprint) {
    const manifests = files.map(({ manifest }) => manifest);
    return {
      pack: {
        id,
        kind,
        displayName: id,
        modelIdentitySha256: fingerprint,
        files: manifests,
      },
      artifacts: files.map(({ manifest, file }) => ({ manifest, file })),
    };
  }

  test("honors a layer clause and refuses one naming an unfitted layer", async () => {
    const { request } = await fixture({ withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.deepEqual(compiler.compileMelatonin("0.5 alert").steeringTerms[0].layers, [0, 1]);
    const scoped = compiler.compileMelatonin("0.5 alert{1}");
    const input = new Float32Array([0.4, -0.2]);
    assertFloatArray(steeredResidual(scoped, 0, input), input);
    assert.ok(steeredResidual(scoped, 1, input).some((value, index) => Math.abs(value - input[index]) > 1e-3));
    assert.equal(scoped.steeringDepth, 2);
    assert.equal(scoped.steeringTerms.length, 1);
    assert.equal(scoped.steeringTerms[0].key, "local/demo%alert{1}");
    assert.deepEqual(scoped.steeringTerms[0].fitted, [0, 1]);
    assert.deepEqual(scoped.steeringTerms[0].layers, [1]);
    assert.equal(scoped.steeringTerms[0].share.length, 2);
    assert.ok(Math.abs(scoped.steeringTerms[0].share.reduce((a, b) => a + b, 0) - 2) < 1e-9);
    assert.deepEqual(compiler.compileMelatonin("0.5 !alert{0}").steeringTerms[0].layers, [0]);
    assert.throws(
      () => compiler.compileMelatonin("0.5 alert{1,4-5}"),
      (error) => error.status === 422 && error.message ===
        "steering term 'local/demo%alert{1,4-5}' selects layer(s) 4-5 it is not fitted at; " +
          "fitted layers: 0-1",
    );
    // One position under two clauses is two terms, each with its own trigger.
    assert.deepEqual(
      compiler.compileMelatonin("0.5 alert{1} + 0.2 alert@response").steeringTerms.map((term) => term.key),
      ["local/demo%alert{1}", "local/demo%alert"],
    );
  });

  test("resolves a one-node concept through its label; the retired axis does not resolve", async () => {
    const { request } = await fixture({ withWhitener: true, oneNode: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.equal(compiler.compileMelatonin("0.5 deceptive").steeringTerms[0].key, "local/demo%deceptive");
    // One node folds to a push: the opposite coefficient pushes the other way, by as much.
    const input = new Float32Array([0.4, -0.2]);
    for (const layer of [0, 1]) {
      const toward = steeredResidual(compiler.compileMelatonin("0.5 deceptive"), layer, input);
      const away = steeredResidual(compiler.compileMelatonin("-0.5 deceptive"), layer, input);
      assert.ok(toward.some((value, index) => Math.abs(value - input[index]) > 1e-3));
      assertFloatArray(away.map((value, index) => value - input[index]), toward.map((value, index) => input[index] - value), 1e-5);
    }
    for (const retired of ["0.5 honest.deceptive", "0.5 honest", "0.5 demo"]) {
      assert.throws(
        () => compiler.compileMelatonin(retired),
        (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND",
        retired,
      );
    }
  });

  test("routes auto fits by their fitted geometry and preserves inspector diagnostics", async () => {
    for (const curved of [false, true]) {
      const diagnostics = curved
        ? { eigenvalues: [0, 0.5], picked_k: 1, gap_index: 1, gap_magnitude: 0.5, bandwidth: 1, k_nn: 1, component_count: 1 }
        : { per_component_variance: [1], cumulative_variance: [1], picked_k: 1, threshold: 0.9 };
      const { request } = await fixture({ auto: true, curved, diagnostics, withWhitener: true });
      const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
      const [summary] = compiler.listManifolds();
      assert.equal(summary.fit_mode, "auto");
      assert.equal(summary.resolved_fit_mode, curved ? "spectral" : "pca");
      assert.equal(summary.fitted_for_session, true);
      assert.equal(compiler.attachProbe({ selector: "local/demo" }).is_affine, !curved);
      const detail = compiler.getManifold("local", "demo");
      assert.deepEqual(detail.fitted[0].diagnostics, diagnostics);
      assert.equal(detail.fitted[0].fit_mode, "auto");
      detail.fitted[0].diagnostics.picked_k = 99;
      assert.equal(compiler.getManifold("local", "demo").fitted[0].diagnostics.picked_k, 1);
      assert.ok(compiler.compileMelatonin("0.1 local/demo%alert").program !== null);
    }
  });

  test("loads a verified legacy-named core archive", async () => {
    for (const extension of ["polythetic", "saklas", "saklaspack"]) {
      const { request } = await fixture({ archiveName: `demo.${extension}`, withWhitener: true });
      const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
      assert.equal(compiler.compileMelatonin("0.5 alert").program !== null, true);
    }
  });

  test("rejects explicitly context-bound core fits from a different context", async () => {
    const { request } = await fixture({ fittedContextBindingSha256: "e".repeat(64) });
    await assert.rejects(() => BrowserFeasibilityCorePackCompiler.load(request),
      /has no fit for this exact browser runtime/);
    const unbound = await fixture({ fittedContextBindingSha256: null, withWhitener: true });
    assert.equal((await BrowserFeasibilityCorePackCompiler.load(unbound.request))
      .compileMelatonin("0.5 alert").program !== null, true);
  });

  test("selects the exact-context fit from a bundled archive collection", async () => {
    const first = await fixture({ archiveName: "demo-2048.drowse" });
    const second = await fixture({ archiveName: "demo-4096.drowse",
      fittedContextBindingSha256: "e".repeat(64) });
    const request = first.request;
    request.variant.contextProfiles.push({ contextTokens: 4096, bindingSha256: "e".repeat(64) });
    request.artifacts.push(...second.request.artifacts);
    request.requiredCorePack.files.push(...second.request.requiredCorePack.files);
    for (const contextTokens of [2048, 4096]) {
      request.contextTokens = contextTokens;
      const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
      assert.equal(compiler.listManifolds().length, 1);
      assert.equal(compiler.listManifolds()[0].fitted_for_session, true);
    }
    request.variant.contextProfiles.push({ contextTokens: 8192, bindingSha256: "f".repeat(64) });
    request.contextTokens = 8192;
    await assert.rejects(() => BrowserFeasibilityCorePackCompiler.load(request),
      /has no fit for this exact browser runtime/);
  });

  test("reads a core pack bound to the retired runtime identity only through the load's legacy alias", async () => {
    const { legacyContextBindingSha256 } = await server.ssrLoadModule("/src/lib/runtime/catalog.ts");
    // An MLC-era pack binds the retired runtime identity and its context binding over it.
    const legacyId = "c".repeat(64);
    const legacyBinding = legacyContextBindingSha256(legacyId, 2048);
    const build = async (legacyRuntimeIdentitySha256) => {
      const built = await fixture({
        fingerprint: legacyId,
        withWhitener: true,
        fittedContextBindingSha256: legacyBinding,
        whitenerContextBindingSha256: legacyBinding,
        legacyRuntimeIdentitySha256,
      });
      built.request.variant.modelIdentitySha256 = "e".repeat(64);
      return built;
    };
    await assert.rejects(async () => BrowserFeasibilityCorePackCompiler.load((await build(null)).request),
      /has no fit for this exact browser runtime/);
    // Another legacy id is no alias for this one.
    await assert.rejects(async () => BrowserFeasibilityCorePackCompiler.load((await build("d".repeat(64))).request),
      /has no fit for this exact browser runtime/);
    const named = await build(legacyId);
    const compiler = await BrowserFeasibilityCorePackCompiler.load(named.request);
    assert.ok(compiler.compileMelatonin("0.5 alert").program !== null);
  });
  test("requires explicit role selectors and stamps the active generation role", async () => {
    const { request } = await fixture({ role: "scholar", withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const [profile] = compiler.listProfiles().profiles;
    assert.equal(profile.name, "local/demo:role-scholar");
    assert.equal(profile.metadata.selector_key, "local/demo:role-scholar");
    assert.equal(profile.metadata.feature_space, "raw");
    assert.equal(profile.metadata.variant, "raw");
    assert.equal(profile.metadata.variant_identity, null);
    // A raw name is its first node's position (drowse's name tier), whose node carries the role.
    assert.equal(compiler.compileMelatonin("0.5 local/demo").activeRole, "scholar");
    const program = compiler.compileMelatonin("0.5 local/demo:role-scholar");
    assert.equal(program.activeRole, "scholar");
  });

  test("infers mixed per-node roles from labels and authoring coordinates", async () => {
    const { request } = await fixture({
      nodeRoles: ["pirate", "scholar"],
      withWhitener: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.equal(compiler.compileMelatonin("0.5 local/demo").activeRole, "pirate", "the name is its first node");
    assert.equal(compiler.compileMelatonin("0.5 local/demo%calm").activeRole, "pirate");
    assert.equal(compiler.compileMelatonin("0.5 local/demo%alert").activeRole, "scholar");
    assert.equal(compiler.compileMelatonin("0.5 local/demo%0.75").activeRole, "scholar");
    assert.equal(
      compiler.compileMelatonin("0.2 local/demo%calm + 0.8 local/demo%alert").activeRole,
      "scholar",
    );
    assert.throws(
      () => compiler.compileMelatonin("0.5 local/demo:role-pirate"),
      (error) => error.code === "CORE_PACK_VARIANT_UNAVAILABLE",
    );
  });

  test("uses chordal domain geometry for per-node role selection", async () => {
    const periodic = await fixture({
      curved: true,
      periodic: true,
      nodeRoles: ["seam", "opposite"],
      withWhitener: true,
    });
    const periodicCompiler = await BrowserFeasibilityCorePackCompiler.load(periodic.request);
    assert.equal(periodicCompiler.compileMelatonin("0.5 local/demo%1.8").activeRole, "seam");
    assert.equal(periodicCompiler.compileMelatonin("0.5 local/demo%1.2").activeRole, "opposite");

    const sphere = await fixture({
      sphere: true,
      nodeRoles: ["prime", "quarter"],
      withWhitener: true,
    });
    const sphereCompiler = await BrowserFeasibilityCorePackCompiler.load(sphere.request);
    assert.equal(
      sphereCompiler.compileMelatonin(`0.5 local/demo%${Math.PI / 2},${Math.PI * 0.45}`).activeRole,
      "quarter",
    );
  });

  test("lets an explicit role override a manifold-implied role", async () => {
    const { request } = await fixture({
      nodeRoles: ["pirate", "scholar"],
      withSecondManifold: true,
      secondRole: "narrator",
      withWhitener: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const program = compiler.compileMelatonin(
      "0.8 local/demo%alert + 0.2 local/focus:role-narrator",
    );
    assert.equal(program.activeRole, "narrator");
  });

  test("infers a role from a bare multi-axis node label", async () => {
    const { request } = await fixture({
      affineRank2: true,
      nodeRoles: ["centered", "eastern", "northern"],
      withWhitener: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.equal(compiler.compileMelatonin("0.5 east").activeRole, "eastern");
  });

  test("keys SAE analytics by full selector and preserves fitted metadata", async () => {
    const { request } = await fixture({ saeFit: true, withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const [profile] = compiler.listProfiles().profiles;
    assert.equal(profile.name, "local/demo:sae-_zojswyzlbonss2yi");
    assert.equal(profile.metadata.manifold, "local/demo");
    assert.equal(profile.metadata.selector_key, profile.name);
    assert.equal(profile.metadata.feature_space, "sae-release-a");
    assert.equal(profile.metadata.variant, "sae");
    assert.equal(profile.metadata.variant_identity, "release-a");
    const probe = compiler.attachProbe({ selector: profile.name, name: "SAE geometry" });
    assert.equal(probe.manifold, profile.name);
  });

  test("keeps co-installed analytics variants distinct", async () => {
    const raw = await fixture();
    const sae = await fixture({ saeFit: true });
    raw.request.requiredCorePack.files.push(sae.manifest);
    raw.request.artifacts.push(...sae.artifacts);
    const compiler = await BrowserFeasibilityCorePackCompiler.load(raw.request);
    assert.deepEqual(
      compiler.listProfiles().profiles.map((profile) => profile.name),
      ["local/demo", "local/demo:sae-_zojswyzlbonss2yi"],
    );
    assert.equal(compiler.getProfile("local/demo").metadata.variant, "raw");
    assert.equal(
      compiler.getProfile("local/demo:sae-_zojswyzlbonss2yi").metadata.variant,
      "sae",
    );
  });

  test("rejects conflicting explicit role baselines before generation", async () => {
    const { request } = await fixture({
      role: "scholar",
      withSecondManifold: true,
      secondRole: "critic",
      withWhitener: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.throws(
      () => compiler.compileMelatonin(
        "0.5 local/demo:role-scholar + 0.5 local/focus:role-critic",
      ),
      (error) => error.code === "CORE_PACK_ROLE_CONFLICT",
    );
  });

  test("folds duplicate resolved terms and rejects conflicting triggers", async () => {
    const { request } = await fixture({
      curved: true,
      withWhitener: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const combined = compiler.compileMelatonin("0.2,0.1 demo%alert + 0.3,0.2 demo%alert");
    const expected = compiler.compileMelatonin("0.5,0.3 demo%alert");
    assert.equal(combined.steeringExpression, expected.steeringExpression);
    assert.deepEqual(combined.steeringTerms, expected.steeringTerms);
    assert.throws(
      () => compiler.compileMelatonin("0.2 demo%alert@response + 0.3 demo%alert@prompt"),
      (error) => error.code === "SteeringExprError" && /conflicting triggers/.test(error.message),
    );

    const flatFixture = await fixture({ withWhitener: true, withSecondManifold: true });
    const flat = await BrowserFeasibilityCorePackCompiler.load(flatFixture.request);
    const duplicateProjection = flat.compileMelatonin(
      "0.2 alert~sharp@response + 0.3 alert~sharp@response",
    );
    const singleProjection = flat.compileMelatonin("0.5 alert~sharp@response");
    const input = new Float32Array([0.4, -0.2]);
    for (const layer of [0, 1]) {
      assertFloatArray(steeredResidual(duplicateProjection, layer, input), steeredResidual(singleProjection, layer, input), 1e-5);
    }
    const duplicateAblation = flat.compileMelatonin(
      "0.2 !alert@response + 0.3 !alert@response",
    );
    const singleAblation = flat.compileMelatonin("0.5 !alert@response");
    for (const layer of [0, 1]) {
      assertFloatArray(steeredResidual(duplicateAblation, layer, input), steeredResidual(singleAblation, layer, input), 1e-5);
    }
    assert.throws(
      () => flat.compileMelatonin("0.2 !alert@response + 0.3 !alert@prompt"),
      (error) => error.code === "SteeringExprError" && /conflicting triggers/.test(error.message),
    );
  });

  test("folds by IR key: a label term and an explicit-position term stay two terms", async () => {
    const { request } = await fixture({ withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const input = new Float32Array([0.4, -0.2]);
    const run = (steering) => steeredResidual(steering, 0, input);
    const split = compiler.compileMelatonin("0.5 alert@response + 0.2 demo%alert@response");
    assert.deepEqual(split.steeringTerms.map((term) => term.key), ["local/demo%alert", "demo%alert"]);
    assert.deepEqual(split.steeringParts.map((part) => part.text), ["0.5 local/demo%alert@response", "0.2 demo%alert@response"]);
    // The affine pushes sum linearly (synthesize_subspace), so two terms act as one.
    assertFloatArray(run(split), run(compiler.compileMelatonin("0.7 alert@response")), 1e-5);
    // Different keys take different triggers, as drowse accepts them.
    const phased = compiler.compileMelatonin("0.5 alert@prompt + 0.2 demo%alert@response");
    assert.equal(phased.steeringTerms.length, 2);
    assert.equal(phased.steeringParts.length, 2);

    const curved = await fixture({ curved: true, withWhitener: true });
    const curvedCompiler = await BrowserFeasibilityCorePackCompiler.load(curved.request);
    // Two curved terms on one manifold overlap, as drowse's OverlappingManifoldError.
    assert.throws(
      () => curvedCompiler.compileMelatonin("0.2,0.1 alert + 0.3,0.2 demo%alert"),
      (error) => error.code === "CORE_PACK_CURVED_OVERLAP",
    );
  });

  test("lists a ~ projection as fitted only where it is not zero", async () => {
    const { request } = await fixture({ withWhitener: true, withSae: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    // Layer 1 only (the SAE's layer): alert's [0, 1] against decoder rows [1, 0] and [0, 1].
    assert.deepEqual(compiler.compileMelatonin("0.5 alert~sae/1").steeringTerms[0].fitted, [1]);
    // M-orthogonal operands project to zero there, so project_profile drops the layer and, with
    // none left, refuses the term before any clause is checked.
    for (const expression of ["0.5 alert~sae/0", "0.5 alert~sae/0{1}"]) {
      assert.throws(
        () => compiler.compileMelatonin(expression),
        (error) => error.status === 422 && error.message ===
          "project_profile: no layers produced for operator '~' (base layers: [0, 1], onto layers: [1])",
        expression,
      );
    }
  });

  test("folds a plain term with its @both form", async () => {
    const { request } = await fixture({ withWhitener: true, withSae: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const both = compiler.compileMelatonin("0.5 sae/0 + 0.5 sae/0@both");
    const single = compiler.compileMelatonin("1 sae/0");
    assert.equal(both.steeringExpression, "1 sae/0");
    assert.deepEqual(both.steeringTerms.map((term) => term.key), ["sae/0"]);
    const input = new Float32Array([0.4, -0.2]);
    for (const layer of [0, 1]) assertFloatArray(steeredResidual(both, layer, input), steeredResidual(single, layer, input), 1e-5);
  });

  test("matches Python bare-selector tier gating and canonicalization", async () => {
    const rawFixture = await fixture({ withWhitener: true });
    const raw = await BrowserFeasibilityCorePackCompiler.load(rawFixture.request);
    // drowse's name tier is case-sensitive: `demo` is the 2-node manifold's pole term
    // (`local/demo%calm`), while `Demo` misses it and is the canonical vector `demo`, which folds
    // from the same manifold to `basis · share` (geometry/fold.py::folded_directions). The fixture
    // puts calm at -1 along the basis, so the two push the residual by as much, in opposite ways.
    const canonical = raw.compileMelatonin("0.5 demo");
    const mixedCase = raw.compileMelatonin("0.5 Demo");
    assert.equal(canonical.steeringExpression, "0.5 local/demo%calm");
    assert.equal(mixedCase.steeringExpression, "0.5 demo");
    for (const input of [new Float32Array([0.4, -0.2]), new Float32Array([-1, 1])]) {
      const push = (steering) => steeredResidual(steering, 0, input).map((value, index) => value - input[index]);
      assertFloatArray(push(mixedCase), push(canonical).map((value) => -value), 1e-5);
    }
    assert.throws(
      () => raw.compileMelatonin("0.5 local/alert"),
      (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND",
    );

    const saeFixture = await fixture({ saeFit: true, withWhitener: true });
    const sae = await BrowserFeasibilityCorePackCompiler.load(saeFixture.request);
    assert.throws(
      () => sae.compileMelatonin("0.5 alert:sae"),
      (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND",
    );
    assert.doesNotThrow(() => sae.compileMelatonin("0.5 Demo:sae"));
  });

  test("rejects free coordinates on a non-poised flat layout while labels remain valid", async () => {
    const { request } = await fixture({ nonPoised: true, withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);

    assert.doesNotThrow(() => compiler.compileMelatonin("0.5 demo%east@response"));
    assert.throws(
      () => compiler.compileMelatonin("0.5 demo%1,1@response"),
      (error) => error.code === "CORE_PACK_AFFINE_POSITION_INVALID",
    );
  });

  test("rejects overlapping curved terms before generation", async () => {
    const { request } = await fixture({ curved: true, withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.throws(
      () => compiler.compileMelatonin("0.5,1 demo%alert + 0.5,1 demo%calm"),
      (error) => error.code === "CORE_PACK_CURVED_OVERLAP",
    );
  });

  test("loads a local v1 SAE: decoder steering composes, gates on SAE probes wait for live readouts", async () => {
    const { request } = await fixture({ withWhitener: true, withSae: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    compiler.attachProbe({ selector: "sae/0" });
    const pushed = compiler.compileMelatonin("0.5 sae/0");
    const input = new Float32Array([1, 2]);
    assert.ok(steeredResidual(pushed, 1, input).some((value, index) => Math.abs(value - input[index]) > 1e-3));
    assert.throws(
      () => compiler.compileMelatonin("0.5 sae/0@when:sae/0>0.2"),
      (error) => error.code === "STEERING_GATE_UNAVAILABLE" && error.status === 422,
    );
  });
  test("uses uncentered Gemma Scope 2 encoding for fitting", async () => {
    for (const size of ["270m", "1b", "4b"]) {
      for (const explicit of [false, true]) {
        const { request } = await fixture({
          withWhitener: true,
          withSae: true,
          saeFormatVersion: 2,
          saeActivation: "jump_relu",
          saeManifestOverrides: {
            corpus_spec: `provider:google/gemma-scope-2-${size}-it`,
            ...(explicit ? { apply_b_dec_to_input: false } : {}),
          },
        });
        const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
        const fitting = compiler.exactSaeFitting("fixture-sae");
        const transformed = fitting.transformCentroids(1, {
          rows: 2, columns: 2, values: new Float64Array([1, 2, 0.75, 1.75]),
        });
        assertFloatArray(transformed.values, [1.75, 3.5, 0.25, 0.5], 1e-6);
        assert.notEqual(fitting.provenance.fingerprint, fitting.provenance.revision,
          "uncentered reads and fitted artifacts must not reuse the old centered identity");
      }
    }
  });

  test("preserves centered local SAEs and honors explicit encoder conventions", async () => {
    const compilers = [];
    for (const apply of [undefined, true, false]) {
      const { request } = await fixture({
        withWhitener: true, withSae: true, withSaeMetadata: true,
        saeManifestOverrides: apply === undefined ? {} : { apply_b_dec_to_input: apply },
      });
      const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
      compiler.attachProbe({ selector: "sae/0", name: "feature strength" });
      compilers.push(compiler);
    }
    assert.deepEqual(compilers[0].probeHashes(), compilers[1].probeHashes());
    assert.notDeepEqual(compilers[0].probeHashes(), compilers[2].probeHashes());
  });

  test("rejects invalid or unknown provider SAE input conventions", async () => {
    for (const overrides of [
      { apply_b_dec_to_input: null },
      { apply_b_dec_to_input: "false" },
      { apply_b_dec_to_input: 0 },
      { corpus_spec: "provider:unknown/sae" },
    ]) {
      const { request } = await fixture({ withSae: true, saeManifestOverrides: overrides });
      await assert.rejects(BrowserFeasibilityCorePackCompiler.load(request),
        error => error.code === "SAE_PACK_INVALID");
    }
  });

  test("backfills published descriptions without changing activation calibration", async () => {
    const binding = { model: "gemma-3-270m-it", source: "12-gemmascope-2-res-16k",
      repository: "google/gemma-scope-2-270m-it", folder: "resid_post/layer_12_width_16k_l0_medium" };
    const compiler = {
      instrumentDescriptor: () => ({ sae: { descriptionSource: binding }, jlens: null }),
      validateSaeFeature: id => ({ id, label: id === 0 ? "bundled label" : null, max_act: id === 1 ? 42 : null }),
    };
    const runtime = new BrowserInstrumentRuntime(compiler, null, null, false);
    const originalFetch = globalThis.fetch;
    const requested = [];
    try {
      globalThis.fetch = async url => {
        if (url.includes("/sae-descriptions/")) return new Response("unavailable", { status: 503 });
        const id = url.split("/").at(-1);
        requested.push(id);
        return Response.json({ modelId: binding.model, layer: binding.source, index: id,
          source: { hfRepoId: binding.repository, hfFolderId: binding.folder },
          maxActApprox: 999, explanations: id === "1" ? [{ description: "published label" }] : [] });
      };
      const request = { service: "instruments", method: "saeFeaturesMetadata", args: [[0, 1, 2]] };
      const expected = { features: {
        "0": { label: "bundled label", max_act: null },
        "1": { label: "published label", max_act: 42 },
        "2": { label: null, max_act: null },
      } };
      assert.deepEqual(await runtime.request(request, () => null), expected);
      assert.deepEqual(await runtime.request(request, () => null), expected);
      assert.deepEqual(requested, ["1", "2"], "bundled labels and cached misses never trigger duplicate requests");
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  test("keeps successful SAE descriptions when another lookup fails and retries the missing feature", async () => {
    const binding = { model: "partial-model", source: "partial-source",
      repository: "test/partial", folder: "layer_1" };
    const compiler = {
      instrumentDescriptor: () => ({ sae: { descriptionSource: binding }, jlens: null }),
      validateSaeFeature: id => ({ id, label: null, max_act: 42 }),
    };
    const runtime = new BrowserInstrumentRuntime(compiler, null, null, false);
    const originalFetch = globalThis.fetch;
    const requested = [];
    try {
      globalThis.fetch = async url => {
        const id = url.split("/").at(-1);
        requested.push(id);
        if (id === "2" && requested.filter(value => value === "2").length === 1) {
          return new Response("unavailable", { status: 503 });
        }
        return Response.json({ modelId: binding.model, layer: binding.source, index: id,
          source: { hfRepoId: binding.repository, hfFolderId: binding.folder },
          explanations: [{ description: `published ${id}` }] });
      };
      const request = { service: "instruments", method: "saeFeaturesMetadata", args: [[1, 2]] };
      assert.deepEqual(await runtime.request(request, () => null), {
        features: { "1": { label: "published 1", max_act: 42 } },
      });
      assert.deepEqual(await runtime.request(request, () => null), {
        features: { "1": { label: "published 1", max_act: 42 }, "2": { label: "published 2", max_act: 42 } },
      });
      assert.deepEqual(requested, ["1", "2", "2"]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  test("loads validated SAE feature metadata into sources and attached probes", async () => {
    const { request } = await fixture({
      withWhitener: true,
      withSae: true,
      withSaeMetadata: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.deepEqual(compiler.validateSaeFeature(0), {
      id: 0,
      label: "opening delimiters",
      layer: 1,
      max_act: 2.5,
    });
    assert.deepEqual(compiler.validateSaeFeature(1), {
      id: 1,
      label: null,
      layer: 1,
      max_act: null,
    });
    const instruments = new BrowserInstrumentRuntime(compiler);
    const sources = instruments.request({ service: "instruments", method: "sources", args: ["sae"] }, () => null);
    assert.deepEqual(sources.sources[0].model_layers, request.variant.runtimeIdentity.model.layerMap);
    assert.equal(sources.sources[0].description_source, null, "Unverified dictionaries must not borrow published descriptions");
    assert.deepEqual(await instruments.request({
      service: "instruments",
      method: "saeFeaturesMetadata",
      args: [[0, 1]],
    }, () => null), {
      features: {
        "0": { label: "opening delimiters", max_act: 2.5 },
        "1": { label: null, max_act: null },
      },
    });
    const attached = compiler.attachProbe({ selector: "sae/0", name: "delimiter strength" });
    assert.equal(attached.label, "opening delimiters");
    assert.equal(attached.max_act, 2.5);
  });

  test("rejects Top-K SAE packs instead of silently encoding them as ReLU", async () => {
    for (const saeActivation of ["topk", "top_k", "batch_topk"]) {
      const { request } = await fixture({ withSae: true, saeActivation });
      await assert.rejects(
        BrowserFeasibilityCorePackCompiler.load(request),
        (error) => error.code === "SAE_PACK_INVALID",
      );
    }
  });

  test("activates only an exact instrument pack already loaded for this context", async () => {
    const binding = "b".repeat(64);
    const { request } = await fixture({
      withWhitener: true,
      withSae: true,
      withJlens: true,
      contextBindingSha256: binding,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const instruments = new BrowserInstrumentRuntime(compiler, null, binding);
    const tokenLookup = () => null;

    assert.deepEqual(
      instruments.blocks().filter((block) => block.family !== "geometry").map((block) => ({
        family: block.family,
        preparations: block.capabilities.preparations,
        sourceSwitch: block.capabilities.source_switch,
      })),
      [
        { family: "lens", preparations: [], sourceSwitch: false },
        { family: "sae", preparations: [], sourceSwitch: false },
      ],
    );
    assert.deepEqual(instruments.request({
      service: "instruments",
      method: "activateInstalledPack",
      args: ["lens", { source: "fixture-jlens", contextBindingSha256: binding }],
    }, tokenLookup), {
      state: "active",
      family: "lens",
      source: "fixture-jlens",
      // Live lens and SAE readouts wait on the melatonin engine; activation still binds the pack.
      live: { enabled: false, layers: null },
      contextBindingSha256: binding,
      reloadRequired: false,
    });
    assert.deepEqual(instruments.request({
      service: "instruments",
      method: "activateInstalledPack",
      args: ["sae", { source: "fixture-sae", layer: 1 }],
    }, tokenLookup), {
      state: "active",
      family: "sae",
      source: "fixture-sae",
      live: { enabled: false, layer: 1, source: "fixture-sae" },
      contextBindingSha256: binding,
      reloadRequired: false,
    });

    for (const [args, code] of [
      [["lens", { source: "other-jlens" }], "INSTRUMENT_PACK_SOURCE_MISMATCH"],
      [["lens", { source: "fixture-jlens", contextBindingSha256: "c".repeat(64) }], "INSTRUMENT_PACK_CONTEXT_MISMATCH"],
      [["sae", { source: "fixture-sae", layer: 0 }], "INSTRUMENT_PACK_LAYER_MISMATCH"],
    ]) {
      assert.throws(
        () => instruments.request({
          service: "instruments",
          method: "activateInstalledPack",
          args,
        }, tokenLookup),
        (error) => error.code === code,
      );
    }
    assert.throws(
      () => instruments.request({
        service: "instruments",
        method: "startPreparation",
        args: ["lens", { operation: "fetch", source: "fixture-jlens" }],
      }, tokenLookup),
      (error) => error.code === "HOSTED_PACK_DOWNLOAD_MANAGED",
    );
    assert.match(
      instruments.request({
        service: "instruments",
        method: "cancelPreparation",
        args: ["lens"],
      }, tokenLookup).message,
      /Model settings/u,
    );

    const withoutOptional = await fixture({ withWhitener: true });
    const emptyCompiler = await BrowserFeasibilityCorePackCompiler.load(withoutOptional.request);
    const emptyInstruments = new BrowserInstrumentRuntime(emptyCompiler, null, binding);
    assert.throws(
      () => emptyInstruments.request({
        service: "instruments",
        method: "activateInstalledPack",
        args: ["sae", { source: "fixture-sae" }],
      }, tokenLookup),
      (error) => error.code === "INSTRUMENT_PACK_NOT_LOADED" &&
        /close and reopen/u.test(error.message),
    );
  });

  test("rejects an invalid SAE feature metadata sidecar as one failed pack", async () => {
    const { request } = await fixture({
      withSae: true,
      withSaeMetadata: true,
      invalidSaeMetadata: true,
    });
    await assert.rejects(
      BrowserFeasibilityCorePackCompiler.load(request),
      (error) => error.code === "SAE_FEATURE_METADATA_INVALID",
    );
  });

  test("reconstructs manifold centroids through the exact installed SAE", async () => {
    const { request } = await fixture({ withWhitener: true, withSae: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const fitting = compiler.exactSaeFitting("fixture-sae");
    assert.ok(fitting);
    assert.deepEqual(fitting.layers, [1]);
    assert.equal(fitting.provenance.release, "local:fixture");
    assert.equal(fitting.provenance.fullCoverage, false);
    assert.equal(fitting.provenance.idsByLayer.get(1), "local:fixture:layer-1");
    const transformed = fitting.transformCentroids(1, {
      rows: 2,
      columns: 2,
      values: new Float64Array([1, 2, 0, 0]),
    });
    assertFloatArray(transformed.values, [1.5, 2.5, 0.5, 0.5]);
    assert.ok(compiler.exactSaeFitting("fixture-sae"));
    assert.equal(compiler.exactSaeFitting("another-sae"), null);
  });

  test("rejects J-lens manifests outside drowse's v7 output-site schema", async () => {
    for (const [label, overrides] of [
      ["v6 manifest", { format_version: 6 }],
      ["unknown kind", { kind: "S" }],
      ["checkpoint pointer", { checkpoint: true }],
      ["mid site", { sites: { mid: { layers: [0], tensor_files: { 0: "layers.safetensors" }, tensor_sha256: { 0: "0".repeat(64) } } } }],
      ["shard keys off the layers", { sites: { out: { layers: [0, 1], tensor_files: { 0: "layers.safetensors" }, tensor_sha256: { 0: "0".repeat(64), 1: "0".repeat(64) } } } }],
      ["v6 top-level layers", { source_layers: [0, 1] }],
    ]) {
      const { request } = await fixture({
        withWhitener: true,
        withJlens: true,
        jlensManifestOverrides: overrides,
      });
      await assert.rejects(
        BrowserFeasibilityCorePackCompiler.load(request),
        (error) => error.code === "JLENS_PACK_INVALID",
        label,
      );
    }
  });

  test("loads local v7 J-lens matrices and lowers curated token directions", async () => {
    const { request } = await fixture({ withWhitener: true, withJlens: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const program = compiler.compileMelatonin("0.5 jlens/hello");
    // A lens atom is a read u: it steers along its raised vector Σu (Σ = diag(2.25, 0.25) and
    // diag(0.5, 3.5) here), so each layer's write is parallel to Σu whatever the residual.
    for (const input of [new Float32Array([0.4, -0.2]), new Float32Array([-1, 0.5])]) {
      assertParallel(steeredResidual(program, 0, input).map((value, index) => value - input[index]), [4.5, 0.75]);
      assertParallel(steeredResidual(program, 1, input).map((value, index) => value - input[index]), [1, 24.5]);
    }
    assert.throws(
      () => compiler.compileMelatonin("0.5 jlens/missing"),
      (error) => error.code === "JLENS_TOKEN_UNAVAILABLE",
    );
  });

  test("binds J-lens packs to the variant's own runtime identity; the vocabulary alias loads", async () => {
    const baseline = await fixture();
    const currentFingerprint = sha256(canonicalJson(baseline.request.variant.runtimeIdentity.model));
    // An MLC-era pack binds the retired runtime identity; it loads only when the variant names
    // that identity as its legacy alias.
    const legacyFingerprint = "c".repeat(64);
    const legacy = await fixture({
      withWhitener: true,
      withJlens: true,
      fingerprint: currentFingerprint,
      instrumentModelFingerprint: legacyFingerprint,
    });
    await assert.rejects(() => BrowserFeasibilityCorePackCompiler.load(legacy.request));
    const aliased = await fixture({
      withWhitener: true,
      withJlens: true,
      fingerprint: currentFingerprint,
      instrumentModelFingerprint: legacyFingerprint,
      legacyRuntimeIdentitySha256: legacyFingerprint,
    });
    assert.ok((await BrowserFeasibilityCorePackCompiler.load(aliased.request))
      .compileMelatonin("0.5 jlens/hello").program !== null);
    for (const slug of ["polythetic", "saklas"]) {
      const { request } = await fixture({
        withWhitener: true,
        withJlens: true,
        fingerprint: currentFingerprint,
        jlensVocabularyFormat: `${slug}-jlens-vocabulary-v2`,
      });
      const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
      assert.ok(compiler.compileMelatonin("0.5 jlens/hello").program !== null);
    }
  });

  test("resolves arbitrary single-token J-lens selectors through the loaded model", async () => {
    const { request } = await fixture({ withWhitener: true, withJlens: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.equal(
      compiler.steeringDelta("0.5 jlens/uncached", "0.25 jlens/uncached"),
      "-0.25 jlens/uncached",
    );
    const tokenByWord = new Map([
      ["novel", 7],
      ...Array.from({ length: 10 }, (_, index) => [`word${index}`, 20 + index]),
    ]);
    const wordByToken = new Map([...tokenByWord].map(([word, token]) => [token, word]));
    const batches = [];
    const resolver = {
      vocabularySize() { return 128; },
      async tokenizeText(text) {
        const word = text.trim();
        if (word === "split") return [100, 101];
        const token = tokenByWord.get(word);
        return token === undefined ? [100, 101] : [token];
      },
      async decodeTokens(ids) {
        return ids.length === 1 && wordByToken.has(ids[0])
          ? ` ${wordByToken.get(ids[0])}`
          : ids.map((id) => `<${id}>`).join("");
      },
      // The engine hands back unembedding rows; the J-lens direction u·J is taken on the CPU.
      async unembeddingRows(tokenIds) {
        assert.ok(tokenIds.length > 0 && tokenIds.length <= 8);
        batches.push([...tokenIds]);
        return Float32Array.from(tokenIds.flatMap((token) => [token, token + 1]));
      },
    };
    await compiler.prepareJlensSelectors(
      "0.5 jlens/novel@when:jlens/novel>0.01",
      resolver,
    );
    compiler.attachProbe({ selector: "jlens/novel" });
    const program = compiler.compileMelatonin("0.5 jlens/novel");
    // Token 7's row [7, 8] through J gives u = [7, 8] and [7, 22]; the atom writes along Σu.
    const input = new Float32Array([0.4, -0.2]);
    const along = (steering, layer) => steeredResidual(steering, layer, input).map((value, index) => value - input[index]);
    assertParallel(along(program, 0), [15.75, 2]);
    assertParallel(along(program, 1), [3.5, 77]);
    assert.deepEqual(batches, [[7]]);

    const tokenize = resolver.tokenizeText;
    resolver.tokenizeText = async () => assert.fail("a #<id> atom names its token without tokenizing");
    await compiler.prepareJlensSelectors("0.5 jlens/#7@when:jlens/#7>0.01", resolver);
    compiler.attachProbe({ selector: "jlens/#7" });
    const exact = compiler.compileMelatonin("0.5 jlens/#7");
    assertFloatArray(along(exact, 0), along(program, 0), 1e-6);
    assert.deepEqual(batches, [[7]], "the exact id reuses the resolved directions");
    // An id past the vocabulary fails as drowse's InvalidTokenIdError does,
    // before any direction lookup reaches the runtime.
    // A gate naming no attached probe reads nothing, so its word is never resolved.
    await compiler.prepareJlensSelectors("0.5 x@when:jlens/#4096>0.01", resolver);
    for (const expression of ["0.5 jlens/#128"]) {
      await assert.rejects(
        compiler.prepareJlensSelectors(expression, resolver),
        (error) =>
          error.code === "JLENS_TOKENIZATION_INVALID" &&
          /outside this vocabulary \(size 128\)/u.test(error.message),
        expression,
      );
    }
    await assert.rejects(
      compiler.prepareJlensWords(["#128"], resolver),
      (error) => error.code === "JLENS_TOKENIZATION_INVALID",
    );
    await compiler.prepareJlensSelectors("0.5 jlens/#127", resolver);
    assert.deepEqual(batches, [[7], [127]], "the last in-vocabulary id still resolves");
    resolver.tokenizeText = tokenize;

    await compiler.prepareJlensWords(
      Array.from({ length: 10 }, (_, index) => `word${index}`),
      resolver,
    );
    assert.deepEqual(batches.slice(2).map((batch) => batch.length), [8, 2]);
    assert.equal(compiler.validateLensToken("word9").token_id, 29);
    await assert.rejects(
      compiler.prepareJlensWords(["split"], resolver),
      (error) => error.code === "MULTI_TOKEN_WORD",
    );
  });

  test("bounds unpinned J-lens directions while attached probes stay resident", async () => {
    const { request } = await fixture({ withWhitener: true, withJlens: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const first = Array.from({ length: 64 }, (_, index) => `cached${index}`);
    const later = Array.from({ length: 10 }, (_, index) => `later${index}`);
    const tokenByWord = new Map(
      [...first, ...later].map((word, index) => [word, 100 + index]),
    );
    const wordByToken = new Map([...tokenByWord].map(([word, token]) => [token, word]));
    const resolver = {
      async tokenizeText(text) {
        return [tokenByWord.get(text.trim())];
      },
      async decodeTokens(ids) {
        return ` ${wordByToken.get(ids[0])}`;
      },
      async unembeddingRows(tokenIds) {
        return Float32Array.from({ length: tokenIds.length * 2 }, (_value, index) => index + 1);
      },
    };

    await compiler.prepareJlensWords(first, resolver);
    compiler.attachProbe({ selector: "jlens/cached0", name: "pinned token" });
    await compiler.prepareJlensWords(later, resolver);

    assert.equal(compiler.validateLensToken("cached0").token_id, 100);
    assert.throws(
      () => compiler.validateLensToken("cached1"),
      (error) => error.code === "JLENS_TOKEN_UNAVAILABLE",
    );
    const jlens = compiler.instruments.jlens;
    assert.equal(jlens.resolvedByTokenId.size, 65);
    assert.equal(jlens.resolvedBytes, jlens.resolvedByTokenId.size * 16);

    compiler.detachProbe("pinned token");
    assert.equal(jlens.resolvedByTokenId.size, 64);
    assert.equal(jlens.resolvedBytes, jlens.resolvedByTokenId.size * 16);
  });

  test("passes partial J-lens Jacobians in fitted-layer order without zero padding", async () => {
    const { request } = await fixture({ withWhitener: true, withJlens: true, partialJlens: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const resolver = {
      async tokenizeText(text) {
        return text.trim() === "novel" ? [7] : [100, 101];
      },
      async decodeTokens(ids) {
        return ids.length === 1 && ids[0] === 7 ? " novel" : "not-novel";
      },
      async unembeddingRows(tokenIds) {
        assert.deepEqual(tokenIds, [7]);
        return new Float32Array([7, 8]);
      },
    };

    await compiler.prepareJlensSelectors("0.5 jlens/novel", resolver);
    compiler.attachProbe({ selector: "jlens/novel" });
    const program = compiler.compileMelatonin("0.5 jlens/novel");
    // Only layer 1 has a Jacobian ([[1, 2], [0, 1]]): [7, 8]·J = [7, 22], written along Σu there.
    const input = new Float32Array([0.4, -0.2]);
    assertFloatArray(steeredResidual(program, 0, input), input);
    assertParallel(steeredResidual(program, 1, input).map((value, index) => value - input[index]), [3.5, 77]);
  });

  test("lists an inactive lens pack whose manifest fails the loader without coverage", async () => {
    const { request } = await fixture({ withWhitener: true, withJlens: true });
    request.optionalPacks.push(instrumentPack(
      "fixture-k-lens",
      "jlens",
      [instrumentFile("packs/klens/manifest.json", jsonBytes({ format_version: 7, kind: "K" }))],
      request.variant.modelIdentitySha256,
    ));
    request.optionalPacks.push(instrumentPack(
      "fixture-r-sideless",
      "jlens",
      [instrumentFile("packs/rsideless/manifest.json", jsonBytes({ format_version: 7, kind: "R" }))],
      request.variant.modelIdentitySha256,
    ));
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const runtime = new BrowserInstrumentRuntime(compiler, {});
    const { sources } = runtime.request({
      service: "instruments",
      method: "sources",
      args: ["lens"],
    }, () => null);
    assert.deepEqual(sources.map((row) => [row.source, row.active, row.sites]), [
      ["fixture-jlens", true, ["out"]],
      ["fixture-k-lens", false, []],
      ["fixture-r-sideless", false, []],
    ]);
    // Native's row for a manifest that no longer validates: its kind, family and no coverage.
    // A hosted lens pack selects into the R slot, so a K manifest names no kind it could serve.
    const brokenRow = {
      kind: "catalog",
      family: "R",
      sites: [],
      active: false,
      provider: "catalog",
    };
    assert.deepEqual(sources[1], {
      ...brokenRow, source: "fixture-k-lens", name: "fixture-k-lens",
    });
    // An R manifest that fails only the site checks keeps its kind.
    assert.deepEqual(sources[2], {
      ...brokenRow, source: "fixture-r-sideless", name: "fixture-r-sideless", lens: "R",
    });
    await assert.rejects(
      () => compiler.activateJlensSource("fixture-k-lens"),
      (error) => error.code === "JLENS_PACK_INVALID" || error.code === "JLENS_VOCABULARY_INVALID" ||
        /Lens browser vocabulary/.test(error.message),
    );
  });

  test("swaps installed standard and R-lens packs without fitting or losing probes", async () => {
    const { request } = await fixture({
      withWhitener: true,
      withJlens: true,
      withSecondJlens: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const rowRequests = [];
    const resolver = {
      async tokenizeText() { return [0]; },
      async decodeTokens() { return "hello"; },
      async unembeddingRows(tokenIds) {
        rowRequests.push([...tokenIds]);
        return Float32Array.from({ length: tokenIds.length * 2 }, () => 1);
      },
    };
    const runtime = new BrowserInstrumentRuntime(compiler, resolver);
    const watched = compiler.attachProbe({ selector: "jlens/hello", name: "watched hello" });
    assert.equal(watched.family, "lens");
    assert.equal(watched.namespace, "jlens");

    assert.equal(runtime.blocks()[1].capabilities.source_switch, true);
    // 6.0's rows (lens/sources.py::list_lens_sources) for every installed source, the inactive one
    // read from its manifest: kind, family R, the out site the browser reads, its layers,
    // documents and (when the fit recorded it) the split-half difference by ascending layer.
    const rRow = {
      source: "fixture-rlens",
      kind: "catalog",
      name: "fixture-rlens",
      lens: "R",
      family: "R",
      sites: ["out"],
      layers: { out: [0, 1] },
      n_prompts: 64,
      split_half: { out: { 0: 0.01, 1: 0.02 } },
      provider: "catalog",
    };
    const listed = runtime.request({
      service: "instruments",
      method: "sources",
      args: ["lens"],
    }, () => null);
    assert.deepEqual(listed, {
      sources: [
        {
          source: "fixture-jlens",
          kind: "catalog",
          name: "fixture-jlens",
          lens: "J",
          family: "R",
          sites: ["out"],
          layers: { out: [0, 1] },
          n_prompts: 1,
          active: true,
          provider: "catalog",
        },
        { ...rRow, active: false },
      ],
    });
    assert.deepEqual(Object.keys(listed.sources[1].split_half.out), ["0", "1"]);

    // A units service the model load configured: an R source change drops its resident reads and
    // re-sources the compiler's unit programs over the new packs.
    let unitResets = 0;
    let unitSources = 0;
    await runtime.configureUnits({
      reset() { unitResets += 1; },
      async programSource() {
        unitSources += 1;
        return {
          spec: null, refusal: "fixture refusal", layerCount: 2, statistics: null, scales: null,
          neuronWrite: () => null, slensAtom: () => null, slensIdentity: () => null,
          prepare: async () => undefined, prepareProbe: async () => undefined,
        };
      },
      async request() { throw new Error("not called"); },
    });
    assert.deepEqual([unitResets, unitSources], [0, 1]);
    const switched = await runtime.request({
      service: "instruments",
      method: "setLensSource",
      args: ["fixture-rlens"],
    }, () => null);
    // Live lens readouts wait on the melatonin engine, so a switch reports no live layers.
    assert.deepEqual(switched, { source: "fixture-rlens", live_layers: [] });
    assert.deepEqual([unitResets, unitSources], [1, 2], "the R switch resets the units service");
    await runtime.request({ service: "instruments", method: "setLensSource", args: ["fixture-rlens"] }, () => null);
    assert.deepEqual([unitResets, unitSources], [1, 2], "the same source keeps it");
    assert.equal(compiler.listProbes()[0].token_id, 0);
    assert.doesNotThrow(() => compiler.compileMelatonin("0.25 !jlens/hello"));
    const sources = runtime.request({
      service: "instruments",
      method: "sources",
      args: ["lens"],
    }, () => null).sources;
    assert.deepEqual(sources.find((source) => source.source === "fixture-rlens"), {
      ...rRow,
      active: true,
    });
    assert.equal(sources.find((source) => source.source === "fixture-jlens").lens, "J");
    const refreshed = await compiler.withInstalledManifolds([], request.signal);
    await runtime.replaceCompiler(refreshed);
    assert.deepEqual(refreshed.listProbes(), compiler.listProbes());
    assert.equal(refreshed.geometryLiveEnabled(), compiler.geometryLiveEnabled());
    assert.doesNotThrow(() => refreshed.compileMelatonin("0.25 !jlens/hello"));
  });

  test("resolves a two-node PCA manifold name to its first pole", async () => {
    const { request } = await fixture({ isotropicWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const steering = compiler.compileMelatonin("0.25 local/demo");
    assert.equal(steering.steeringExpression, "0.25 local/demo%calm");
    // The pole's push is -e0 at layer 0 and -e1 at layer 1 (isotropic whitening).
    const input = new Float32Array([0.4, -0.2]);
    assertParallel(steeredResidual(steering, 0, input).map((value, index) => value - input[index]), [1, 0]);
    assertParallel(steeredResidual(steering, 1, input).map((value, index) => value - input[index]), [0, 1]);
  });

  test("canonicalizes steering deltas through installed manifold identities", async () => {
    const { request } = await fixture({ withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.equal(
      compiler.steeringDelta("0.5 calm", "0.25 alert"),
      "-0.5 local/demo%calm +0.25 local/demo%alert",
    );
    assert.equal(compiler.steeringDelta(null, "0.5 demo%alert"), "0.5 local/demo%alert");
    assert.equal(compiler.steeringDelta(null, "0.25 demo%0.25"), "0.25 local/demo%0.25");
    assert.doesNotThrow(() =>
      compiler.compileMelatonin(compiler.steeringDelta(null, "0.25 demo%0.25"))
    );
  });

  test("keeps projection steering deltas parseable", async () => {
    const { request } = await fixture({ withWhitener: true, withSecondManifold: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.equal(compiler.steeringDelta(null, "0.5 calm~sharp"), "0.5 calm~sharp");
    assert.doesNotThrow(() => compiler.compileMelatonin(compiler.steeringDelta(null, "0.5 calm~sharp")));
  });

  test("loads an exact-runtime neutral whitener for every fitting layer", async () => {
    const { request } = await fixture({ withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const whiteners = compiler.fittingWhiteners();
    assert.deepEqual([...whiteners.keys()], [0, 1]);
    assert.deepEqual([...whiteners.get(0).mean], [0.5, -0.5]);
    assert.deepEqual([...whiteners.get(1).basis], [0, 1]);
    assert.equal(whiteners.get(0).ridge, 0.25);
    assert.equal(whiteners.get(1).rank, 1);
    whiteners.get(0).mean[0] = 99;
    assert.equal(compiler.fittingWhiteners().get(0).mean[0], 0.5);
  });

  test("attaches a real affine geometry probe and reports its whitened geometry", async () => {
    const { request } = await fixture({ withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const attached = compiler.attachProbe({ selector: "local/demo", name: "calm scale" });
    assert.equal(attached.family, "geometry");
    assert.equal(attached.name, "calm scale");
    assert.deepEqual(attached.layers, [0, 1]);
    assert.deepEqual(compiler.listProbes().map((probe) => probe.name), ["calm scale"]);
    assert.equal(compiler.hasAttachedProbes(), true);

    const geometry = compiler.probeGeometry("calm scale");
    assert.equal(geometry.manifold, "local/demo");
    assert.deepEqual(geometry.node_labels, ["calm", "alert"]);
    assert.equal(geometry.layers["0"].node_white.length, 2);
    assert.equal(geometry.layers["0"].rank, 1);

    compiler.detachProbe("calm scale");
    assert.deepEqual(compiler.listProbes(), []);
    assert.equal(compiler.hasAttachedProbes(), false);

    const aliased = compiler.attachProbe({ selector: "demo", name: "friendly alias" });
    assert.equal(aliased.name, "friendly alias");
    assert.equal(aliased.manifold, "local/demo");
    // Native's attach route: a nearest count past the candidates is kept (a read clamps it), and a
    // non-positive one is the default 3.
    assert.equal(compiler.attachProbe({ selector: "demo", name: "wide", top_n: 10 }).top_n, 10);
    assert.equal(compiler.attachProbe({ selector: "demo", name: "zero", top_n: 0 }).top_n, 3);
    assert.throws(() => compiler.attachProbe({ selector: "demo", name: "half", top_n: 1.5 }), { code: "INVALID_PROBE" });
  });

  test("matches Python curved neutral whitening at a nonzero manifold origin", async () => {
    // The fixture's curve is linear in its coordinate, so the whitened neutral is origin times
    // the whitened unit coordinate (Python's `neutral_white`): zero at origin 0, linear beyond.
    const neutrals = [];
    for (const curveOrigin of [0, 0.25, 0.5]) {
      const { request } = await fixture({ curved: true, mixedRank: true, withWhitener: true, curveOrigin });
      const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
      compiler.attachProbe({ selector: "local/demo", top_n: 3 });
      const geometry = compiler.probeGeometry("local/demo");
      neutrals.push(Object.keys(geometry.layers).sort().map((layer) => geometry.layers[layer].neutral_white));
    }
    assert.ok(neutrals[0].flat().every((value) => Math.abs(value) < 1e-9));
    assert.ok(neutrals[1].flat().some((value) => Math.abs(value) > 1e-6));
    assertFloatArray(neutrals[2].flat(), neutrals[1].flat().map((value) => 2 * value), 1e-6);
  });

  test("loads sphere artifacts into curved melatonin steering and geometry probes", async () => {
    const { request } = await fixture({
      sphere: true,
      withWhitener: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    compiler.attachProbe({ selector: "local/demo" });
    assert.equal(compiler.probeGeometry("local/demo").layers["0"].is_affine, false);
    const steering = compiler.compileMelatonin("0.5 local/demo%alert");
    const wire = steering.program.toMelatoninWire({ dModel: 2, layers: [{ headDim: 0 }, { headDim: 0 }] });
    try {
      const curved = JSON.parse(wire.json).actions.filter((action) => action.op === "custom_wgsl");
      assert.deepEqual(curved.map((action) => action.site).sort(), ["blocks.0.resid_post", "blocks.1.resid_post"]);
    } finally {
      wire.free();
    }
  });

  test("computes real Mahalanobis profile correlation and cross-layer comparison", async () => {
    const { request } = await fixture({
      withWhitener: true,
      withSecondManifold: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.deepEqual(
      compiler.listProfiles().profiles.map((profile) => profile.name),
      ["local/demo", "local/focus"],
    );
    assert.deepEqual(compiler.getProfile("local/demo").layers, [0, 1]);

    const correlation = compiler.profileCorrelation();
    assert.deepEqual(correlation.names, ["local/demo", "local/focus"]);
    assert.equal(correlation.matrix["local/demo"]["local/demo"], 1);
    assert.equal(correlation.matrix["local/focus"]["local/focus"], 1);
    assert.equal(correlation.layers_shared["local/demo__local/focus"], 2);
    assert.equal(
      correlation.matrix["local/demo"]["local/focus"],
      correlation.matrix["local/focus"]["local/demo"],
    );
    assert.ok(Number.isFinite(correlation.matrix["local/demo"]["local/focus"]));

    const pairwise = compiler.profilePairwise("local/demo", "local/focus");
    assert.equal(pairwise.metric, "mahalanobis");
    assert.equal(pairwise.model, "fixture-model");
    assert.deepEqual(pairwise.layers_a, [0, 1]);
    assert.deepEqual(pairwise.layers_b, [0, 1]);
    assert.deepEqual(pairwise.matrix.map((row) => row.length), [2, 2]);
    assert.ok(pairwise.matrix.flat().every((value) => value === null || Number.isFinite(value)));

    compiler.attachProbe({ selector: "local/demo", name: "calm scale" });
    assert.ok(compiler.listProfiles().profiles.some((profile) => profile.name === "calm scale"));
    assert.equal(compiler.getProfile("calm scale").metadata.manifold, "local/demo");
    assert.throws(
      () => compiler.profileCorrelation(["missing"]),
      (error) => error.code === "PROFILE_NOT_FOUND",
    );
  });

  test("attaches aliased J-lens and SAE probes", async () => {
    const { request } = await fixture({ withWhitener: true, withSae: true, withJlens: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const lens = compiler.attachProbe({ selector: "jlens/hello", name: "next hello" });
    const sae = compiler.attachProbe({ selector: "sae/1", name: "feature one" });
    assert.equal(lens.family, "lens");
    assert.equal(lens.token_id, 0);
    assert.equal(sae.family, "sae");
    assert.equal(sae.feature_id, 1);
    assert.deepEqual(
      compiler.listProbes().map((probe) => ({ name: probe.name, family: probe.family })),
      [
        { name: "next hello", family: "lens" },
        { name: "feature one", family: "sae" },
      ],
    );
    assert.ok(compiler.compileMelatonin("").program === null);
  });

  test("preflights a prospective probe roster without mutating the attached roster", async () => {
    const { request } = await fixture({ withWhitener: true, withSae: true, withJlens: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    compiler.attachProbe({ selector: "local/demo", name: "existing geometry" });
    const before = compiler.listProbes();
    assert.doesNotThrow(() => compiler.compileMelatonin("0.5 alert", [
      { selector: "jlens/hello", name: "next token" },
      { selector: "sae/1", name: "latent alias" },
    ]));
    assert.deepEqual(compiler.listProbes(), before);

    assert.throws(
      () => compiler.compileMelatonin("", [{ selector: "local/demo:sae-missing", name: "wrong variant" }]),
      (error) => error.code === "CORE_PACK_VARIANT_UNAVAILABLE",
    );
    assert.deepEqual(compiler.listProbes(), before);
    assert.throws(
      () => compiler.compileMelatonin("", Array.from({ length: 9 }, (_, index) => ({
        selector: "sae/0",
        name: `capacity ${index}`,
      }))),
      (error) => error.code === "CORE_PACK_PROBE_LIMIT",
    );
    assert.deepEqual(compiler.listProbes(), before);
  });

  test("prospective probe preflight rejects an unavailable instrument", async () => {
    const { request } = await fixture({ withWhitener: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.throws(
      () => compiler.compileMelatonin("", [{ selector: "sae/0", name: "missing SAE" }]),
      (error) => error.code === "SAE_PACK_UNAVAILABLE",
    );
    assert.deepEqual(compiler.listProbes(), []);
  });

  test("matches Python geometry, J-lens, and SAE probe identity digests", async () => {
    const { request } = await fixture({
      withWhitener: true,
      withSae: true,
      withSaeMetadata: true,
      withJlens: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    compiler.attachProbe({ selector: "local/demo", name: "geometry identity" });
    compiler.attachProbe({ selector: "jlens/hello", name: "lens identity" });
    compiler.attachProbe({ selector: "sae/0", name: "sae identity" });
    const saeTensorSha256 = request.optionalPacks
      .find(({ pack }) => pack.kind === "sae")
      .artifacts.find(({ manifest }) => manifest.path.endsWith(".safetensors"))
      .manifest.sha256;
    assert.deepEqual(compiler.probeHashes(), {
      "geometry identity": "c10a9ef9572329ac589e570f44593ead935178f314ff850078f1770937e5c061",
      "lens identity": "b2981e7c47a9f889620a77e6a69129945ce7e934789aa1d811f6a8d1f96dfcc5",
      "sae identity": sha256(Buffer.from(
        `('sae-readout-v2', 'fixture-model', '${saeTensorSha256}', 'local:fixture', 1, 0, 2.5)`,
      )),
    });
    const instruments = new BrowserInstrumentRuntime(compiler);
    assert.deepEqual(instruments.probeHashes(), compiler.probeHashes());
    compiler.detachProbe("lens identity");
    assert.equal(instruments.probeHashes()["lens identity"], undefined);
  });

  test("matches Python curved geometry tensor-walk identity", async () => {
    const { request } = await fixture({
      curved: true,
      withWhitener: true,
    });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    compiler.attachProbe({ selector: "local/demo", name: "curved identity" });
    // sha256 over each layer's fp32 mean, basis and read rows (drowse 6.1 `_record_digest`).
    assert.deepEqual(compiler.probeHashes(), {
      "curved identity": "ec688cf469fcef744d9219d0f05c72de26ed1371d8b5b3ef924a652c562076ab",
    });
  });

  test("selects the neutral whitener bound to the active context", async () => {
    const { request } = await fixture({ withWhitener: true, withSecondWhitener: true,
      fittedContextBindingSha256: null });
    request.contextTokens = 4096;
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.deepEqual([...compiler.fittingWhiteners().keys()], [0, 1]);
  });

  test("activates exact-runtime fitted manifolds from the local artifact repository", async () => {
    const fixtureWithLocal = await fixture({ withSecondManifold: true, withWhitener: true });
    const focus = fixtureWithLocal.artifacts.find((artifact) =>
      artifact.manifest.path.endsWith("/focus.drowse")
    );
    assert.ok(focus);
    fixtureWithLocal.request.artifacts = fixtureWithLocal.request.artifacts.filter(
      (artifact) => artifact !== focus,
    );
    fixtureWithLocal.request.requiredCorePack.files =
      fixtureWithLocal.request.requiredCorePack.files.filter(
        (file) => file.sha256 !== focus.manifest.sha256,
      );
    const compiler = await BrowserFeasibilityCorePackCompiler.load(
      fixtureWithLocal.request,
      { installedManifoldArchives: [focus.file] },
    );
    assert.doesNotThrow(() => compiler.compileMelatonin("0.5 sharp"));
  });

  test("refreshes only installed manifolds while reusing verified core and instrument tensors", async () => {
    const { request, artifacts } = await fixture({
      withWhitener: true,
      withSecondManifold: true,
      withSae: true,
      withJlens: true,
    });
    const focus = artifacts.find((artifact) => artifact.manifest.path.endsWith("/focus.drowse"));
    request.artifacts = request.artifacts.filter((artifact) => artifact !== focus);
    request.requiredCorePack.files = request.requiredCorePack.files.filter(
      (file) => file.sha256 !== focus.manifest.sha256,
    );
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const baseline = compiler.compileMelatonin("0.5 alert");
    for (const { file } of [
      ...request.artifacts,
      ...request.optionalPacks.flatMap((pack) => pack.artifacts),
    ]) {
      for (const method of ["arrayBuffer", "stream", "slice"]) {
        file[method] = () => { throw new Error("unchanged artifact was reread"); };
      }
    }
    const next = await compiler.withInstalledManifolds([focus.file], request.signal);
    assert.doesNotThrow(() => next.compileMelatonin("0.5 sharp"));
    assert.deepEqual(wireOf(next.compileMelatonin("0.5 alert")), wireOf(baseline));
    assert.equal(next.instruments, compiler.instruments, "the verified instrument tensors carry over");
    assert.deepEqual(next.fittingWhiteners(), compiler.fittingWhiteners());
    assert.throws(() => compiler.compileMelatonin("0.5 sharp"),
      (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND");
    const removed = await next.withInstalledManifolds([], request.signal);
    assert.deepEqual(wireOf(removed.compileMelatonin("0.5 alert")), wireOf(baseline));
    assert.throws(() => removed.compileMelatonin("0.5 sharp"),
      (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND");
    await assert.rejects(compiler.withInstalledManifolds([focus.file, focus.file], request.signal),
      (error) => error.code === "CORE_PACK_IDENTITY_COLLISION");
    await assert.rejects(compiler.withInstalledManifolds([new Blob(["corrupt"])], request.signal));
    const aborted = new AbortController();
    aborted.abort();
    await assert.rejects(compiler.withInstalledManifolds([], aborted.signal),
      (error) => error.name === "AbortError");
  });

  test("keeps incompatible local fitted manifolds installed but inactive", async () => {
    const compatible = await fixture({ withWhitener: true });
    const incompatible = await fixture({
      fingerprint: "b".repeat(64),
      withSecondManifold: true,
    });
    const focus = incompatible.artifacts.find((artifact) =>
      artifact.manifest.path.endsWith("/focus.drowse")
    );
    assert.ok(focus);
    const compiler = await BrowserFeasibilityCorePackCompiler.load(
      compatible.request,
      { installedManifoldArchives: [focus.file] },
    );
    assert.doesNotThrow(() => compiler.compileMelatonin("0.5 alert"));
    assert.throws(
      () => compiler.compileMelatonin("0.5 sharp"),
      (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND",
    );
    const refreshed = await compiler.withInstalledManifolds([focus.file], compatible.request.signal);
    assert.throws(() => refreshed.compileMelatonin("0.5 sharp"),
      (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND");
  });

  test("keeps a local fit for another context installed but inactive", async () => {
    const compatible = await fixture({ withWhitener: true });
    const otherContext = await fixture({
      withSecondManifold: true,
      fittedContextBindingSha256: "e".repeat(64),
    });
    const focus = otherContext.artifacts.find((artifact) =>
      artifact.manifest.path.endsWith("/focus.drowse")
    );
    assert.ok(focus);
    const compiler = await BrowserFeasibilityCorePackCompiler.load(
      compatible.request,
      { installedManifoldArchives: [focus.file] },
    );
    assert.doesNotThrow(() => compiler.compileMelatonin("0.5 alert"));
    assert.throws(
      () => compiler.compileMelatonin("0.5 sharp"),
      (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND",
    );
    const refreshed = await compiler.withInstalledManifolds([focus.file], compatible.request.signal);
    assert.throws(() => refreshed.compileMelatonin("0.5 sharp"),
      (error) => error.code === "CORE_PACK_SELECTOR_NOT_FOUND");
  });

  test("rejects local manifold identities that collide with the core pack", async () => {
    const compatible = await fixture();
    await assert.rejects(
      BrowserFeasibilityCorePackCompiler.load(compatible.request, {
        installedManifoldArchives: [compatible.artifacts[0].file],
      }),
      (error) => error.code === "CORE_PACK_IDENTITY_COLLISION",
    );
  });

  test("fails closed when browser fitting has no neutral whitener", async () => {
    const { request } = await fixture();
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    assert.throws(
      () => compiler.fittingWhiteners(),
      (error) => error.code === "CORE_PACK_WHITENER_UNAVAILABLE",
    );
  });

  test("rejects an optional instrument pack from another runtime", async () => {
    const { request } = await fixture({ withSae: true });
    request.optionalPacks[0].pack.modelIdentitySha256 = "f".repeat(64);
    await assert.rejects(
      BrowserFeasibilityCorePackCompiler.load(request),
      (error) => error.code === "INSTRUMENT_PACK_RUNTIME_MISMATCH",
    );
  });

  test("rejects runtime, catalog, and unsupported expression mismatches", async () => {
    const mismatched = await fixture({ fingerprint: "b".repeat(64) });
    mismatched.request.variant.modelIdentitySha256 = "c".repeat(64);
    await assert.rejects(
      BrowserFeasibilityCorePackCompiler.load(mismatched.request),
      (error) => error.code === "CORE_PACK_RUNTIME_MISMATCH",
    );

    const missing = await fixture();
    missing.request.requiredCorePack.files = [{
      ...missing.manifest,
      sha256: "d".repeat(64),
    }];
    await assert.rejects(
      BrowserFeasibilityCorePackCompiler.load(missing.request),
      (error) => error.code === "CORE_PACK_ARTIFACT_MISMATCH",
    );

    const valid = await fixture();
    const compiler = await BrowserFeasibilityCorePackCompiler.load(valid.request);
    for (const expression of ["!calm", "demo%alert", "calm@response"]) {
      assert.throws(
        () => compiler.compileMelatonin(expression),
        (error) => error.code?.startsWith("CORE_PACK_"),
        expression,
      );
    }
    const whitened = await BrowserFeasibilityCorePackCompiler.load(
      (await fixture({ withWhitener: true })).request,
    );
    // The same words hook-capabilities pins for the library check (instrumentAtomUnavailable).
    const unavailable = (namespace) => (error) =>
      error.code === "CORE_PACK_EXPRESSION_UNAVAILABLE" &&
      error.message === `${namespace}/ instrument atoms are not available in the browser runtime`;
    for (const [expression, namespace] of [
      ["0.5 alert@when:neuron/L8n344>2", "neuron"],
      ["0.5 alert@after&when:head/L3h2<=0.5", "head"],
    ]) {
      assert.throws(() => whitened.compileMelatonin(expression), unavailable(namespace), expression);
    }
    // A gate on an slens/ probe nothing attached reads nothing (native): it compiles and never
    // fires, with or without an S lens.
    assert.ok(whitened.compileMelatonin("0.5 alert@when:slens/Owl>3").program.reads().some((read) => read.probe === "slens/Owl"));
    for (const [expression, namespace] of [
      ["0.3 slens/#12", "slens"],
      ["0.3 slens/Owl", "slens"],
      ["0.2 neuron/L8n344", "neuron"],
      ["!head/L3h2", "head"],
      ["0.2 attn/L3a2", "attn"],
      ["!query/L3q2", "query"],
      ["!expert/L3e2", "expert"],
    ]) {
      assert.throws(() => compiler.compileMelatonin(expression), unavailable(namespace), expression);
    }
  });

  let passed = 0;
  test("composes affine steering on drowse-core for melatonin", async () => {
    const { request } = await fixture({ withWhitener: true, withSecondManifold: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const sites = { dModel: 2, layers: [{ headDim: 0 }, { headDim: 0 }] };
    const inputs = [new Float32Array([0.4, -0.2]), new Float32Array([-0.7, 0.3]), new Float32Array([0.05, 0.9])];
    let moved = 0;
    for (const expression of [
      "0.5 alert", "0.9 alert@response", "0.5 !alert", "!alert", "0.5 !alert + 0.25 calm",
      "0.5 alert{1}", "0.5 !alert{0}", "0.1 local/demo%alert", "0.3 alert + 0.2 sharp",
      "0.5 sharp", "0.5 alert~sharp", "0.5 alert|sharp", "0.2 alert + 0.7 !sharp",
    ]) {
      const steering = compiler.compileMelatonin(expression);
      assert.ok(steering.program !== null, expression);
      assert.equal(steering.activeRole, null, expression);
      const wire = steering.program.toMelatoninWire(sites);
      try {
        // Every control fires (no gates, decode step 1 of the response).
        const mask = wire.mask(steering.program.frame(false, false, 1, null));
        for (const [layer] of [0, 1].entries()) {
          for (const input of inputs) {
            const actual = runWireResidual(wire, mask, layer, input);
            assert.ok(actual.every(Number.isFinite), expression);
            moved = Math.max(moved, ...actual.map((value, index) => Math.abs(value - input[index])));
          }
        }
      } finally {
        wire.free();
      }
    }
    assert.ok(moved > 0.05, "the programs steer");
    // The same expression and probes answer the same program; an empty expression none.
    assert.equal(compiler.compileMelatonin("0.5 alert"), compiler.compileMelatonin("0.5 alert"));
    assert.equal(compiler.compileMelatonin("").program, null);
  });

  test("composes curved manifold terms for melatonin as drowse-core's curved kernel", async () => {
    const { request } = await fixture({ withWhitener: true, curved: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    const steering = compiler.compileMelatonin("0.1 local/demo%alert");
    assert.deepEqual(steering.steeringTerms.map((term) => term.key), ["local/demo%alert"]);
    const wire = steering.program.toMelatoninWire({ dModel: 2, layers: [{ headDim: 0 }, { headDim: 0 }] });
    try {
      const payload = JSON.parse(wire.json);
      const curved = payload.actions.filter((action) => action.op === "custom_wgsl");
      // One curved write per fitted layer, each dispatched per row over its own foot slot.
      assert.deepEqual(curved.map((action) => action.site).sort(), ["blocks.0.resid_post", "blocks.1.resid_post"]);
      for (const action of curved) {
        assert.equal(action.workgroups.kind, "per_row");
        assert.ok(action.state_slot in payload.state_slots, `${action.state_slot} is declared`);
      }
      assert.equal(payload.actions.filter((action) => action.op === "add").length, 0);
    } finally {
      wire.free();
    }
  });

  test("binds melatonin gates on units and attached geometry probes", async () => {
    const { request } = await fixture({ withWhitener: true, withSecondManifold: true });
    const compiler = await BrowserFeasibilityCorePackCompiler.load(request);
    compiler.attachProbe({ selector: "demo", name: "demo" });
    const gated = compiler.compileMelatonin("0.5 sharp@when:demo[0]>0.1 + 0.2 alert@when:nothing>1");
    assert.deepEqual([...gated.residualGates.keys()], ["demo"]);
    assert.deepEqual([...gated.residualGates.get("demo").layers], [0, 1]);
    assert.equal(gated.unitGates.size, 0);
    // A probe nothing attached is read by no gate binding: it never fires.
    assert.ok(gated.program.reads().some((read) => read.probe === "nothing"));
  });

  const failed = [];
  for (const { name, run } of tests) {
    try {
      await run();
    } catch (error) {
      failed.push(name);
      process.stdout.write(`not ok - ${name}\n${error?.stack ?? error}\n`);
      continue;
    }
    passed += 1;
    process.stdout.write(`ok ${passed} - ${name}\n`);
  }
  process.stdout.write(`1..${passed + failed.length}\n`);
  if (failed.length > 0) {
    process.stdout.write(`${failed.length} failed: ${failed.join("; ")}\n`);
    process.exitCode = 1;
  }
} finally {
  await server.close();
}

function discoverNodesHash(
  labels,
  nodePayloads,
  fitMode = "pca",
  roles = [null, null],
) {
  const hash = createHash("sha256");
  hash.update(canonicalJson(labels));
  for (const payload of nodePayloads) hash.update(payload);
  hash.update(canonicalJson({ fit_mode: fitMode, hyperparams: {} }));
  hash.update(canonicalJson(roles));
  hash.update(canonicalJson(roles.map(() => "abstract")));
  return hash.digest("hex");
}

function canonicalJson(value) {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (value !== null && typeof value === "object") {
    return `{${Object.keys(value).sort().map((key) => (
      `${JSON.stringify(key)}:${canonicalJson(value[key])}`
    )).join(",")}}`;
  }
  return JSON.stringify(value);
}

function assertFloatArray(actual, expected, tolerance = 1e-6) {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, index) => {
    assert.ok(
      Math.abs(value - expected[index]) <= tolerance,
      `${value} != ${expected[index]} at ${index}`,
    );
  });
}

/** melatonin's residual actions at `layer`'s `resid_post` on one row, as drowse-core's own wire
 *  tests run them on the CPU: `project_out` then `add`, in wire order, where the mask is on. */
/** The residual a composed program leaves at `layer` for `input` with every control firing
 *  (decode step 1 of the response, no gates): its affine writes on the CPU. */
function steeredResidual(steering, layer, input) {
  const wire = steering.program.toMelatoninWire({ dModel: input.length, layers: [{ headDim: 0 }, { headDim: 0 }] });
  try {
    return runWireResidual(wire, wire.mask(steering.program.frame(false, false, 1, null)), layer, input);
  } finally {
    wire.free();
  }
}

/** A composed program's wire payload and buffers, comparable across compilers. */
function wireOf(steering) {
  const wire = steering.program.toMelatoninWire({ dModel: 2, layers: [{ headDim: 0 }, { headDim: 0 }] });
  try {
    return { json: JSON.parse(wire.json), buffers: wire.buffers.map((buffer) => [...buffer]) };
  } finally {
    wire.free();
  }
}

function assertParallel(actual, direction, tolerance = 1e-5) {
  const norm = Math.hypot(...actual);
  assert.ok(norm > 1e-4, `expected a write along [${direction}], got [${[...actual]}]`);
  const unit = Math.hypot(...direction);
  const cosine = actual.reduce((sum, value, index) => sum + value * direction[index], 0) / (norm * unit);
  assert.ok(Math.abs(Math.abs(cosine) - 1) <= tolerance, `[${[...actual]}] is not along [${direction}] (cos ${cosine})`);
}

function runWireResidual(wire, mask, layer, input) {
  const row = Float64Array.from(input);
  const site = `blocks.${layer}.resid_post`;
  JSON.parse(wire.json).actions.forEach((action, index) => {
    if (action.site !== site || !mask[index]) return;
    if (action.op === "add") {
      const c = wire.buffers[action.buf_idx];
      for (let j = 0; j < row.length; j += 1) row[j] += c[j];
    } else if (action.op === "project_out") {
      const read = wire.buffers[action.read_buf_idx];
      const write = wire.buffers[action.write_buf_idx];
      const q = Array.from({ length: action.rank }, (_, k) =>
        row.reduce((sum, value, j) => sum + value * read[k * action.dim + j], 0));
      q.forEach((qk, k) => {
        for (let j = 0; j < action.dim; j += 1) row[j] -= qk * write[k * action.dim + j];
      });
    } else if (action.op !== "read" && action.op !== "read_units") {
      throw new Error(`no CPU form for wire op ${action.op}`);
    }
  });
  return Float32Array.from(row);
}
