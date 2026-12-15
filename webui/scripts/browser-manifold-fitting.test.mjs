import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";
import { drowsePath } from "./drowse-package.mjs";

const baselinePromptsJson = JSON.parse(
  await readFile(drowsePath("drowse/data/baseline_prompts.json"), "utf8"),
);

const root = fileURLToPath(new URL("..", import.meta.url));
const server = await createServer({
  root,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});

try {
  const {
    BrowserManifoldFitting,
    resolveBrowserFitLayerIndices,
  } = await server.ssrLoadModule(
    "/src/hosted/runtime/browserManifoldFitting.ts",
  );
  const {
    compilerBackedFittingDependencies,
    withInstalledManifoldArchives,
  } = await server.ssrLoadModule(
    "/src/hosted/runtime/browserModelBackend.ts",
  );
  const leasedArchives = [new Blob(["one"]), new Blob(["two"])];
  let leasedIds = null;
  const compileLeaseResult = await withInstalledManifoldArchives({
    async request() { throw new Error("public export must not be used for compiler reads"); },
    async withDrowseArchiveArchives(ids, _signal, consumer) {
      leasedIds = [...ids];
      return consumer(leasedArchives);
    },
  }, ["manifolds/local/one", "manifolds/local/two"], new AbortController().signal,
  async (archives) => archives.reduce((sum, archive) => sum + archive.size, 0));
  assert.equal(compileLeaseResult, 6);
  assert.deepEqual(leasedIds, ["manifolds/local/one", "manifolds/local/two"]);
  const loadedWhiteners = new Map([[0, whitener()]]);
  let compilerLookups = 0;
  const validatedArchives = [];
  const compiler = {
    fittingWhiteners() { return loadedWhiteners; },
    exactSaeFitting(selector) { return { selector }; },
    async withInstalledManifolds(archives, signal) {
      signal.throwIfAborted();
      validatedArchives.push(...archives);
      return this;
    },
  };
  const compilerDependencies = compilerBackedFittingDependencies(async () => {
    compilerLookups += 1;
    return compiler;
  });
  assert.equal(await compilerDependencies.loadWhiteners(loadRequest()), loadedWhiteners);
  assert.deepEqual(
    await compilerDependencies.loadExactSae(loadRequest(), "sae/test", {}),
    { selector: "sae/test" },
  );
  assert.equal(compilerLookups, 2);
  const fittedArchive = new Blob(["fitted"]);
  await compilerDependencies.validateFittedPack(loadRequest(), fittedArchive);
  assert.deepEqual(validatedArchives, [fittedArchive]);
  assert.equal(compilerLookups, 3);
  const {
    defaultTuning,
    maxDimensionValidationMessage,
    tuningMessages,
  } = await server.ssrLoadModule("@stdlogits/drowse/webui/drawers/manifold/shared.ts");
  const { installRuntimeCapabilities } = await server.ssrLoadModule(
    "@stdlogits/drowse/webui/lib/runtime/registry.ts",
  );
  assert.equal(defaultTuning().maxDim, 8);
  assert.equal(defaultTuning(null).maxDim, 8);
  assert.equal(defaultTuning(4).maxDim, 4);
  assert.equal(defaultTuning(16).maxDim, 8);
  assert.equal(maxDimensionValidationMessage(9, null), null);
  installRuntimeCapabilities({ limits: { manifoldFitMaxIntrinsicDim: 4 } });
  assert.equal(defaultTuning().maxDim, 4);
  assert.equal(maxDimensionValidationMessage(4, 4), null);
  assert.equal(
    maxDimensionValidationMessage(5, 4),
    "Hosted browser fitting supports at most 4 dimensions.",
  );
  assert.deepEqual(
    tuningMessages({ ...defaultTuning(4), maxDim: 5 }, 4),
    ["Hosted browser fitting supports at most 4 dimensions."],
  );
  workspaceLayerSelectionCheck(resolveBrowserFitLayerIndices);
  const { browserFittedPack } = await server.ssrLoadModule(
    "/src/hosted/artifacts/fittedAuthoring.ts",
  );
  const { loadDrowseCore } = await server.ssrLoadModule("/src/hosted/runtime/drowseCore.ts");
  const { runGeometryJob } = await server.ssrLoadModule("/src/hosted/fitting/geometry.ts");
  const core = await loadDrowseCore();
  // A coordinator whose capture is canned and whose geometry is drowse-core's own job.
  const coordinator = (centroids, options = {}) =>
    coreCoordinator(core, runGeometryJob, centroids, options);
  const { readVerifiedDrowseArchiveFile, validateDrowseArchive } = await server.ssrLoadModule(
    "/src/hosted/artifacts/drowseArchive.ts",
  );
  const artifactCalls = [];
  const fitLifecycle = [];
  const source = manifold("auto", { max_dim: 2 });
  const fitted = { ...source, fitted_for_session: true, layers_fitted: 1 };
  let getCount = 0;
  const artifacts = {
    async request(request) {
      artifactCalls.push(request);
      if (request.service === "manifolds" && request.method === "get") {
        getCount += 1;
        return getCount === 1 ? source : fitted;
      }
      if (request.service === "manifolds" && request.method === "drowseArchiveInstall") {
        fitLifecycle.push("install");
        assert.equal(request.args[0] instanceof Blob, true);
        assert.deepEqual(request.args[1], { force: true });
        return { installed: true };
      }
      throw new Error(`unexpected artifact request ${request.service}.${request.method}`);
    },
  };
  const preparedRows = [];
  const runtime = {
    async prepareCaptureRows(rows) {
      preparedRows.push(...rows);
      return rows.map((_row, index) => ({ inputIds: [1, 10 + index, 2], position: 2 }));
    },
    async capturePreparedRow() {
      throw new Error("the fake coordinator must not execute GPU capture");
    },
  };
  const plans = [];
  const packInputs = [];
  const progress = [];
  const fitting = new BrowserManifoldFitting(artifacts, "browser-test", {
    async validateFittedPack(_request, archive) {
      assert.equal(archive instanceof Blob, true);
      fitLifecycle.push("validate");
    },
    async loadWhiteners() {
      return new Map([[0, whitener()]]);
    },
    createCoordinator(request) {
      assert.equal(request.contextTokens, 2048);
      return coordinator([[0, 0], [2, 3]], { plans });
    },
    async buildFittedPack(input) {
      packInputs.push(input);
      return new Blob(["fitted-pack"]);
    },
  });
  const result = await fitting.request({
    request: {
      service: "manifolds",
      method: "fit",
      args: ["local", "demo", {
        layers: [0],
        fit_mode: "auto",
        hyperparams: { max_dim: 3, persistence_frac: 0.25 },
      }],
    },
    loadRequest: loadRequest(),
    runtime,
    onProgress(event) { progress.push(event); },
    signal: new AbortController().signal,
  });

  assert.equal(result, fitted);
  assert.deepEqual(fitLifecycle, ["validate", "install"]);
  assert.deepEqual(artifactCalls.map((call) => `${call.service}.${call.method}`), [
    "manifolds.get",
    "manifolds.drowseArchiveInstall",
    "manifolds.get",
  ]);
  assert.equal(preparedRows.length, 4);
  assert.equal(preparedRows[0].system, "Answer in one short paragraph.");
  assert.deepEqual(preparedRows[0].messages, [
    { role: "user", content: "Who are you?" },
    { role: "assistant", content: "calm one" },
  ]);
  assert.deepEqual([...plans[0].groupOffsets], [0, 2, 4]);
  assert.equal(plans[0].descriptor.layers[0].rows, 4);
  assert.equal(plans[0].descriptor.layers[0].width, 2);
  // The fit request is drowse's own: the browser's profile caps ride on it as knobs.
  assert.deepEqual(plans[0].request, {
    name: "demo",
    node_labels: ["calm", "alert"],
    node_roles: [null, null],
    node_kinds: [null, null],
    feature_space: "raw",
    mode: "auto",
    max_dim: 3,
    smoothing: "auto",
    persistence_frac: 0.25,
    score_dim: 2,
  });
  assert.equal(plans[0].fitSigma, true);
  assert.equal(packInputs.length, 1);
  assert.equal(packInputs[0].manifold.fitMode, "auto");
  assert.deepEqual(packInputs[0].manifold.hyperparams, {
    max_dim: 3,
    persistence_frac: 0.25,
  });
  // The capture identity is drowse-core's: the rows in node order bound to the model identity
  // the sidecar records as model_fingerprint, the context binding beside it.
  const fitRender = core.captureRenderSha256(
    [2, 2],
    [0, 1, 2, 3].map((index) => ({ inputIds: [1, 10 + index, 2], position: 2 })),
  );
  assert.deepEqual(
    {
      captureVersion: packInputs[0].identity.captureVersion,
      captureRenderSha256: packInputs[0].identity.captureRenderSha256,
      captureSha256: packInputs[0].identity.captureSha256,
      baselinePromptsSha256: packInputs[0].identity.baselinePromptsSha256,
    },
    {
      captureVersion: 4,
      captureRenderSha256: fitRender,
      captureSha256: core.captureSha256(fitRender, "a".repeat(64)),
      baselinePromptsSha256: core.baselinePromptsSha256(baselinePromptsJson),
    },
  );
  assert.equal(plans[0].descriptor.captureSha256, packInputs[0].identity.captureSha256);
  assert.equal(packInputs[0].identity.runtimeIdentitySha256, "a".repeat(64));
  assert.equal(packInputs[0].identity.contextBindingSha256, "b".repeat(64));
  assert.equal(packInputs[0].identity.modelSourceFingerprint, "d".repeat(64));
  assert.deepEqual(packInputs[0].closure, {
    source: { uri: "local", repository: null, revision: null },
    tags: [],
    template: null,
  });
  assert.equal(packInputs[0].geometry.provenance.topology_winner, "flat-pca");
  assert.equal(packInputs[0].geometry.provenance.effective_fit_mode, "pca");
  assert.equal(progress[0].event, "progress");

  await assert.rejects(
    fitting.request({
      request: {
        service: "manifolds",
        method: "fit",
        args: ["local", "demo", { fit_mode: "auto", hyperparams: { max_dim: 5 } }],
      },
      loadRequest: loadRequest(),
      runtime,
      onProgress() {},
      signal: new AbortController().signal,
    }),
    (error) => error.code === "BROWSER_FIT_PROFILE_LIMIT" && /up to 4 dimensions/.test(error.message),
  );
  assert.equal(preparedRows.length, 4);
  await assert.rejects(
    fitting.request({
      request: {
        service: "manifolds",
        method: "fit",
        args: ["local", "demo", { mystery: true }],
      },
      loadRequest: loadRequest(),
      runtime,
      onProgress() {},
      signal: new AbortController().signal,
    }),
    (error) => error.code === "INVALID_FIT_REQUEST" && /mystery/.test(error.message),
  );
  await assert.rejects(
    fitting.request({
      request: {
        service: "manifolds",
        method: "fit",
        args: ["local", "demo", { fit_mode: "pca", hyperparams: { k_nn: 3 } }],
      },
      loadRequest: loadRequest(),
      runtime,
      onProgress() {},
      signal: new AbortController().signal,
    }),
    (error) => error.code === "INVALID_FIT_REQUEST" && /k_nn/.test(error.message),
  );
  await assert.rejects(
    fitting.request({
      request: {
        service: "manifolds",
        method: "fit",
        args: ["local", "demo", { sae: "installed-sae" }],
      },
      loadRequest: loadRequest(),
      runtime,
      onProgress() {},
      signal: new AbortController().signal,
    }),
    (error) => error.code === "BROWSER_SAE_FITTING_PORT_UNAVAILABLE" &&
      /exact centroid encode\/decode port/.test(error.message),
  );

  const productionFitting = new BrowserManifoldFitting(artifacts, "browser-test", {
    allowAutomaticTopologyDiscovery: false,
    createCoordinator() {
      throw new Error("production policy must reject before fitting starts");
    },
  });
  await assert.rejects(
    productionFitting.request({
      request: {
        service: "manifolds",
        method: "fit",
        args: ["local", "demo", { fit_mode: "spectral" }],
      },
      loadRequest: loadRequest(),
      runtime,
      onProgress() {},
      signal: new AbortController().signal,
    }),
    (error) => error.code === "BROWSER_AUTOMATIC_TOPOLOGY_UNAVAILABLE",
  );

  await generatedManifoldCheck(BrowserManifoldFitting, defaultTuning().maxDim);
  await generatedProfileLimitPreflightCheck(BrowserManifoldFitting);
  await resumedGenerationCheck(BrowserManifoldFitting);
  await cancelledFitRollbackCheck(BrowserManifoldFitting, coordinator);
  await orderedTemplateCaptureCheck(BrowserManifoldFitting);
  await exactTemplateScoringCheck(BrowserManifoldFitting);
  await authoredFittingCheck(
    BrowserManifoldFitting,
    coordinator,
    browserFittedPack,
    validateDrowseArchive,
    readVerifiedDrowseArchiveFile,
  );
  await monopolarExtractionCheck(BrowserManifoldFitting, coordinator, browserFittedPack);
  await saeExtractionCheck(BrowserManifoldFitting, coordinator, browserFittedPack);
  await extractionCaptureCacheCheck(BrowserManifoldFitting, coordinator, browserFittedPack);

  console.log("Browser manifold fitting, generation, and extraction checks passed");
} finally {
  await server.close();
}

function manifold(fitMode, hyperparams) {
  return {
    namespace: "local",
    name: "demo",
    description: "fixture",
    source: "local",
    tags: [],
    template_ref: null,
    fit_mode: fitMode,
    is_discover: true,
    domain: { type: "custom", embed_dim: 1 },
    domain_label: "custom(1d)",
    intrinsic_dim: 1,
    min_nodes: 2,
    node_count: 2,
    node_labels: ["calm", "alert"],
    node_coords: [],
    node_roles: [null, null],
    node_kinds: [null, null],
    hyperparams,
    fitted_models: [],
    tensor_variants: {},
    fitted_for_session: false,
    stale: false,
    resolved_fit_mode: null,
    nodes: [
      { label: "calm", coords: null, statements: ["calm one", "calm two"], role: null },
      { label: "alert", coords: null, statements: ["alert one", "alert two"], role: null },
    ],
  };
}

function workspaceLayerSelectionCheck(resolveLayers) {
  assert.deepEqual(resolveLayers("workspace", [0, 1, 2, 3]), [2]);
  assert.deepEqual(resolveLayers("workspace", [0, 1, 2, 3, 4, 5]), [2, 3, 4]);
  assert.deepEqual(
    resolveLayers("workspace", Array.from({ length: 11 }, (_, layer) => layer)),
    [4, 5, 6, 7, 8, 9],
  );
  assert.deepEqual(
    resolveLayers("workspace", Array.from({ length: 32 }, (_, layer) => layer)),
    Array.from({ length: 15 }, (_, index) => index + 13),
  );
  assert.deepEqual(resolveLayers("workspace", [0]), [0]);
  assert.deepEqual(resolveLayers("workspace", [0, 1]), [0, 1]);
  assert.deepEqual(resolveLayers("workspace", [0, 1, 2]), [1]);
  assert.deepEqual(resolveLayers("all", [0, 1, 2, 3]), [0, 1, 2, 3]);
  assert.deepEqual(resolveLayers([3, 1], [0, 1, 2, 3]), [1, 3]);
}

async function cancelledFitRollbackCheck(BrowserManifoldFitting, coordinator) {
  const source = manifold("pca", { max_dim: 1 });
  const fitted = { ...source, fitted_for_session: true, layers_fitted: 1 };
  let installed = false;
  let installs = 0;
  let validationCalls = 0;
  let activeController;
  const fitting = new BrowserManifoldFitting({
    async request(request) {
      if (request.service === "manifolds" && request.method === "get") {
        return installed ? fitted : source;
      }
      if (request.service === "manifolds" && request.method === "drowseArchiveInstall") {
        installs += 1;
        installed = true;
        return { installed: true };
      }
      throw new Error(`unexpected cancellation artifact request ${request.service}.${request.method}`);
    },
  }, "browser-cancel-test", {
    async loadWhiteners() {
      return new Map([[0, whitener()]]);
    },
    createCoordinator() {
      return coordinator([[0, 0], [2, 3]]);
    },
    async buildFittedPack() {
      return new Blob(["staged-fitted-pack"]);
    },
    async validateFittedPack() {
      validationCalls += 1;
      if (validationCalls === 1) activeController.abort();
    },
  });
  const runtime = {
    async prepareCaptureRows(rows) {
      return rows.map((_row, index) => ({ inputIds: [1, index + 2], position: 1 }));
    },
    async capturePreparedRow() {
      throw new Error("the cancellation fixture must not execute GPU capture");
    },
  };
  const fit = (signal) => fitting.request({
    request: {
      service: "manifolds",
      method: "fit",
      args: ["local", "demo", { layers: [0], fit_mode: "pca" }],
    },
    loadRequest: loadRequest(),
    runtime,
    onProgress() {},
    signal,
  });

  activeController = new AbortController();
  await assert.rejects(fit(activeController.signal), { name: "AbortError" });
  assert.equal(installed, false);
  assert.equal(installs, 0);

  activeController = new AbortController();
  assert.equal(await fit(activeController.signal), fitted);
  assert.equal(installed, true);
  assert.equal(installs, 1);
}

function loadRequest() {
  return {
    model: { id: "fixture-model" },
    variant: {
      runtimeIdentitySha256: "9".repeat(64),
      modelIdentitySha256: "a".repeat(64),
      runtimeIdentity: {
        model: {
          sourceModel: "fixture/source",
          sourceRevision: "c".repeat(40),
          weightFormat: "safetensors-f16",
          weightsSha256: "d".repeat(64),
          tokenizerSha256: "e".repeat(64),
          tokenizerConfigSha256: "f".repeat(64),
          chatTemplateSha256: null,
          wireFormat: "melatonin-hook-program-v1",
          hiddenSize: 2,
          layerMap: [0],
        },
        engine: { engine: "melatonin" },
      },
      contextProfiles: [{ contextTokens: 2048, bindingSha256: "b".repeat(64) }],
    },
    requiredCorePack: {},
    contextTokens: 2048,
    artifacts: [],
    activationSpool: {},
    signal: new AbortController().signal,
  };
}

function whitener() {
  return {
    columns: 2,
    rank: 2,
    ridge: 0.1,
    mean: new Float64Array(2),
    basis: new Float64Array([1, 0, 0, 1]),
    eigenvalues: new Float64Array([1, 1]),
    inverseScales: new Float64Array([1, 1]),
  };
}

/**
 * A coordinator whose capture is canned: each layer's node centroids are `centroids`, and the
 * retained capture is two rows per node, ±0.1 about its centroid. The geometry is the real job.
 */
function coreCoordinator(core, runGeometryJob, centroids, { plans = [], onPlan } = {}) {
  return {
    async fitGeometry(plan, _capture, options = {}) {
      plans.push(plan);
      onPlan?.(plan);
      const total = plan.descriptor.layers[0].rows;
      options.onProgress?.({ stage: "capturing", layer: null, completed: total, total });
      const identity = {
        runtimeIdentitySha256: plan.descriptor.runtimeIdentitySha256,
        contextBindingSha256: plan.descriptor.contextBindingSha256,
        captureSha256: plan.descriptor.captureSha256,
      };
      const nodeCount = plan.groupOffsets.length - 1;
      assert.equal(centroids.length, nodeCount);
      const layers = plan.descriptor.layers.map(({ layer, width }) => {
        let pooled = { rows: nodeCount, columns: width, values: Float64Array.from(centroids.flat()) };
        if (plan.transformCentroids) pooled = plan.transformCentroids(layer, pooled);
        return { layer, whitener: plan.whiteners.get(layer), centroids: pooled.values };
      });
      const rows = {
        async stream(fitLayers, sink) {
          for (const layer of fitLayers) {
            const values = [];
            for (let node = 0; node < nodeCount; node += 1) {
              for (let row = plan.groupOffsets[node]; row < plan.groupOffsets[node + 1]; row += 1) {
                const sign = row % 2 === 0 ? 1 : -1;
                values.push(...centroids[node].map((value, column) => value + sign * (column % 2 === 0 ? 0.1 : -0.1)));
              }
            }
            sink(layer, Float32Array.from(values), 0, plan.groupOffsets[nodeCount]);
          }
        },
      };
      const geometry = await runGeometryJob(core, {
        operation: "geometry",
        request: plan.request,
        nodeCount,
        layers,
        sigma: plan.fitSigma ? { identity, offsets: plan.groupOffsets } : null,
      }, rows);
      return { identity, captureRetained: false, geometry };
    },
  };
}

async function generatedManifoldCheck(BrowserManifoldFitting, defaultMaxDim) {
  const harness = authoringHarness();
  const fitting = new BrowserManifoldFitting(harness.artifacts, "browser-test", {
    async buildDiscoverPack(input) {
      harness.published.push(structuredClone(input));
      harness.current = detailFromMerged(input);
      return new Blob([`discover-${harness.published.length}`]);
    },
  });
  const progress = [];
  const result = await fitting.request({
    request: {
      service: "manifolds",
      method: "generate",
      args: [{
        namespace: "local",
        name: "personas",
        concepts: ["calm", "fox"],
        description: "two generated nodes",
        kind: "concrete",
        samples_per_prompt: 1,
        fit_mode: "auto",
        hyperparams: { max_dim: defaultMaxDim, persistence_frac: 0.25 },
        role_per_node: true,
      }],
    },
    loadRequest: loadRequest(),
    runtime: harness.runtime,
    onProgress(event) { progress.push(event); },
    signal: new AbortController().signal,
  });

  assert.equal(harness.generationPlans.length % 2, 0);
  const promptsPerConcept = harness.generationPlans.length / 2;
  assert.ok(promptsPerConcept > 1);
  assert.equal(harness.published.length, 2);
  assert.equal(harness.published[0].nodes.length, 1);
  assert.equal(harness.published[1].nodes.length, 2);
  assert.deepEqual(harness.published[1].nodes.map((node) => [node.label, node.role, node.kind]), [
    ["calm", "calm", "concrete"],
    ["fox", "fox", "concrete"],
  ]);
  assert.equal(harness.published[1].fitMode, "auto");
  assert.deepEqual(harness.published[1].hyperparams, {
    max_dim: 4,
    persistence_frac: 0.25,
  });
  assert.equal(harness.generationPlans[0].generationRoleName, "calm");
  assert.deepEqual(harness.generationPlans[0].sampling, {
    temperature: 1,
    top_p: 0.9,
    max_tokens: 256,
  });
  assert.equal(harness.generationPlans[0].thinking, false);
  assert.equal(
    harness.generationPlans[0].input.messages[0].content,
    "Answer in one short paragraph. You are a calm. Respond exactly as a calm would.",
  );
  assert.equal(harness.generationPlans[promptsPerConcept].generationRoleName, "fox");
  assert.equal(result.node_count, 2);
  assert.equal(progress.filter((event) => event.event === "progress" && event.data?.message).length,
    harness.generationPlans.length);
}

async function generatedProfileLimitPreflightCheck(BrowserManifoldFitting) {
  const harness = authoringHarness();
  const fitting = new BrowserManifoldFitting(harness.artifacts, "browser-test");
  await assert.rejects(
    fitting.request({
      request: {
        service: "manifolds",
        method: "generate",
        args: [{
          namespace: "local",
          name: "too_wide",
          concepts: ["calm", "alert"],
          fit_mode: "auto",
          hyperparams: { max_dim: 5 },
        }],
      },
      loadRequest: loadRequest(),
      runtime: harness.runtime,
      onProgress() {},
      signal: new AbortController().signal,
    }),
    (error) => error.code === "BROWSER_FIT_PROFILE_LIMIT" && /up to 4 dimensions/.test(error.message),
  );
  assert.equal(harness.generationPlans.length, 0);
  assert.equal(harness.published.length, 0);
}

async function resumedGenerationCheck(BrowserManifoldFitting) {
  const harness = authoringHarness();
  harness.current = detailFromMerged({
    namespace: "local",
    name: "personas",
    description: "old",
    fitMode: "auto",
    hyperparams: { max_dim: 2, persistence_frac: 0.4 },
    nodes: [{
      label: "calm",
      statements: ["retained response"],
      role: null,
      kind: "abstract",
    }],
  });
  const fitting = new BrowserManifoldFitting(harness.artifacts, "browser-test", {
    async buildDiscoverPack(input) {
      harness.published.push(structuredClone(input));
      harness.current = detailFromMerged(input);
      return new Blob(["resumed"]);
    },
  });
  await fitting.request({
    request: {
      service: "manifolds",
      method: "generate",
      args: [{
        namespace: "local",
        name: "personas",
        description: "refreshed",
        concepts: ["calm", "alert"],
        kind: "concrete",
        fit_mode: "pca",
        hyperparams: { max_dim: 1 },
      }],
    },
    loadRequest: loadRequest(),
    runtime: harness.runtime,
    onProgress() {},
    signal: new AbortController().signal,
  });

  assert.equal(harness.published.length, 1);
  assert.equal(harness.published[0].fitMode, "auto");
  assert.deepEqual(harness.published[0].hyperparams, {
    max_dim: 2,
    persistence_frac: 0.4,
  });
  assert.equal(harness.published[0].description, "refreshed");
  assert.deepEqual(harness.published[0].nodes[0], {
    label: "calm",
    statements: ["retained response"],
    role: null,
    kind: "abstract",
  });
  assert.equal(harness.published[0].nodes[1].kind, "concrete");
}

async function exactTemplateScoringCheck(BrowserManifoldFitting) {
  const template = {
    namespace: "local",
    name: "weekday",
    slot: "[DAY]",
    n_values: 2,
    n_contexts: 1,
    values: [" Monday", " Tuesday"],
    labels: ["monday", "tuesday"],
    description: "weekday fixture",
    tags: [],
    contexts: [{
      turns: [{ role: "user", content: "Complete the sentence." }],
      assistant: "Today is[DAY]",
    }],
  };
  const tokenizations = new Map([
    ["Today is", [10, 20]],
    ["Today is Monday", [10, 21, 31]],
    ["Today is Tuesday", [10, 22, 41, 42]],
  ]);
  const logprobs = new Map([
    [21, -0.5],
    [31, -0.25],
    [22, -0.2],
    [41, -0.3],
    [42, -0.4],
  ]);
  const scorings = [];
  const renders = [];
  const compiled = [];
  const runtime = {
    async tokenizeText(text) {
      const ids = tokenizations.get(text);
      assert.ok(ids, `unexpected tokenizer input ${JSON.stringify(text)}`);
      return [...ids];
    },
    async renderScoringContext(input) {
      renders.push(input);
      return [1, 2];
    },
    async scoreSequences(request) {
      scorings.push(request);
      return request.sequences.map((sequence, index) =>
        sequence.slice(request.cuts[index]).map((tokenId) => logprobs.get(tokenId) ?? -10));
    },
    async streamGeneration() { throw new Error("template scoring is teacher-forced, not generated"); },
    async prepareCaptureRows() { throw new Error("unexpected capture preparation"); },
    async capturePreparedRow() { throw new Error("unexpected capture"); },
  };
  const fitting = new BrowserManifoldFitting({
    async request(request) {
      assert.deepEqual(request, {
        service: "templates",
        method: "get",
        args: ["local", "weekday"],
      });
      return template;
    },
  }, "browser-test");
  const result = await fitting.request({
    request: {
      service: "templates",
      method: "score",
      args: ["local", "weekday", " 0.5 calm "],
    },
    loadRequest: loadRequest(),
    runtime,
    onProgress() {},
    signal: new AbortController().signal,
    async compileSteering(expression) {
      compiled.push(expression);
      return { hookAbi: "post-block-residual-v4" };
    },
  });

  assert.deepEqual(compiled, ["0.5 calm"]);
  // Native `choice_sequences`: the context's render, then `prefix + choice` tokenized after it,
  // each candidate's span from where it parts from the prefix; one scoring call per context under
  // the compiled steering.
  assert.deepEqual(renders, [{ kind: "chat", messages: [{ role: "user", content: "Complete the sentence." }] }]);
  assert.equal(scorings.length, 1);
  assert.deepEqual(scorings[0].sequences, [[1, 2, 10, 21, 31], [1, 2, 10, 22, 41, 42]]);
  assert.deepEqual(scorings[0].cuts, [3, 3]);
  assert.deepEqual(scorings[0].hookProgram, { hookAbi: "post-block-residual-v4" });
  const [monday, tuesday] = result.contexts[0].choices;
  assert.deepEqual(
    [monday.n_tokens, monday.sum_logprob, monday.mean_logprob],
    [2, -0.75, -0.375],
  );
  assert.deepEqual(
    [tuesday.n_tokens, tuesday.sum_logprob, tuesday.mean_logprob],
    [3, -0.9, -0.3],
  );
  assert.ok(monday.prob_sum > tuesday.prob_sum);
  assert.ok(monday.prob_mean < tuesday.prob_mean);
  assert.ok(Math.abs(monday.prob_sum + tuesday.prob_sum - 1) < 1e-12);
  assert.ok(Math.abs(monday.prob_mean + tuesday.prob_mean - 1) < 1e-12);
}

async function orderedTemplateCaptureCheck(BrowserManifoldFitting) {
  const source = {
    ...manifold("pca", { max_dim: 1 }),
    template_ref: "local/ordered-template",
  };
  const template = {
    namespace: "local",
    name: "ordered-template",
    slot: "[VALUE]",
    n_values: 2,
    n_contexts: 1,
    values: ["calm", "alert"],
    labels: ["calm", "alert"],
    description: "ordered capture fixture",
    tags: [],
    contexts: [{
      turns: [
        { role: "system", content: "first history system" },
        { role: "user", content: "first question" },
        { role: "assistant", content: "first answer" },
        { role: "system", content: "second history system" },
        { role: "user", content: "final question" },
      ],
      assistant: "[VALUE]",
    }],
  };
  let capturedRows = null;
  const fitting = new BrowserManifoldFitting({
    async request(request) {
      if (request.service === "manifolds" && request.method === "get") return source;
      if (request.service === "templates" && request.method === "get") {
        assert.deepEqual(request.args, ["local", "ordered-template"]);
        return template;
      }
      throw new Error(`unexpected artifact request ${request.service}.${request.method}`);
    },
  }, "browser-test", {
    async loadWhiteners() {
      return new Map([[0, whitener()]]);
    },
    createCoordinator() {
      throw new Error("capture preparation should fail first");
    },
  });

  await assert.rejects(
    fitting.request({
      request: {
        service: "manifolds",
        method: "fit",
        args: ["local", "demo", { layers: [0] }],
      },
      loadRequest: loadRequest(),
      runtime: {
        async prepareCaptureRows(rows) {
          capturedRows = structuredClone(rows);
          throw new Error("ordered rows captured");
        },
        async capturePreparedRow() {
          throw new Error("unexpected capture");
        },
      },
      onProgress() {},
      signal: new AbortController().signal,
    }),
    /ordered rows captured/,
  );
  assert.equal(capturedRows[0].system, "Answer in one short paragraph.");
  assert.deepEqual(capturedRows[0].messages, [
    { role: "system", content: "first history system" },
    { role: "user", content: "first question" },
    { role: "assistant", content: "first answer" },
    { role: "system", content: "second history system" },
    { role: "user", content: "final question" },
    { role: "assistant", content: "calm one" },
  ]);
}

async function authoredFittingCheck(
  BrowserManifoldFitting,
  coordinator,
  browserFittedPack,
  validateDrowseArchive,
  readVerifiedDrowseArchiveFile,
) {
  for (const useSae of [false, true]) {
    const source = authoredManifold();
    const fitted = { ...source, fitted_for_session: true, layers_fitted: 1 };
    let archive = null;
    let getCount = 0;
    const plans = [];
    const packs = [];
    const artifacts = {
      async request(request) {
        if (request.service === "manifolds" && request.method === "get") {
          getCount += 1;
          return getCount === 1 ? source : fitted;
        }
        if (request.service === "manifolds" && request.method === "drowseArchiveInstall") {
          archive = request.args[0];
          return { installed: true };
        }
        throw new Error(`unexpected artifact request ${request.service}.${request.method}`);
      },
    };
    const runtime = {
      async prepareCaptureRows(rows) {
        return rows.map((_row, index) => ({ inputIds: [1, index + 2], position: 1 }));
      },
      async capturePreparedRow() {
        throw new Error("the authored coordinator owns capture");
      },
      async exactSaeFitting(selector) {
        if (!useSae) return null;
        assert.equal(selector, "installed-sae");
        return {
          layers: [0],
          transformCentroids(layer, centroids) {
            assert.equal(layer, 0);
            return {
              ...centroids,
              values: Float64Array.from(centroids.values, (value) => value + 1),
            };
          },
          provenance: {
            release: "local:test",
            revision: "8".repeat(64),
            fingerprint: "9".repeat(64),
            idsByLayer: new Map([[0, "local:test:layer-0"]]),
            fullCoverage: true,
          },
        };
      },
    };
    const fitting = new BrowserManifoldFitting(artifacts, "browser-test", {
      async validateFittedPack() {},
      async loadWhiteners() {
        return new Map([[0, whitener()]]);
      },
      createCoordinator() {
        return coordinator([[0, 0], [1, 2], [3, 1]], {
          plans,
          onPlan(plan) {
            assert.deepEqual(plan.request.node_coords, [[-1], [0], [1]]);
            assert.deepEqual(plan.request.domain, { type: "custom", embed_dim: 1, bounds: [[-2, 2]] });
            assert.equal(plan.request.max_subspace_dim, 2);
            assert.equal(plan.request.feature_space, useSae ? "sae-local:test" : "raw");
            assert.equal(plan.fitSigma, !useSae);
            if (useSae) {
              assert.deepEqual(
                [...plan.transformCentroids(0, {
                  rows: 3,
                  columns: 2,
                  values: new Float64Array([1, 2, 3, 4, 5, 6]),
                }).values],
                [2, 3, 4, 5, 6, 7],
              );
            }
          },
        });
      },
      async buildFittedPack(input) {
        packs.push(input);
        return browserFittedPack(input);
      },
    });
    const result = await fitting.request({
      request: {
        service: "manifolds",
        method: "fit",
        args: ["local", "authored", useSae ? { sae: "installed-sae" } : { layers: [0] }],
      },
      loadRequest: loadRequest(),
      runtime,
      onProgress() {},
      signal: new AbortController().signal,
    });
    assert.equal(result, fitted);
    assert.equal(plans.length, 1);
    const verified = await validateDrowseArchive(archive);
    assert.equal(verified.fittedArtifacts.length, 1);
    const artifact = verified.fittedArtifacts[0];
    assert.equal(artifact.variant, useSae ? "sae" : "raw");
    const sidecar = JSON.parse(new TextDecoder().decode(
      await readVerifiedDrowseArchiveFile(verified, artifact.sidecarPath),
    ));
    assert.equal(sidecar.fit_mode, "authored");
    // The manifest spells its domain and coordinates as Python floats, so native reading it back
    // hashes the nodes_sha256 the sidecar records.
    const manifest = new TextDecoder().decode(await readVerifiedDrowseArchiveFile(verified, "manifolds/local/authored/manifold.json"));
    assert.match(manifest, /"bounds":\[\[-2\.0,2\.0\]\]/u);
    assert.match(manifest, /"coords":\[-1\.0\]/u);
    assert.deepEqual(JSON.parse(manifest).domain, source.domain);
    assert.equal(sidecar.method, useSae ? "manifold_sae" : "manifold_pca");
    assert.deepEqual(sidecar.domain, source.domain);
    assert.equal(sidecar.feature_space, useSae ? "sae-local:test" : "raw");
    assert.equal(sidecar.model_fingerprint, "a".repeat(64));
    assert.equal(sidecar.context_binding_sha256, "b".repeat(64));
    assert.equal(sidecar.model_source_fingerprint, "d".repeat(64));
    // The record is drowse-core's provenance, written as Python writes it: an authored surface
    // interpolates its nodes, so it records no smoothing, and only a raw fit carries a σ-field.
    const { provenance } = packs[0].geometry;
    assert.deepEqual(sidecar.node_spread_per_layer, provenance.node_spread);
    assert.deepEqual(sidecar.rbf_smoothing_per_layer, {});
    assert.deepEqual(Object.keys(sidecar.sigma_field_per_layer), useSae ? [] : ["0"]);
    const layer = packs[0].geometry.layers[0];
    assert.equal(layer.rank, 2);
    assert.equal(layer.node_count, 3);
    assert.equal(layer.sigma_rbf_weights == null, useSae);
  }
}

function authoredManifold() {
  return {
    namespace: "local",
    name: "authored",
    description: "authored fixture",
    source: "local",
    tags: [],
    template_ref: null,
    fit_mode: "authored",
    is_discover: false,
    domain: { type: "custom", embed_dim: 1, bounds: [[-2, 2]] },
    domain_label: "custom(1d)",
    intrinsic_dim: 1,
    min_nodes: 3,
    node_count: 3,
    node_labels: ["low", "middle", "high"],
    node_coords: [[-1], [0], [1]],
    node_roles: [null, null, null],
    node_kinds: [null, null, null],
    hyperparams: {},
    fitted_models: [],
    tensor_variants: {},
    fitted_for_session: false,
    stale: false,
    resolved_fit_mode: null,
    nodes: [
      { label: "low", coords: [-1], statements: ["low one", "low two"], role: null },
      { label: "middle", coords: [0], statements: ["middle one", "middle two"], role: null },
      { label: "high", coords: [1], statements: ["high one", "high two"], role: null },
    ],
  };
}

async function monopolarExtractionCheck(BrowserManifoldFitting, coordinator, browserFittedPack) {
  const harness = authoringHarness();
  let fittedArchive = null;
  const packInputs = [];
  const fitting = new BrowserManifoldFitting(harness.artifacts, "browser-test", {
    async validateFittedPack() {},
    async loadWhiteners() {
      return new Map([[0, {
        ...whitener(),
        mean: new Float64Array([1, 1]),
      }]]);
    },
    createCoordinator() {
      return coordinator([[3, 4]], {
        onPlan(plan) {
          assert.equal(plan.request.mode, "pca");
          assert.equal(plan.fitSigma, false);
        },
      });
    },
    async buildDiscoverPack(input) {
      harness.published.push(structuredClone(input));
      harness.current = detailFromMerged(input);
      return new Blob(["monopolar-source"]);
    },
    async buildFittedPack(input) {
      packInputs.push(input);
      fittedArchive = await browserFittedPack(input);
      return fittedArchive;
    },
  });
  harness.onInstall = (archive) => {
    if (archive === fittedArchive) harness.exported = archive;
  };
  const result = await fitting.request({
    request: {
      service: "profiles",
      method: "extract",
      args: [{ concept: "calm", namespace: "local", kind: "abstract" }, "default"],
    },
    loadRequest: loadRequest(),
    runtime: harness.runtime,
    onProgress() {},
    signal: new AbortController().signal,
  });

  assert.equal(result.done, true);
  assert.equal(result.canonical, "local/calm");
  assert.deepEqual(result.profile, {
    name: "local/calm",
    layers: [0],
    metadata: {
      method: "manifold_pca",
      name: "calm",
    },
  });
  assert.equal(harness.published[0].nodes.length, 1);
  assert.equal(harness.published[0].nodes[0].role, null);
  assert.equal(harness.generationPlans[0].generationRoleName, "someone_calm");
  assert.equal(packInputs.length, 1);
  // The typed fold (drowse 6.1): d = (2, 3) against Σ = 1.1·I writes d/‖d‖_M, reads
  // Σ⁻¹d/‖d‖_M, and puts the pole at ‖d‖_M (the layer's share); the pack's pole sits at 1.
  const { geometry } = packInputs[0];
  const layer = geometry.layers[0];
  const norm = Math.sqrt(13 / 1.1);
  assert.equal(geometry.provenance.effective_fit_mode, "monopolar");
  assert.ok(Math.abs(layer.share - norm) < 1e-6);
  assert.ok(Math.abs(layer.basis[0] - 2 / norm) < 1e-6);
  assert.ok(Math.abs(layer.basis[1] - 3 / norm) < 1e-6);
  assert.ok(Math.abs(layer.read[0] - 2 / 1.1 / norm) < 1e-6);
  assert.ok(Math.abs(layer.read[1] - 3 / 1.1 / norm) < 1e-6);
  assert.deepEqual([...geometry.nodeCoords], [1]);
}

async function saeExtractionCheck(BrowserManifoldFitting, coordinator, browserFittedPack) {
  const harness = authoringHarness();
  let fittedArchive = null;
  const flatInputs = [];
  const exactSae = {
    layers: [0],
    transformCentroids(_layer, centroids) {
      return { ...centroids, values: centroids.values.slice() };
    },
    provenance: {
      release: "fixture-sae",
      revision: "8".repeat(64),
      fingerprint: "9".repeat(64),
      idsByLayer: new Map([[0, "fixture-sae:layer-0"]]),
      fullCoverage: false,
    },
  };
  const fitting = new BrowserManifoldFitting(harness.artifacts, "browser-test", {
    async validateFittedPack() {},
    async loadWhiteners() {
      return new Map([[0, { ...whitener(), mean: new Float64Array([1, 1]) }]]);
    },
    async loadExactSae(_request, selector) {
      return selector === "fixture-sae" ? exactSae : null;
    },
    createCoordinator() {
      return coordinator([[3, 4]], {
        onPlan(plan) {
          assert.equal(plan.request.feature_space, "sae-fixture-sae");
          assert.equal(plan.fitSigma, false);
        },
      });
    },
    async buildDiscoverPack(input) {
      harness.published.push(structuredClone(input));
      harness.current = detailFromMerged(input);
      return new Blob(["sae-monopolar-source"]);
    },
    async buildFittedPack(input) {
      flatInputs.push(input);
      fittedArchive = await browserFittedPack(input);
      return fittedArchive;
    },
  });
  harness.onInstall = (archive) => {
    if (archive === fittedArchive) harness.exported = archive;
  };
  const result = await fitting.request({
    request: {
      service: "profiles",
      method: "extract",
      args: [{
        concept: "calm",
        namespace: "local",
        kind: "abstract",
        sae: "fixture-sae",
      }, "default"],
    },
    loadRequest: loadRequest(),
    runtime: harness.runtime,
    onProgress() {},
    signal: new AbortController().signal,
  });
  assert.equal(result.canonical, "local/calm:sae-fixture-sae");
  assert.equal(result.profile.name, "local/calm:sae-fixture-sae");
  assert.equal(result.profile.metadata.name, "calm:sae-fixture-sae");
  assert.equal(flatInputs.length, 1);
  assert.equal(flatInputs[0].sae.release, "fixture-sae");
  assert.equal(flatInputs[0].sae.fullCoverage, true);
  assert.deepEqual([...flatInputs[0].sae.idsByLayer], [[0, "fixture-sae:layer-0"]]);

  const repeatExtraction = (request = loadRequest()) => fitting.request({
    request: {
      service: "profiles", method: "extract",
      args: [{ concept: "calm", namespace: "local", kind: "abstract", sae: "fixture-sae" }, "default"],
    },
    loadRequest: request,
    runtime: harness.runtime,
    onProgress() {},
    signal: new AbortController().signal,
  });
  await repeatExtraction();
  assert.equal(flatInputs.length, 1, "matching SAE extraction reuses its fit");
  exactSae.provenance.fingerprint = "7".repeat(64);
  await repeatExtraction();
  assert.equal(flatInputs.length, 2, "changed SAE encoder must refit cached centroids");
  assert.equal(flatInputs.at(-1).sae.fingerprint, "7".repeat(64));
  exactSae.provenance.revision = "6".repeat(64);
  await repeatExtraction();
  assert.equal(flatInputs.length, 3, "changed SAE revision must not reuse an old fit");
  const changedContext = loadRequest();
  changedContext.variant.contextProfiles[0].bindingSha256 = "5".repeat(64);
  await repeatExtraction(changedContext);
  assert.equal(flatInputs.length, 4, "changed model context must refit");
  assert.equal(flatInputs.at(-1).identity.contextBindingSha256, "5".repeat(64));
  assert.equal(harness.published.length, 1, "refitting preserves the original research corpus");

  await assert.rejects(
    fitting.request({
      request: {
        service: "profiles",
        method: "extract",
        args: [{ concept: "other", sae: "fixture-sae", role: "pirate" }, "default"],
      },
      loadRequest: loadRequest(),
      runtime: harness.runtime,
      onProgress() {},
      signal: new AbortController().signal,
    }),
    (error) => error.code === "INVALID_EXTRACT_REQUEST" && /mutually exclusive/.test(error.message),
  );
}

/** An extraction reuses its cached fit only while the fit's recorded capture is the one a fit
 *  would make now: version 4 by drowse-core's digest, version 3 (the browser's own form before
 *  drowse-core held the identity) by that form, as native drowse still verifies the version 3 it
 *  wrote; any other version, or other rows, refits. */
async function extractionCaptureCacheCheck(BrowserManifoldFitting, coordinator, browserFittedPack) {
  const harness = authoringHarness();
  let fittedArchive = null;
  const packInputs = [];
  const fitting = new BrowserManifoldFitting(harness.artifacts, "browser-test", {
    async validateFittedPack() {},
    async loadWhiteners() {
      return new Map([[0, { ...whitener(), mean: new Float64Array([1, 1]) }]]);
    },
    createCoordinator() {
      return coordinator([[3, 4]]);
    },
    async buildDiscoverPack(input) {
      harness.published.push(structuredClone(input));
      harness.current = detailFromMerged(input);
      return new Blob(["capture-cache-source"]);
    },
    async buildFittedPack(input) {
      packInputs.push(input);
      fittedArchive = await browserFittedPack(input);
      return fittedArchive;
    },
  });
  harness.onInstall = (archive) => {
    if (archive === fittedArchive) harness.exported = archive;
  };
  const extract = () => fitting.request({
    request: {
      service: "profiles",
      method: "extract",
      args: [{ concept: "calm", namespace: "local", kind: "abstract" }, "default"],
    },
    loadRequest: loadRequest(),
    runtime: harness.runtime,
    onProgress() {},
    signal: new AbortController().signal,
  });
  await extract();
  assert.equal(packInputs.length, 1);
  assert.equal(packInputs[0].identity.captureVersion, 4);
  await extract();
  assert.equal(packInputs.length, 1, "a current version-4 fit is reused");

  // The same fit as the browser recorded it before version 4.
  const statements = harness.current.nodes[0].statements.length;
  const json = (value) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  const legacyCapture = (rows) => json({
    captureRenderSha256: json({
      schemaVersion: 1,
      groupOffsets: [0, statements],
      rows: rows.map((inputIds) => ({ inputIds, position: 1 })),
    }),
    captureVersion: 3,
    contextBindingSha256: "b".repeat(64),
    runtimeIdentitySha256: "a".repeat(64),
  });
  const rows = Array.from({ length: statements }, (_row, index) => [1, index + 2]);
  const install = async (identity) => {
    harness.exported = await browserFittedPack({
      ...packInputs[0],
      identity: { ...packInputs[0].identity, ...identity },
    });
  };
  await install({ captureVersion: 3, captureSha256: legacyCapture(rows), captureRenderSha256: null });
  await extract();
  assert.equal(packInputs.length, 1, "a version-3 fit of the same rows stays current");
  await install({ captureVersion: 3, captureSha256: legacyCapture(rows.map(([bos, id]) => [bos, id + 1])) });
  await extract();
  assert.equal(packInputs.length, 2, "a version-3 fit of other rows refits");
  assert.equal(packInputs[1].identity.captureVersion, 4);
  await install({ captureVersion: 2 });
  await extract();
  assert.equal(packInputs.length, 3, "an unknown capture version refits");
  await extract();
  assert.equal(packInputs.length, 3);
  // The loaded model now renders the corpus to other ids (a tokenizer or template the model
  // identity does not name): the recorded capture no longer matches.
  const prepare = harness.runtime.prepareCaptureRows;
  harness.runtime.prepareCaptureRows = async (captureRows) =>
    (await prepare(captureRows)).map((row) => ({ ...row, inputIds: [7, ...row.inputIds.slice(1)] }));
  await extract();
  assert.equal(packInputs.length, 4, "a fit of rows the model no longer renders refits");
  harness.runtime.prepareCaptureRows = prepare;
}

function authoringHarness() {
  const harness = {
    current: null,
    exported: null,
    published: [],
    generationPlans: [],
    onInstall: null,
  };
  harness.artifacts = {
    async request(request) {
      if (request.service !== "manifolds") {
        throw new Error(`unexpected artifact request ${request.service}.${request.method}`);
      }
      if (request.method === "list") {
        return { manifolds: harness.current ? [harness.current] : [] };
      }
      if (request.method === "get") {
        assert.ok(harness.current);
        return harness.current;
      }
      if (request.method === "drowseArchiveInstall") {
        harness.onInstall?.(request.args[0]);
        return { installed: true };
      }
      if (request.method === "drowseArchiveExport") {
        assert.ok(harness.exported);
        return harness.exported;
      }
      throw new Error(`unexpected artifact request ${request.service}.${request.method}`);
    },
  };
  harness.runtime = {
    async streamGeneration(plan) {
      harness.generationPlans.push(plan);
      return {
        text: ` response ${harness.generationPlans.length} `,
        thinkingText: null,
        tokens: 1,
        finishReason: "stop",
        usage: { promptTokens: 1, completionTokens: 1, totalTokens: 2 },
        meanLogprob: null,
        meanSurprise: null,
        prefillTokensPerSecond: null,
        decodeTokensPerSecond: null,
      };
    },
    async prepareCaptureRows(rows) {
      return rows.map((_row, index) => ({ inputIds: [1, index + 2], position: 1 }));
    },
    async capturePreparedRow() {
      throw new Error("fake coordinator owns capture");
    },
  };
  return harness;
}

function detailFromMerged(input) {
  return {
    namespace: input.namespace,
    name: input.name,
    description: input.description,
    source: "local",
    tags: [],
    template_ref: null,
    fit_mode: input.fitMode,
    is_discover: true,
    domain: {},
    domain_label: `discover-${input.fitMode}`,
    intrinsic_dim: 0,
    min_nodes: null,
    node_count: input.nodes.length,
    node_labels: input.nodes.map((node) => node.label),
    node_coords: [],
    node_roles: input.nodes.map((node) => node.role),
    node_kinds: input.nodes.map((node) => node.kind),
    hyperparams: structuredClone(input.hyperparams),
    fitted_models: [],
    tensor_variants: {},
    fitted_for_session: false,
    stale: false,
    resolved_fit_mode: null,
    nodes: input.nodes.map((node) => ({
      label: node.label,
      coords: null,
      statements: [...node.statements],
      role: node.role,
    })),
  };
}
