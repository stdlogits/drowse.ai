// The melatonin backend over a scripted runtime: load builds the loom session from the runtime's
// capabilities and the core pack compiler, a submit generates through the host loop with the
// expression compiled on drowse-core and its unit gates bound once per program, the stop flag
// cancels, and the members melatonin does not serve yet refuse in their own words.
import assert from "node:assert/strict";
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

// Token 0 is "a", 1 is "b", 2 is EOS.
const TEXT = ["a", "b", ""];
const EOS = 2;

class ScriptedRuntime {
  constructor({ answer = [0, 1, EOS], gate = null } = {}) {
    this.answer = answer;
    this.vocabSize = TEXT.length;
    this.maxSequence = 64;
    this.prefillChunkSize = 4;
    this.stopTokenIds = new Set([EOS]);
    this.specialTokenIds = [EOS];
    this.baseModel = false;
    this.forwards = [];
    this.prepared = [];
    this.boundGates = [];
    this.freed = false;
    this.gate = gate;
    this.onForward = null;
  }
  renderPrompt(plan) {
    const text = plan.input.kind === "raw" ? plan.input.prompt : plan.input.messages.map((m) => m.content).join("");
    return { ids: [...text].map(() => 0), thinking: false };
  }
  stopStrings(_plan, stop) { return [...stop]; }
  decode(ids) { return ids.map((id) => TEXT[id]).join(""); }
  tokenize(text) { return [...text].map(() => 0); }
  resetSession() { this.decodeStep = 0; }
  async forward(ids, hooks, logits) {
    this.forwards.push({ ids: [...ids], logits, hooks });
    await this.onForward?.(this.forwards.length);
    if (logits === "none") return { logits: null, reads: {} };
    const out = new Float32Array(TEXT.length).fill(-8);
    out[this.answer[Math.min(this.decodeStep, this.answer.length - 1)]] = 8;
    this.decodeStep += 1;
    return { logits: out, reads: {} };
  }
  async prepareSteering(compiled) {
    if (compiled.program === null) return null;
    this.prepared.push(compiled);
    return { hooks: { compiled }, hasGates: false, reset() {}, begin() { return new Uint8Array(); }, async score() { return new Map(); }, free() {} };
  }
  capabilities(baseModel) {
    return {
      positionSpans: true, topK: true, forcedReplay: true, replayScoring: true, tokenizer: true,
      namedRoles: false, userSeatGeneration: false, sceneStitching: false, baseModel,
      defaultUserRole: null, defaultAssistantRole: null,
    };
  }
  thinkingProfile() { return null; }
  async unitGates(specs) {
    this.boundGates.push([...specs.keys()]);
    return new Map([...specs.keys()].map((name) => [name, { value: () => 0 }]));
  }
  async prepareCaptureRows(rows) {
    return rows.map((row) => ({ inputIds: [0, 1, 2], position: row.messages.length }));
  }

  async capturePreparedRow(row) {
    return { layerCount: 1, positionCount: 1, hiddenSize: 2, positions: [row.position], values: new Float32Array([row.position, 0]) };
  }

  free() { this.freed = true; }
}

/** A compiler whose programs are drowse-core's, on a 2-layer, 4-wide toy model. */
function scriptedCompiler(core) {
  const compiled = [];
  const means = { 0: new Float32Array(4), 1: new Float32Array(4) };
  const factors = new core.WhitenerFactors();
  const eye = new Float64Array(16);
  for (let i = 0; i < 4; i += 1) eye[i * 4 + i] = 1;
  for (const layer of [0, 1]) factors.addLayer(layer, means[layer], eye, new Float64Array(4).fill(1), 1e-3);
  const whitener = factors.finish();
  const cache = new Map();
  const prepared = [];
  return {
    compiled,
    prepared,
    async prepareJlensSelectors(expression) { prepared.push(["jlens", expression]); },
    async prepareUnitSelectors(expression) { prepared.push(["units", expression]); },
    async prepareJlensWords(words) { prepared.push(["jlensWords", words]); },
    async prepareUnitProbe(selector) { prepared.push(["unitProbe", selector]); },
    compileMelatonin(expression) {
      compiled.push(expression);
      if (cache.has(expression)) return cache.get(expression);
      const composer = new core.Composer(2, means, whitener);
      composer.addVector("x", { 0: Float32Array.from([1, 0, 0, 0]) }, 0.5, {});
      const steering = {
        program: composer.finish(),
        unitGates: new Map([["neuron/L1n0", { unit: { kind: "neuron", layer: 1, index: 0 }, scale: [1, 1] }]]),
        residualGates: new Map(),
        activeRole: null,
        steeringExpression: expression.replace(/\s+/gu, " ").trim(),
        steeringParts: [],
        steeringTerms: [],
        steeringDepth: 2,
      };
      cache.set(expression, steering);
      return steering;
    },
    steeringDelta: (parent, child) => `${parent ?? "none"}->${child ?? "none"}`,
    steeringManifolds: () => [],
    // No attached probes: a generation measures nothing.
    listProbes: () => [],
    unitProbeTaps: () => new Map(),
    geometryReadPorts: () => new Map(),
    geometryLiveEnabled: () => false,
    layerCount: () => 2,
    instrumentDescriptor: () => ({ jlens: null, sae: null }),
    setProbeGates() {},
  };
}

function loadRequest(overrides = {}) {
  return {
    model: { id: "fixture-model", displayName: "Fixture", description: "fixture", sourceUrl: "https://example.test/model", license: "Apache-2.0", languages: ["en"], variants: [] },
    variant: { id: "fixture-f16", thinkingProfile: null, runtimeIdentity: { model: { weightFormat: "safetensors-f16" } } },
    requiredCorePack: { id: "fixture-core" },
    contextTokens: 64,
    adapter: {},
    artifacts: [],
    optionalPacks: [],
    activationSpool: {},
    signal: new AbortController().signal,
    onDeviceLost() {},
    ...overrides,
  };
}

const service = (name, method, args = []) => ({ service: name, method, args });

try {
  const { MelatoninBackend } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/melatoninBackend.ts");
  const { loadDrowseCore } = await server.ssrLoadModule("/src/hosted/runtime/drowseCore.ts");
  const core = await loadDrowseCore();

  const runtime = new ScriptedRuntime();
  const compiler = scriptedCompiler(core);
  const progress = [];
  const backend = new MelatoninBackend({
    drowseVersion: "0.0.0-test",
    compilerFor: async () => compiler,
    loadRuntime: async () => runtime,
    now: () => 1_000,
  });
  const request = loadRequest({ onProgress: (event) => progress.push(event.data.phase) });
  assert.deepEqual(await backend.load(request), { prefillTokensPerSecond: null, decodeTokensPerSecond: null });
  assert.deepEqual(progress, ["runtime_loading", "runtime_ready", "core_pack_preparing", "core_pack_ready"]);

  const session = await backend.request(service("sessions", "get", ["default"]), () => {}, new AbortController().signal);
  assert.equal(session.model_id, "fixture-model");
  assert.equal(session.supports_thinking, false);
  assert.equal(session.is_base_model, false);
  assert.equal(session.role_substitution_supported, false);

  // A steered submit: compiled once, gates bound once, the program reaches the host loop.
  const events = [];
  const performance = await backend.generate(
    { type: "submit", text: "hi", authored_role: "user", generated_role: "assistant", steering: "0.5  x", sampling: { temperature: 0, max_tokens: 8 } },
    (event) => events.push(event),
  );
  assert.ok(performance.decodeTokensPerSecond === null || performance.decodeTokensPerSecond > 0);
  assert.deepEqual(events.filter((event) => event.type === "token").map((event) => event.data?.text ?? event.text), ["a", "b"]);
  assert.equal(events.at(-1).type, "done");
  assert.ok(compiler.compiled.includes("0.5  x"));
  // The device reads a compile needs come first: jlens/ directions and neuron/ writes.
  assert.deepEqual(compiler.prepared.slice(0, 2), [["jlens", "0.5  x"], ["units", "0.5  x"]]);
  assert.deepEqual(runtime.boundGates, [["neuron/L1n0"]]);
  assert.equal(runtime.prepared.length, 1);
  assert.equal(runtime.prepared[0].steeringExpression, "0.5 x");
  assert.ok(runtime.prepared[0].gates.units.has("neuron/L1n0"));
  const tree = await backend.request(service("tree", "get"), () => {}, new AbortController().signal);
  assert.equal(tree.nodes.at(-1).text, "ab");
  assert.equal(tree.nodes.at(-1).recipe.steering, "0.5 x");

  // The same expression again binds nothing new (the compiler answers the same program).
  await backend.generate(
    { type: "submit", text: "again", authored_role: "user", generated_role: "assistant", steering: "0.5  x", sampling: { temperature: 0, max_tokens: 8 } },
    () => {},
  );
  assert.deepEqual(runtime.boundGates, [["neuron/L1n0"]]);

  // An unsteered submit prepares nothing.
  const preparedBefore = runtime.prepared.length;
  await backend.generate(
    { type: "submit", text: "plain", authored_role: "user", generated_role: "assistant", sampling: { temperature: 0, max_tokens: 8 } },
    () => {},
  );
  assert.equal(runtime.prepared.length, preparedBefore);

  // A user stop mid-decode cancels the generation.
  const stopping = new ScriptedRuntime({ answer: [0, 0, 0, 0, 0, 0, 0, 0] });
  const stopBackend = new MelatoninBackend({ drowseVersion: "0.0.0-test", compilerFor: async () => compiler, loadRuntime: async () => stopping });
  await stopBackend.load(loadRequest());
  stopping.onForward = async (count) => { if (count === 3) await stopBackend.stop("user"); };
  const stopEvents = [];
  await stopBackend.generate(
    { type: "submit", text: "go", authored_role: "user", generated_role: "assistant", sampling: { temperature: 0, max_tokens: 8 } },
    (event) => stopEvents.push(event),
  ).catch(() => undefined);
  assert.ok(stopping.forwards.length < 8, "the stop ends the decode");

  // What melatonin does not serve yet refuses; a runtime with no model to read serves no unit
  // sites.
  await assert.rejects(
    backend.request(service("manifolds", "fit", []), () => {}, new AbortController().signal),
    (error) => error.code === "FITTING_UNAVAILABLE" && error.status === 422,
  );
  assert.equal(backend.blockSites().capabilities(), null);
  await assert.rejects(
    backend.blockSites().residentHeadGrams({}),
    (error) => error.status === 422 && /does not serve unit sites/u.test(error.message),
  );

  // Unloading frees the runtime; the session is gone.
  // Fitting runs through authoringRequest with the loaded runtime as its port.
  {
    const fitRuntime = new ScriptedRuntime();
    const seen = [];
    const fitting = new MelatoninBackend({
      drowseVersion: "0.0.0-test",
      compilerFor: async () => compiler,
      loadRuntime: async () => fitRuntime,
      async authoringRequest(context) {
        const [prepared] = await context.runtime.prepareCaptureRows([
          { system: "Answer in one short paragraph.", messages: [{ role: "user", content: "hi" }, { role: "assistant", content: "ok" }] },
        ]);
        const capture = await context.runtime.capturePreparedRow(prepared);
        const steering = await context.compileSteering("0.5 a@when:neuron/L1n0>0.1");
        seen.push({ capture: [...capture.values], ids: await context.runtime.tokenizeText("ab"), gates: [...steering.gates.units.keys()] });
        return { fitted: context.request.method };
      },
      async refreshAfterAuthoring(context) {
        seen.push({ refreshed: context.request.method });
      },
    });
    await fitting.load(loadRequest());
    assert.deepEqual(await fitting.request(service("manifolds", "fit", []), () => {}, new AbortController().signal), { fitted: "fit" });
    assert.deepEqual(seen, [
      { capture: [2, 0], ids: fitRuntime.tokenize("ab"), gates: ["neuron/L1n0"] },
      { refreshed: "fit" },
    ]);
    await fitting.unload();
  }

  await backend.unload();
  assert.equal(runtime.freed, true);
  await assert.rejects(
    backend.request(service("sessions", "get", ["default"]), () => {}, new AbortController().signal),
    (error) => error.code === "MODEL_NOT_LOADED",
  );

  // A failing compiler load frees the runtime it loaded.
  const orphan = new ScriptedRuntime();
  const failing = new MelatoninBackend({
    drowseVersion: "0.0.0-test",
    compilerFor: async () => { throw Object.assign(new Error("no core pack"), { code: "CORE_PACK_MISSING" }); },
    loadRuntime: async () => orphan,
  });
  await assert.rejects(failing.load(loadRequest()), (error) => error.code === "CORE_PACK_MISSING");
  assert.equal(orphan.freed, true);

  // A manifold refresh replaces the session's compiler: the next steering compiles on the new one,
  // and the instruments built at load saw the model through the resolver.
  const first = scriptedCompiler(core);
  const second = scriptedCompiler(core);
  const resolvers = [];
  const refreshing = new MelatoninBackend({
    drowseVersion: "0.0.0-test",
    compilerFor: async () => first,
    loadRuntime: async () => new ScriptedRuntime(),
    instrumentsFor: (_request, compiler, resolver) => {
      resolvers.push({ compiler, resolver });
      return undefined;
    },
    refreshManifolds: async () => second,
  });
  await refreshing.load(loadRequest());
  assert.equal(resolvers.length, 1);
  assert.equal(resolvers[0].compiler, first);
  assert.equal(resolvers[0].resolver.vocabularySize(), TEXT.length);
  assert.deepEqual(await resolvers[0].resolver.tokenizeText("ab"), [0, 0]);
  await refreshing.refreshManifolds(new AbortController().signal);
  await refreshing.generate(
    { type: "submit", text: "hi", authored_role: "user", generated_role: "assistant", steering: "0.25 x", sampling: { temperature: 0, max_tokens: 4 } },
    () => {},
  );
  assert.deepEqual(first.compiled, []);
  assert.deepEqual(second.compiled, ["0.25 x"]);
  assert.equal(refreshing.steeringManifolds !== undefined, true);

  // The device: a lost device reaches the worker once (an earlier OOM marks it confirmed), an
  // uncaptured OOM alone is a confirmed OOM, and unloading stops listening.
  class ScriptedContext {
    constructor() { this.lost = new Set(); this.oom = new Set(); this.lastOomError = null; }
    onDeviceLost(cb) { this.lost.add(cb); return () => this.lost.delete(cb); }
    onOutOfMemory(cb) { this.oom.add(cb); return () => this.oom.delete(cb); }
  }
  const watched = async () => {
    const context = new ScriptedContext();
    const runtime = Object.assign(new ScriptedRuntime(), { context });
    const reports = [];
    const watching = new MelatoninBackend({ drowseVersion: "0.0.0-test", compilerFor: async () => compiler, loadRuntime: async () => runtime });
    await watching.load(loadRequest({ onDeviceLost: (failure) => reports.push(failure) }));
    return { context, reports, watching };
  };
  const lost = await watched();
  lost.context.lastOomError = "out of memory";
  for (const cb of lost.context.lost) cb({ reason: "unknown", message: "" });
  for (const cb of lost.context.lost) cb({ reason: "unknown", message: "again" });
  assert.deepEqual(lost.reports, [{ code: "WEBGPU_DEVICE_LOST", message: "The WebGPU device was lost (unknown)", confirmedOom: true }]);
  const oom = await watched();
  for (const cb of oom.context.oom) cb(new Error("allocation failed"));
  assert.deepEqual(oom.reports, [{ code: "WEBGPU_OUT_OF_MEMORY", message: "allocation failed", confirmedOom: true }]);
  const quiet = await watched();
  await quiet.watching.unload();
  assert.equal(quiet.context.lost.size + quiet.context.oom.size, 0);

  // The unit source: dimensions off the neutral statistics, a neuron push's write centred under
  // LayerNorm and times the MLP output norm's gain, slens/ refused without the S-lens pack (its
  // atoms are melatonin-units-slens.test.mjs's), no statistics refused.
  const { melatoninUnitSource } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/unitSource.ts");
  const { parseSteeringExpression } = await server.ssrLoadModule("/src/hosted/runtime/steeringExpression.ts");
  const unitModel = (modelType, sites) => ({
    info: { model_type: modelType, num_layers: 2 },
    normSites: () => sites,
    neuronWeights: async (layer, ids) => ({ dModel: 3, gate: null, up: new Float32Array(3), down: Float32Array.from([1, 2, 6].map((v) => v * (layer + 1) + ids[0])) }),
    normWeights: async () => ({ kind: "rms_norm", weight: Float32Array.from([2, 0.5, 1]), bias: null, eps: 1e-6 }),
  });
  const unitStats = {
    statistics: {
      documents: 4,
      neuronMean: new Float32Array(2 * 5).fill(0.25),
      neuronScale: new Float32Array(2 * 2 * 5).fill(1),
      headMean: new Float32Array(2 * 3 * 4),
      headScale: new Float32Array(2 * 3).fill(1),
    },
    absent: null,
  };
  const gemmaUnits = await melatoninUnitSource(unitModel("gemma3_text", ["blocks.1.mlp.post_norm"]), { statistics: async () => unitStats });
  assert.deepEqual(gemmaUnits.spec, { dFF: 5, nHeads: 3, headDim: 4 });
  assert.equal(gemmaUnits.refusal, null);
  await gemmaUnits.prepare(parseSteeringExpression("0.5 neuron/L1n4 + !neuron/L0n1", { manifolds: [] }));
  assert.deepEqual([...gemmaUnits.neuronWrite(1, 4)], [12, 4, 16]);
  assert.equal(gemmaUnits.neuronWrite(0, 1), null);
  const gptUnits = await melatoninUnitSource(unitModel("gpt2", []), { statistics: async () => unitStats });
  await gptUnits.prepare(parseSteeringExpression("1 neuron/L0n0", { manifolds: [] }));
  assert.deepEqual([...gptUnits.neuronWrite(0, 0)], [-2, -1, 3]);
  await assert.rejects(gemmaUnits.prepare(parseSteeringExpression("1 slens/sea", { manifolds: [] })), (error) => error.code === "UnsupportedBlockError");
  const noUnits = await melatoninUnitSource(unitModel("qwen3", []), { statistics: async () => ({ statistics: null, absent: "no unit statistics here" }) });
  assert.equal(noUnits.spec, null);
  assert.equal(noUnits.refusal, "no unit statistics here");

  console.log("melatonin backend: ok");
} finally {
  await server.close();
}
