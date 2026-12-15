// The block-sites device seam (modelBackend.ts) and node replay over it (units/nodeReplay.ts):
// the surfaces every backend exposes without block sites, the error drowse answers unit calls
// with on an undescribed model, capabilities and replay bounds, typed tensors, the replay buffer
// layouts of B1 §2.3, and replay segmenting and driving under a drowse-core program (the
// engine-neutral `ReplayProgram`) on the CPU reference backend.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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

try {
  const [backend, fake, replay, cpu, tiny, replayProgram, { loadDrowseCore }] = await Promise.all([
    server.ssrLoadModule("/src/hosted/runtime/modelBackend.ts"),
    server.ssrLoadModule("/src/hosted/runtime/fakeModelBackend.ts"),
    server.ssrLoadModule("/src/hosted/runtime/units/nodeReplay.ts"),
    server.ssrLoadModule("/src/hosted/runtime/units/cpuBackend.ts"),
    server.ssrLoadModule("/src/hosted/runtime/units/tinyModels.ts"),
    server.ssrLoadModule("/src/hosted/runtime/units/replayProgram.ts"),
    server.ssrLoadModule("/src/hosted/runtime/drowseCore.ts"),
  ]);
  const members = backend.BLOCK_SITES_BACKEND_MEMBERS;
  assert.equal(new Set(members).size, members.length);
  assert.ok(backend.BLOCK_SITES_UNIT_MEMBERS.every((member) => members.includes(member)));
  assert.equal(members.includes("bindStructuredProgram"), false);

  // ------------------------------------------------ surfaces with no block sites behind them ---
  const surfaceRejects = async (surface, check) => {
    assert.equal(surface.capabilities(), null);
    assert.deepEqual(Object.keys(surface).sort(), ["capabilities", ...members].sort());
    for (const member of members) {
      await assert.rejects(surface[member](), check, member);
    }
  };
  const fixture = new fake.DeterministicBrowserModelBackend();
  await surfaceRejects(fixture.blockSites(), (error) =>
    error instanceof backend.UnsupportedBlockError &&
    error.name === "UnsupportedBlockError" &&
    error.code === "UnsupportedBlockError" &&
    error.status === 422 &&
    error.message === fake.FIXTURE_UNIT_REFUSAL);
  await surfaceRejects(new backend.UnavailableBrowserModelBackend().blockSites(), (error) =>
    error.code === "BROWSER_BACKEND_UNAVAILABLE" && error.status === 503);

  // Native's message shape: `reason`, or `layer N: reason` (B2's recorded refusals).
  const refusal = new backend.UnsupportedBlockError(
    "block has no softmax self-attention ('self_attn')",
    { layer: 0 },
  );
  assert.equal(refusal.message, "layer 0: block has no softmax self-attention ('self_attn')");
  assert.equal(refusal.layer, 0);
  assert.equal(new backend.UnsupportedBlockError("no rotary embedding").layer, null);

  // -------------------------------------------------------------------- capabilities ---
  const spec = Object.freeze({
    dFF: 9728, nHeads: 32, nKvHeads: 8, headDim: 128, sandwich: false, normOffset: 0,
    activation: "silu", embedScale: 1, rmsEps: 1e-6, qkNorm: true, attnScaling: 128 ** -0.5,
    attnLogitSoftcap: null, finalLogitSoftcap: null, ropeTheta: 1e6, ropeLocalTheta: null,
    ropeGlobalScale: 1, ropeInGraph: false, slidingWindow: null, slidingPattern: null,
  });
  const limits = backend.STANDARD_BLOCK_SITES_LIMITS;
  assert.deepEqual(limits, { maxActivityTraces: 32, maxActivitySpans: 4, maxPatternLayers: 16, maxLensReadTopK: 256 });
  const capabilities = {
    limits, layerCount: 36, hiddenSize: 2560, vocabSize: 151936, contextTokens: 4096,
    prefillChunkSize: 2048, blockSpec: spec, unitRefusal: null,
  };
  assert.equal(backend.validateBlockSitesCapabilities(capabilities), capabilities);
  backend.validateBlockSitesCapabilities({
    ...capabilities, blockSpec: null,
    unitRefusal: "layer 0: linear-attention layer ('linear_attn') in a hybrid stack",
  });
  assert.throws(() => backend.validateBlockSitesCapabilities({ ...capabilities, unitRefusal: "x" }), /reverse/);
  assert.throws(
    () => backend.validateBlockSitesCapabilities({ ...capabilities, blockSpec: null, unitRefusal: "" }),
    /name the reason/,
  );
  assert.throws(() => backend.validateBlockSitesCapabilities({ ...capabilities, vocabSize: 0 }), /vocabSize/);
  assert.throws(
    () => backend.validateBlockSitesCapabilities({ ...capabilities, limits: { ...limits, maxPatternLayers: 0 } }),
    /maxPatternLayers/,
  );

  // -------------------------------------------------------------- replay bounds (§3.4) ---
  const scalesHandle = { kind: "unit_scales", id: "s", bytes: 0, shape: [36, 19488] };
  const request = (change = {}) => ({ program: null, anatomyPosition: null, activity: null, patternLayers: null, ...change });
  const activity = (change = {}) => ({
    spans: [{ firstRow: 0, rows: 3, firstPosition: -1 }, { firstRow: 3, rows: 5, firstPosition: 30 }],
    rowCount: 8, scales: scalesHandle, traces: [{ kind: "neuron", layer: 8, index: 344 }], populationRow: 2, ...change,
  });
  backend.validateReplayRequest(capabilities, request({ anatomyPosition: 41, activity: activity(), patternLayers: [6, 10, 35] }));
  backend.validateReplayRequest(capabilities, request());
  for (const [bad, message] of [
    [request({ patternLayers: [1] }), /needs the anatomy position/],
    [request({ anatomyPosition: 1, patternLayers: Array.from({ length: 17 }, (_, i) => i) }), /1 to 16 layers/],
    [request({ anatomyPosition: 1, patternLayers: [2, 2] }), /distinct layers/],
    [request({ anatomyPosition: 1, patternLayers: [36] }), /distinct layers/],
    [request({ anatomyPosition: 4096 }), /anatomy position/],
    [request({ anatomyPosition: 5, tokenCount: 5 }), /anatomy position/],
    [request({ tokenCount: 4097 }), /1 to 4096 positions/],
    [request({ activity: activity({ spans: [] }) }), /1 to 4 spans/],
    [request({ activity: activity({ traces: Array.from({ length: 33 }, (_, index) => ({ kind: "neuron", layer: 0, index })) }) }), /at most 32 units/],
    [request({ activity: activity({ populationRow: 8 }) }), /population row/],
  ]) {
    assert.throws(() => backend.validateReplayRequest(capabilities, bad), message);
  }

  // ------------------------------------------------------------------------ tensors ---
  const rows = backend.f32Tensor(new Float32Array(6), [2, 3]);
  assert.deepEqual(rows.shape, [2, 3]);
  assert.ok(Object.isFrozen(rows) && Object.isFrozen(rows.shape));
  assert.throws(() => backend.f32Tensor(new Float32Array(5), [2, 3]), /needs 6 values/);
  assert.equal(backend.requireTensorShape(rows, "f32", [2, null], "rows"), rows);
  assert.throws(() => backend.requireTensorShape(rows, "f32", [3, null], "rows"), /rows must be f32 \[3, \*\]/);
  assert.throws(() => backend.requireTensorShape(rows, "i32", [2, 3], "rows"), /must be i32/);
  assert.equal(backend.i32Tensor(new Int32Array(4), [4]).dtype, "i32");
  assert.equal(backend.u32Tensor(new Uint32Array(1), [1]).dtype, "u32");
  assert.equal(backend.f16Tensor(new Uint16Array(2), [1, 2]).dtype, "f16");

  // ----------------------------------------------------------- replay layouts (§2.3) ---
  const anatomy = backend.anatomyTapLayout(2560, spec);
  assert.deepEqual(anatomy, {
    stride: 29184, blockIn: 0, mid: 2560, outPre: 5120, out: 7680, attnO: 10240, mlpO: 12800,
    act: 15360, z: 25088,
  });
  assert.equal(anatomy.z + spec.nHeads * spec.headDim, anatomy.stride);
  const tinySpec = { ...spec, dFF: 3, nHeads: 2, nKvHeads: 1, headDim: 2 };
  assert.deepEqual(backend.activityStateLayout(tinySpec), {
    stride: 15, neuronValue: 0, neuronRow: 3, neuronRank: 6, headValue: 9, headRow: 11, headRank: 13,
  });
  const initialLayer = [0, 0, 0, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1];
  assert.deepEqual(
    Array.from(backend.initialActivityState(2, tinySpec)),
    [...initialLayer, ...initialLayer],
  );
  assert.deepEqual(backend.unitScalesLayout(tinySpec), { stride: 8, positive: 0, negative: 3, head: 6 });
  assert.equal(backend.UNIT_POSITIONS_FROM, 1);

  // ------------------------------------- replay segments under a drowse-core program ---
  // A drowse-core `Program` is a `ReplayProgram` as it stands: segments split where any
  // control's frame changes, a gated program steps one decode position per forward, and a
  // thinking-phase window refuses on a thinking model (native `replay_segments`).
  const core = await loadDrowseCore();
  const both = { prompt: true, generated: true, thinking: true, response: true, first_n: null, after_n: null, gate: null };
  const compose = (terms) => {
    const factors = new core.WhitenerFactors();
    const identity = Float64Array.from({ length: 16 }, (_, index) => (index % 5 === 0 ? 1 : 0));
    for (const layer of [0, 1]) factors.addLayer(layer, [0, 0, 0, 0], identity, [1, 1, 1, 1], 1e-3);
    const composer = new core.Composer(2, { 0: [0, 0, 0, 0], 1: [0, 0, 0, 0] }, factors.finish());
    terms.forEach((control, index) => {
      const direction = [0, 0, 0, 0];
      direction[index % 4] = 1;
      composer.addVector(`t${index}`, { 0: direction, 1: direction }, 0.5, { control });
    });
    return composer.finish();
  };
  const plain = compose([both]);
  assert.deepEqual(replay.replaySegments(plain, 3, 7), [
    { start: 0, stop: 7, prefill: false, endsPrompt: false, genStep: 0, gated: false, inSpan: true },
  ]);
  assert.deepEqual(replay.replaySegments(null, 3, 7), replay.replaySegments(plain, 3, 7));

  const windowed = compose([both, { ...both, prompt: false, first_n: 2 }]);
  assert.deepEqual(
    replay.replaySegments(windowed, 3, 7).map(({ start, stop, prefill, endsPrompt, genStep, gated }) => [start, stop, prefill, endsPrompt, genStep, gated]),
    [[0, 3, true, true, 0, false], [3, 4, false, false, 1, false], [4, 7, false, false, 2, false]],
    "the first_n:2 window fires on generated tokens 0 and 1: the prefill's last row, which ends the prompt, and the forward at position 3",
  );
  assert.deepEqual(Array.from(windowed.frame(true, false, 0, null, true, 3)), [1, 2]);
  // Outside the node's steering positions nothing fires: the split marks those pieces, and only
  // the prefill's last piece ends the prompt.
  assert.deepEqual(
    replay.replaySegments(windowed, 3, 7, false, [[1, 5]]).map(({ start, stop, endsPrompt, genStep, inSpan }) => [start, stop, endsPrompt, genStep, inSpan]),
    [[0, 1, false, 0, false], [1, 3, true, 0, true], [3, 4, false, 1, true], [4, 5, false, 2, true], [5, 7, false, 3, false]],
  );

  const gated = compose([both, { ...both, gate: { probe: "neuron/L1n0", op: ">=", threshold: 0.5 } }]);
  assert.deepEqual(
    replay.replaySegments(gated, 3, 6).map(({ start, stop, prefill, genStep, gated: stepped }) => [start, stop, prefill, genStep, stepped]),
    [[0, 3, true, 0, true], [3, 4, false, 1, true], [4, 5, false, 2, true], [5, 6, false, 3, true]],
  );
  const thinkingOnly = compose([both, { ...both, prompt: false, response: false }]);
  for (const length of [6, 3]) {
    // Raw token 0 too: the prompt's last position fires a phase window in the phase the prompt
    // ended in, which the node does not record.
    assert.throws(
      () => replay.replaySegments(thinkingOnly, 3, length, true),
      (error) => error.code === "SteeringCompositionError" && error.status === 422 && /thinking-phase terms/.test(error.message),
    );
  }
  assert.equal(replay.replaySegments(thinkingOnly, 3, 6, false).length, 2, "a model that cannot think never enters the phase");

  // ------------------------------------------------- driving a replay on the CPU reference ---
  const file = JSON.parse(readFileSync(new URL("../src/hosted/runtime/fixtures/units-tiny-models-v1.json", import.meta.url), "utf8"));
  const model = tiny.tinyModelWeights(file, "gemma3");
  const cpuBackend = cpu.cpuBlockSitesBackend(model, { contextTokens: 16 });
  assert.deepEqual(cpuBackend.capabilities().limits, limits);
  const fed = [];
  const recording = {
    ...cpuBackend,
    async openReplay(replayRequest, signal) {
      const opened = await cpuBackend.openReplay(replayRequest, signal);
      return {
        ...opened,
        forward: (segment) => {
          fed.push([segment.tokenIds.length, [...segment.frame]]);
          return opened.forward(segment);
        },
      };
    },
  };
  const forward = { ids: Int32Array.from([1, 5, 6, 7, 8, 9, 10]), promptLength: 3, rawIds: Int32Array.from([7, 8, 9, 10]), spans: [] };
  const anatomyRequest = { anatomyPosition: 6, activity: null, patternLayers: null };
  const steered = await replay.driveReplay(recording, { ...anatomyRequest, program: windowed }, forward);
  assert.deepEqual(fed, [[3, [1, 2]], [1, [1, 1]], [3, [1, 0]]],
    "the prefill fires the always-on control on every row and the generated-only window on its last row (generated token 0), the first decode step both");
  const unsteered = await replay.driveReplay(cpuBackend, { ...anatomyRequest, program: null }, forward);
  assert.deepEqual(Array.from(steered.anatomyTaps.data), Array.from(unsteered.anatomyTaps.data),
    "the CPU reference reads; it does not steer");
  fed.length = 0;
  await replay.driveReplay(recording, { ...anatomyRequest, program: windowed }, { ...forward, positionSpans: [[4, 6]] });
  assert.deepEqual(fed.map(([, frame]) => frame), [[0, 0], [0, 0], [1, 0], [0, 0]], "outside the steering positions nothing fires");
  // A gated replay needs the engine to score its gates; the reference scores none, so it refuses
  // in native's words rather than leaving the gate shut.
  await assert.rejects(
    replay.driveReplay(cpuBackend, { ...anatomyRequest, program: gated }, forward),
    (error) => error.code === "SteeringCompositionError" && error.status === 422 && /neuron\/L1n0/.test(error.message),
  );
  // A frame that does not match the program is the engine's to refuse.
  const opened = await cpuBackend.openReplay({ ...anatomyRequest, anatomyPosition: null, program: windowed, tokenCount: 2 });
  await assert.rejects(opened.forward({ tokenIds: Int32Array.from([1, 2]), frame: new Uint8Array(1) }), /one byte per control/);
  await opened.cancel();
  assert.deepEqual(replayProgram.EMPTY_REPLAY_PROGRAM.controls, []);
  assert.equal(replayProgram.EMPTY_REPLAY_PROGRAM.frame(true, false, 0, null).length, 0);

  const residual = cpu.cpuBlockSitesBackend(model, { contextTokens: 16, unitRefusal: "layer 0: no unit sites here" });
  assert.equal(residual.capabilities().blockSpec, null);
  await assert.rejects(residual.openReplay(request()), (error) => error.status === 422 && error.message === "layer 0: no unit sites here");

  console.log("block-sites backend seam: surfaces, errors, bounds, tensors, layouts and replay driving pass");
} finally {
  await server.close();
}
