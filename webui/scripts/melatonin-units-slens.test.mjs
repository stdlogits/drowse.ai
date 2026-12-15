// The units family on melatonin over scripted taps: the host `read_units` actions, unit readings
// (fp32 value, raw meta, live vs aggregate), and the units family's live switch without a units
// service.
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

const read = (values) => ({ data: Float32Array.from(values), shape: [1, values.length] });

try {
  const { ForwardRows, GenerationMeasurements } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/instrumentReads.ts");
  const units = await server.ssrLoadModule("/src/hosted/runtime/melatonin/unitReads.ts");
  const { loadDrowseCore } = await server.ssrLoadModule("/src/hosted/runtime/drowseCore.ts");
  const core = await loadDrowseCore();

  // Units: one host tap per unit, shaped as drowse-core's gate tap (before the forward's writes,
  // a head's attn.z slice, a normed mixer's attn.proj row once per layer).
  {
    const sites = {
      dModel: 3,
      layers: [
        { headDim: 2, attnProj: false, mlpProj: false },
        { headDim: 2, attnProj: true, mlpProj: false },
      ],
      residualProbes: {},
    };
    const neuron = { kind: "neuron", layer: 0, index: 4 };
    const head = { kind: "head", layer: 1, index: 1 };
    const actions = units.unitTapActions([neuron, head, { ...head }, { kind: "head", layer: 1, index: 0 }], sites);
    assert.deepEqual(actions, [
      { op: "read_units", site: "blocks.0.mlp.act", tag: "instr.unit.neuron/L0n4", indices: [4], unit_width: 1, positions: { kind: "last" }, before_writes: true },
      { op: "read_units", site: "blocks.1.attn.z", tag: "instr.unit.head/L1h1", indices: [1], unit_width: 2, positions: { kind: "last" }, before_writes: true },
      { op: "read", site: "blocks.1.attn.proj", tag: "instr.unit.attn_proj.1", positions: { kind: "last" } },
      { op: "read_units", site: "blocks.1.attn.z", tag: "instr.unit.head/L1h0", indices: [0], unit_width: 2, positions: { kind: "last" }, before_writes: true },
    ]);
    assert.throws(
      () => units.unitTapActions([head], { ...sites, layers: [sites.layers[0], { headDim: 0, attnProj: false }] }),
      (error) => error.code === "UnitsUnavailableError",
    );

    // The value divides in fp32 by the pole the sign picks; the raw meta is the fp32 tap to 6
    // decimals under the kind's key.
    const neuronScale = { source: "neutral", detail: "d", top: [1, 1], value: [0.3, 0.7] };
    assert.equal(units.tapValue(neuronScale, 0.5), Math.fround(Math.fround(0.5) / Math.fround(0.3)));
    assert.equal(units.tapValue(neuronScale, -0.5), Math.fround(Math.fround(-0.5) / Math.fround(0.7)));
    const reading = units.unitReading({ unit: neuron, scale: neuronScale }, 0.123456789, 4);
    assert.deepEqual(reading, {
      value: 0.411523,
      unit: "activation_over_scale",
      per_layer: { 0: 0.411523 },
      depth: { center: [0], spread: [0], basis: "single_layer" },
      meta: { unit: "neuron/L0n4", activation: 0.123457, scale: "neutral" },
    });
    const headReading = units.unitReading({ unit: head, scale: { source: "neutral", detail: "d", top: 1, value: 2 } }, 3, 4);
    assert.deepEqual(headReading.meta, { unit: "head/L1h1", write_norm: 3, scale: "neutral" });
    assert.deepEqual(headReading.depth.center, [0.333333]);

    // The raw firing through drowse-core's UnitGate at scale 1: a neuron's activation; a head's
    // sqrt(zᵀGz) over the mixer norm's RMS of the attn.proj row.
    const specs = units.rawUnitGateSpecs(new Map([
      ["n", { unit: neuron, scale: neuronScale }],
      ["h", { unit: head, scale: { source: "neutral", detail: "d", top: 1, value: 2 } }],
      ["h-again", { unit: head, scale: { source: "neutral", detail: "d", top: 1, value: 2 } }],
    ]));
    assert.deepEqual([...specs.keys()], ["neuron/L0n4", "head/L1h1"]);
    assert.deepEqual(specs.get("head/L1h1").scale, [1]);
    const gram = [2, 0.5, 0.5, 1];
    const raw = new Map([
      ["neuron/L0n4", new core.UnitGate("neuron", [1, 1])],
      ["head/L1h1", new core.UnitGate("head", [1], gram, [3, 1e-6])],
    ]);
    const probes = new Map([
      ["n", { unit: neuron, scale: neuronScale }],
      ["h", { unit: head, scale: { source: "neutral", detail: "d", top: 1, value: 2 } }],
    ]);
    const forwardReads = {
      "instr.unit.neuron/L0n4": read([-0.25]),
      "instr.unit.head/L1h1": { data: Float32Array.from([9, 9, 0.5, -1]), shape: [2, 1, 2] },
      "instr.unit.attn_proj.1": read([1, 2, 2]),
    };
    const live = units.unitReads(probes, raw, { live: true, nLayers: 4, sites });
    assert.deepEqual(live.layers, []);
    assert.equal(live.actions.length, 3);
    const rows = ForwardRows.from(forwardReads, []);
    const measured = live.forward(rows, true);
    const z = [0.5, -1];
    const quad = z[0] * (z[0] * gram[0] + z[1] * gram[2]) + z[1] * (z[0] * gram[1] + z[1] * gram[3]);
    const norm = Math.sqrt(quad) / Math.sqrt((1 + 4 + 4) / 3 + 1e-6);
    assert.equal(measured.token.units.n.meta.activation, -0.25);
    assert.equal(measured.token.units.n.value, -0.357143);
    assert.equal(measured.token.units.h.meta.write_norm, Math.round(Math.fround(norm) * 1e6) / 1e6);
    assert.equal(measured.token.units.h.value, Number(Math.fround(Math.fround(norm) / 2).toPrecision(6)));
    assert.deepEqual(live.forward(rows, false), {});
    const off = units.unitReads(probes, raw, { live: false, nLayers: 4, sites });
    assert.deepEqual(off.forward(rows, true), { offer: { units: measured.token.units } });
    assert.equal(units.unitReads(new Map(), raw, { live: true, nLayers: 4, sites }), null);
    assert.throws(() => live.forward(ForwardRows.from({}, []), true), (error) => error.code === "MEASUREMENT_READBACK_MISSING");

    // Through the orchestrator: live, the token carries the readings and the aggregate keeps the
    // last content token's; off, only the aggregate does.
    for (const isLive of [true, false]) {
      const family = units.unitReads(probes, raw, { live: isLive, nLayers: 4, sites });
      const generation = new GenerationMeasurements([family], {
        bindings: { steering: "0.5 x" }, returnAggregate: true, specialTokenIds: [9],
      });
      assert.deepEqual(generation.actions, family.actions);
      const first = await generation.token(forwardReads, 0);
      generation.observe(3, first.aggregateSource);
      const second = await generation.token({ ...forwardReads, "instr.unit.neuron/L0n4": read([0.6]) }, 1);
      generation.observe(9, second.aggregateSource);
      assert.equal(first.measurements !== undefined, isLive);
      if (isLive) {
        assert.deepEqual(first.measurements.instruments.units.binding, { source: null, steering: "0.5 x" });
        assert.equal(first.measurements.scores.n, -0.357143);
      }
      const aggregate = await generation.finish();
      assert.equal(aggregate.scope, "aggregate");
      assert.equal(aggregate.instruments.units.readings.n.value, -0.357143);
    }
  }

  // Without a units service the units family is served while the compiler reads unit probes:
  // its block, its live switch (all or nothing) and the generation's flag.
  {
    const { BrowserInstrumentRuntime } = await server.ssrLoadModule("/src/hosted/runtime/browserInstrumentRuntime.ts");
    let readable = true;
    const compiler = {
      unitsReadable: () => readable,
      geometryLiveEnabled: () => true,
      instrumentDescriptor: () => ({ sae: null, jlens: null }),
      listProbes: () => [{ family: "units", name: "u" }],
      jlensSources: () => [],
    };
    const runtime = new BrowserInstrumentRuntime(compiler);
    const block = () => runtime.blocks().find((entry) => entry.family === "units");
    assert.deepEqual(block().live, { enabled: true });
    assert.deepEqual(block().probes, ["u"]);
    assert.equal(runtime.unitsLiveEnabled(), true);
    assert.deepEqual(runtime.request({ service: "instruments", method: "setLive", args: ["units", { enabled: false }] }, () => null), { enabled: false });
    assert.equal(runtime.unitsLiveEnabled(), false);
    assert.throws(
      () => runtime.request({ service: "instruments", method: "setLive", args: ["units", { enabled: true, layers: [1] }] }, () => null),
      (error) => error.code === "INVALID_INSTRUMENT_REQUEST",
    );
    readable = false;
    assert.equal(block(), undefined);
    assert.equal(runtime.unitsLiveEnabled(), false);
  }

  console.log("melatonin units: ok");
} finally {
  await server.close();
}
