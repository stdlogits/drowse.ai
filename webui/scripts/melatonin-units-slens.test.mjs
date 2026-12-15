// The units and `slens/` families on melatonin over scripted taps, rows and packs: the host
// `read_units` actions, unit readings (fp32 value, raw meta, live vs aggregate), the S read's
// footprint z, probe rows, gate values and atom directions against a direct reference, the
// `slens/` atoms and probe identity of the melatonin unit source, and the units family's live
// switch without a units service.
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

/** A deterministic pseudo-random stream in [-1, 1). */
function stream(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 31 - 1;
  };
}

const read = (values) => ({ data: Float32Array.from(values), shape: [1, values.length] });

try {
  const { ForwardRows, GenerationMeasurements } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/instrumentReads.ts");
  const units = await server.ssrLoadModule("/src/hosted/runtime/melatonin/unitReads.ts");
  const slens = await server.ssrLoadModule("/src/hosted/runtime/melatonin/slensReads.ts");
  const { melatoninUnitSource } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/unitSource.ts");
  const { parseSteeringExpression } = await server.ssrLoadModule("/src/hosted/runtime/steeringExpression.ts");
  const { centreDigest } = await server.ssrLoadModule("/src/hosted/runtime/units/probeDigest.ts");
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
        bindings: { steering: "0.5 x" }, returnAggregate: true, contentSkipIds: [9], decode: () => "x",
      });
      assert.deepEqual(generation.actions, family.actions);
      const first = await generation.token(forwardReads, 0, 3);
      generation.observe(first.aggregateSource, false);
      const second = await generation.token({ ...forwardReads, "instr.unit.neuron/L0n4": read([0.6]) }, 1, 9);
      generation.observe(second.aggregateSource, false);
      assert.equal(first.measurements !== undefined, isLive);
      if (isLive) {
        assert.deepEqual(first.measurements.instruments.units.binding, { source: null, steering: "0.5 x" });
        assert.equal(first.measurements.scores.n, -0.357143);
      }
      const aggregate = await generation.finish({ stopSequence: false });
      assert.equal(aggregate.scope, "aggregate");
      assert.equal(aggregate.instruments.units.readings.n.value, -0.357143);
    }
  }

  // The S read: footprint z per S:out layer against a direct reference, probe rows, the gate's
  // value from the weighted layers alone (bit-equal to the row's), atom directions K ẽ.
  const d = 4;
  const nLayers = 5;
  const sLayers = [0, 1, 2, 4];
  const next = stream(7);
  const matrices = new Map(sLayers.map((layer) => [layer, Float32Array.from({ length: d * d }, next)]));
  const outMeans = Float32Array.from({ length: nLayers * d }, () => next() / 4);
  const meanE = Float32Array.from({ length: d }, () => next() / 8);
  const factor = Float32Array.from({ length: d * d }, next);
  const sigmaE = new Float32Array(d * d);
  for (let i = 0; i < d; i += 1) {
    for (let j = 0; j < d; j += 1) {
      let s = 0;
      for (let k = 0; k < d; k += 1) s += factor[i * d + k] * factor[j * d + k];
      sigmaE[i * d + j] = s / d + (i === j ? 0.1 : 0);
    }
  }
  const vocab = 40;
  const embed = Float32Array.from({ length: vocab * d }, next);
  const mask = new Uint32Array(2);
  for (let v = 0; v < vocab; v += 1) if (v !== 13) mask[v >>> 5] |= 1 << (v & 31);
  const scale = 1.75;
  let embedReads = 0;
  const model = {
    info: { hidden_size: d, num_layers: nLayers, model_type: "toy" },
    embedRows: async (ids) => {
      embedReads += 1;
      return Float32Array.from([...ids].flatMap((id) => [...embed.subarray(id * d, (id + 1) * d)]));
    },
    normSites: () => [],
  };
  const sPack = {
    band: { lo: 0.15, hi: 0.35 },
    lens: (family) => family === "S"
      ? { source: "s-pack", identity: "s-identity", sites: ["out"], layers: () => sLayers, fetch: async (_site, layer) => matrices.get(layer) }
      : null,
    means: async () => ({ out: outMeans, mid: null }),
    embeddingStatistics: async () => ({ meanE, sigmaE, mask, embeddingScale: scale, source: "corpus", detail: "x", maskDigest: "abc123" }),
  };
  const centred = (v) => Array.from({ length: d }, (_, i) => embed[v * d + i] * scale - meanE[i]);
  const referenceZ = (h, layer, v) => {
    const c = Array.from({ length: d }, (_, i) => h[i] - outMeans[layer * d + i]);
    const K = matrices.get(layer);
    const u = Array.from({ length: d }, (_, j) => c.reduce((sum, ci, i) => sum + ci * K[i * d + j], 0));
    let variance = 0;
    for (let i = 0; i < d; i += 1) for (let j = 0; j < d; j += 1) variance += u[i] * sigmaE[i * d + j] * u[j];
    const e = centred(v);
    return u.reduce((sum, ui, i) => sum + ui * e[i], 0) / Math.sqrt(Math.max(variance, 1e-30));
  };
  const near = (actual, expected, what) =>
    assert.ok(Math.abs(actual - expected) <= 2e-5 * Math.max(1, Math.abs(expected)), `${what}: ${actual} vs ${expected}`);
  const hidden = new Map(Array.from({ length: nLayers }, (_, layer) => [layer, Float32Array.from({ length: d }, next)]));
  {
    const reader = new slens.SlensReader(slens.slensSource(sPack, model));
    assert.deepEqual(reader.layers, sLayers);
    // w_S over depths 0, .25, .5, 1 under the 0.15–0.35 band: 1, 0.5, 0, 0, normalized.
    assert.deepEqual(reader.weights, [2 / 3, 1 / 3, 0, 0].map(Math.fround));
    assert.deepEqual(reader.valueLayers, [0, 1]);
    const z = await reader.z((layer) => hidden.get(layer), sLayers, [3, 7]);
    sLayers.forEach((layer, l) => {
      near(z[l * 2], referenceZ(hidden.get(layer), layer, 3), `z ${layer} 3`);
      near(z[l * 2 + 1], referenceZ(hidden.get(layer), layer, 7), `z ${layer} 7`);
    });
    const [row3, row7] = await reader.probeRows((layer) => hidden.get(layer), [3, 7]);
    assert.equal(row3.length, 3 + sLayers.length);
    near(row3[0], (2 / 3) * referenceZ(hidden.get(0), 0, 3) + (1 / 3) * referenceZ(hidden.get(1), 1, 3), "value 3");
    assert.equal(row7[3 + 2], z[2 * 2 + 1]);
    assert.equal(await reader.value((layer) => hidden.get(layer), 3), row3[0]);
    assert.equal(await reader.value((layer) => hidden.get(layer), 7), row7[0]);
    assert.equal(embedReads, 2, "each probe token's embedding row is read once");

    const directions = await reader.directions(3);
    assert.deepEqual([...directions.keys()], sLayers);
    const e = centred(3);
    for (const layer of sLayers) {
      const K = matrices.get(layer);
      directions.get(layer).forEach((value, i) => near(value, e.reduce((sum, ej, j) => sum + K[i * d + j] * ej, 0), `direction ${layer}`));
    }
    assert.equal(await reader.kept(13), false);
    await assert.rejects(reader.requireKept("x", 13), (error) => error.code === "InvalidTokenIdError" && error.status === 400 && /mask: corpus/u.test(error.message));

    // The family: live, each kept token carries the readings; off, the aggregate reads them once
    // from its forward's rows.
    const rowsOf = () => ForwardRows.from(Object.fromEntries([...hidden].map(([layer, row]) => [`instr.resid_post.${layer}`, read(row)])), sLayers);
    const probes = new Map([["sea", 3], ["owl", 7]]);
    const liveFamily = slens.slensReads(probes, reader, { live: true });
    assert.deepEqual(liveFamily.layers, sLayers);
    const measured = await liveFamily.forward(rowsOf(), true);
    assert.deepEqual(measured.token.lensReadings.sea, slens.slensReading(row3, sLayers));
    assert.equal(measured.token.lensReadings.sea.unit, "mean_footprint_z");
    assert.deepEqual(Object.keys(measured.token.lensReadings.owl.per_layer), ["0", "1", "2", "4"]);
    assert.equal(measured.token.lensReadings.owl.depth.basis, "footprint_z");
    assert.deepEqual(await liveFamily.forward(rowsOf(), false), {});
    const offFamily = slens.slensReads(probes, reader, { live: false });
    assert.deepEqual(await offFamily.forward(rowsOf(), true), { deferred: true });
    assert.deepEqual(await offFamily.aggregate(rowsOf().detach()), measured.token);
    assert.equal(slens.slensReads(new Map(), reader, { live: true }), null);

    // The envelope names the S source for S readings.
    const generation = new GenerationMeasurements([offFamily], {
      bindings: { steering: null, lensSources: { R: "r-pack", S: "s-pack" } }, returnAggregate: true, contentSkipIds: [], decode: () => "x",
    });
    const token = await generation.token(Object.fromEntries([...hidden].map(([layer, row]) => [`instr.resid_post.${layer}`, read(row)])), 0, 1);
    assert.equal(token.measurements, undefined);
    generation.observe(token.aggregateSource, false);
    const aggregate = await generation.finish({ stopSequence: false });
    assert.deepEqual(aggregate.instruments.lens.binding, { sources: { S: "s-pack" }, steering: null });
    assert.equal(aggregate.scores.sea, measured.token.lensReadings.sea.value);

    // The gate reads the probe's exact value under its name and `name[0]`, nothing else.
    const port = slens.slensGatePort("sea", 3, reader);
    assert.deepEqual([...port.layers], [0, 1]);
    const gateHidden = { 0: hidden.get(0), 1: hidden.get(1) };
    assert.equal(await port.gateValue(gateHidden, "sea"), row3[0]);
    assert.equal(await port.gateValue(gateHidden, "sea[0]"), row3[0]);
    assert.equal(await port.gateValue(gateHidden, "sea[1]"), undefined);
    assert.equal(await port.gateValue(gateHidden, "owl"), undefined);

    assert.deepEqual(slens.slensProbes([
      { family: "lens", namespace: "slens", name: "a", token_id: 3 },
      { family: "lens", namespace: "jlens", name: "b", token_id: 4 },
      { family: "units", name: "c" },
    ]), new Map([["a", 3]]));
  }

  // The melatonin unit source's slens/ atoms: the token resolved, refused when masked, its
  // directions K ẽ, and the identity an attached probe's digest binds.
  {
    const unitStats = {
      statistics: {
        documents: 4,
        neuronMean: new Float32Array(nLayers * 2),
        neuronScale: new Float32Array(nLayers * 2 * 2).fill(1),
        headMean: new Float32Array(nLayers * 2),
        headScale: new Float32Array(nLayers).fill(1),
      },
      absent: null,
    };
    const resolveToken = async (word) => {
      if (word === "sea") return 3;
      if (word === "hidden") return 13;
      throw Object.assign(new Error(`'${word}' is not a single token`), { code: "MultiTokenWordError", status: 400 });
    };
    const source = await melatoninUnitSource(model, { statistics: async () => unitStats, ...sPack }, { modelId: "toy", resolveToken });
    assert.equal(source.slensAtom("sea"), null);
    assert.equal(source.slensIdentity([0]), null);
    await source.prepare(parseSteeringExpression("0.5 slens/sea", { manifolds: [] }));
    const atom = source.slensAtom("sea");
    assert.equal(atom.tokenId, 3);
    const reader = new slens.SlensReader(slens.slensSource(sPack, model));
    assert.deepEqual([...atom.directions], [...await reader.directions(3)]);
    assert.deepEqual(source.slensIdentity([0, 1]), { lens: "s-identity", centre: centreDigest(outMeans, d, [0, 1]), mask: "abc123" });
    await source.prepareProbe(" slens/sea ");
    await assert.rejects(source.prepareProbe("slens/hidden"), (error) => error.code === "InvalidTokenIdError");
    await assert.rejects(source.prepareProbe("slens/two words"), (error) => error.code === "MultiTokenWordError");
    const noS = await melatoninUnitSource(model, { statistics: async () => unitStats, ...sPack, lens: () => null }, { modelId: "toy", resolveToken });
    await assert.rejects(
      noS.prepare(parseSteeringExpression("1 slens/sea", { manifolds: [] })),
      (error) => error.code === "LensNotFittedError" && error.status === 404 && error.message === "no S-lens is installed for toy (install the model's S lens pack)",
    );
    const noPacks = await melatoninUnitSource(model, { statistics: async () => unitStats });
    await assert.rejects(noPacks.prepareProbe("slens/sea"), (error) => error.code === "UnsupportedBlockError");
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

  console.log("melatonin units and slens: ok");
} finally {
  await server.close();
}
