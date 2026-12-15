// The instrument families' reads on melatonin, family by family, over scripted probes and rows:
// what each forward reads and keeps, what rides the token and what the aggregate gets.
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

/** One forward's readbacks: `resid_post` at each layer, every entry `value`. */
function reads(layers, value, width = 3) {
  return Object.fromEntries(layers.map((layer) => [
    `instr.resid_post.${layer}`,
    { data: new Float32Array(width).fill(value + layer / 10), shape: [1, width] },
  ]));
}

try {
  const { ForwardRows, buildMeasurements } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/instrumentReads.ts");
  const { geometryReads, geometryReadable, probeReadingJson } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/geometryReads.ts");

  // Geometry: every attached probe reads its own layers; live, each forward's curved foot starts
  // from the last forward's feet (cold at the first), kept or not, and the reading rides the
  // token; off, the aggregate reads cold once from its forward's rows.
  {
    const calls = [];
    const port = (name, layers) => ({
      layers: Uint32Array.from(layers),
      read(hidden, options, warm) {
        const values = Object.entries(hidden).map(([layer, row]) => [Number(layer), row[0]]);
        calls.push({ name, layers: values.map(([layer]) => layer), options, warm });
        const first = values[0][1];
        return {
          empty: false, fraction: 0.5, coords: [first], residual: 0.25, membership: 0.75,
          nearest: [["a", 1.5]], assignment: [["a", 0.9]],
          fraction_per_layer: Object.fromEntries(values.map(([layer]) => [layer, 0.5])),
          coords_per_layer: Object.fromEntries(values.map(([layer, value]) => [layer, [value]])),
          residual_per_layer: Object.fromEntries(values.map(([layer]) => [layer, 0.25])),
          subspace_coords_per_layer: Object.fromEntries(values.map(([layer, value]) => [layer, [value, 0]])),
          depth_com: [0.4], depth_spread: [0.1],
          feet: [[first]],
        };
      },
    });
    const probes = new Map([["flat", port("flat", [2, 0])], ["curve", port("curve", [1])]]);
    const live = geometryReads(probes, { live: true, subspace: false, nLayers: 4 });
    assert.deepEqual(live.layers, [0, 1, 2]);
    const first = await live.forward(ForwardRows.from(reads([0, 1, 2], 1), live.layers), true);
    const hidden = await live.forward(ForwardRows.from(reads([0, 1, 2], 2), live.layers), false);
    const third = await live.forward(ForwardRows.from(reads([0, 1, 2], 3), live.layers), true);
    assert.deepEqual(hidden, {});
    assert.deepEqual(calls.map((call) => [call.name, call.layers, call.warm]), [
      ["flat", [0, 2], null], ["curve", [1], null],
      ["flat", [0, 2], [[1]]], ["curve", [1], [[1.100000023841858]]],
      ["flat", [0, 2], [[2]]], ["curve", [1], [[2.0999999046325684]]],
    ]);
    assert.deepEqual(calls[0].options, { traces: true, subspace: false, nLayers: 4 });
    assert.deepEqual(first.token.geometry.flat.coords, [1]);
    assert.deepEqual(third.token.geometry.curve.coords_per_layer, { 1: [3.0999999046325684] });
    // Native serializes the inspector's trail on every reading, empty unless it was asked for.
    assert.deepEqual(third.token.geometry.flat.subspace_coords_per_layer, {});
    // Native `ProbeReading.to_dict`'s fields, layer keys as strings in ascending order.
    assert.deepEqual(Object.keys(first.token.geometry.flat), [
      "fraction", "nearest", "coords", "residual", "fraction_per_layer", "coords_per_layer",
      "residual_per_layer", "assignment", "membership", "depth_com", "depth_spread", "subspace_coords_per_layer",
    ]);
    assert.deepEqual(Object.keys(first.token.geometry.flat.coords_per_layer), ["0", "2"]);

    calls.length = 0;
    const off = geometryReads(probes, { live: false, subspace: true, nLayers: 4 });
    const rows = ForwardRows.from(reads([0, 1, 2], 5), off.layers);
    assert.deepEqual(await off.forward(rows, true), { deferred: true });
    assert.deepEqual(await off.forward(rows, false), {});
    assert.equal(calls.length, 0);
    const aggregate = await off.aggregate(rows.detach());
    assert.ok(calls.every((call) => call.warm === null && call.options.subspace === true));
    assert.deepEqual(aggregate.geometry.flat.subspace_coords_per_layer, { 0: [5, 0], 2: [5.199999809265137, 0] });

    assert.equal(geometryReads(new Map(), { live: true, subspace: false, nLayers: 4 }), null);
    assert.equal(geometryReadable(class { read() {} }), true);
    assert.equal(geometryReadable(class { gateValue() {} }), false);
    assert.equal(probeReadingJson({ ...probes.get("flat").read({ 0: [1] }), empty: true, coords: null }, false).coords.length, 0);
  }

  // Envelopes (native `build_measurements`): scores are each reading's rounded axis 0; the lens
  // binding names the families that produced data, told apart by unit; nothing read, no envelope.
  {
    const scalar = (value, unit) => ({ value, unit, per_layer: {}, depth: null });
    const envelope = buildMeasurements({
      geometry: { g: { fraction: 1, nearest: [], coords: [0.123456789], residual: 0, assignment: [], membership: 1, depth_com: [], depth_spread: [] } },
      lensReadings: { s: scalar(1.5, "mean_footprint_z") },
      saeReadings: { f: scalar(0.25, "activation_over_max") },
      saeFeatures: [{ id: 3, activation: 2, label: null, max_act: 4 }],
      units: { u: scalar(-1, "activation_over_scale") },
    }, { steering: "0.5 x", lensSources: { R: "r-pack", S: "s-pack" }, sae: { source: "sae-pack", layer: 6 } });
    assert.deepEqual(envelope.scores, { g: 0.123457, s: 1.5, f: 0.25, u: -1 });
    assert.deepEqual(envelope.instruments.lens.binding, { sources: { S: "s-pack" }, steering: "0.5 x" });
    assert.deepEqual(envelope.instruments.sae.binding, { source: "sae-pack", steering: "0.5 x", layer: 6 });
    assert.deepEqual(envelope.instruments.sae.readout, { features: [{ id: 3, activation: 2, label: null, max_act: 4 }] });
    assert.deepEqual(envelope.instruments.units.binding, { source: null, steering: "0.5 x" });
    const readout = buildMeasurements({ lensReadout: { layers: [], aggregate: [] } }, { steering: null, lensSources: { R: "r" } });
    assert.deepEqual(readout.instruments.lens.binding.sources, { R: "r" });
    assert.equal(readout.scores, undefined);
    assert.equal(buildMeasurements({ geometry: {} }, { steering: null }), undefined);
  }

  console.log("melatonin instruments: ok");
} finally {
  await server.close();
}
