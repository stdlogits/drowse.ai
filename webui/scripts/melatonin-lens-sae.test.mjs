// The live R-lens and SAE readouts on melatonin over a scripted model port that does the math on
// the CPU (melatonin's contract: `lensReadLayers` maps each layer's `x @ J_lᵀ`, then the
// unembedding and a full softmax, and aggregates `mean_l p_l` over the full vocabulary;
// `createSae` takes `wEnc [features, hidden]`): the readout's orientation and exactness against a
// brute-force full-softmax reference (a flat aggregate included), one read per readout, which
// forwards read what, deferral to the aggregate, the gates and their shared reads, and the
// instruments' live switches and token-readout refusals.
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

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
}

function randomMatrix(random, rows, cols, scale = 1) {
  return Float32Array.from({ length: rows * cols }, () => random() * 2 * scale);
}

/** `x @ Jᵀ` (native `J h`) for a row-major `[d, d]` J. */
function transport(J, h, d) {
  const out = new Float64Array(d);
  for (let i = 0; i < d; i += 1) for (let j = 0; j < d; j += 1) out[i] += J[i * d + j] * h[j];
  return out;
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((value) => Math.exp(value - max));
  const sum = exps.reduce((total, value) => total + value, 0);
  return { probs: exps.map((value) => value / sum), lse: max + Math.log(sum) };
}

/** A scripted melatonin model: the lens read and SAE encode done on the CPU. */
function scriptedModel({ d, vocab, unembed }) {
  const calls = { matrices: [], reads: [], saes: [], encodes: [] };
  const probsOf = (x) => {
    const logits = [];
    for (let v = 0; v < vocab; v += 1) {
      let sum = 0;
      for (let i = 0; i < d; i += 1) sum += unembed[v * d + i] * x[i];
      logits.push(sum);
    }
    return softmax(logits);
  };
  return {
    calls,
    probsOf,
    info: { vocab_size: vocab, hidden_size: d },
    createLensMatrix(data) {
      const matrix = { data: Float32Array.from(data), freed: false, free() { this.freed = true; } };
      calls.matrices.push(matrix);
      return matrix;
    },
    async lensReadLayers(vectors, { nLayers: n, lensMatrices, lensLayers, topK, probeTokenIds, aggregateTopW }) {
      assert.equal(vectors.length, n * d);
      assert.equal(lensMatrices.length, n);
      assert.equal(lensLayers, undefined);
      assert.ok(lensMatrices.every((matrix) => !matrix.freed));
      assert.ok(topK >= 1 && topK <= 256 && (aggregateTopW === undefined || (aggregateTopW >= 1 && aggregateTopW <= 256)));
      calls.reads.push({
        matrices: lensMatrices.map((matrix) => calls.matrices.indexOf(matrix)),
        topK,
        probes: [...probeTokenIds],
        aggregate: aggregateTopW ?? 0,
      });
      const rows = lensMatrices.map((matrix, l) => probsOf(transport(matrix.data, vectors.subarray(l * d, (l + 1) * d), d)));
      const ranked = (values, k) => values.map((p, id) => [id, p]).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, k);
      const tops = rows.map(({ probs }) => ranked(probs, topK));
      let aggregate = null;
      if (aggregateTopW !== undefined) {
        const strength = rows[0].probs.map((_, id) => rows.reduce((sum, { probs }) => sum + probs[id], 0) / n);
        const winners = ranked(strength, aggregateTopW);
        aggregate = {
          topW: winners.length,
          nLayers: n,
          ids: Uint32Array.from(winners, ([id]) => id),
          strengths: Float32Array.from(winners, ([, value]) => value),
          perLayerProbs: Float32Array.from(winners.flatMap(([id]) => rows.map(({ probs }) => probs[id]))),
        };
      }
      return {
        nLayers: n,
        topK,
        topIds: Uint32Array.from(tops.flat(), ([id]) => id),
        topProbs: Float32Array.from(tops.flat(), ([, p]) => p),
        probeProbs: Float32Array.from(rows.flatMap(({ probs }) => Array.from(probeTokenIds, (id) => probs[id]))),
        logsumexp: Float32Array.from(rows, ({ lse }) => lse),
        aggregate,
      };
    },
    createSae(options) {
      calls.saes.push(options);
      return {
        freed: false,
        free() { this.freed = true; },
        async encodeTopK(x, topK, nRows) {
          assert.equal(nRows, 1);
          calls.encodes.push(topK);
          const acts = [];
          for (let f = 0; f < options.nFeatures; f += 1) {
            let pre = options.bEnc[f];
            for (let i = 0; i < options.dModel; i += 1) {
              const input = x[i] - (options.subtractBDec ? options.bDec[i] : 0);
              pre += options.wEnc[f * options.dModel + i] * input;
            }
            acts.push(options.threshold ? (pre > options.threshold[f] ? pre : 0) : Math.max(pre, 0));
          }
          const order = acts.map((a, id) => [id, a]).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, topK);
          return { nRows: 1, topK: order.length, ids: Uint32Array.from(order, ([id]) => id), acts: Float32Array.from(order, ([, a]) => a) };
        },
      };
    },
  };
}

/** One forward's readbacks: `resid_post` rows by layer. */
function reads(rows) {
  return Object.fromEntries([...rows].map(([layer, row]) => [
    `instr.resid_post.${layer}`,
    { data: Float32Array.from(row), shape: [1, row.length] },
  ]));
}

/** The brute-force native readout: per-layer top-w, mean-probability aggregate, depth moments. */
function nativeReadout(model, jacobians, rows, layers, width, nLayers, d) {
  const probs = layers.map((layer) => model.probsOf(transport(jacobians.get(layer), rows.get(layer), d)).probs);
  const perLayer = layers.map((layer, l) => ({
    layer,
    ids: probs[l].map((p, id) => [id, p]).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, width),
  }));
  const depths = layers.map((layer) => layer / (nLayers - 1));
  const strength = probs[0].map((_, id) => probs.reduce((sum, row) => sum + row[id], 0) / layers.length);
  const aggregate = strength.map((s, id) => [id, s]).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, width)
    .map(([id, s]) => {
      const p = probs.map((row) => row[id]);
      const mass = Math.max(p.reduce((sum, value) => sum + value, 0), 1e-12);
      const com = p.reduce((sum, value, i) => sum + value * depths[i], 0) / mass;
      const spread = Math.sqrt(Math.max(p.reduce((sum, value, i) => sum + value * (depths[i] - com) ** 2, 0) / mass, 0));
      return { id, strength: s, com, spread };
    });
  return { perLayer, aggregate, probs };
}

function close(actual, expected, tolerance, label) {
  assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)), `${label}: ${actual} vs ${expected}`);
}

try {
  const { ResidentReadouts, transpose } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/residentReadouts.ts");
  const { jlensGate, lensReadout, rlensFamily, readoutWidth } =
    await server.ssrLoadModule("/src/hosted/runtime/melatonin/rlensReads.ts");
  const { saeFamily, saeGate, saeProbeValue } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/saeReads.ts");
  const { generationMeasurements, probeGateSource } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/instrumentFamilies.ts");
  const { BrowserInstrumentRuntime } = await server.ssrLoadModule("/src/hosted/runtime/browserInstrumentRuntime.ts");

  const d = 4;
  const vocab = 300;
  const nLayers = 4;
  const fitted = [0, 1, 2];
  const random = rng(7);
  const unembed = randomMatrix(random, vocab, d, 2.5);
  const jacobians = new Map(fitted.map((layer) => [layer, randomMatrix(random, d, d)]));
  const tokenText = (id) => `t${id}`;

  /** The registry slice the readouts read, over `jacobians` and an SAE. */
  function packs(sae = null) {
    const registry = {
      source: "fixture-r",
      lensSource: (family) => family === "R" ? registry.source : null,
      lensIdentity: () => `identity-${registry.source}`,
      lensSiteLayers: () => fitted,
      lensMatrix: async (_family, _site, layer) => jacobians.get(layer) ?? null,
      saeWeights: () => sae,
    };
    return registry;
  }

  // The readout's math and orientation: per-layer rows and the aggregate equal native's
  // full-softmax readout of `J h` (the pack's J uploaded as fitted, not transposed).
  {
    const model = scriptedModel({ d, vocab, unembed });
    const registry = packs();
    const readouts = new ResidentReadouts(model, () => registry);
    const lens = readouts.rlens();
    assert.deepEqual(lens.layers, fitted);
    const rows = new Map(fitted.map((layer) => [layer, randomMatrix(random, 1, d)]));
    const measured = await lensReadout(lens, {
      layers: fitted, row: (layer) => rows.get(layer), width: 5, probeIds: [7, 11], nLayers, tokenText,
    });
    const expected = nativeReadout(model, jacobians, rows, fitted, 5, nLayers, d);
    assert.deepEqual(measured.readout.layers.map((row) => row.layer), fitted);
    measured.readout.layers.forEach((row, l) => {
      assert.deepEqual(row.tokens.map((token) => token.id), expected.perLayer[l].ids.map(([id]) => id));
      row.tokens.forEach((token, i) => {
        assert.equal(token.token, `t${token.id}`);
        close(token.logprob, Math.log(expected.perLayer[l].ids[i][1]), 1e-6, "logprob");
      });
    });
    assert.deepEqual(measured.readout.aggregate.map((chip) => chip.id), expected.aggregate.map((chip) => chip.id));
    measured.readout.aggregate.forEach((chip, i) => {
      close(chip.strength, expected.aggregate[i].strength, 1e-6, "strength");
      close(chip.com, expected.aggregate[i].com, 1e-6, "com");
      close(chip.spread, expected.aggregate[i].spread, 1e-6, "spread");
      assert.equal(chip.strength, Math.fround(chip.strength));
    });
    for (const layer of fitted) {
      close(measured.probeProbs.get(layer).get(7), expected.probs[fitted.indexOf(layer)][7], 1e-6, "probe p");
    }
    // One matrix per fitted layer, uploaded once; one read of every layer at the readout's width,
    // the aggregate and the probes riding it.
    assert.equal(model.calls.matrices.length, 3);
    assert.ok(model.calls.matrices.every((matrix, l) => matrix.data.every((value, i) => value === jacobians.get(fitted[l])[i])));
    assert.deepEqual(model.calls.reads, [{ matrices: [0, 1, 2], topK: 5, probes: [7, 11], aggregate: 5 }]);
    // The same rows read again: the memoized read.
    await lensReadout(lens, { layers: fitted, row: (layer) => rows.get(layer), width: 3, probeIds: [7], nLayers, tokenText });
    assert.equal(model.calls.reads.length, 1);
    // A transposed upload would read another distribution.
    const transposed = nativeReadout(
      model, new Map(fitted.map((layer) => [layer, transpose(jacobians.get(layer), d, d)])), rows, fitted, 5, nLayers, d,
    );
    assert.notDeepEqual(transposed.perLayer.map((row) => row.ids.map(([id]) => id)), expected.perLayer.map((row) => row.ids.map(([id]) => id)));

    // A source switch frees the matrices and uploads the new source's on the next read.
    registry.source = "fixture-r2";
    const next = readouts.rlens();
    assert.notEqual(next, lens);
    assert.ok(model.calls.matrices.every((matrix) => matrix.freed));
    readouts.free();
  }

  // A flat aggregate (no layer's top list near its top `w`) is exact in the one read.
  {
    const flatModel = scriptedModel({ d, vocab, unembed: randomMatrix(rng(3), vocab, d, 0.02) });
    const readouts = new ResidentReadouts(flatModel, () => packs());
    const rows = new Map(fitted.map((layer) => [layer, randomMatrix(random, 1, d)]));
    const measured = await lensReadout(readouts.rlens(), {
      layers: fitted, row: (layer) => rows.get(layer), width: 3, probeIds: [], nLayers, tokenText,
    });
    assert.deepEqual(flatModel.calls.reads.map((call) => [call.topK, call.aggregate]), [[3, 3]]);
    const expected = nativeReadout(flatModel, jacobians, rows, fitted, 3, nLayers, d);
    assert.deepEqual(measured.readout.aggregate.map((chip) => chip.id), expected.aggregate.map((chip) => chip.id));
    measured.readout.aggregate.forEach((chip, i) => close(chip.strength, expected.aggregate[i].strength, 1e-6, "flat strength"));
  }

  // Widths: a token readout's topK (default 8), else the generation's alternatives, within 256.
  assert.equal(readoutWidth({ sampling: { return_top_k: 5 } }), 5);
  assert.equal(readoutWidth({ sampling: { return_top_k: 0 } }), 8);
  assert.equal(readoutWidth({ readoutFamily: "lens", sampling: { return_top_k: 5 } }), 8);
  assert.equal(readoutWidth({ readoutTopK: 300 }), 256);

  // The SAE: the pack's `W_enc [d, d_sae]` transposed into melatonin's layout, encoder only, no
  // `maxAct`, raw activations ranked; probe readings on the host.
  const dSae = 6;
  const saeRandom = rng(11);
  const sae = {
    source: "fixture-sae",
    layer: 2,
    hiddenSize: d,
    featureCount: dSae,
    activation: "jump_relu",
    encoder: randomMatrix(saeRandom, d, dSae, 2),
    decoder: randomMatrix(saeRandom, dSae, d),
    encoderBias: randomMatrix(saeRandom, 1, dSae, 0.5),
    threshold: Float32Array.from({ length: dSae }, (_, f) => f === 0 ? 10 : 0.05),
    decoderBias: randomMatrix(saeRandom, 1, d),
    subtractDecoderBias: false,
  };
  const saeFeature = (value) => {
    const f = Number(value);
    return {
      key: `sae/${f}`, layer: sae.layer, label: f === 1 ? "one" : null, maxAct: f === 1 ? 4 : null,
      activation: sae.activation, threshold: sae.threshold[f],
      direction: new Float32Array(d),
      encoderDirection: Float32Array.from({ length: d }, (_, i) => sae.encoder[i * dSae + f]),
      encoderInputBias: new Float32Array(d), featureBias: sae.encoderBias[f],
    };
  };
  /** Native's SAE in numpy terms: `pre = h @ W_enc + b_enc`, JumpReLU. */
  const nativeActs = (h) => Array.from({ length: dSae }, (_, f) => {
    let pre = sae.encoderBias[f];
    for (let i = 0; i < d; i += 1) pre += h[i] * sae.encoder[i * dSae + f];
    return pre > sae.threshold[f] ? pre : 0;
  });

  /** A compiler over the fixture packs with `probes` attached. */
  function compiler(probes, registry) {
    return {
      listProbes: () => probes,
      layerCount: () => nLayers,
      instrumentDescriptor: () => ({
        jlens: { source: registry.lensSource("R"), layers: fitted, words: [] },
        sae: { source: sae.source, layer: sae.layer, features: dSae },
      }),
      instrumentRegistry: () => ({
        lensSource: (space) => registry.lensSource(space),
        saeFeature,
        saeFeatureMetadata: () => ({ 1: { label: "one", maxAct: 4 } }),
      }),
    };
  }
  const jlensProbe = (name, tokenId, layers = fitted) => ({
    family: "lens", namespace: "jlens", name, layers, intrinsic_dim: 1, feature_space: "R", word: name, token_id: tokenId,
  });
  const saeProbe = (featureId) => ({
    family: "sae", name: `sae/${featureId}`, layers: [sae.layer], intrinsic_dim: 1, feature_space: "sae",
    feature_id: featureId, label: null, max_act: featureId === 1 ? 4 : null,
  });

  // A generation with the lens and SAE live: every kept token carries the readouts and the
  // probes' readings (the live layers' readings), the aggregate the readings alone; a gate on a
  // `jlens/` probe fitted on the live layers reads the live readout's shape, so the envelope
  // reuses its read.
  {
    const model = scriptedModel({ d, vocab, unembed });
    const registry = packs(sae);
    const readouts = new ResidentReadouts(model, () => registry);
    const probes = [jlensProbe("jlens/cat", 7), jlensProbe("jlens/dog", 11, [1, 2]), saeProbe(1), saeProbe(2)];
    const compiled = compiler(probes, registry);
    const instruments = {
      lensLiveEnabled: () => true,
      lensLiveLayers: () => [1, 2],
      saeLiveEnabled: () => true,
    };
    const measurements = await generationMeasurements({
      compiler: compiled, instruments, model: null, readouts, tokenText,
      plan: { input: { kind: "raw", prompt: "" }, sampling: { return_top_k: 3 }, steeringExpression: "0.5 jlens/cat" },
    }, { skipIds: [99], decode: tokenText }, [rlensFamily, saeFamily]);
    assert.deepEqual(measurements.actions.map((action) => action.tag), [0, 1, 2].map((layer) => `instr.resid_post.${layer}`));
    const gates = probeGateSource({ compiler: () => compiled, model: null, readouts: () => readouts }, [jlensGate, saeGate]);
    const catGate = gates(probes[0]);
    const dogGate = gates(probes[1]);
    const saeOneGate = gates(probes[2]);
    assert.deepEqual([...catGate.layers], fitted);
    assert.deepEqual([...dogGate.layers], [1, 2]);
    assert.deepEqual([...saeOneGate.layers], [2]);
    assert.equal(gates({ family: "lens", namespace: "slens", name: "slens/x", token_id: 3, layers: [0] }), null);

    const rows = new Map(fitted.map((layer) => [layer, randomMatrix(random, 1, d)]));
    const hidden = Object.fromEntries(rows);
    const expected = nativeReadout(model, jacobians, rows, [1, 2], 3, nLayers, d);
    const allProbs = fitted.map((layer) => model.probsOf(transport(jacobians.get(layer), rows.get(layer), d)).probs);
    const catValue = allProbs.reduce((sum, p) => sum + p[7], 0) / 3;
    close(await catGate.gateValue(hidden, "jlens/cat"), catValue, 1e-6, "cat gate");
    close(await catGate.gateValue(hidden, "jlens/cat[0]"), catValue, 1e-6, "cat gate [0]");
    assert.equal(await catGate.gateValue(hidden, "jlens/cat.fraction"), undefined);
    // `jlens/cat` was fitted beyond the live layers: its gate reads its own layers at top-1, every
    // probe token riding along; `jlens/dog`'s are the live layers, read at the live shape.
    const dogValue = allProbs.slice(1).reduce((sum, p) => sum + p[11], 0) / 2;
    close(await dogGate.gateValue(hidden, "jlens/dog"), dogValue, 1e-6, "dog gate");
    assert.deepEqual(model.calls.reads, [
      { matrices: [0, 1, 2], topK: 1, probes: [7, 11], aggregate: 0 },
      { matrices: [1, 2], topK: 3, probes: [7, 11], aggregate: 3 },
    ]);
    const readsAfterGate = model.calls.reads.length;
    const acts = nativeActs(rows.get(2));
    assert.equal(saeOneGate.gateValue(hidden, "sae/1"), saeProbeValue(saeFeature(1), rows.get(2)).value);
    close(saeOneGate.gateValue(hidden, "sae/1"), acts[1] / 4, 1e-6, "sae gate");

    const token = await measurements.token(reads(rows), 0, 5);
    // The envelope's readout is the dog gate's read.
    assert.equal(model.calls.reads.length, readsAfterGate);
    const lens = token.measurements.instruments.lens;
    assert.deepEqual(lens.binding, { sources: { R: "fixture-r" }, steering: "0.5 jlens/cat" });
    assert.deepEqual(lens.readout.layers.map((row) => [row.layer, row.tokens.map((t) => t.id)]),
      expected.perLayer.map((row) => [row.layer, row.ids.map(([id]) => id)]));
    assert.deepEqual(lens.readout.aggregate.map((chip) => chip.id), expected.aggregate.map((chip) => chip.id));
    // Token readings read the live layers a probe was fitted on.
    assert.deepEqual(Object.keys(lens.readings["jlens/cat"].per_layer), ["1", "2"]);
    assert.equal(lens.readings["jlens/cat"].unit, "mean_token_probability");
    assert.equal(lens.readings["jlens/cat"].depth.basis, "readout_probability_mass");
    const saeEnvelope = token.measurements.instruments.sae;
    assert.deepEqual(saeEnvelope.binding, { source: "fixture-sae", steering: "0.5 jlens/cat", layer: 2 });
    const ranked = acts.map((a, id) => [id, a]).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, 3);
    assert.deepEqual(saeEnvelope.readout.features.map((f) => f.id), ranked.map(([id]) => id));
    saeEnvelope.readout.features.forEach((f, i) => close(f.activation, ranked[i][1], 1e-6, "sae activation"));
    const one = saeEnvelope.readout.features.find((f) => f.id === 1);
    if (one !== undefined) assert.deepEqual([one.label, one.max_act], ["one", 4]);
    assert.deepEqual(saeEnvelope.readings["sae/1"].depth, { center: [0.666667], spread: [0], basis: "single_layer" });
    assert.equal(saeEnvelope.readings["sae/1"].unit, "activation_over_max");
    assert.equal(saeEnvelope.readings["sae/2"].unit, "raw_activation");
    // The encoder was built once, transposed, encoder only, with no maxAct; JumpReLU thresholds
    // and the decoder bias (what `subtractBDec` centers by) ride along.
    assert.equal(model.calls.saes.length, 1);
    const built = model.calls.saes[0];
    assert.equal(built.maxAct, undefined);
    assert.equal(built.wDec, undefined);
    assert.equal(built.bDec, sae.decoderBias);
    assert.equal(built.subtractBDec, false);
    assert.deepEqual(Array.from(built.wEnc.subarray(0, d)), Array.from({ length: d }, (_, i) => sae.encoder[i * dSae]));
    assert.equal(built.threshold, sae.threshold);
    assert.deepEqual(token.measurements.scores["jlens/cat"], lens.readings["jlens/cat"].value);

    // The aggregate: its forward's readings, every probe layer (`jlens/cat` was fitted beyond the
    // live layers) in one read, and no readouts.
    measurements.observe(token.aggregateSource, false);
    const aggregate = await measurements.finish({ stopSequence: false });
    assert.deepEqual(model.calls.reads.slice(readsAfterGate), [{ matrices: [0, 1, 2], topK: 1, probes: [7, 11], aggregate: 0 }]);
    assert.equal(aggregate.scope, "aggregate");
    assert.equal(aggregate.instruments.lens.readout, undefined);
    assert.equal(aggregate.instruments.sae.readout, undefined);
    assert.deepEqual(Object.keys(aggregate.instruments.lens.readings["jlens/cat"].per_layer), ["0", "1", "2"]);
    close(aggregate.instruments.lens.readings["jlens/cat"].value, catValue, 1e-5, "aggregate cat");
    assert.deepEqual(Object.keys(aggregate.instruments.lens.readings["jlens/dog"].per_layer), ["1", "2"]);
    readouts.free();
  }

  // Neither family live: no forward reads a lens or encodes; the aggregate reads the probes once
  // from its selected forward (the last content token's).
  {
    const model = scriptedModel({ d, vocab, unembed });
    const registry = packs(sae);
    const readouts = new ResidentReadouts(model, () => registry);
    const probes = [jlensProbe("jlens/cat", 7), saeProbe(2)];
    const measurements = await generationMeasurements({
      compiler: compiler(probes, registry),
      instruments: { lensLiveEnabled: () => false, lensLiveLayers: () => null, saeLiveEnabled: () => false },
      model: null, readouts, tokenText,
      plan: { input: { kind: "raw", prompt: "" }, sampling: {} },
    }, { skipIds: [99], decode: tokenText }, [rlensFamily, saeFamily]);
    const forwards = [0, 1, 2].map(() => new Map(fitted.map((layer) => [layer, randomMatrix(random, 1, d)])));
    const tokens = [];
    for (const [index, rows] of forwards.entries()) {
      const token = await measurements.token(reads(rows), index, [5, 6, 99][index]);
      assert.equal(token.measurements, undefined);
      tokens.push(token);
    }
    assert.equal(model.calls.reads.length, 0);
    assert.equal(model.calls.saes.length, 0);
    for (const token of tokens) measurements.observe(token.aggregateSource, false);
    const aggregate = await measurements.finish({ stopSequence: false });
    const selected = forwards[1];
    const p = fitted.map((layer) => model.probsOf(transport(jacobians.get(layer), selected.get(layer), d)).probs[7]);
    close(aggregate.instruments.lens.readings["jlens/cat"].value, p.reduce((a, b) => a + b, 0) / 3, 1e-5, "deferred cat");
    assert.deepEqual(model.calls.reads, [{ matrices: [0, 1, 2], topK: 1, probes: [7], aggregate: 0 }]);
    close(aggregate.instruments.sae.readings["sae/2"].value, nativeActs(selected.get(2))[2], 1e-5, "deferred sae");
    assert.equal(model.calls.saes.length, 0);
    // No R pack in a scripted runtime's place: the families stay out.
    assert.equal(await generationMeasurements({
      compiler: compiler(probes, registry), instruments: null, model: null, readouts: null,
      plan: { input: { kind: "raw", prompt: "" } },
    }, { skipIds: [], decode: tokenText }, [rlensFamily, saeFamily]), null);
  }

  // A token readout's replay: the requested family's readout at the target token whatever its
  // live switch, over the requested layers and width, the readings over every probe layer.
  {
    const model = scriptedModel({ d, vocab, unembed });
    const registry = packs(sae);
    const readouts = new ResidentReadouts(model, () => registry);
    const probes = [jlensProbe("jlens/cat", 7)];
    const measurements = await generationMeasurements({
      compiler: compiler(probes, registry),
      instruments: { lensLiveEnabled: () => false, lensLiveLayers: () => null, saeLiveEnabled: () => true },
      model: null, readouts, tokenText,
      plan: {
        input: { kind: "raw", prompt: "" }, readoutFamily: "lens", readoutLayers: [2], readoutTopK: 2,
        measurementTargetRawIndex: 1,
      },
    }, { skipIds: [], decode: tokenText }, [rlensFamily, saeFamily]);
    const rows = new Map(fitted.map((layer) => [layer, randomMatrix(random, 1, d)]));
    assert.deepEqual(await measurements.token(reads(rows), 0, 5), {});
    assert.equal(model.calls.reads.length, 0);
    const token = await measurements.token(reads(rows), 1, 6);
    const lens = token.measurements.instruments.lens;
    assert.equal(token.measurements.instruments.sae, undefined);
    assert.deepEqual(lens.readout.layers.map((row) => [row.layer, row.tokens.length]), [[2, 2]]);
    assert.equal(lens.readout.aggregate.length, 2);
    assert.deepEqual(Object.keys(lens.readings["jlens/cat"].per_layer), ["0", "1", "2"]);
  }

  // The instruments' live switches: on by default where the engine serves the family and its
  // pack is installed; layers checked against the fitted lens; a switch off frees the device
  // state; a source switch turns the lens back on over the new source's layers.
  {
    const released = [];
    const probes = [];
    let geometryLive = false;
    const compilerPort = {
      listProfiles: () => ({ profiles: [] }),
      listProbes: () => probes,
      geometryLiveEnabled: () => geometryLive,
      unitsReadable: () => false,
      setGeometryLive(enabled) { geometryLive = enabled; },
      sessionModelId: () => "fixture-model",
      source: "fixture-r",
      instrumentDescriptor() {
        return {
          jlens: { source: this.source, displayName: "R", kind: "R", layers: this.source === "fixture-r" ? fitted : [0, 1], nPrompts: 1, splitHalf: null, words: [] },
          sae: { source: sae.source, displayName: "SAE", layer: 2, features: dSae },
        };
      },
      async activateJlensSource(source) { this.source = source; },
      async refreshJlensProbes() {},
    };
    const runtime = new BrowserInstrumentRuntime(compilerPort, { tokenizeText: async () => [] });
    const block = (family) => runtime.blocks().find((row) => row.family === family);
    // Without engine readouts the families stay off and refuse to go live.
    assert.deepEqual(block("lens").live, { enabled: false, layers: null });
    assert.equal(block("lens").capabilities.token_readout, false);
    assert.throws(() => runtime.request({ service: "instruments", method: "setLive", args: ["lens", { enabled: true }] }, () => null),
      (error) => error.code === "LIVE_READOUT_UNAVAILABLE");
    assert.equal(runtime.hasLiveReadout(), false);

    runtime.configureReadouts({ lens: true, sae: true, release: (family) => released.push(family) });
    assert.deepEqual(block("lens").live, { enabled: true, layers: fitted });
    assert.deepEqual(block("sae").live, { enabled: true, layer: 2, source: "fixture-sae" });
    assert.equal(block("lens").capabilities.token_readout, true);
    assert.equal(block("sae").capabilities.token_readout, true);
    assert.equal(runtime.hasLiveReadout(), true);
    const setLive = (family, body) => runtime.request({ service: "instruments", method: "setLive", args: [family, body] }, () => null);
    assert.deepEqual(setLive("lens", { enabled: true, layers: [2, 1, 2] }), { enabled: true, layers: [1, 2] });
    assert.deepEqual(runtime.lensLiveLayers(), [1, 2]);
    assert.throws(() => setLive("lens", { enabled: true, layers: [1, 7] }),
      (error) => error.code === "JLENS_PACK_LAYER_MISMATCH" && /7/.test(error.message));
    assert.throws(() => setLive("lens", { enabled: true, layers: [] }), (error) => error.code === "JLENS_PACK_LAYER_MISMATCH");
    assert.throws(() => setLive("lens", { enabled: false, layers: [1] }), (error) => error.code === "INVALID_INSTRUMENT_REQUEST");
    assert.throws(() => setLive("sae", { enabled: true, layer: 2 }), (error) => error.code === "INVALID_INSTRUMENT_REQUEST");
    assert.deepEqual(setLive("lens", { enabled: false }), { enabled: false, layers: null });
    assert.deepEqual(setLive("sae", { enabled: false }), { enabled: false, layer: 2, source: "fixture-sae" });
    assert.deepEqual(released, ["lens", "sae"]);
    assert.equal(runtime.hasLiveReadout(), false);
    assert.deepEqual(setLive("sae", { enabled: true }), { enabled: true, layer: 2, source: "fixture-sae" });
    // Native `activate_lens_source`: the lens back on over every layer the new source fitted.
    const switched = await runtime.request({ service: "instruments", method: "setLensSource", args: ["fixture-r2"] }, () => null);
    assert.deepEqual(switched, { source: "fixture-r2", live_layers: [0, 1] });
    assert.deepEqual(block("lens").live, { enabled: true, layers: [0, 1] });
    assert.equal(released.at(-1), "lens");

    // Token readout widths, in native's orders and words.
    const readout = (family, options) => Promise.resolve().then(() => runtime.request({
      service: "instruments", method: "tokenReadout", args: [family, "node", 0, options],
    }, () => null));
    await assert.rejects(readout("lens", { topK: 257 }), (error) =>
      error.code === "RequestError" && error.status === 400 && error.message === "top_k must be in [1, 256]");
    await assert.rejects(readout("lens", { topK: 0 }), (error) => error.message === "top_k must be in [1, 256]");
    await assert.rejects(readout("sae", { topK: 7 }), (error) =>
      error.status === 400 && error.message === `top_k must be in [1, ${dSae}]`);
    await assert.rejects(readout("sae", { layers: "2" }), (error) => error.code === "INVALID_INSTRUMENT_REQUEST");
    // A width in range with no captured envelope and no replay: the not-available refusal.
    await assert.rejects(readout("lens", { topK: 200 }), (error) => error.code === "TOKEN_REPLAY_UNAVAILABLE");
    // A captured envelope answers when nothing changes the capture.
    const captured = { version: 2, scope: "token", provenance: "captured", instruments: { sae: { binding: {}, readout: { features: [] } } } };
    const answered = await runtime.request({ service: "instruments", method: "tokenReadout", args: ["sae", "node", 0, {}] }, () => captured);
    assert.equal(answered.measurements, captured);
  }

  // A model with neither pack (pythia, gpt2, qwen35-2b-base): an engine that reads lens and SAE
  // live reports both off and unanswerable, and refuses to turn them on in the packs' words.
  {
    const bare = new BrowserInstrumentRuntime({
      listProfiles: () => ({ profiles: [] }),
      listProbes: () => [],
      geometryLiveEnabled: () => false,
      unitsReadable: () => false,
      sessionModelId: () => "pythia-70m-base",
      instrumentDescriptor: () => ({ jlens: null, sae: null }),
    });
    bare.configureReadouts({ lens: true, sae: true, release() {} });
    const rows = bare.blocks();
    assert.deepEqual(rows.find((row) => row.family === "lens").live, { enabled: false, layers: null });
    assert.deepEqual(rows.find((row) => row.family === "sae").live, { enabled: false, layer: null, source: null });
    assert.ok(rows.every((row) => row.family === "geometry" || row.capabilities.token_readout === false));
    assert.equal(bare.hasLiveReadout(), false);
    const setLive = (family) => () => bare.request({ service: "instruments", method: "setLive", args: [family, { enabled: true }] }, () => null);
    assert.throws(setLive("lens"), (error) => error.code === "JLENS_PACK_UNAVAILABLE");
    assert.throws(setLive("sae"), (error) => error.code === "SAE_PACK_UNAVAILABLE");
    const readouts = new ResidentReadouts(scriptedModel({ d, vocab, unembed }), () => ({
      lensSource: () => null, lensIdentity: () => null, lensSiteLayers: () => [], lensMatrix: async () => null, saeWeights: () => null,
    }));
    assert.equal(readouts.rlens(), null);
    assert.equal(readouts.saeEncoder(), null);
  }

  console.log("melatonin lens and sae: ok");
} finally {
  await server.close();
}
