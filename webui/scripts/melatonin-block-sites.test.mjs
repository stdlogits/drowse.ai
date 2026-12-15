// The block-sites surface on melatonin against a scripted model: the block spec read off the
// model and its config, replays (chunking, one session, the anatomy taps and pattern capture,
// each segment's frame as the prepared program's mask, gate scores from the last chunk, one replay
// at a time, the activity seam), the weight and vocabulary reads, and teacher-forced scoring.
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

const L = 2;
const D = 4;
const H = 2;
const KV = 1;
const HD = 2;
const F = 3;
const V = 6;
const SITE_WIDTH = {
  resid_pre: D, resid_mid: D, resid_post: D, "ln1.out": D, "ln2.out": D, "mlp.act": F,
  "mlp.proj": D, "mlp.out": D, "attn.z": H * HD, "attn.proj": D, "attn.out": D,
  "attn.q_rot": H * HD, "attn.k_rot": KV * HD,
};
const SITE_CODE = Object.fromEntries(Object.keys(SITE_WIDTH).map((name, index) => [name, index + 1]));
const value = (seed) => Math.sin(seed * 12.9898) * 0.5;
/** The value a scripted read gives: its site, layer, absolute position, column and whether it
 *  was read before the writes. */
const readValue = (site, layer, position, column, before) =>
  value(SITE_CODE[site] * 1000 + layer * 100 + position * 10 + column + (before ? 0.5 : 0));
const weight = (kind, layer, row, column) => value(kind * 7919 + layer * 613 + row * 31 + column);

/** A gemma3-shaped model: two layers, d 4, two heads of width 2 over one KV head, three neurons,
 *  sandwich norms, six tokens. Every read answers `readValue`; a forward whose program patches
 *  `norm_final` answers `W_U · rows` for its logits. */
class BlockModel {
  constructor({ modelType = "gemma3_text" } = {}) {
    this.info = { model_type: modelType, num_layers: L, hidden_size: D, vocab_size: V, max_position_embeddings: 64 };
    this.forwards = [];
    this.prepared = [];
    this.sessions = [];
  }

  sites() {
    const out = [];
    for (let layer = 0; layer < L; layer += 1) {
      for (const [name, width] of Object.entries(SITE_WIDTH)) {
        const shape = name === "attn.z" || name === "attn.q_rot" ? [H, HD] : name === "attn.k_rot" ? [KV, HD] : [width];
        out.push({ name: `blocks.${layer}.${name}`, layer, kind: name, shape, unit_width: name === "attn.z" ? HD : name === "mlp.act" ? 1 : null, description: "" });
      }
    }
    return out;
  }

  normSites() {
    const out = ["norm_final"];
    for (let layer = 0; layer < L; layer += 1) {
      out.push(`blocks.${layer}.ln1`, `blocks.${layer}.ln2`, `blocks.${layer}.attn.post_norm`, `blocks.${layer}.mlp.post_norm`, `blocks.${layer}.attn.q_norm`);
    }
    return out;
  }

  async normWeights(site) {
    const code = [...site].reduce((total, char) => total + char.charCodeAt(0), 0);
    return { kind: "rms_norm", weight: Float32Array.from({ length: D }, (_, i) => 1 + value(code + i)), bias: null, eps: 1e-6 };
  }

  async neuronWeights(layer, ids) {
    const rows = (kind) => Float32Array.from({ length: ids.length * D }, (_, i) => weight(kind, layer, ids[Math.floor(i / D)], i % D));
    return { dModel: D, gate: rows(1), up: rows(2), down: rows(3) };
  }

  async headWeights(layer, ids) {
    const rows = (kind, head) => Float32Array.from({ length: HD * D }, (_, i) => weight(kind, layer, head * HD + Math.floor(i / D), i % D));
    const stack = (kind, group) => {
      const out = new Float32Array(ids.length * HD * D);
      ids.forEach((head, n) => out.set(rows(kind, group ? Math.floor(head / (H / KV)) : head), n * HD * D));
      return out;
    };
    return { headDim: HD, dModel: D, q: stack(4, false), k: stack(5, true), v: stack(6, true), o: stack(7, false) };
  }

  async embedRows(ids) {
    return Float32Array.from({ length: ids.length * D }, (_, i) => weight(8, 0, ids[Math.floor(i / D)], i % D));
  }

  async unembedRows(ids) {
    return this.embedRows(ids);
  }

  newSession(maxSeq) {
    const session = { maxSeq, pos: 0, freed: false, free() { this.freed = true; } };
    this.sessions.push(session);
    return session;
  }

  prepareHooksFromWire(json, buffers) {
    const hooks = { wire: JSON.parse(json), buffers, masks: [], freed: false, setActive(mask) { this.masks.push(Array.from(mask, Number)); }, free() { this.freed = true; } };
    this.prepared.push(hooks);
    return hooks;
  }

  async forward(ids, { session, hooks, logits = "all" } = {}) {
    const first = session?.pos ?? 0;
    const count = ids.length;
    this.forwards.push({ ids: Array.from(ids), first, logits, mask: hooks?.masks.at(-1) ?? null, hooks });
    if (session) {
      assert.ok(first + count <= session.maxSeq, "a forward overruns its session");
      session.pos += count;
    }
    const reads = {};
    const active = hooks?.masks.at(-1) ?? null;
    hooks?.wire.actions.forEach((action, index) => {
      if ((action.op !== "read" && action.op !== "read_units") || (active !== null && active[index] === 0)) return;
      const [, layer, ...rest] = action.site.split(".");
      const site = rest.join(".");
      const unitWidth = action.unit_width ?? 1;
      const columns = action.op === "read_units"
        ? action.indices.flatMap((unit) => Array.from({ length: unitWidth }, (_, j) => unit * unitWidth + j))
        : Array.from({ length: SITE_WIDTH[site] }, (_, column) => column);
      const width = columns.length;
      const positions = action.positions.kind === "all"
        ? Array.from({ length: count }, (_, i) => first + i)
        : action.positions.kind === "last"
          ? [first + count - 1]
          : action.positions.indices.filter((position) => position >= first && position < first + count);
      const data = new Float32Array(positions.length * width);
      positions.forEach((position, row) => {
        columns.forEach((column, c) => {
          data[row * width + c] = readValue(site, Number(layer), position, column, action.before_writes === true);
        });
      });
      reads[action.tag] = { data, shape: [positions.length, width] };
    });
    const patch = hooks?.wire.actions.find((action) => action.op === "patch");
    const rows = logits === "none" ? [] : logits === "last" ? [count - 1] : logits === "all" ? Array.from({ length: count }, (_, i) => i) : logits.positions;
    const out = new Float32Array(rows.length * V);
    const unembed = await this.unembedRows(Array.from({ length: V }, (_, v) => v));
    rows.forEach((row, r) => {
      for (let v = 0; v < V; v += 1) {
        if (patch) {
          let dot = 0;
          for (let i = 0; i < D; i += 1) dot += unembed[v * D + i] * hooks.buffers[0][row * D + i];
          out[r * V + v] = dot;
        } else {
          out[r * V + v] = value((first + row) * 17 + v * 3) * 4;
        }
      }
    });
    return { logits: out, logitsShape: [1, rows.length, V], reads };
  }
}

/** `runCustomWgsl` for the product kernel: `rows [n, k] · params [k, m]` in each row's place. */
const context = {
  calls: 0,
  async runCustomWgsl(_source, data, { shape: [rows, width], params, uniforms: [k, m, stride], workgroups }) {
    assert.equal(workgroups, "per_row");
    assert.equal(stride, width);
    this.calls += 1;
    const out = Float32Array.from(data);
    for (let r = 0; r < rows; r += 1) {
      for (let j = 0; j < m; j += 1) {
        let total = 0;
        for (let i = 0; i < k; i += 1) total += data[r * width + i] * params[i * m + j];
        out[r * width + j] = total;
      }
    }
    return { data: out, shape: [rows, width], state: null };
  },
};

const near = (actual, expected, tolerance = 1e-5) => {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < expected.length; i += 1) {
    assert.ok(Math.abs(actual[i] - expected[i]) <= tolerance * Math.max(1, Math.abs(expected[i])), `index ${i}: ${actual[i]} vs ${expected[i]}`);
  }
};

try {
  const blockSites = await server.ssrLoadModule("/src/hosted/runtime/melatonin/blockSites.ts");
  const { scoreSequences } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/sequenceScoring.ts");
  const { anatomyTapLayout } = await server.ssrLoadModule("/src/hosted/runtime/modelBackend.ts");
  const { loadDrowseCore } = await server.ssrLoadModule("/src/hosted/runtime/drowseCore.ts");
  const core = await loadDrowseCore();

  // The block spec: shapes from melatonin's sites, norms from its norm sites, the rest from the
  // config, an MLC chat config's nested text config overriding its top-level placeholders.
  const model = new BlockModel();
  const mlcConfig = {
    model_type: "gemma3_text",
    sliding_window_size: -1,
    model_config: {
      sliding_window_size: -1,
      text_config: {
        query_pre_attn_scalar: 16, sliding_window_size: 3, sliding_window_pattern: 2,
        position_embedding_base: 1000000, rope_local_base_freq: 10000,
        kwargs: { final_logit_softcapping: null, attn_logit_softcapping: null },
      },
    },
  };
  const { spec, refusal } = await blockSites.melatoninBlockSpec(model, mlcConfig);
  assert.equal(refusal, null);
  assert.deepEqual(
    { ...spec },
    {
      dFF: F, nHeads: H, nKvHeads: KV, headDim: HD, sandwich: true, normOffset: 1, activation: "gelu_tanh",
      embedScale: 2, rmsEps: 1e-6, qkNorm: true, attnScaling: 0.25, attnLogitSoftcap: null, finalLogitSoftcap: null,
      ropeTheta: 1000000, ropeLocalTheta: 10000, ropeGlobalScale: 1, ropeInGraph: true, slidingWindow: 3, slidingPattern: 2,
    },
  );
  assert.match((await blockSites.melatoninBlockSpec(new BlockModel({ modelType: "gpt2" }), {})).refusal, /no rotary embedding beside the block list/u);
  assert.match((await blockSites.melatoninBlockSpec(model, { tie_word_embeddings: false })).refusal, /tied embeddings/u);

  const surface = (options = {}) => blockSites.melatoninBlockSitesBackend({
    model, context, spec, unitRefusal: null, contextTokens: 16, prefillChunkSize: 2, ...options,
  });
  const sites = surface();
  const layout = anatomyTapLayout(D, spec);

  // An unsteered replay: one session sized to the replay, prefill-sized chunks with no logits,
  // the anatomy taps at position 2 and the keys and query the pattern rows read.
  {
    model.forwards.length = 0;
    const replay = await sites.openReplay({ program: null, anatomyPosition: 2, activity: null, patternLayers: [0, 1], tokenCount: 5 });
    assert.deepEqual(await replay.forward({ tokenIds: Int32Array.of(0, 1, 2), frame: new Uint8Array(0) }), { gateScores: null });
    await replay.forward({ tokenIds: Int32Array.of(3, 4), frame: new Uint8Array(0) });
    const result = await replay.finish();
    assert.deepEqual(model.forwards.map((entry) => [entry.ids, entry.first, entry.logits]), [[[0, 1], 0, "none"], [[2], 2, "none"], [[3, 4], 3, "none"]]);
    assert.equal(model.sessions.at(-1).maxSeq, 5);
    assert.ok(model.sessions.at(-1).freed && model.prepared.at(-1).freed);
    const taps = result.anatomyTaps.data;
    assert.deepEqual(result.anatomyTaps.shape, [L, layout.stride]);
    const expect = (layer, offset, site, siteLayer, width, before = false) =>
      near(taps.subarray(layer * layout.stride + offset, layer * layout.stride + offset + width),
        Array.from({ length: width }, (_, column) => readValue(site, siteLayer, 2, column, before)));
    for (let layer = 0; layer < L; layer += 1) {
      // block_in[0] is block 0's input; block_in[L] is out[L - 1].
      expect(layer, layout.blockIn, layer === 0 ? "resid_pre" : "resid_post", layer === 0 ? 0 : layer - 1, D);
      expect(layer, layout.mid, "resid_mid", layer, D);
      expect(layer, layout.outPre, "resid_post", layer, D, true);
      expect(layer, layout.out, "resid_post", layer, D);
      expect(layer, layout.attnO, "attn.proj", layer, D);
      expect(layer, layout.mlpO, "mlp.proj", layer, D);
      expect(layer, layout.act, "mlp.act", layer, F);
      expect(layer, layout.z, "attn.z", layer, H * HD);
    }
    // Head 1 of layer 1 (a full-attention layer: pattern 2) over keys 0..2 of its KV group.
    const rows = await sites.attentionRows(result.patterns, [{ layer: 1, head: 1 }, { layer: 0, head: 0 }]);
    assert.deepEqual(rows.shape, [2, 3]);
    const softmax = (layer, head, lo) => {
      const scores = [0, 1, 2].map((j) => j < lo ? -Infinity : [0, 1].reduce((total, i) =>
        total + readValue("attn.q_rot", layer, 2, head * HD + i, false) * readValue("attn.k_rot", layer, j, i, false), 0) * 0.25);
      const max = Math.max(...scores);
      const total = scores.reduce((sum, score) => sum + Math.exp(score - max), 0);
      return scores.map((score) => Math.exp(score - max) / total);
    };
    near(rows.data.subarray(0, 3), softmax(1, 1, 0));
    // Layer 0 is local with window 3: position 2 sees 0..2, the whole row.
    near(rows.data.subarray(3, 6), softmax(0, 0, 0));
    await sites.release(result.patterns);
    await assert.rejects(sites.attentionRows(result.patterns, [{ layer: 1, head: 0 }]), /not a resident pattern_capture/u);
  }

  // One replay at a time; a replay fed short does not finish; cancelling frees it.
  {
    const first = await sites.openReplay({ program: null, anatomyPosition: null, activity: null, patternLayers: null, tokenCount: 3 });
    await assert.rejects(
      sites.openReplay({ program: null, anatomyPosition: null, activity: null, patternLayers: null, tokenCount: 3 }),
      (error) => error.code === "REPLAY_BUSY" && error.status === 409,
    );
    await first.forward({ tokenIds: Int32Array.of(0, 1), frame: new Uint8Array(0) });
    await assert.rejects(first.finish(), /REPLAY_INCOMPLETE/u);
    const second = await sites.openReplay({ program: null, anatomyPosition: null, activity: null, patternLayers: null, tokenCount: 3 });
    await second.cancel();
    assert.ok(model.sessions.at(-1).freed);
  }

  // Unit activity runs only through drowse's replay reductions: refused without them; with them
  // the replay runs their wire (reducers on in every forward, the anatomy and pattern reads
  // appended), and finishing decodes the session's state slot.
  {
    const scales = await sites.uploadUnitScales({ dtype: "f32", shape: [L, 2 * F + H], data: new Float32Array(L * (2 * F + H)).fill(1) });
    const activity = { spans: [{ firstRow: 0, rows: 3, firstPosition: 1 }], rowCount: 3, scales, traces: [], populationRow: null };
    await assert.rejects(
      sites.openReplay({ program: null, anatomyPosition: null, activity, patternLayers: null, tokenCount: 4 }),
      (error) => error.code === "UnsupportedBlockError" && /replay reductions/u.test(error.message),
    );
    const decoded = [];
    let freed = 0;
    const reducerWire = {
      json: JSON.stringify({ format: 1, actions: [{ op: "custom_wgsl", site: "blocks.0.mlp.act", source: "", positions: { kind: "all" } }] }),
      buffers: [],
      stateSlot: "drowse.activity",
      mask: () => Uint8Array.of(1),
      reads: () => [],
      free() { freed += 1; },
    };
    const reducing = surface({
      activity: async (input) => {
        assert.equal(input.request.spans, activity.spans);
        assert.equal(input.scales.length, L * (2 * F + H));
        assert.equal((await input.grams()).length, L * H * HD * HD);
        return {
          unsteered: () => reducerWire,
          steered: () => { throw new Error("unsteered replay"); },
          decode(state) {
            decoded.push(Array.from(state));
            return { state: new Float32Array(L * (3 * (F + H))), traces: new Float32Array(0), population: null };
          },
        };
      },
    });
    const scaled = await reducing.uploadUnitScales({ dtype: "f32", shape: [L, 2 * F + H], data: new Float32Array(L * (2 * F + H)).fill(1) });
    model.forwards.length = 0;
    const replay = await reducing.openReplay({ program: null, anatomyPosition: 1, activity: { ...activity, scales: scaled }, patternLayers: null, tokenCount: 4 });
    const session = model.sessions.at(-1);
    session.getState = async (slot) => {
      assert.equal(slot, "drowse.activity");
      return Float32Array.of(7, 8);
    };
    await replay.forward({ tokenIds: Int32Array.of(0, 1, 2, 3), frame: new Uint8Array(0) });
    const result = await replay.finish();
    const hooks = model.prepared.at(-1);
    assert.equal(hooks.wire.actions[0].op, "custom_wgsl");
    assert.ok(hooks.wire.actions.slice(1).every((action) => action.op === "read"));
    assert.ok(model.forwards.every((entry) => entry.mask.every((on) => on === 1)));
    assert.deepEqual(decoded, [[7, 8]]);
    assert.deepEqual(result.activity.state.shape, [L, 3 * (F + H)]);
    assert.ok(hooks.freed && freed === 1 && session.freed);
  }

  // A steered replay: each segment's frame is the prepared program's mask (the reads appended
  // after it always on; an all-zero frame runs every write off and every read on), and the gates
  // score from the segment's last chunk.
  {
    const both = { prompt: true, generated: true, thinking: true, response: true, first_n: null, after_n: null, gate: null };
    const factors = new core.WhitenerFactors();
    const identity = Float64Array.from({ length: 16 }, (_, index) => (index % 5 === 0 ? 1 : 0));
    for (const layer of [0, 1]) factors.addLayer(layer, [0, 0, 0, 0], identity, [1, 1, 1, 1], 1e-3);
    const composer = new core.Composer(2, { 0: [0, 0, 0, 0], 1: [0, 0, 0, 0] }, factors.finish());
    composer.addVector("a", { 0: [1, 0, 0, 0], 1: [1, 0, 0, 0] }, 0.8, { control: { ...both, prompt: false } });
    composer.addVector("b", { 0: [0, 1, 0, 0], 1: [0, 1, 0, 0] }, 0.5, {
      control: { ...both, gate: { probe: "neuron/L1n0", op: ">=", threshold: 0.5 } },
    });
    const program = composer.finish();
    const gate = new core.UnitGate("neuron", [1, 1]);
    const replayProgram = blockSites.melatoninReplayProgram({ program, gates: { units: new Map([["neuron/L1n0", gate]]) } });
    assert.equal(replayProgram.controls.length, 3);
    model.forwards.length = 0;
    const replay = await sites.openReplay({ program: replayProgram, anatomyPosition: 3, activity: null, patternLayers: null, tokenCount: 5 });
    const prefill = replayProgram.frame(true, false, 0, null);
    const scored = await replay.forward({ tokenIds: Int32Array.of(0, 1, 2), frame: Uint8Array.from(prefill) });
    const silent = new Uint8Array(3);
    await replay.forward({ tokenIds: Int32Array.of(3), frame: silent });
    await replay.forward({ tokenIds: Int32Array.of(4), frame: Uint8Array.from(replayProgram.frame(false, false, 2, scored.gateScores)) });
    await replay.finish();
    const hooks = model.prepared.at(-1);
    const wire = program.toMelatoninWire({ dModel: D, layers: [{ headDim: HD }, { headDim: HD }] }, {});
    const programActions = JSON.parse(wire.json).actions.length;
    const extra = hooks.wire.actions.length - programActions;
    assert.ok(extra > 0 && hooks.wire.actions.slice(programActions).every((action) => action.op === "read"));
    const withExtras = (mask) => [...Array.from(mask, Number), ...new Array(extra).fill(1)];
    const readOnly = JSON.parse(wire.json).actions.map((action) => (["read", "read_units", "cache"].includes(action.op) ? 1 : 0));
    assert.deepEqual(model.forwards.map((entry) => entry.mask), [
      withExtras(wire.mask(Uint8Array.from(prefill))),
      withExtras(wire.mask(Uint8Array.from(prefill))),
      withExtras(readOnly),
      withExtras(wire.mask(Uint8Array.from(replayProgram.frame(false, false, 2, scored.gateScores)))),
    ]);
    // The gate read the last chunk's last row (position 2) of neuron 0 at layer 1, before the
    // writes.
    const [key] = Object.keys(scored.gateScores);
    assert.equal(scored.gateScores[key], gate.value([Math.fround(readValue("mlp.act", 1, 2, 0, true))]));
    wire.free();
    program.free();
  }

  // Weight reads: a neuron's write (γ_mo ⊙ W_down[:, n]) and unit-norm reads (γ_mi ⊙ gate, up), a
  // head's write (γ_ao ⊙ W_O columns, [d, hd]) and its gram, the write scores through the GPU
  // product.
  {
    const unit = [{ kind: "neuron", layer: 1, index: 2 }];
    const weights = await model.neuronWeights(1, [2]);
    const mo = (await model.normWeights("blocks.1.mlp.post_norm")).weight;
    near((await sites.unitWeightRows("neuron_write", unit)).data, Array.from({ length: D }, (_, i) => mo[i] * weights.down[i]));
    const reads = (await sites.unitWeightRows("neuron_read", unit)).data;
    for (const part of [0, 1]) {
      const row = reads.subarray(part * D, (part + 1) * D);
      near([Math.hypot(...row)], [1]);
    }
    const head = await model.headWeights(0, [1]);
    const ao = (await model.normWeights("blocks.0.attn.post_norm")).weight;
    const write = Array.from({ length: D * HD }, (_, at) => ao[Math.floor(at / HD)] * head.o[(at % HD) * D + Math.floor(at / HD)]);
    near((await sites.unitWeightRows("head_write", [{ kind: "head", layer: 0, index: 1 }])).data, write);
    const gram = Array.from({ length: HD * HD }, (_, at) => {
      const [a, c] = [Math.floor(at / HD), at % HD];
      return Array.from({ length: D }, (_, i) => write[i * HD + a] * write[i * HD + c]).reduce((x, y) => x + y, 0);
    });
    near((await sites.headWriteGrams([{ layer: 0, head: 1 }])).data, gram);
    const x = { dtype: "f32", shape: [1, 1, D], data: Float32Array.of(1, -1, 0.5, 2) };
    const all = await model.neuronWeights(1, [0, 1, 2]);
    near((await sites.layerWriteScores(x, Int32Array.of(1))).data,
      [0, 1, 2].map((n) => Array.from({ length: D }, (_, i) => x.data[i] * mo[i] * all.down[n * D + i]).reduce((a, b) => a + b, 0)));
    assert.ok(context.calls > 0);
  }

  // Vocabulary reads: every token's logit of a residual row is lm_head over the final norm's
  // output, patched in for placeholder tokens.
  {
    const row = Float32Array.of(0.5, -1, 2, 0.25);
    const { weight, eps } = await model.normWeights("norm_final");
    const scale = 1 / Math.sqrt(row.reduce((sum, v) => sum + v * v, 0) / D + eps);
    const unembed = await model.unembedRows([0, 1, 2, 3, 4, 5]);
    const logits = Array.from({ length: V }, (_, v) => Array.from({ length: D }, (_, i) => unembed[v * D + i] * row[i] * scale * weight[i]).reduce((a, b) => a + b, 0));
    const read = await sites.vocabTokenLogits({ dtype: "f32", shape: [1, D], data: row }, { dtype: "i32", shape: [1, 2], data: Int32Array.of(4, 1) });
    near(read.logits.data, [logits[4], logits[1]]);
    const max = Math.max(...logits);
    near(read.logSumExp.data, [max + Math.log(logits.reduce((sum, v) => sum + Math.exp(v - max), 0))]);
    const patch = model.forwards.at(-1).hooks.wire.actions[0];
    assert.deepEqual([patch.op, patch.site, patch.alpha], ["patch", "norm_final", 1]);
  }

  // Teacher-forced scoring: prefill-sized chunks on a fresh session, logits only where a position
  // predicts a scored token, the steering at rest; the log-softmax at each predictor.
  {
    model.forwards.length = 0;
    const engine = { model, prefillChunkSize: 2, vocabSize: V };
    const [scores, empty] = await scoreSequences(engine, { sequences: [[0, 1, 2, 3, 4], [5, 5]], cuts: [2, 2], hookProgram: null });
    assert.deepEqual(empty, []);
    assert.deepEqual(model.forwards.map((entry) => [entry.ids, entry.first, entry.logits]), [
      [[0, 1], 0, { positions: [1] }],
      [[2, 3], 2, { positions: [0, 1] }],
    ]);
    const logprob = (position, token) => {
      const row = Array.from({ length: V }, (_, v) => Math.fround(value(position * 17 + v * 3) * 4));
      const max = Math.max(...row);
      return row[token] - max - Math.log(row.reduce((sum, v) => sum + Math.exp(v - max), 0));
    };
    near(scores, [logprob(1, 2), logprob(2, 3), logprob(3, 4)]);
    assert.ok(model.sessions.at(-1).freed);
    await assert.rejects(
      scoreSequences(engine, { sequences: [[0, 9]], cuts: [1], hookProgram: null }),
      (error) => error.code === "INVALID_REPLAY_REQUEST",
    );
  }
  console.log("melatonin block sites: ok");
} finally {
  await server.close();
}
