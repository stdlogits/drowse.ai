// The melatonin host loop against a scripted model: chunked prefill, the decode loop's stream and
// terminals, the forced prefix, the stop flag, and steering's frames, masks and one-forward gate
// lag through a real drowse-core program. Also the runtime's error mapping.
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

// A toy vocabulary: 5 and 6 are the two bytes of "é"; 7 is EOS.
const VOCAB = [[0x61], [0x62], [0x63], [0x20], [0x78], [0xc3], [0xa9], []];
const EOS = 7;
const utf8 = new TextDecoder("utf-8");
const decode = (ids) => utf8.decode(new Uint8Array(ids.flatMap((id) => VOCAB[id])));
const encode = (text) => [...text].map((char) => VOCAB.findIndex((bytes) => bytes.length === 1 && bytes[0] === char.charCodeAt(0)));

/** A model port that records each forward and answers from a script: `next(step)` is the token the
 *  logits favour after `step` decode forwards, `unit(forward)` the value its unit reads return. */
class ScriptedModel {
  constructor({ next, unit = () => 0, layers = 2, hidden = 4 }) {
    this.info = { num_layers: layers, hidden_size: hidden, vocab_size: VOCAB.length, model_type: "toy", max_position_embeddings: 64 };
    this.next = next;
    this.unit = unit;
    this.forwards = [];
    this.prepared = [];
  }

  sites() {
    const sites = [];
    for (let layer = 0; layer < this.info.num_layers; layer += 1) {
      sites.push({ name: `blocks.${layer}.resid_post`, layer, unit_width: null });
      sites.push({ name: `blocks.${layer}.attn.z`, layer, unit_width: 2 });
      sites.push({ name: `blocks.${layer}.mlp.act`, layer, unit_width: 1 });
    }
    return sites;
  }

  async neuronWeights(_layer, ids) {
    const down = new Float32Array(ids.length * this.info.hidden_size);
    down.fill(0.5);
    return { dModel: this.info.hidden_size, down };
  }

  prepareHooksFromWire(json, buffers) {
    const hooks = {
      wire: JSON.parse(json),
      buffers,
      masks: [],
      freed: false,
      setActive(mask) { this.masks.push(Array.from(mask, Number)); },
      free() { this.freed = true; },
    };
    this.prepared.push(hooks);
    return hooks;
  }

  async forward(ids, hooks, logits) {
    const index = this.forwards.length;
    const decodeSteps = this.forwards.filter((entry) => entry.logits === "last").length;
    this.forwards.push({ ids: [...ids], logits, mask: hooks?.masks.at(-1) ?? null });
    const reads = {};
    for (const action of hooks?.wire.actions ?? []) {
      if (action.op !== "read" && action.op !== "read_units") continue;
      const value = this.unit(index);
      const rows = action.positions?.kind === "all" ? ids.length : 1;
      const width = action.indices?.length ?? this.info.hidden_size;
      reads[action.tag] = { data: new Float32Array(rows * width).fill(value), shape: [rows, width] };
    }
    if (logits === "none") return { logits: null, reads };
    const out = new Float32Array(VOCAB.length).fill(-4);
    out[this.next(decodeSteps)] = 4;
    return { logits: out, reads };
  }
}

function engineFor(model, PreparedSteering, { chunk = 2, maxSequence = 64 } = {}) {
  let steering = null;
  return {
    vocabSize: VOCAB.length,
    maxSequence,
    prefillChunkSize: chunk,
    stopTokenIds: new Set([EOS]),
    specialTokenIds: [EOS],
    promptTokenIds(input) {
      assert.equal(input.kind, "raw");
      return encode(input.prompt);
    },
    decode,
    resetSession() { model.resets = (model.resets ?? 0) + 1; },
    forward: (ids, hooks, logits) => model.forward(ids, hooks, logits),
    async prepareSteering(compiled) {
      steering ??= await PreparedSteering.prepare(model, compiled.program, compiled.gates, { record: true });
      return steering;
    },
    get steering() { return steering; },
  };
}

async function run(stream, engine, plan, stopAfter = Infinity) {
  const tokens = [];
  const result = await stream(engine, plan, (token) => { tokens.push(token); }, () => tokens.length >= stopAfter);
  return { tokens, result };
}

try {
  const { streamMelatoninGeneration } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/melatoninGeneration.ts");
  const { PreparedSteering } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/steering.ts");
  const { loadDrowseCore } = await server.ssrLoadModule("/src/hosted/runtime/drowseCore.ts");
  const errors = await server.ssrLoadModule("/src/hosted/runtime/melatonin/errors.ts");
  const core = await loadDrowseCore();
  const greedy = { temperature: 0, max_tokens: 16 };

  // Unsteered greedy: a five-token prompt prefills in chunks of two, logits only on the last; each
  // decode forward feeds the token just emitted; EOS ends the reply uncounted and unseen.
  {
    const script = [0, 1, 2, EOS];
    const model = new ScriptedModel({ next: (step) => script[step] });
    const { tokens, result } = await run(streamMelatoninGeneration, engineFor(model, PreparedSteering), {
      input: { kind: "raw", prompt: "abcab" },
      sampling: greedy,
    });
    assert.deepEqual(model.forwards.map((entry) => entry.logits), ["none", "none", "last", "last", "last", "last"]);
    assert.deepEqual(model.forwards.map((entry) => entry.ids), [[0, 1], [2, 0], [1], [0], [1], [2]]);
    assert.equal(model.resets, 1);
    assert.deepEqual(tokens.map((token) => token.text), ["a", "b", "c"]);
    assert.deepEqual(tokens.map((token) => token.rawIndex), [0, 1, 2]);
    assert.ok(tokens.every((token) => token.logprob === 0 && token.thinking === false));
    assert.equal(result.text, "abc");
    assert.equal(result.terminalReason, "eos");
    assert.equal(result.finishReason, "stop");
    assert.deepEqual(result.usage, { promptTokens: 5, completionTokens: 3, totalTokens: 8 });
    assert.equal(result.meanLogprob, 0);
  }

  // The length limit: the last token is emitted without a forward after it.
  {
    const model = new ScriptedModel({ next: () => 4 });
    const { tokens, result } = await run(streamMelatoninGeneration, engineFor(model, PreparedSteering), {
      input: { kind: "raw", prompt: "a" },
      sampling: { temperature: 0, max_tokens: 3 },
    });
    assert.equal(tokens.length, 3);
    assert.equal(result.terminalReason, "length");
    assert.equal(model.forwards.length, 1 + 2);
  }

  // A stop sequence holds back its text and ends the reply.
  {
    const script = [0, 3, 1, 2, 0, 0];
    const model = new ScriptedModel({ next: (step) => script[step] });
    const { result } = await run(streamMelatoninGeneration, engineFor(model, PreparedSteering), {
      input: { kind: "raw", prompt: "a" },
      sampling: { ...greedy, stop: ["bc"] },
    });
    assert.equal(result.text, "a ");
    assert.equal(result.terminalReason, "stop_sequence");
    assert.equal(result.finishReason, "stop_sequence");
  }

  // A split UTF-8 character: the first byte's token carries no text, the second the whole "é".
  {
    const script = [5, 6, 0, EOS];
    const model = new ScriptedModel({ next: (step) => script[step] });
    const raw = [];
    const { tokens, result } = await run(streamMelatoninGeneration, engineFor(model, PreparedSteering), {
      input: { kind: "raw", prompt: "a" },
      sampling: greedy,
      onRawToken: (row) => { raw.push(row.text); },
    });
    assert.deepEqual(raw, ["", "é", "a"]);
    assert.deepEqual(tokens.map((token) => token.text), ["é", "a"]);
    assert.deepEqual(tokens.map((token) => token.rawIndex), [1, 2]);
    assert.equal(result.text, "éa");
    assert.equal(result.usage.completionTokens, 3);
  }

  // The stop flag ends the reply between tokens as an external stop.
  {
    const model = new ScriptedModel({ next: () => 1 });
    const { tokens, result } = await run(streamMelatoninGeneration, engineFor(model, PreparedSteering), {
      input: { kind: "raw", prompt: "a" },
      sampling: greedy,
    }, 2);
    assert.equal(tokens.length, 2);
    assert.equal(result.terminalReason, "external_stop");
    assert.equal(result.finishReason, "cancelled");
  }

  // The forced prefix is emitted in place of the sampled token at the same step, each scored under
  // the sampler's support (greedy's is the argmax alone, so a forced off-argmax token has no
  // finite logprob).
  {
    const model = new ScriptedModel({ next: () => 0 });
    const { tokens } = await run(streamMelatoninGeneration, engineFor(model, PreparedSteering), {
      input: { kind: "raw", prompt: "a" },
      sampling: { temperature: 0, max_tokens: 3 },
      replay: { forcedPrefixTokenIds: [2, 1] },
    });
    assert.deepEqual(tokens.map((token) => token.tokenId), [2, 1, 0]);
    assert.equal(tokens[0].replayScore.forcedTokenId, 2);
    assert.equal(tokens[0].replayScore.sampledTokenId, 0);
    assert.equal(tokens[0].logprob, null);
    assert.equal(tokens[2].replayScore.forcedTokenId, null);
    assert.deepEqual(model.forwards.slice(1).map((entry) => entry.ids), [[2], [1]]);
  }

  // Position-targeted steering and chat prompts are refused, not run unsteered.
  {
    const model = new ScriptedModel({ next: () => 0 });
    await assert.rejects(
      streamMelatoninGeneration(engineFor(model, PreparedSteering), {
        input: { kind: "raw", prompt: "a" },
        sampling: greedy,
        position_spans: [{ start: 0, end: 1 }],
      }, () => {}),
      (error) => error.code === "STEERING_POSITIONS_UNAVAILABLE",
    );
    assert.equal(model.forwards.length, 0);
  }

  // Steering: a vector on the generated phase only, and a second gated on a neuron's reading. Each
  // forward's frame comes from its phase and the previous forward's score (prefill opens no gate),
  // and the mask set on the prepared program before the forward is the wire's mask of that frame.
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
    // The neuron reads 1, 0, 1, 1, 0 … on successive forwards (prefill is forward 0).
    const units = [1, 0, 1, 1, 0, 0, 0, 0];
    const model = new ScriptedModel({ next: (step) => (step < 4 ? 1 : EOS), unit: (forward) => units[forward] });
    const engine = engineFor(model, PreparedSteering, { chunk: 8 });
    const compiled = { program, gates: { units: new Map([["neuron/L1n0", gate]]) } };
    const { tokens } = await run(streamMelatoninGeneration, engine, {
      input: { kind: "raw", prompt: "ab" },
      sampling: greedy,
      hookProgram: compiled,
    });
    assert.equal(tokens.length, 4);
    const records = engine.steering.records;
    assert.equal(records.length, model.forwards.length);
    assert.deepEqual(records.map((record) => [record.prefill, record.genStep]), [[true, 0], [false, 1], [false, 2], [false, 3], [false, 4]]);
    const fired = records.map((record) => record.frame);
    // The frame is per control, `controls[0]` always on: "a"'s is off in prefill and on after,
    // "b"'s fires iff the last forward read ≥ 0.5 (prefill opens no gate).
    assert.equal(program.controls.length, 3);
    assert.equal(program.controls[2].gate.probe, "neuron/L1n0");
    const expected = [1, 0, 1, 1, 0].map((_, index) => index === 0
      ? [true, false, false]
      : [true, true, gate.value([units[index - 1]]) >= 0.5]);
    assert.deepEqual(fired, expected);
    assert.deepEqual(records[0].scores, null);
    assert.deepEqual(records[1].scores, { [engine.steering.gateKeys[0]]: gate.value([1]) });
    const wire = program.toMelatoninWire({ dModel: 4, layers: [{ headDim: 2 }, { headDim: 2 }] }, {});
    for (const [index, entry] of model.forwards.entries()) {
      assert.deepEqual(entry.mask, Array.from(wire.mask(Uint8Array.from(fired[index], Number)), Number));
    }
    wire.free();
    // The prepared program is the engine's to keep; a new generation resets its scores.
    model.forwards.length = 0;
    await run(streamMelatoninGeneration, engine, { input: { kind: "raw", prompt: "ab" }, sampling: greedy, hookProgram: compiled });
    assert.deepEqual(engine.steering.records[0].scores, null);
    assert.equal(model.prepared.length, 1);
  }

  // Error mapping: a core error carries native drowse's status; a lost device ends the session.
  {
    const parse = (() => {
      try {
        core.parseExpr("0.5 *** nope", null);
      } catch (error) {
        return error;
      }
      return null;
    })();
    if (parse !== null) {
      const mapped = errors.coreFailure(parse);
      assert.equal(mapped.status, 400);
      assert.equal(mapped.recoverable, true);
      assert.match(mapped.code, /^[A-Z_]+$/u);
    }
    const kinds = { steering_composition: 422, unknown_manifold_label: 404, unsupported_probe_channel: 400, runtime: 500 };
    for (const [kind, status] of Object.entries(kinds)) {
      const mapped = errors.coreFailure(Object.assign(new Error("x"), { kind, name: "SteeringCompositionError" }));
      assert.equal(mapped.status, status, kind);
      assert.equal(mapped.recoverable, status < 500, kind);
    }
    const lost = errors.melatoninFailure(new Error("GPU device was lost: destroyed"), "MELATONIN_FORWARD_FAILED");
    assert.equal(lost.code, "WEBGPU_DEVICE_LOST");
    assert.ok(errors.endsDevice(lost));
    const oom = errors.melatoninFailure(new Error("Out of memory while allocating buffer"), "MELATONIN_FORWARD_FAILED");
    assert.equal(oom.code, "WEBGPU_OUT_OF_MEMORY");
    const other = errors.melatoninFailure(new Error("bad tensor"), "MODEL_LOAD_FAILED");
    assert.deepEqual([other.code, other.status, other.recoverable], ["MODEL_LOAD_FAILED", 500, false]);
    const coded = Object.assign(new Error("x"), { code: "KEEP", status: 409 });
    assert.equal(errors.melatoninFailure(coded, "OTHER"), coded);
  }

  console.log("melatonin generation: ok");
} finally {
  await server.close();
}
