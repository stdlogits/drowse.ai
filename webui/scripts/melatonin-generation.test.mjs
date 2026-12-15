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
    renderPrompt(plan) {
      assert.equal(plan.input.kind, "raw");
      return { ids: encode(plan.input.prompt), thinking: false };
    },
    decode,
    resetSession() { model.resets = (model.resets ?? 0) + 1; },
    forward: (ids, hooks, logits) => model.forward(ids, hooks, logits),
    async prepareSteering(compiled, extraActions = []) {
      steering ??= await PreparedSteering.prepare(model, compiled?.program ?? null, compiled?.gates ?? {}, {
        record: true,
        extraReads: extraActions,
      });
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

  // Position targeting needs a steering program.
  {
    const model = new ScriptedModel({ next: () => 0 });
    await assert.rejects(
      streamMelatoninGeneration(engineFor(model, PreparedSteering), {
        input: { kind: "raw", prompt: "a" },
        sampling: greedy,
        position_spans: [[0, 1]],
      }, () => {}),
      (error) => error.code === "STEERING_PROGRAM_REQUIRED",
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
    // The frame is per control, `controls[0]` always on (fire code 1): "a"'s fires on the
    // prefill's last row alone (2: that row samples the first token) and on every decode step
    // after, "b"'s fires iff the last forward read ≥ 0.5 (prefill opens no gate).
    assert.equal(program.controls.length, 3);
    assert.equal(program.controls[2].gate.probe, "neuron/L1n0");
    assert.deepEqual(records.map((record) => record.endsPrompt), [true, false, false, false, false]);
    const expected = [1, 0, 1, 1, 0].map((_, index) => index === 0
      ? [1, 2, 0]
      : [1, 1, gate.value([units[index - 1]]) >= 0.5 ? 1 : 0]);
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
    // A chunked prefill: only the last chunk ends the prompt, so "a" stays off before it.
    const chunked = engineFor(new ScriptedModel({ next: () => EOS, unit: () => 0 }), PreparedSteering, { chunk: 4 });
    await run(streamMelatoninGeneration, chunked, { input: { kind: "raw", prompt: "abcabc" }, sampling: greedy, hookProgram: compiled });
    assert.deepEqual(
      chunked.steering.records.map((record) => [record.endsPrompt, record.rows, record.frame]),
      [[false, 4, [1, 0, 0]], [true, 2, [1, 2, 0]]],
    );
  }

  // Position spans: the prefill splits at every span boundary (and at the chunk size); a forward
  // outside the spans runs with every write off and every read on (its gates still score), one
  // inside with the wire's mask of its frame; a decode forward is in or out by the position of
  // the token it feeds.
  {
    const both = { prompt: true, generated: true, thinking: true, response: true, first_n: null, after_n: null, gate: null };
    const factors = new core.WhitenerFactors();
    const identity = Float64Array.from({ length: 16 }, (_, index) => (index % 5 === 0 ? 1 : 0));
    for (const layer of [0, 1]) factors.addLayer(layer, [0, 0, 0, 0], identity, [1, 1, 1, 1], 1e-3);
    const composer = new core.Composer(2, { 0: [0, 0, 0, 0], 1: [0, 0, 0, 0] }, factors.finish());
    composer.addVector("a", { 0: [1, 0, 0, 0], 1: [1, 0, 0, 0] }, 0.8, { control: both });
    composer.addVector("b", { 0: [0, 1, 0, 0], 1: [0, 1, 0, 0] }, 0.5, {
      control: { ...both, gate: { probe: "neuron/L1n0", op: ">=", threshold: 0.5 } },
    });
    const program = composer.finish();
    const gate = new core.UnitGate("neuron", [1, 1]);
    const model = new ScriptedModel({ next: (step) => (step < 3 ? 1 : EOS), unit: () => 1 });
    const engine = engineFor(model, PreparedSteering, { chunk: 4 });
    const { tokens } = await run(streamMelatoninGeneration, engine, {
      input: { kind: "raw", prompt: "abcabc" },
      sampling: greedy,
      hookProgram: { program, gates: { units: new Map([["neuron/L1n0", gate]]) } },
      position_spans: [[1, 3], [7, 8]],
    });
    assert.equal(tokens.length, 3);
    // Prompt positions 0..5 split at 1, 3 (spans) and 4 (chunk); decode feeds positions 6, 7, 8.
    assert.deepEqual(model.forwards.map((entry) => entry.ids), [[0], [1, 2], [0], [1, 2], [1], [1], [1]]);
    const wire = program.toMelatoninWire({ dModel: 4, layers: [{ headDim: 2 }, { headDim: 2 }] }, {});
    const silent = JSON.parse(wire.json).actions.map((action) => (action.op === "read" || action.op === "read_units" ? 1 : 0));
    assert.ok(silent.includes(1) && silent.includes(0));
    const records = engine.steering.records;
    const inside = [false, true, false, false, false, true, false];
    for (const [index, entry] of model.forwards.entries()) {
      const expected = inside[index]
        ? Array.from(wire.mask(Uint8Array.from(records[index].frame, Number)), Number)
        : silent;
      assert.deepEqual(entry.mask, expected, `forward ${index}`);
      if (!inside[index]) assert.ok(records[index].frame.every((value) => value === 0));
    }
    // The gate scored through the silent forwards: the in-span decode forward's frame opens it.
    assert.deepEqual(records[5].frame, [1, 1]);
    wire.free();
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

  // Prompt ids: drowse-core's segments, a special one as its single id, the rest tokenized one by
  // one; the post-processor's BOS only when the render asks for special tokens; the last
  // segment's thinking state is decode's.
  {
    const prompts = await server.ssrLoadModule("/src/hosted/runtime/melatonin/promptIds.ts");
    const added = new Map([["<bos>", 2], ["<start_of_turn>", 105], ["<end_of_turn>", 106]]);
    const tokenizer = {
      encode: (text) => [...text].map((char) => 1000 + char.codePointAt(0)),
      tokenId: (content) => added.get(content) ?? null,
      bosTokenId: 2,
    };
    const grammar = core.builtinGrammar("gemma3");
    const format = { kind: "grammar", grammar };
    const chat = {
      input: { kind: "chat", messages: [{ role: "system", content: "Be brief." }, { role: "user", content: "Hi" }] },
    };
    const rendered = prompts.renderPromptIds(chat, format, core, tokenizer);
    const text = (value) => [...value].map((char) => 1000 + char.codePointAt(0));
    assert.deepEqual(rendered.ids, [2, 105, ...text("user\nBe brief.\n\nHi"), 106, ...text("\n"), 105, ...text("model\n")]);
    assert.equal(rendered.thinking, false);
    // A cast label heads its turn, and generating into the user seat opens that seat.
    const cast = prompts.renderPromptIds({
      input: { kind: "chat", messages: [{ role: "user", content: "Hi", name: "alice" }, { role: "assistant", content: "Yo", name: "bob" }] },
      generationSeat: "user",
      generationRoleName: "alice",
    }, format, core, tokenizer);
    assert.deepEqual(cast.ids.slice(-1 - "alice\n".length), [105, ...text("alice\n")]);
    // A base model's markers render takes the post-processor's BOS; raw text takes it too.
    assert.deepEqual(prompts.renderPromptIds(chat, { kind: "markers" }, core, tokenizer).ids.slice(0, 1), [2]);
    assert.deepEqual(prompts.renderPromptIds({ input: { kind: "raw", prompt: "ab" } }, format, core, tokenizer).ids, [2, ...text("ab")]);
    assert.deepEqual(
      prompts.renderPromptIds({ input: { kind: "raw", prompt: "ab" } }, format, core, { ...tokenizer, bosTokenId: null }).ids,
      text("ab"),
    );
    // A special segment the vocabulary lacks, and a system message after the first, refuse.
    assert.throws(
      () => prompts.renderPromptIds(chat, format, core, { ...tokenizer, tokenId: () => null }),
      (error) => error.code === "PROMPT_SPECIAL_TOKEN_UNKNOWN" && error.status === 422,
    );
    assert.throws(
      () => prompts.renderPromptIds({
        input: { kind: "chat", messages: [{ role: "user", content: "a" }, { role: "system", content: "b" }] },
      }, format, core, tokenizer),
      (error) => error.code === "SCENE_RENDER_UNSUPPORTED",
    );
    // Qwen3's think pair arrives as single ids: thinking off pre-fills an empty block, thinking on
    // leaves the turn open for the model's own `<think>`; decode starts in the response either way.
    const qwen = { kind: "grammar", grammar: core.builtinGrammar("qwen3") };
    const qwenTokenizer = {
      ...tokenizer,
      tokenId: (content) => ({ "<|im_start|>": 151644, "<|im_end|>": 151645, "<think>": 151667, "</think>": 151668 })[content] ?? null,
    };
    const hi = { kind: "chat", messages: [{ role: "user", content: "Hi" }] };
    const off = prompts.renderPromptIds({ input: hi, thinking: false }, qwen, core, qwenTokenizer);
    const on = prompts.renderPromptIds({ input: hi, thinking: true }, qwen, core, qwenTokenizer);
    assert.deepEqual(off.ids.slice(-6), [151667, ...text("\n\n"), 151668, ...text("\n\n")]);
    assert.ok(!on.ids.includes(151667));
    assert.equal(off.thinking, false);
    assert.equal(on.thinking, false);
    // Gemma 3's seats share one close, which EOS already ends on: no seat adds a stop string.
    assert.deepEqual(prompts.seatStops({ input: chat.input, generationSeat: "user" }, format, core, ["x"]), ["x"]);
    assert.deepEqual(prompts.seatStops({ input: chat.input }, format, core, ["x"]), ["x"]);
    assert.equal(prompts.grammarName("gemma3_text"), "gemma3");
    assert.equal(prompts.grammarName("gpt2"), null);
  }

  // Stop ids follow native drowse's `chat_eos_ids`: the generation config's EOS when the checkpoint
  // has one (config.json's only without it), the tokenizer's EOS and every end-of-turn token; BOS is
  // what the post-processor's template prepends.
  {
    const { tokenizerSettings } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/melatoninRuntime.ts");
    const tokenizerJson = JSON.stringify({
      added_tokens: [
        { id: 1, content: "<eos>", special: true },
        { id: 2, content: "<bos>", special: true },
        { id: 106, content: "<end_of_turn>", special: true },
      ],
      post_processor: { type: "TemplateProcessing", single: [{ SpecialToken: { id: "<bos>" } }, { Sequence: { id: "A" } }] },
      model: { vocab: {} },
    });
    const gemma = tokenizerSettings(tokenizerJson, JSON.stringify({ eos_token: "<end_of_turn>", chat_template: "x" }), JSON.stringify({ eos_token_id: 1 }), JSON.stringify({ top_k: 64 }), null);
    assert.deepEqual(gemma.eosTokenIds, [106]);
    assert.equal(gemma.bosTokenId, 2);
    assert.equal(gemma.baseModel, false);
    assert.equal(gemma.addedTokens.get("<end_of_turn>"), 106);
    const bare = tokenizerSettings(tokenizerJson, null, JSON.stringify({ eos_token_id: 1 }), null, null);
    assert.deepEqual(bare.eosTokenIds, [1, 106]);
    assert.equal(bare.baseModel, true);
    // An MLC repository's mlc-chat-config.json stands in for config.json (mlc_q4_torch builds the
    // oracle's config from it), so its EOS list counts.
    const mlcGemma = tokenizerSettings(tokenizerJson, JSON.stringify({ eos_token: "<eos>", chat_template: "x" }), JSON.stringify({ model_type: "gemma3_text", eos_token_id: [1, 106] }), null, null);
    assert.deepEqual(mlcGemma.eosTokenIds, [1, 106]);
    // tokenizer_config.json's added_tokens_decoder adds what tokenizer.json leaves out, as
    // AutoTokenizer merges it (Qwen3.5's think pair).
    const qwen = tokenizerSettings(
      JSON.stringify({ added_tokens: [{ id: 10, content: "<|im_end|>", special: true }], model: { vocab: {} } }),
      JSON.stringify({ chat_template: "x", added_tokens_decoder: {
        10: { content: "<|im_end|>", special: true },
        11: { content: "<think>", special: false },
        12: { content: "</think>", special: false },
        13: { content: "<|vision_pad|>", special: true },
      } }),
      JSON.stringify({ eos_token_id: 10 }), null, null,
    );
    assert.equal(qwen.addedTokens.get("<think>"), 11);
    assert.equal(qwen.addedTokens.get("</think>"), 12);
    assert.deepEqual(qwen.specialTokenIds, [10, 13]);
    assert.deepEqual(qwen.eosTokenIds, [10]);
  }

  // An MLC repository is told apart by its tensor cache, as melatonin's loader tells it.
  {
    const { BlobWeightSource, isMlcRepository } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/melatoninRuntime.ts");
    const blob = (text) => new Blob([text]);
    assert.equal(await isMlcRepository(new BlobWeightSource(new Map([["tensor-cache.json", blob("{}")], ["mlc-chat-config.json", blob("{}")]]))), true);
    assert.equal(await isMlcRepository(new BlobWeightSource(new Map([["config.json", blob("{}")]]))), false);
    const readOnly = { readText: async (path) => { if (path === "tensor-cache.json") return "{}"; throw new Error("missing"); } };
    assert.equal(await isMlcRepository(readOnly), true);
    assert.equal(await isMlcRepository({ readText: async () => { throw new Error("missing"); } }), false);
  }

  // Fitting capture renders a closed transcript and pools at the last content token, as native
  // drowse's `_render_capture_text` and `last_content_index` do.
  {
    const { captureScene, plainCaptureIds, plainCaptureText, lastContentIndex } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/promptIds.ts");
    const row = {
      system: "Answer in one short paragraph.",
      messages: [
        { role: "user", content: "Hi" },
        { role: "assistant", content: "Hello.", roleName: "narrator" },
        { role: "user", content: "How cold is it?" },
        { role: "assistant", content: "Freezing.", roleName: "narrator" },
      ],
    };
    assert.deepEqual(captureScene(row), {
      system: "Answer in one short paragraph.",
      turns: [
        { seat: "user", text: "Hi", label: null },
        { seat: "assistant", text: "Hello.", label: "narrator" },
        { seat: "user", text: "How cold is it?", label: null },
        { seat: "assistant", text: "Freezing.", label: "narrator" },
      ],
      genSeat: null,
      genThinking: false,
    });
    assert.equal(plainCaptureText(row), "Answer in one short paragraph.\nHi\nHello.\nHow cold is it?\nFreezing.");
    // A base row takes the tokenizer's BOS, as base generation does; a tokenizer without one adds nothing.
    const letters = { encode: (text) => [...text].map((character) => character.charCodeAt(0)) };
    assert.deepEqual(plainCaptureIds(row, { ...letters, bosTokenId: 2 }).slice(0, 3), [2, 65, 110]);
    assert.deepEqual(plainCaptureIds(row, { ...letters, bosTokenId: null }).slice(0, 2), [65, 110]);
    assert.throws(() => captureScene({ system: "", messages: [{ role: "user", content: "x" }] }), /assistant's response/);
    // 9 is a closing special, 0 a newline the template appends after it: both are trimmed.
    const pieces = new Map([[0, "\n"], [5, "Freezing"], [6, "."], [9, "<|im_end|>"]]);
    const decode = (id) => pieces.get(id) ?? "x";
    assert.equal(lastContentIndex([5, 6, 9, 0], new Set([9]), decode), 1);
    // Whitespace before the close stays content (its state predicts the close).
    assert.equal(lastContentIndex([5, 0, 9], new Set([9]), decode), 1);
    // Trailing whitespace with no close before it is content too.
    assert.equal(lastContentIndex([5, 6, 0], new Set([9]), decode), 2);
    assert.equal(lastContentIndex([9, 9], new Set([9]), decode), 0);
    assert.equal(lastContentIndex([], new Set(), decode), 0);
  }

  // Prefix reuse: the session keeps the prompt positions the last generation's prefill wrote in
  // forwards of more than four tokens, under the same prefill identity; the next generation
  // truncates to what it shares with them and prefills from there to the chunk grid and on it, so
  // its last forward is the fresh prefill's, and its first is never a matrix-vector one where the
  // fresh prefill's is not.
  {
    const { SessionPrefix, prefillIdentity, reusableStart } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/sessionPrefix.ts");
    const both = { prompt: true, generated: true, thinking: true, response: true, first_n: null, after_n: null, gate: null };
    const vectorProgram = (alpha) => {
      const factors = new core.WhitenerFactors();
      const identity = Float64Array.from({ length: 16 }, (_, index) => (index % 5 === 0 ? 1 : 0));
      for (const layer of [0, 1]) factors.addLayer(layer, [0, 0, 0, 0], identity, [1, 1, 1, 1], 1e-3);
      const composer = new core.Composer(2, { 0: [0, 0, 0, 0], 1: [0, 0, 0, 0] }, factors.finish());
      composer.addVector("a", { 0: [1, 0, 0, 0], 1: [1, 0, 0, 0] }, alpha, { control: both });
      return { program: composer.finish(), gates: {} };
    };
    const fakeSession = ({ truncateThrows = false } = {}) => ({
      log: [],
      reset() { this.log.push("reset"); },
      truncate(length) {
        if (truncateThrows) throw new Error("a recurrent layout rewinds only to 0 or its position");
        this.log.push(`truncate ${length}`);
      },
    });
    const prefixEngine = (model, { chunk = 8, truncateThrows = false } = {}) => {
      const session = fakeSession({ truncateThrows });
      const prefix = new SessionPrefix(session);
      const prepared = new Map();
      return {
        ...engineFor(model, PreparedSteering, { chunk }),
        session,
        sessionPrefix: prefix,
        resetSession() { prefix.reset(); },
        async prepareSteering(compiled) {
          if (!prepared.has(compiled)) prepared.set(compiled, await PreparedSteering.prepare(model, compiled.program, compiled.gates));
          return prepared.get(compiled);
        },
      };
    };
    const turn = (engine, prompt, hookProgram = null) => run(streamMelatoninGeneration, engine, {
      input: { kind: "raw", prompt },
      sampling: { temperature: 0, max_tokens: 2 },
      hookProgram,
    });
    const ids = (from, to) => Array.from({ length: to - from }, (_, index) => (from + index) % 3);
    const text = (length) => "abc".repeat(12).slice(0, length);
    const spans = (model) => model.forwards.filter((entry) => entry.logits === "none" || entry.ids.length > 1);

    // The start: the shared prefix below the prompt's last position, backed off when the forward
    // to the grid line would be four tokens or fewer (chunk 8).
    assert.equal(reusableStart(ids(0, 10), ids(0, 20), 8), 10);
    assert.equal(reusableStart(ids(0, 12), ids(0, 20), 8), 11);
    assert.equal(reusableStart(ids(0, 16), ids(0, 30), 8), 16);
    assert.equal(reusableStart(ids(0, 20), ids(0, 20), 8), 16);
    assert.equal(reusableStart(ids(0, 10), ids(0, 12), 8), 8);
    assert.equal(reusableStart([...ids(0, 9), 4], ids(0, 20), 8), 9);
    assert.equal(reusableStart(ids(0, 3), ids(0, 4), 4), 0);

    // Unsteered, chunk 8. Turn 1 (14 tokens) prefills [0, 8) and [8, 14) and keeps 13: never the
    // prompt's last position, generated position 0, which a generated-scope term steers. Turn 2
    // (26) shares them: the forward [13, 16) would be three tokens, so it starts at 11, then runs
    // [16, 24) and [24, 26); that last forward is two tokens, so the session keeps 24. Turn 3 (30)
    // starts there.
    {
      const model = new ScriptedModel({ next: () => 1 });
      const engine = prefixEngine(model);
      await turn(engine, text(14));
      assert.deepEqual(spans(model).map((entry) => entry.ids.length), [8, 6]);
      assert.deepEqual(engine.session.log, ["reset"]);
      assert.equal(engine.sessionPrefix.held, 13);
      model.forwards.length = 0;
      await turn(engine, `${text(14)}xxabcabcabca`);
      assert.deepEqual(engine.session.log, ["reset", "truncate 11"]);
      assert.deepEqual(spans(model).map((entry) => [entry.ids.length, entry.logits]), [[5, "none"], [8, "none"], [2, "last"]]);
      assert.deepEqual(spans(model)[0].ids, encode(`${text(14)}xx`.slice(11, 16)));
      assert.equal(engine.sessionPrefix.held, 24);
      model.forwards.length = 0;
      await turn(engine, `${text(14)}xxabcabcabcabbbb`);
      assert.deepEqual(engine.session.log.slice(2), ["truncate 24"]);
      assert.deepEqual(spans(model).map((entry) => entry.ids.length), [6]);
      // A prompt that shares less truncates further back, and one that shares nothing resets.
      await turn(engine, `${text(10)}xxxxxxxx`);
      assert.deepEqual(engine.session.log.slice(3), ["truncate 10"]);
      await turn(engine, "xabc");
      assert.deepEqual(engine.session.log.slice(4), ["reset"]);
    }

    // Steering: the same program's JSON (another object) reuses; another program resets, and so
    // does going back to unsteered.
    {
      const model = new ScriptedModel({ next: () => 1 });
      const engine = prefixEngine(model);
      const first = vectorProgram(0.8);
      const same = vectorProgram(0.8);
      const other = vectorProgram(0.5);
      assert.notEqual(first.program, same.program);
      assert.equal(prefillIdentity({ hookProgram: first }), prefillIdentity({ hookProgram: same }));
      assert.notEqual(prefillIdentity({ hookProgram: first }), prefillIdentity({ hookProgram: other }));
      await turn(engine, text(14), first);
      await turn(engine, text(20), same);
      assert.deepEqual(engine.session.log, ["reset", "truncate 11"]);
      await turn(engine, text(24), other);
      assert.deepEqual(engine.session.log.slice(2), ["reset"]);
      await turn(engine, text(28), null);
      assert.deepEqual(engine.session.log.slice(3), ["reset"]);
    }

    // No reuse and no prefix left behind: a program with declared state (curved feet), position
    // targeting, a program without its JSON. A forward of four tokens or fewer, or one that does
    // not continue what the session holds, adds nothing.
    {
      assert.equal(prefillIdentity({ hookProgram: { program: { stateLens: Uint32Array.of(3), toJson: () => "{}" } } }), null);
      assert.equal(prefillIdentity({ hookProgram: { program: { stateLens: new Uint32Array(0) } } }), null);
      assert.equal(prefillIdentity({ position_spans: [{ start: 0, end: 1 }] }), null);
      assert.equal(prefillIdentity({ hookProgram: null }), "");
      const session = fakeSession();
      const prefix = new SessionPrefix(session);
      assert.equal(prefix.begin(ids(0, 12), "", 8), 0);
      prefix.prefilled(ids(0, 12), 0, 8);
      prefix.prefilled(ids(0, 12), 8, 12);
      assert.equal(prefix.held, 8);
      prefix.prefilled(ids(0, 12), 9, 12);
      assert.equal(prefix.held, 8);
      // A forward that ends the prompt keeps all but its last position.
      const whole = new SessionPrefix(fakeSession());
      assert.equal(whole.begin(ids(0, 12), "", 16), 0);
      whole.prefilled(ids(0, 12), 0, 12);
      assert.equal(whole.held, 11);
      assert.equal(prefix.begin(ids(0, 20), null, 8), 0);
      prefix.prefilled(ids(0, 20), 0, 8);
      assert.equal(prefix.held, 0);
      assert.equal(prefix.begin(ids(0, 24), null, 8), 0);
      assert.deepEqual(session.log, ["reset", "reset", "reset"]);
    }

    // melatonin refuses the truncation (a recurrent layout): the session resets instead.
    {
      const model = new ScriptedModel({ next: () => 1 });
      const engine = prefixEngine(model, { truncateThrows: true });
      await turn(engine, text(14));
      model.forwards.length = 0;
      await turn(engine, text(20));
      assert.deepEqual(engine.session.log, ["reset", "reset"]);
      assert.deepEqual(model.forwards[0].ids, encode(text(8)));
    }

    // Another use of the session (fitting capture goes through `resetSession`) drops the prefix.
    {
      const model = new ScriptedModel({ next: () => 1 });
      const engine = prefixEngine(model);
      await turn(engine, text(14));
      engine.resetSession();
      assert.equal(engine.sessionPrefix.held, 0);
      await turn(engine, text(20));
      assert.deepEqual(engine.session.log, ["reset", "reset", "reset"]);
    }

    // A prefill stopped between forwards keeps only the forwards that ran.
    {
      const model = new ScriptedModel({ next: () => 1 });
      const engine = prefixEngine(model);
      let forwards = 0;
      const forward = engine.forward;
      engine.forward = async (...args) => { forwards += 1; return forward(...args); };
      await streamMelatoninGeneration(engine, { input: { kind: "raw", prompt: text(20) }, sampling: greedy }, () => {}, () => forwards >= 2);
      assert.equal(engine.sessionPrefix.held, 16);
      await turn(engine, text(22));
      assert.deepEqual(engine.session.log, ["reset", "truncate 16"]);
    }
  }

  // Measurements: the instruments' reads ride every forward (alone, with nothing steering) at its
  // last position; each token's envelope comes from the forward that sampled it (the prompt's last
  // forward measures the first token), and the reply's aggregate is the last content token's
  // readings, without readouts. A family off live defers to one read of the aggregate's forward.
  {
    const { GenerationMeasurements } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/instrumentReads.ts");
    const probe = (rows) => ({
      fraction: 1, nearest: [], coords: [rows.row(1)[0]], residual: 0, assignment: [], membership: 1,
      depth_com: [], depth_spread: [],
    });
    const family = (live, seen) => ({
      layers: [1],
      forward(rows, display) {
        seen.push(rows.row(1)[0]);
        if (!live) return display ? { deferred: true } : {};
        return display ? { token: { geometry: { p: probe(rows) }, lensReadout: { aggregate: [] } } } : {};
      },
      aggregate(rows) { return { geometry: { p: probe(rows) } }; },
    });
    const measure = async ({ live, plan = {}, special = [2], options = {}, reply = [0, 1, 2] }) => {
      const model = new ScriptedModel({ next: (step) => [...reply, EOS][step], unit: (index) => index });
      const seen = [];
      const measurements = new GenerationMeasurements([family(live, seen)], {
        bindings: { steering: null },
        returnAggregate: plan.sampling?.return_probe_readings !== false,
        contentSkipIds: special,
        decode: (id) => decode([id]),
        ...options,
      });
      const tokens = [];
      const result = await streamMelatoninGeneration(engineFor(model, PreparedSteering), {
        input: { kind: "raw", prompt: "abcab" },
        sampling: greedy,
        ...plan,
      }, (token) => { tokens.push(token); }, () => false, measurements);
      return { model, tokens, result, seen };
    };

    const live = await measure({ live: true });
    assert.deepEqual(live.model.prepared[0].wire.actions, [{
      op: "read", site: "blocks.1.resid_post", tag: "instr.resid_post.1", positions: { kind: "last" }, phase: { kind: "any" },
    }]);
    assert.deepEqual(live.model.forwards.map((entry) => entry.mask), [[1], [1], [1], [1], [1], [1]]);
    assert.deepEqual(live.seen, [2, 3, 4]);
    assert.deepEqual(live.tokens.map((token) => token.measurements.scores), [{ p: 2 }, { p: 3 }, { p: 4 }]);
    assert.ok(live.tokens.every((token) => token.measurements.scope === "token" && token.measurements.instruments.lens.readout));
    // "c" (id 2) is special: the aggregate walks back to "b", whose forward was 3; no readout.
    assert.equal(live.result.measurements.scope, "aggregate");
    assert.deepEqual(live.result.measurements.scores, { p: 3 });
    assert.deepEqual(Object.keys(live.result.measurements.instruments), ["geometry"]);
    assert.deepEqual(live.tokens[1].aggregateMeasurements.instruments.geometry.readings.p.coords, [3]);

    const deferred = await measure({ live: false, special: [] });
    assert.ok(deferred.tokens.every((token) => token.measurements === undefined));
    assert.deepEqual(deferred.result.measurements.scores, { p: 4 });

    // Native last_content_index: whitespace after a closing id is trimmed before the walk back
    // ("a", "c" special, " " → "a", forward 2), and a stop sequence's reply reads its last piece
    // of response text ("c" stops it: "b", forward 3; deferred families read that forward cold).
    const trailing = await measure({ live: true, reply: [0, 2, 3] });
    assert.deepEqual(trailing.result.measurements.scores, { p: 2 });
    const stopped = await measure({ live: false, special: [], plan: { sampling: { ...greedy, stop: ["c"] } } });
    assert.equal(stopped.result.terminalReason, "stop_sequence");
    assert.deepEqual(stopped.result.measurements.scores, { p: 3 });
    const stoppedEarly = await measure({ live: true, special: [], plan: { sampling: { ...greedy, stop: ["a"] } } });
    assert.equal(stoppedEarly.result.measurements, undefined);

    const none = await measure({ live: true, plan: { sampling: { ...greedy, return_probe_readings: false } } });
    assert.equal(none.result.measurements, undefined);
    assert.ok(none.tokens.every((token) => token.aggregateMeasurements === undefined && token.measurements));

    // A token replay measures its target only; a fork's preserved prefix is not measured.
    const target = await measure({ live: true, options: { targetRawIndex: 1 } });
    assert.deepEqual(target.tokens.map((token) => token.measurements?.scores ?? null), [null, { p: 3 }, null]);
    assert.deepEqual(target.seen, [2, 3, 4]);
    const fork = await measure({ live: true, options: { startRawIndex: 2 } });
    assert.deepEqual(fork.tokens.map((token) => token.measurements?.scores ?? null), [null, null, { p: 4 }]);
    assert.deepEqual(fork.result.measurements.scores, { p: 4 });
  }

  console.log("melatonin generation: ok");
} finally {
  await server.close();
}
