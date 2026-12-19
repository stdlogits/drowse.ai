// The page half of melatonin-model-check.mjs: runs drowse.ai's melatonin runtime and host loop on
// a real checkpoint in Chromium's WebGPU, against native drowse's references (parity), and times
// prefill and decode (perf).

import { HttpRangeWeightSource } from "@stdlogits/melatonin";
import { loadDrowseCore, type DrowseCore } from "../src/hosted/runtime/drowseCore";
import type { ManifoldParts, Program, Whitener } from "@stdlogits/drowse/core";
import {
  streamMelatoninGeneration,
  type CompiledMelatoninSteering,
  type MelatoninGenerationEngine,
  type MelatoninGenerationPlan,
} from "../src/hosted/runtime/melatonin/melatoninGeneration";
import { MelatoninRuntime } from "../src/hosted/runtime/melatonin/melatoninRuntime";
import { PreparedSteering, type ResidualGatePort, type SteeringModelPort, type UnitGatePort } from "../src/hosted/runtime/melatonin/steering";
import type { WireAction } from "../src/hosted/runtime/melatonin/instrumentReads";
import { scoreSequences } from "../src/hosted/runtime/melatonin/sequenceScoring";
import {
  melatoninBlockSitesBackend,
  melatoninBlockSpec,
  melatoninReplayProgram,
} from "../src/hosted/runtime/melatonin/blockSites";
import { choiceSequences } from "../src/hosted/runtime/choiceScoring";
import { unitActivity, type NodeReplayForward } from "../src/hosted/runtime/units/nodeReplay";
import { parseUnit } from "../src/hosted/runtime/units/unitReader";
import type { UnitScales } from "../src/hosted/runtime/units/scales";
import { anatomyTapLayout, f32Tensor } from "../src/hosted/runtime/modelBackend";

export { readouts } from "./melatonin-readouts-check.page";

type Control = {
  prompt: boolean; generated: boolean; thinking: boolean; response: boolean;
  first_n: number | null; after_n: number | null;
  gate: { probe: string; op: ">" | ">=" | "<" | "<="; threshold: number } | null;
};
type Call =
  | { op: "init"; n_layers: number; means: Record<string, number[]>; whitener: number[] | null }
  | { op: "vector" | "ablation"; name: string; alpha?: number; coeff?: number; directions: Record<string, number[]>; control: Control; layers: number[] | "workspace" | null }
  | { op: "unit"; name: string; coeff: number; control: Control; unit: { layer: number; point: "mlp.act" | "attn.z" | "mlp.experts"; start: number; stop: number; width: number; mean: number[]; expert: boolean } }
  | { op: "manifold"; name: string; term: string | null; position: string | number[]; along: number; onto: number; control: Control; layers: number[] | "workspace" | null; manifold: ManifoldParts };

interface ReferenceCase {
  id: string;
  expr: string;
  calls: Call[];
  unit_gates: Record<string, { kind: string; scale: number[]; gram: number[] | null; norm: [number, number] | null }>;
  tokens: number[];
  ids: number[][];
  /** Each forward's fire codes per control (0 off, 1 every row, 2 the last row alone). */
  frames: number[][];
  scores: (Record<string, number> | null)[];
  controls: number | null;
  forwards: number;
  /** Each forward's gen_step as native's driver passed it (0 in the prefill, then the index of
   *  the generated token the forward produces). */
  gen_steps: number[];
  /** The program native ran, as drowse-core's Program JSON. */
  program_json: string | null;
}

interface Reference {
  model: string;
  prompt: string;
  /** The prompt is a user turn through the chat template, not raw text. */
  chat?: boolean;
  prompt_ids: number[];
  /** Native's thinking flag when it was set (false); absent: the template's default. */
  thinking?: boolean | null;
  vocab: number;
  neutral: Record<string, { rows: number; dim: number }>;
  cases: ReferenceCase[];
  /** Native fitting capture: rendered ids, pooled position, and `capture-{index}.bin` ([layers, d]). */
  capture?: { index: number; ids: number[]; position: number; row: Parameters<MelatoninRuntime["prepareCaptureRows"]>[0][number] }[];
  /** Native restricted-choice scoring (`session.score_choices`) under generation cases' steering. */
  choice_prefix?: string;
  choice_values?: string[];
  choices?: { id: string; seqs: number[][]; cuts: number[]; choices: { n_tokens: number; sum_logprob: number; mean_logprob: number }[] }[];
}

/** Native's logprob of `token` under drowse's sampler at temperature 1 from the `index`th
 *  forward's logits: the softmax renormalized over the top-`pool` candidates (drowse's default
 *  pool of 1024), or -Infinity outside it. */
function nativePoolLogprob(logits: Float32Array, index: number, vocab: number, token: number, pool = 1024): number {
  const row = logits.subarray(index * vocab, (index + 1) * vocab);
  const order = Array.from(row.keys()).sort((a, b) => row[b] - row[a] || a - b).slice(0, pool);
  const top = row[order[0]];
  let mass = 0;
  for (const id of order) mass += Math.exp(row[id] - top);
  return order.includes(token) ? row[token] - top - Math.log(mass) : Number.NEGATIVE_INFINITY;
}

/** Native's log-softmax of the `index`th forward's logits at `token`, in f64. */
function nativeLogprob(logits: Float32Array, index: number, vocab: number, token: number): number {
  const row = logits.subarray(index * vocab, (index + 1) * vocab);
  let max = -Infinity;
  for (const value of row) max = Math.max(max, value);
  let total = 0;
  for (const value of row) total += Math.exp(value - max);
  return row[token] - max - Math.log(total);
}

/** An engine over `runtime` that captures each forward's last-position logits and prepares
 *  steering with recording on. */
function recordingEngine(runtime: MelatoninRuntime, overrides: Partial<MelatoninGenerationEngine> = {}) {
  const logits: Float32Array[] = [];
  let prepared: PreparedSteering | null = null;
  const engine: MelatoninGenerationEngine = Object.create(runtime, {
    forward: {
      value: async (...args: Parameters<MelatoninRuntime["forward"]>) => {
        const out = await runtime.forward(...args);
        if (out.logits !== null) logits.push(out.logits.slice());
        return out;
      },
    },
    prepareSteering: {
      value: async (compiled: CompiledMelatoninSteering) => {
        if (compiled.program === null) return null;
        prepared?.free();
        prepared = await PreparedSteering.prepare(
          runtime.model as unknown as SteeringModelPort,
          compiled.program,
          compiled.gates,
          { record: true },
        );
        return prepared;
      },
    },
    ...Object.fromEntries(Object.entries(overrides).map(([key, value]) => [key, { value }])),
  });
  return {
    engine,
    logits,
    get prepared() { return prepared; },
  };
}

async function fetchF32(url: string): Promise<Float32Array> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return new Float32Array(await response.arrayBuffer());
}

function buildProgram(core: DrowseCore, calls: Call[], whitener: Whitener | null) {
  const init = calls[0];
  if (init?.op !== "init") throw new Error("a case's calls start with init");
  const composer = new core.Composer(init.n_layers, init.means, init.whitener === null ? null : whitener);
  for (const call of calls.slice(1)) {
    if (call.op === "vector") {
      composer.addVector(call.name, call.directions, call.alpha!, { control: call.control, layers: call.layers });
    } else if (call.op === "ablation") {
      composer.addAblation(call.name, call.directions, call.coeff!, { control: call.control, layers: call.layers });
    } else if (call.op === "unit") {
      composer.addUnit(call.name, call.unit, call.coeff, { control: call.control });
    } else if (call.op === "manifold") {
      composer.addManifold(call.name, core.Manifold.fromParts(call.manifold), call.position, call.along, {
        onto: call.onto, control: call.control, layers: call.layers, term: call.term ?? undefined,
      });
    }
  }
  return composer.finish();
}

/** The largest difference between two Program JSON documents' numbers, relative to the larger
 *  magnitude (Infinity when their shapes differ): how far the wasm rebuild is from native's. */
function programJsonDiff(left: string, right: string): number {
  if (left === right) return 0;
  let worst = 0;
  const walk = (a: unknown, b: unknown): boolean => {
    if (typeof a === "number" && typeof b === "number") {
      worst = Math.max(worst, Math.abs(a - b) / Math.max(1, Math.abs(a), Math.abs(b)));
      return true;
    }
    if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((value, index) => walk(value, b[index]));
    if (a !== null && b !== null && typeof a === "object" && typeof b === "object") {
      const keys = Object.keys(a as object);
      return keys.length === Object.keys(b as object).length &&
        keys.every((key) => walk((a as Record<string, unknown>)[key], (b as Record<string, unknown>)[key]));
    }
    return a === b;
  };
  return walk(JSON.parse(left), JSON.parse(right)) ? worst : Number.POSITIVE_INFINITY;
}

const rel = (a: ArrayLike<number>, b: ArrayLike<number>, n = b.length) => {
  let diff = 0;
  let scale = 0;
  for (let i = 0; i < n; i += 1) {
    diff = Math.max(diff, Math.abs(a[i] - b[i]));
    scale = Math.max(scale, Math.abs(b[i]));
  }
  return diff / Math.max(scale, 1e-12);
};

export async function parity(base: string, options: { prefillChunk: number; contextTokens: number }) {
  const core = await loadDrowseCore();
  const reference = await (await fetch(`${base}/reference.json`)).json() as Reference;
  const runtime = await MelatoninRuntime.load(new HttpRangeWeightSource(base), {
    maxSequence: options.contextTokens,
    prefillChunkSize: options.prefillChunk,
  });
  try {
    const input: MelatoninGenerationPlan["input"] = reference.chat
      ? { kind: "chat", messages: [{ role: "user", content: reference.prompt }] }
      : { kind: "raw", prompt: reference.prompt };
    // Native chat leaves thinking at the template's default, which is on for a family with a
    // think pair (Qwen3's `enable_thinking`): the turn stays open and decode starts thinking.
    // A reference that ran with thinking off says so (`thinking: false`).
    const thinkingProfile = reference.chat ? runtime.thinkingProfile() : null;
    const thinking = thinkingProfile !== null && reference.thinking !== false;
    const promptIds = runtime.renderPrompt({ input, thinking }).ids;
    const fit = new core.WhitenerFit();
    const init = reference.cases.flatMap((entry) => entry.calls).find((call) => call.op === "init") as
      | Extract<Call, { op: "init" }>
      | undefined;
    let whitener: Whitener | null = null;
    if (init !== undefined) {
      for (const [layer, shape] of Object.entries(reference.neutral)) {
        const acts = await fetchF32(`${base}/neutral-${layer}.bin`);
        if (acts.length !== shape.rows * shape.dim) throw new Error(`neutral-${layer}.bin has ${acts.length} values`);
        fit.addLayer(Number(layer), acts, init.means[layer]);
      }
      whitener = fit.finish(1);
    }
    const cases = [];
    const byId = new Map(reference.cases.map((entry) => [entry.id, entry]));
    const compiledFor = async (entry: ReferenceCase | undefined): Promise<CompiledMelatoninSteering | null> => {
      if (entry === undefined || entry.program_json == null) return null;
      const units = new Map<string, UnitGatePort>();
      for (const [probe, gate] of Object.entries(entry.unit_gates)) {
        const match = /^L(\d+)\/(mlp|Q)(\d+)$/u.exec(probe)!;
        const unit = { kind: match[2] === "mlp" ? "mlp" as const : "head" as const, layer: Number(match[1]), index: Number(match[3]) };
        units.set(probe, (await runtime.unitGates(new Map([[probe, { unit, scale: gate.scale }]]))).get(probe)!);
      }
      return { program: core.Program.fromJson(entry.program_json), gates: { units } };
    };
    for (const entry of reference.cases) {
      // `vector-prompt` (native `4 a@prompt`) runs `vector`'s program under position spans over
      // the prompt (browser position targeting, which native does not have): the same writes at
      // the same positions.
      const spanned = entry.id === "vector-prompt" && byId.has("vector");
      const source = spanned ? byId.get("vector")! : entry;
      // The program native ran (its Program JSON) is the one executed here, so the engines are
      // compared on the same program; the wasm Composer's rebuild from native's PlanBuilder calls
      // is checked against it separately (byte-equal JSON, or its largest numeric difference).
      const rebuilt = entry.calls.length === 0 || spanned ? null : buildProgram(core, entry.calls, whitener);
      const program = source.program_json == null ? rebuilt : core.Program.fromJson(source.program_json);
      const composerJsonDiff = rebuilt === null || entry.program_json == null
        ? null
        : programJsonDiff(rebuilt.toJson(), entry.program_json);
      if (rebuilt !== program) rebuilt?.free();
      // The gates are bound as the backend binds them (`MelatoninRuntime.unitGates`: a head's gram
      // from melatonin's head weights, its norm from the checkpoint), with native's scales; their
      // scores are then checked against native's, which used native's own grams.
      // A gate the runtime refuses to bind takes native's constructor arguments instead, and the
      // case says so (the check fails on it: every unit gate binds on melatonin 0.4.2).
      const units = new Map<string, UnitGatePort>();
      const nativeBound: string[] = [];
      for (const [probe, gate] of Object.entries(entry.unit_gates)) {
        const match = /^L(\d+)\/(mlp|Q)(\d+)$/u.exec(probe);
        if (match === null) throw new Error(`unparsed unit gate ${probe}`);
        const unit = { kind: match[2] === "mlp" ? "mlp" as const : "head" as const, layer: Number(match[1]), index: Number(match[3]) };
        try {
          units.set(probe, (await runtime.unitGates(new Map([[probe, { unit, scale: gate.scale }]]))).get(probe)!);
        } catch (error) {
          if ((error as { code?: string }).code !== "UnitsUnavailableError") throw error;
          units.set(probe, new core.UnitGate(gate.kind, gate.scale, gate.gram, gate.norm));
          nativeBound.push(probe);
        }
      }
      const compiled: CompiledMelatoninSteering = { program, gates: { units } };
      const run = recordingEngine(runtime);
      const tokens: number[] = [];
      const plan: MelatoninGenerationPlan = {
        input,
        thinking,
        thinkingProfile,
        sampling: { temperature: 0, max_tokens: entry.tokens.length },
        hookProgram: program === null ? null : compiled,
        ...(spanned ? { position_spans: [[0, promptIds.length] as const] } : {}),
        onRawToken: (row) => { if (row.tokenId !== null) tokens.push(row.tokenId); },
      };
      const result = await streamMelatoninGeneration(run.engine, plan, () => {});
      const nativeLogits = await fetchF32(`${base}/logits-${entry.id}.bin`);
      const vocab = reference.vocab;
      const logitErr = run.logits.slice(0, entry.forwards).map((row, index) =>
        rel(row, nativeLogits.subarray(index * vocab, (index + 1) * vocab), Math.min(vocab, row.length)));
      const records = run.prepared?.records ?? [];
      const frames = records.map((record) => record.frame);
      const genSteps = records.map((record) => record.genStep);
      // The browser runs exactly the native token count (max_tokens), so where native stopped on
      // an end-of-turn token it ran one forward more: the records compare over the browser's.
      const forwardsAligned = records.length === 0 || records.length === entry.forwards ||
        records.length === entry.forwards - 1;
      // Under spans a forward fires (`vector`'s one control) or is silent as a whole; native's
      // fires where its `@prompt` control does.
      const nativeFrames = spanned
        ? entry.frames.slice(0, frames.length).map((frame) => frame.slice(1).some(Boolean))
        : entry.controls !== null && entry.controls > 1 ? entry.frames.slice(0, frames.length) : frames;
      let scoreErr = 0;
      let scoresCompared = 0;
      records.forEach((record, index) => {
        for (const [key, value] of Object.entries(record.scores ?? {})) {
          const native = entry.scores[index]?.[key];
          if (native === undefined) {
            scoreErr = Infinity;
            continue;
          }
          scoresCompared += 1;
          scoreErr = Math.max(scoreErr, Math.abs(value - native) / Math.max(1, Math.abs(native)));
        }
      });
      const firstDivergence = entry.tokens.findIndex((token, index) => tokens[index] !== token);
      cases.push({
        id: entry.id,
        expr: entry.expr,
        tokensMatch: firstDivergence === -1 && tokens.length === entry.tokens.length,
        firstDivergence,
        tokens: tokens.length,
        forwards: run.logits.length,
        nativeForwards: entry.forwards,
        maxLogitRel: Math.max(...logitErr),
        firstLogitRel: logitErr[0],
        framesMatch: JSON.stringify(spanned ? frames.map((frame) => frame.some(Boolean)) : frames) === JSON.stringify(nativeFrames),
        genStepsMatch: program === null || spanned ||
          (forwardsAligned && JSON.stringify(genSteps) === JSON.stringify(entry.gen_steps.slice(0, genSteps.length))),
        composerJsonDiff,
        spanned,
        gatesFired: !spanned && entry.controls !== null && entry.controls > 1
          ? frames.slice(1).map((frame) => frame.slice(1).map(Number).join("")).join(" ")
          : null,
        scoresCompared,
        maxScoreErr: scoreErr,
        nativeBoundGates: nativeBound,
        text: result.text,
      });
      run.prepared?.free();
      program?.free();
    }
    // Forced replay: native's greedy tokens forced at temperature 1 (the loom's forks and joint
    // logprobs), each emitted as forced with its sampler log-probability (drowse's top-1024 pool),
    // against the same from native's logits; then the same tokens teacher-forced in one chunked pass under the
    // steering at rest (template scoring's port), on cases whose controls all fire at rest.
    const replay: { id: string; forcedMatch: boolean; tokens: number; maxForcedErr: number; teacherForcedErr: number | null }[] = [];
    for (const id of ["off", "vector", "gated"]) {
      const entry = byId.get(id);
      if (entry === undefined) continue;
      const compiled = await compiledFor(entry);
      const nativeLogits = await fetchF32(`${base}/logits-${entry.id}.bin`);
      const forced = entry.tokens.filter((token) => !runtime.stopTokenIds.has(token));
      const rows: { tokenId: number | null; logprob?: number | null }[] = [];
      await streamMelatoninGeneration(runtime, {
        input,
        thinking,
        thinkingProfile,
        sampling: { temperature: 1, top_p: 1, top_k: 0, max_tokens: forced.length, presence_penalty: 0, frequency_penalty: 0 },
        replay: { forcedPrefixTokenIds: forced, scoreTokenIds: [...new Set(forced)].sort((a, b) => a - b) },
        hookProgram: compiled,
        onRawToken: (row) => { rows.push(row); },
      }, () => {});
      // Errors relative to the row's logit scale (pythia's logits run to the hundreds, so its
      // f16 weights' absolute error does too).
      const scale = (index: number) => {
        let max = 1;
        for (const value of nativeLogits.subarray(index * reference.vocab, (index + 1) * reference.vocab)) max = Math.max(max, Math.abs(value));
        return max;
      };
      let maxForcedErr = 0;
      rows.forEach((row, index) => {
        maxForcedErr = Math.max(maxForcedErr, Math.abs((row.logprob ?? NaN) - nativePoolLogprob(nativeLogits, index, reference.vocab, forced[index])) / scale(index));
      });
      let teacherForcedErr: number | null = null;
      if (id !== "gated") {
        const [scores] = await scoreSequences(runtime, {
          sequences: [[...promptIds, ...forced]],
          cuts: [promptIds.length],
          hookProgram: compiled,
        });
        teacherForcedErr = 0;
        scores.forEach((value, index) => {
          teacherForcedErr = Math.max(teacherForcedErr!, Math.abs(value - nativeLogprob(nativeLogits, index, reference.vocab, forced[index])) / scale(index));
        });
        if (scores.length !== forced.length) teacherForcedErr = Infinity;
      }
      replay.push({
        id,
        forcedMatch: rows.length === forced.length && rows.every((row, index) => row.tokenId === forced[index]),
        tokens: forced.length,
        maxForcedErr: Number.isNaN(maxForcedErr) ? Infinity : maxForcedErr,
        teacherForcedErr,
      });
      (compiled?.program as Program | null | undefined)?.free();
    }
    // Template scoring: native's choice sequences rebuilt from the render (thinking off) and the
    // tokenizer, each candidate scored teacher-forced under its case's steering at rest.
    const choices: { id: string; sequencesMatch: boolean; maxSumErr: number }[] = [];
    if (reference.choices?.length) {
      const chat = { kind: "chat" as const, messages: [{ role: "user" as const, content: reference.prompt }] };
      const renderIds = runtime.renderPrompt({ input: chat, thinking: false }).ids;
      const { seqs, cuts } = choiceSequences(renderIds, (text) => runtime.tokenize(text), reference.choice_prefix!, reference.choice_values!);
      for (const entry of reference.choices) {
        const compiled = await compiledFor(byId.get(entry.id));
        const scored = await scoreSequences(runtime, { sequences: seqs, cuts, hookProgram: compiled });
        let maxSumErr = 0;
        entry.choices.forEach((choice, index) => {
          const sum = scored[index].reduce((a, b) => a + b, 0);
          maxSumErr = Math.max(maxSumErr, scored[index].length === choice.n_tokens ? Math.abs(sum - choice.sum_logprob) : Infinity);
        });
        choices.push({
          id: entry.id,
          sequencesMatch: JSON.stringify(seqs) === JSON.stringify(entry.seqs) && JSON.stringify(cuts) === JSON.stringify(entry.cuts),
          maxSumErr,
        });
        (compiled?.program as Program | null | undefined)?.free();
      }
    }
    // Fitting capture: native's render, pooling position and every layer's pooled residual.
    const capture: { index: number; idsMatch: boolean; positionMatch: boolean; maxRel: number; error?: string }[] = [];
    for (const entry of reference.capture ?? []) {
      let prepared;
      try {
        [prepared] = await runtime.prepareCaptureRows([entry.row]);
      } catch (error) {
        capture.push({ index: entry.index, idsMatch: false, positionMatch: false, maxRel: Number.NaN, error: String(error).slice(0, 160) });
        continue;
      }
      const idsMatch = JSON.stringify(prepared.inputIds) === JSON.stringify(entry.ids);
      const native = await fetchF32(`${base}/capture-${entry.index}.bin`);
      let maxRel = Number.POSITIVE_INFINITY;
      if (idsMatch && prepared.position === entry.position) {
        const read = await runtime.capturePreparedRow(prepared);
        const d = read.hiddenSize;
        maxRel = 0;
        for (let layer = 0; layer < read.layerCount; layer += 1) {
          maxRel = Math.max(maxRel, rel(read.values.subarray(layer * d, (layer + 1) * d), native.subarray(layer * d, (layer + 1) * d)));
        }
      }
      capture.push({ index: entry.index, idsMatch, positionMatch: prepared.position === entry.position, maxRel });
    }
    return {
      model: reference.model,
      adapter: runtime.context.adapterName,
      promptIdsMatch: JSON.stringify(promptIds) === JSON.stringify(reference.prompt_ids),
      cases,
      replay,
      choices,
      capture,
    };
  } finally {
    runtime.free();
  }
}

/** A steering program of an `alpha` push along one random unit direction and a half ablation of
 *  another, on every layer (the same work a real vector and ablation do; synthetic geometry). */
function syntheticSteering(core: DrowseCore, layers: number, width: number): CompiledMelatoninSteering & { program: Program } {
  let seed = 12345;
  const random = () => {
    seed = (seed * 48271) % 2147483647;
    return seed / 2147483647 - 0.5;
  };
  const unit = () => {
    const v = Float32Array.from({ length: width }, random);
    const norm = Math.hypot(...v);
    return v.map((x) => x / norm);
  };
  const factors = new core.WhitenerFactors();
  const rank = 16;
  const identity = new Float64Array(rank * width);
  for (let i = 0; i < rank; i += 1) identity[i * width + i] = 1;
  const means: Record<number, Float32Array> = {};
  const a: Record<number, Float32Array> = {};
  const b: Record<number, Float32Array> = {};
  for (let layer = 0; layer < layers; layer += 1) {
    means[layer] = new Float32Array(width);
    factors.addLayer(layer, means[layer], identity, new Float64Array(rank).fill(1), 1e-3);
    a[layer] = unit();
    b[layer] = unit();
  }
  const composer = new core.Composer(layers, means, factors.finish());
  composer.addVector("a", a, 4, {});
  composer.addAblation("b", b, 0.5, {});
  return { program: composer.finish(), gates: {} };
}

export async function perf(base: string, options: {
  prefillChunk: number;
  contextTokens: number;
  decodeTokens: number;
  prefillTokens: number;
  repeats: number;
}) {
  const core = await loadDrowseCore();
  const loadStart = performance.now();
  const runtime = await MelatoninRuntime.load(new HttpRangeWeightSource(base), {
    maxSequence: options.contextTokens,
    prefillChunkSize: options.prefillChunk,
  });
  const loadMs = performance.now() - loadStart;
  try {
    const info = runtime.model.info;
    const steered = syntheticSteering(core, info.num_layers, info.hidden_size);
    const text = "The history of the city begins with a small settlement on the river, where traders met to exchange grain, salt and cloth. ";
    let ids = runtime.tokenize(text);
    while (ids.length < options.prefillTokens) ids = ids.concat(ids);
    const longPrompt = ids.slice(0, options.prefillTokens);
    const shortPrompt = runtime.tokenize("Once upon a time,");
    const noStop = Object.fromEntries([...runtime.stopTokenIds].map((id) => [id, -100]));
    const median = (values: number[]) => [...values].sort((x, y) => x - y)[Math.floor(values.length / 2)];
    const measure = async (hookProgram: CompiledMelatoninSteering | null) => {
      const decode: number[] = [];
      const prefill: number[] = [];
      runtime.resetPoolPeak();
      for (let repeat = 0; repeat < options.repeats + 1; repeat += 1) {
        const longRun = recordingEngine(runtime, { renderPrompt: () => ({ ids: longPrompt, thinking: false }) });
        const pre = await streamMelatoninGeneration(longRun.engine, {
          input: { kind: "raw", prompt: "" },
          sampling: { temperature: 0, max_tokens: 1 },
          hookProgram,
        }, () => {});
        const shortRun = recordingEngine(runtime, { renderPrompt: () => ({ ids: shortPrompt, thinking: false }) });
        const dec = await streamMelatoninGeneration(shortRun.engine, {
          input: { kind: "raw", prompt: "" },
          sampling: { temperature: 0, max_tokens: options.decodeTokens, logit_bias: noStop },
          hookProgram,
        }, () => {});
        longRun.prepared?.free();
        shortRun.prepared?.free();
        if (repeat === 0) continue; // warm-up: pipelines compile on first use
        prefill.push(pre.prefillTokensPerSecond ?? 0);
        decode.push(dec.decodeTokensPerSecond ?? 0);
        if (dec.tokens !== options.decodeTokens) throw new Error(`decode ran ${dec.tokens} tokens`);
      }
      const memory = runtime.memoryStats();
      return {
        prefillTokPerS: median(prefill),
        decodeTokPerS: median(decode),
        prefillSamples: prefill,
        decodeSamples: decode,
        peakGpuMiB: memory.total_peak_gpu_bytes / 2 ** 20,
        weightsMiB: memory.weight_bytes / 2 ** 20,
        sessionCacheMiB: memory.session_cache_bytes / 2 ** 20,
        poolPeakMiB: memory.pool_peak_allocated_bytes / 2 ** 20,
      };
    };
    const unsteered = await measure(null);
    const steeredResult = await measure(steered);
    steered.program.free();
    return {
      model: info.model_type,
      layers: info.num_layers,
      hidden: info.hidden_size,
      adapter: runtime.context.adapterName,
      loadMs,
      unsteered,
      steered: steeredResult,
    };
  } finally {
    runtime.free();
  }
}

interface ActivityReference {
  prompt_length: number;
  raw_ids: number[];
  /** Native `ReplayForward.spans()`: `(first_row, stop_row, producing position of the first)`. */
  spans: [number, number, number][];
  top: { unit: string; peak: number; raw_index: number }[];
  traces: Record<string, number[]>;
  population_row: number;
}

interface UnitsReference {
  cases: { id: string; ids: number[]; position: number; target: number; activity?: ActivityReference }[];
  static: {
    layer: number; neuron: number; head: number; readout_layers: number[]; top_k: number;
    factor_ids: number; factor_width: number; score_layers: number[];
  };
}

/** IEEE binary16 bits to a number. */
function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

function decodeHalves(text: string): Float32Array {
  const bytes = Uint8Array.from(atob(text), (char) => char.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  return Float32Array.from({ length: bytes.length / 2 }, (_, i) => halfToFloat(view.getUint16(2 * i, true)));
}

/** Unit activity over a case's reply against native `_activity` under the same fixed reading
 *  scales: the units service's ranking (`unitActivity`) over the replay reducers' state, the
 *  traces, and the population as both encode it (float16). */
async function activityParity(
  base: string,
  id: string,
  ids: readonly number[],
  reference: ActivityReference,
  sites: ReturnType<typeof melatoninBlockSitesBackend>,
  spec: NonNullable<Awaited<ReturnType<typeof melatoninBlockSpec>>["spec"]>,
  L: number,
  program: ReturnType<typeof melatoninReplayProgram>,
) {
  const F = spec.dFF;
  const H = spec.nHeads;
  const table = await fetchF32(`${base}/units-activity-scales.bin`);
  const neuron = new Float32Array(L * 2 * F);
  const head = new Float32Array(L * H);
  for (let layer = 0; layer < L; layer += 1) {
    neuron.set(table.subarray(layer * (2 * F + H), layer * (2 * F + H) + 2 * F), layer * 2 * F);
    head.set(table.subarray(layer * (2 * F + H) + 2 * F, (layer + 1) * (2 * F + H)), layer * H);
  }
  const scales: UnitScales = {
    source: "neutral", detail: "parity", neuronTop: neuron, headTop: head, neuron, head,
    typical: { neuron: new Float32Array(L), head: new Float32Array(L), modelNeuron: 0, modelHead: 0 },
  };
  // The reply as a generated node: its prompt render, then its tokens bar the last.
  const forward: NodeReplayForward = {
    ids: Int32Array.from(ids),
    promptLength: reference.prompt_length,
    rawIds: Int32Array.from(reference.raw_ids),
    spans: reference.spans.map(([firstRow, stopRow, at]) => ({ firstRow, stopRow, at })),
    positionSpans: null,
  };
  const traced = Object.keys(reference.traces);
  const result = await unitActivity(sites, { nLayers: L, spec }, scales, forward, program, {
    top: 32,
    units: traced.map((name) => parseUnit(name, spec, L)),
    rawIndex: reference.population_row,
    layers: null,
  }, async (tokenIds) => tokenIds.map(String)) as {
    top: { unit: string; peak: number; raw_index: number }[];
    traces: Record<string, number[]>;
    population: { layers: { layer: number; neurons: string; heads: string }[] } | null;
  };
  const key = (entry: { unit: string; raw_index: number }) => `${entry.unit}@${entry.raw_index}`;
  const mine = result.top.map(key);
  const theirs = reference.top.map(key);
  let topMatched = 0;
  while (topMatched < theirs.length && mine[topMatched] === theirs[topMatched]) topMatched += 1;
  // Peaks of the units both rank, relative to the unit's own peak.
  const peaks = new Map(reference.top.map((entry) => [entry.unit, entry.peak]));
  let peakRel = 0;
  for (const entry of result.top) {
    const theirsPeak = peaks.get(entry.unit);
    if (theirsPeak !== undefined) peakRel = Math.max(peakRel, Math.abs(entry.peak - theirsPeak) / Math.max(1e-6, Math.abs(theirsPeak)));
  }
  let traceRel = 0;
  for (const name of traced) traceRel = Math.max(traceRel, rel(result.traces[name], reference.traces[name]));
  const nativePopulation = await fetchF32(`${base}/units-activity-pop-${id}.bin`);
  const population = new Float32Array(L * (F + H));
  for (const layer of result.population?.layers ?? []) {
    population.set(decodeHalves(layer.neurons), layer.layer * (F + H));
    population.set(decodeHalves(layer.heads), layer.layer * (F + H) + F);
  }
  return {
    top: `${topMatched}/${theirs.length}`,
    topMatch: topMatched === theirs.length && mine.length === theirs.length,
    firstDiff: topMatched === theirs.length ? null : { mine: result.top[topMatched] ?? null, native: reference.top[topMatched] ?? null },
    peakRel,
    traceRel,
    populationRel: rel(population, nativePopulation),
  };
}

/** The block-sites surface against native drowse (`units.json` from the reference's `--units`):
 *  each case's replay at its last position under its program at rest, the anatomy taps, the
 *  attention rows, and the logit attributions native's cotangent gives over the browser's taps
 *  (values, and the units room's ranking of the strongest units); then the weight and vocabulary
 *  reads on fixed units and rows. */
export async function units(base: string, options: { prefillChunk: number; contextTokens: number }) {
  const core = await loadDrowseCore();
  const reference = await (await fetch(`${base}/reference.json`)).json() as Reference;
  const runtime = await MelatoninRuntime.load(new HttpRangeWeightSource(base), {
    maxSequence: options.contextTokens,
    prefillChunkSize: options.prefillChunk,
  });
  try {
    // A model without unit sites refuses them, as native does (it writes no units.json).
    const { spec, refusal } = await melatoninBlockSpec(runtime.model, runtime.modelConfig);
    if (spec === null) return { model: reference.model, adapter: runtime.context.adapterName, refusal };
    const unitsReference = await (await fetch(`${base}/units.json`)).json() as UnitsReference;
    const sites = melatoninBlockSitesBackend({
      model: runtime.model,
      context: runtime.context,
      spec,
      unitRefusal: null,
      contextTokens: runtime.maxSequence,
      prefillChunkSize: runtime.prefillChunkSize,
      core,
    });
    const L = runtime.model.info.num_layers;
    const d = runtime.model.info.hidden_size;
    const H = spec.nHeads;
    const hd = spec.headDim;
    const F = spec.dFF;
    const layout = anatomyTapLayout(d, spec);
    const byId = new Map(reference.cases.map((entry) => [entry.id, entry]));
    const patternLayers = Array.from({ length: Math.min(L, 16) }, (_, layer) => layer);
    const fields = ["blockIn", "mid", "outPre", "out", "attnO", "mlpO", "act", "z"] as const;
    const widths = { blockIn: d, mid: d, outPre: d, out: d, attnO: d, mlpO: d, act: F, z: H * hd };
    /** The strongest `k` units by |value|, ties by index (the room's ranking). */
    const strongest = (values: ArrayLike<number>, k: number) =>
      Array.from(values, (value, index) => [Math.abs(value), index] as const)
        .sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, k).map(([, index]) => index);
    const cases = [];
    for (const entry of unitsReference.cases) {
      const nativeCase = byId.get(entry.id)!;
      const program = nativeCase.program_json == null ? null : core.Program.fromJson(nativeCase.program_json);
      const replayProgram = melatoninReplayProgram(program === null ? null : { program, gates: {} });
      const replay = await sites.openReplay({
        program: replayProgram,
        anatomyPosition: entry.position,
        activity: null,
        patternLayers,
        tokenCount: entry.ids.length,
      });
      // The rest state: one forward under the frame native's hooks hold outside a decode loop.
      await replay.forward({
        tokenIds: Int32Array.from(entry.ids),
        frame: replayProgram === null ? new Uint8Array(0) : Uint8Array.from(replayProgram.frame(false, false, 0, null)),
      });
      const result = await replay.finish();
      const taps = result.anatomyTaps!.data;
      const native = await fetchF32(`${base}/units-taps-${entry.id}.bin`);
      const tapErr: Record<string, number> = {};
      for (const field of fields) {
        let worst = 0;
        for (let layer = 0; layer < L; layer += 1) {
          const at = layer * layout.stride + layout[field];
          worst = Math.max(worst, rel(taps.subarray(at, at + widths[field]), native.subarray(at, at + widths[field])));
        }
        tapErr[field] = worst;
      }
      // Attention rows of every head on the captured layers.
      const heads = patternLayers.flatMap((layer) => Array.from({ length: H }, (_, head) => ({ kind: "head" as const, layer, index: head, head })));
      const rows = await sites.attentionRows(result.patterns!, heads.map(({ layer, head }) => ({ layer, head })));
      const nativePatterns = await fetchF32(`${base}/units-patterns-${entry.id}.bin`);
      const width = entry.position + 1;
      let patternErr = 0;
      let argmaxMatch = 0;
      heads.forEach(({ layer, head }, n) => {
        const mine = rows.data.subarray(n * width, (n + 1) * width);
        const theirs = nativePatterns.subarray((layer * H + head) * width, (layer * H + head + 1) * width);
        for (let j = 0; j < width; j += 1) patternErr = Math.max(patternErr, Math.abs(mine[j] - theirs[j]));
        if (strongest(mine, 1)[0] === strongest(theirs, 1)[0]) argmaxMatch += 1;
      });
      await sites.release(result.patterns!);
      // Attributions through native's cotangent over the browser's taps.
      const contrib = await fetchF32(`${base}/units-contrib-${entry.id}.bin`);
      const g = contrib.subarray(0, d);
      const layers = Int32Array.from({ length: L }, (_, layer) => layer);
      const gather = (field: (typeof fields)[number]) => {
        const out = new Float32Array(L * widths[field]);
        for (let layer = 0; layer < L; layer += 1) {
          const at = layer * layout.stride + layout[field];
          out.set(taps.subarray(at, at + widths[field]), layer * widths[field]);
        }
        return f32Tensor(out, [L, widths[field]]);
      };
      const gRows = f32Tensor(Float32Array.from({ length: L * d }, (_, i) => g[i % d]), [L, d]);
      const neurons = await sites.neuronContributions(gRows, gather("act"), gather("mlpO"), layers);
      const headValues = await sites.headContributions(gRows, gather("z"), gather("attnO"), layers);
      const norms = await sites.headWriteNorms(gather("z"), gather("attnO"), layers);
      const nativeNeurons = contrib.subarray(d, d + L * F);
      const nativeHeads = contrib.subarray(d + L * F, d + L * F + L * H);
      const nativeNorms = contrib.subarray(d + L * F + L * H, d + L * F + 2 * L * H);
      cases.push({
        id: entry.id,
        tapErr,
        patternMaxAbs: patternErr,
        patternArgmax: `${argmaxMatch}/${heads.length}`,
        neuronRel: rel(neurons.data, nativeNeurons),
        headRel: rel(headValues.data, nativeHeads),
        normRel: rel(norms.data, nativeNorms),
        topNeuronsMatch: JSON.stringify(strongest(neurons.data, 10)) === JSON.stringify(strongest(nativeNeurons, 10)),
        topHeadsMatch: JSON.stringify(strongest(headValues.data, 5)) === JSON.stringify(strongest(nativeHeads, 5)),
        activity: entry.activity === undefined
          ? null
          : await activityParity(base, entry.id, entry.ids, entry.activity, sites, spec, L, replayProgram),
      });
      program?.free();
    }
    // Static reads.
    const s = unitsReference.static;
    const staticUnits = await fetchF32(`${base}/units-static-units.bin`);
    const unit = [{ kind: "mlp" as const, layer: s.layer, index: s.neuron }];
    const head = [{ kind: "head" as const, layer: s.layer, index: s.head }];
    let at = 0;
    const next = (n: number) => staticUnits.subarray(at, (at += n));
    const unitRel = {
      neuronWrite: rel((await sites.unitWeightRows("neuron_write", unit)).data, next(d)),
      neuronRead: rel((await sites.unitWeightRows("neuron_read", unit)).data, next(2 * d)),
      headWrite: rel((await sites.unitWeightRows("head_write", head)).data, next(d * hd)),
      headRead: rel((await sites.unitWeightRows("head_read", head)).data, next(3 * hd * d)),
    };
    const vocab = await fetchF32(`${base}/units-static-vocab.bin`);
    const R = s.readout_layers.length;
    const k = s.top_k;
    at = 0;
    const readRows = f32Tensor(Float32Array.from(vocab.subarray(0, R * d)), [R, d]);
    const nativeTopValues = vocab.subarray(R * d, R * d + R * k);
    const nativeTopIds = Array.from(vocab.subarray(R * d + R * k, R * d + 2 * R * k), Math.round);
    const nativeLse = vocab.subarray(R * d + 2 * R * k, R * d + 2 * R * k + R);
    const factorAt = R * d + 2 * R * k + R;
    const factor = vocab.subarray(factorAt, factorAt + d * s.factor_width);
    const nativeRowsTimes = vocab.subarray(factorAt + d * s.factor_width, factorAt + d * s.factor_width + s.factor_ids * s.factor_width);
    // Readout rows are final residuals: the lens read normalizes them itself.
    const readout = await sites.vocabReadoutTopK(readRows, k);
    const tokenLogits = await sites.vocabTokenLogits(readRows, { dtype: "i32", shape: [R, k], data: Int32Array.from(nativeTopIds) });
    const rowsTimes = await sites.vocabRowsTimes({
      kind: "unembed",
      ids: Int32Array.from({ length: s.factor_ids }, (_, i) => i),
      factor: f32Tensor(Float32Array.from(factor), [d, s.factor_width]),
    });
    const scores = await fetchF32(`${base}/units-static-scores.bin`);
    const g = (await fetchF32(`${base}/units-contrib-off.bin`)).subarray(0, d);
    const C = s.score_layers.length;
    const x = f32Tensor(Float32Array.from({ length: C * d }, (_, i) => g[i % d]), [C, 1, d]);
    const writeScores = await sites.layerWriteScores(x, Int32Array.from(s.score_layers));
    const readScores = await sites.layerReadScores(x, Int32Array.from(s.score_layers));
    const grams = await sites.headWriteGrams([{ layer: s.layer, head: s.head }]);
    const nativeWrite = staticUnits.subarray(3 * d, 3 * d + d * hd);
    const nativeGram = new Float32Array(hd * hd);
    for (let a = 0; a < hd; a += 1) {
      for (let c = 0; c < hd; c += 1) {
        let sum = 0;
        for (let i = 0; i < d; i += 1) sum += nativeWrite[i * hd + a] * nativeWrite[i * hd + c];
        nativeGram[a * hd + c] = sum;
      }
    }
    return {
      model: reference.model,
      adapter: runtime.context.adapterName,
      refusal: null,
      cases,
      static: {
        ...unitRel,
        gramRel: rel(grams.data, nativeGram),
        readoutIdsMatch: JSON.stringify(Array.from(readout.ids.data)) === JSON.stringify(nativeTopIds),
        readoutRel: rel(readout.logits.data, nativeTopValues),
        readoutLseRel: rel(readout.logSumExp.data, nativeLse),
        tokenLogitsRel: rel(tokenLogits.logits.data, nativeTopValues),
        tokenLseRel: rel(tokenLogits.logSumExp.data, nativeLse),
        rowsTimesRel: rel(rowsTimes.data, nativeRowsTimes),
        writeScoresRel: rel(writeScores.data, scores.subarray(0, C * F)),
        readScoresRel: rel(readScores.data, scores.subarray(C * F, 3 * C * F)),
      },
    };
  } finally {
    runtime.free();
  }
}

/**
 * Prefix reuse: a three-turn conversation, each turn rendering the last one's prompt, its reply and
 * a new question, at each prefill chunk size given. Turns 2 and 3 run with the session's prefix
 * kept from the turn before (`sessionPrefix.ts`; turn 3 reuses positions turn 2's resumed prefill
 * wrote) and fresh (reset), and turn 2 once more under the naive rule, as a finding only: truncate
 * to the longest prefix the session holds, turn 1's decode positions included, and prefill from
 * there. Every forward's logits are compared with the fresh run's, bit for bit and by their largest
 * relative difference.
 */
export async function reuse(base: string, options: { chunks: number[]; contextTokens: number; maxTokens: number }) {
  const core = await loadDrowseCore();
  const reference = await (await fetch(`${base}/reference.json`)).json() as Reference;
  const runtime = await MelatoninRuntime.load(new HttpRangeWeightSource(base), {
    maxSequence: options.contextTokens,
    prefillChunkSize: Math.max(...options.chunks),
  });
  try {
    const chat = reference.chat === true;
    const thinkingProfile = chat ? runtime.thinkingProfile() : null;
    const questions = [
      "Tell me about the history of the old river town, where traders met to exchange grain, salt and cloth.",
      "What did the traders do in winter, when the river froze and the boats could not move?",
      "And how did the town change once the railway reached it?",
    ];
    const inputFor = (turn: number, replies: string[]): MelatoninGenerationPlan["input"] => chat
      ? {
        kind: "chat",
        messages: questions.slice(0, turn + 1).flatMap((content, index) => index < turn
          ? [{ role: "user" as const, content }, { role: "assistant" as const, content: replies[index] }]
          : [{ role: "user" as const, content }]),
      }
      : { kind: "raw", prompt: questions.slice(0, turn + 1).map((question, index) => index < turn ? `${question}${replies[index]}` : question).join("\n\n") };
    const plan = (input: MelatoninGenerationPlan["input"], hookProgram: CompiledMelatoninSteering | null): MelatoninGenerationPlan => ({
      input,
      thinking: false,
      thinkingProfile,
      sampling: { temperature: 0, max_tokens: options.maxTokens },
      hookProgram,
    });
    const generate = async (run: ReturnType<typeof recordingEngine>, input: MelatoninGenerationPlan["input"], hookProgram: CompiledMelatoninSteering | null) => {
      const tokens: number[] = [];
      const result = await streamMelatoninGeneration(run.engine, {
        ...plan(input, hookProgram),
        onRawToken: (row) => { if (row.tokenId !== null) tokens.push(row.tokenId); },
      }, () => {});
      run.prepared?.free();
      return { tokens, text: result.text, logits: run.logits };
    };
    const compare = (left: Float32Array[], right: Float32Array[]) => {
      let bitwise = left.length === right.length;
      let maxRel = left.length === right.length ? 0 : Number.POSITIVE_INFINITY;
      for (let index = 0; index < Math.min(left.length, right.length); index += 1) {
        const a = new Uint32Array(left[index].buffer, left[index].byteOffset, left[index].length);
        const b = new Uint32Array(right[index].buffer, right[index].byteOffset, right[index].length);
        if (a.length !== b.length || a.some((value, i) => value !== b[i])) bitwise = false;
        maxRel = Math.max(maxRel, rel(left[index], right[index]));
      }
      return { bitwise, maxRel };
    };
    const sharedLength = (a: readonly number[], b: readonly number[]) => {
      let shared = 0;
      while (shared < Math.min(a.length, b.length) && a[shared] === b[shared]) shared += 1;
      return shared;
    };
    const prefix = runtime.sessionPrefix;
    const info = runtime.model.info;
    const steered = syntheticSteering(core, info.num_layers, info.hidden_size);
    const variants = [];
    for (const chunk of options.chunks) {
      const engine = (overrides: Partial<MelatoninGenerationEngine> = {}) =>
        recordingEngine(runtime, { prefillChunkSize: chunk, ...overrides });
      for (const [label, hookProgram] of [["unsteered", null], ["steered", steered]] as const) {
        // The kept chain: turn 1 fresh, then each turn on the prefix the one before left.
        runtime.resetSession();
        const replies: string[] = [];
        const prompts: number[][] = [];
        const kept = [];
        for (let turn = 0; turn < questions.length; turn += 1) {
          const input = inputFor(turn, replies);
          prompts.push(runtime.renderPrompt(plan(input, hookProgram)).ids);
          let held = 0;
          let reuseStart = 0;
          const run = engine({
            sessionPrefix: {
              begin: (ids: readonly number[], identity: string | null, size: number) => {
                held = prefix.held;
                return (reuseStart = prefix.begin(ids, identity, size));
              },
              prefilled: (ids: readonly number[], start: number, end: number) => prefix.prefilled(ids, start, end),
            },
          });
          const output = await generate(run, input, hookProgram);
          kept.push({ ...output, held, reuseStart });
          replies.push(output.text);
        }
        // The same turns fresh.
        const turns = [];
        for (let turn = 1; turn < questions.length; turn += 1) {
          runtime.resetSession();
          const fresh = await generate(engine(), inputFor(turn, replies), hookProgram);
          const logits = compare(kept[turn].logits, fresh.logits);
          turns.push({
            turn: turn + 1,
            prompt: prompts[turn].length,
            sharedWithLast: sharedLength(prompts[turn - 1], prompts[turn]),
            held: kept[turn].held,
            reuseStart: kept[turn].reuseStart,
            tokensMatch: JSON.stringify(kept[turn].tokens) === JSON.stringify(fresh.tokens),
            tokens: fresh.tokens.length,
            logitsBitwise: logits.bitwise,
            maxLogitRel: logits.maxRel,
            fresh,
          });
        }
        // The naive rule on turn 2, as a finding: the session holds turn 1's prompt and every token
        // its decode fed.
        runtime.resetSession();
        const fed: number[] = [];
        await generate(engine({
          forward: async (ids: readonly number[], hooks: Parameters<MelatoninRuntime["forward"]>[1], logits: "none" | "last") => {
            fed.push(...ids);
            return runtime.forward(ids, hooks, logits);
          },
        }), inputFor(0, replies), hookProgram);
        let naiveStart = 0;
        const naive = await generate(engine({
          sessionPrefix: {
            begin: (ids: readonly number[]) => {
              const limit = Math.min(fed.length, ids.length - 1);
              while (naiveStart < limit && fed[naiveStart] === ids[naiveStart]) naiveStart += 1;
              if (naiveStart > 0) runtime.session.truncate(naiveStart);
              else runtime.session.reset();
              return naiveStart;
            },
            prefilled: () => undefined,
          },
        }), inputFor(1, replies), hookProgram);
        runtime.resetSession();
        const naiveLogits = compare(naive.logits, turns[0].fresh.logits);
        variants.push({
          label,
          chunk,
          turn1: { prompt: prompts[0].length, tokens: kept[0].tokens.length },
          turns: turns.map(({ fresh: _, ...rest }) => rest),
          naive: {
            reuseStart: naiveStart,
            decodePositions: Math.max(0, naiveStart - prompts[0].length),
            tokensMatch: JSON.stringify(naive.tokens) === JSON.stringify(turns[0].fresh.tokens),
            firstDivergence: turns[0].fresh.tokens.findIndex((token, index) => naive.tokens[index] !== token),
            logitsBitwise: naiveLogits.bitwise,
            maxLogitRel: naiveLogits.maxRel,
          },
        });
      }
    }
    steered.program.free();
    return { model: reference.model, adapter: runtime.context.adapterName, variants };
  } finally {
    runtime.free();
  }
}

/** What melatonin_units_reference.py writes beside a model (`units-reference.json`). */
interface UnitReading {
  value: number;
  unit: string;
  per_layer: Record<string, number>;
  depth: { center: number[]; spread: number[]; basis: string };
  meta?: Record<string, unknown>;
}

interface UnitReadingsReferenceCase {
  id: string;
  expr: string;
  tokens: number[];
  forwards: number;
  scores: (Record<string, number> | null)[];
  program_json: string | null;
  token_rows: { token_id: number; raw_index: number | null; units: Record<string, UnitReading> | null }[];
  slens: Record<string, UnitReading>[];
  aggregate: { instruments?: Record<string, { readings?: Record<string, UnitReading> }> } | null;
}

interface UnitReadingsReference {
  model: string;
  prompt: string;
  chat: boolean;
  thinking: boolean | null;
  hidden_size: number;
  n_layers: number;
  s_layers: number[];
  unit_probes: Record<string, string>;
  unit_scales: Record<string, number[]>;
  slens_probes: Record<string, number>;
  atom: { word: string; token_id: number; raised_layers: number[] };
  gate: { probe: string; threshold: number; alpha: number };
  prompt_ids: number[];
  cases: UnitReadingsReferenceCase[];
}

/** The largest difference between two readings' numbers (value, per-layer, depth, a unit's raw
 *  meta), and whether every field is equal: a native reading is rounded to six significant digits
 *  (a unit's raw meta to six decimals), and so is the browser's. */
function readingDiff(
  browser: UnitReading | undefined,
  native: UnitReading | undefined,
): { diff: number; equal: boolean; worst: string; fields: number; equalFields: number } {
  if (browser === undefined || native === undefined) {
    return { diff: Number.POSITIVE_INFINITY, equal: false, worst: "missing", fields: 0, equalFields: 0 };
  }
  const pairs: [string, number, number][] = [["value", browser.value, native.value]];
  for (const [layer, value] of Object.entries(native.per_layer)) pairs.push([`z${layer}`, browser.per_layer[layer] ?? Number.NaN, value]);
  pairs.push(["center", browser.depth.center[0], native.depth.center[0]], ["spread", browser.depth.spread[0], native.depth.spread[0]]);
  for (const key of ["activation", "write_norm"]) {
    if (native.meta?.[key] !== undefined) pairs.push([key, Number(browser.meta?.[key]), Number(native.meta[key])]);
  }
  let diff = 0;
  let worst = "";
  let equalFields = 0;
  let equal = Object.keys(browser.per_layer).length === Object.keys(native.per_layer).length &&
    browser.unit === native.unit && browser.depth.basis === native.depth.basis;
  for (const [name, left, right] of pairs) {
    let gap = Math.abs(left - right) / Math.max(1, Math.abs(right));
    if (Number.isNaN(gap)) gap = Number.POSITIVE_INFINITY;
    if (gap > diff) {
      diff = gap;
      worst = `${name} ${left} vs ${right}`;
    }
    if (left === right) equalFields += 1;
    else equal = false;
  }
  return { diff, equal, worst, fields: pairs.length, equalFields };
}

/**
 * Units and `slens/` parity against melatonin_units_reference.py: the browser's S read on native's
 * own block-output rows (math isolation), the `slens/` atom's footprint and raised profile, then a
 * greedy generation per case on melatonin with the units and `slens/` families measuring (native's
 * program run as given; the gate on the `slens/` probe bound as the backend binds it), its tokens,
 * per-token readings, gate scores and aggregate compared with native's.
 */
export async function unitReadings(base: string, options: { prefillChunk: number; contextTokens: number }) {
  const { decodeFp32Safetensors } = await import("../src/hosted/artifacts/safetensors");
  const { SlensReader, slensSource, slensReads, slensGatePort, slensReading } = await import("../src/hosted/runtime/melatonin/slensReads");
  const { unitReads, rawUnitGateSpecs } = await import("../src/hosted/runtime/melatonin/unitReads");
  const { GenerationMeasurements } = await import("../src/hosted/runtime/melatonin/instrumentReads");
  const { melatoninSites } = await import("../src/hosted/runtime/melatonin/steering");
  const { melatoninUnitSource } = await import("../src/hosted/runtime/melatonin/unitSource");
  const { unitTapScale } = await import("../src/hosted/runtime/units/unitProgram");
  const { DEFAULT_LENS_BAND } = await import("../src/hosted/runtime/units/lensReads");
  const { sTokenResolver } = await import("../src/hosted/runtime/units/packSource");
  const { parseSteeringExpression } = await import("../src/hosted/runtime/steeringExpression");
  const { raiseLensRead } = await import("../src/hosted/runtime/browserCorePack");
  const core = await loadDrowseCore();
  const reference = await (await fetch(`${base}/units-reference.json`)).json() as UnitReadingsReference;
  const bytes = async (name: string) => {
    const response = await fetch(`${base}/${name}`);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  };
  const json = async (name: string) => JSON.parse(new TextDecoder().decode(await bytes(name)));
  const runtime = await MelatoninRuntime.load(new HttpRangeWeightSource(base), {
    maxSequence: options.contextTokens,
    prefillChunkSize: options.prefillChunk,
  });
  try {
    const d = reference.hidden_size;
    const nLayers = reference.n_layers;
    // The packs, as the registry hands them to the units members (`compilerUnitsPackSource`).
    const statsSidecar = await json("core-neutral-statistics.json");
    // Any-rank fp32 tensors, flat (the neutral statistics hold rank-3 ones).
    const stats = await bytes(`core-${statsSidecar.tensor_file}`);
    const header = JSON.parse(new TextDecoder().decode(stats.subarray(8, 8 + Number(new DataView(stats.buffer, stats.byteOffset).getBigUint64(0, true)))));
    const dataStart = 8 + Number(new DataView(stats.buffer, stats.byteOffset).getBigUint64(0, true));
    const tensor = (name: string) => {
      const [start, end] = header[name].data_offsets as [number, number];
      return new Float32Array(stats.slice(dataStart + start, dataStart + end).buffer);
    };
    const slensPack = await json("slens-pack.json");
    const embeddingRecord = await json("slens-embedding-statistics.json");
    const embedding = decodeFp32Safetensors(await bytes("slens-embedding-statistics.safetensors"));
    const maskBytes = await bytes("slens-embedding-statistics.mask.u32");
    const matrices = new Map<number, Float32Array>();
    const packs = {
      band: DEFAULT_LENS_BAND,
      async statistics() {
        return {
          statistics: {
            documents: statsSidecar.n_documents,
            neuronMean: tensor("neuron_mean"),
            neuronScale: tensor("neuron_scale"),
            headMean: tensor("head_mean"),
            headScale: tensor("head_scale"),
          },
          absent: null,
        };
      },
      async means() { return { out: tensor("out_mean"), mid: tensor("mid_mean") }; },
      lens: (family: "R" | "S") => family !== "S" ? null : {
        source: "pack:slens",
        identity: slensPack.lens_identity as string,
        sites: ["out" as const],
        layers: () => reference.s_layers,
        async fetch(_site: "out" | "mid", layer: number) {
          let matrix = matrices.get(layer);
          if (matrix === undefined) {
            matrix = decodeFp32Safetensors(await bytes(`slens-out.layer-${layer}.safetensors`)).tensor(`layer_${layer}`, [d, d]).data;
            matrices.set(layer, matrix);
          }
          return matrix;
        },
      },
      async embeddingStatistics() {
        return {
          meanE: embedding.tensor("mean_E", [d]).data,
          sigmaE: embedding.tensor("sigma_E", [d, d]).data,
          mask: new Uint32Array(maskBytes.buffer, maskBytes.byteOffset, maskBytes.byteLength / 4),
          embeddingScale: embeddingRecord.embedding_scale as number,
          source: embeddingRecord.mask.source as string,
          detail: embeddingRecord.mask.detail as string,
          maskDigest: embeddingRecord.mask_digest as string,
        };
      },
    };
    const model = runtime.model;
    const reader = new SlensReader(slensSource(packs, model)!);
    const layers = reference.s_layers;
    const probeIds = Object.values(reference.slens_probes);
    const probeNames = Object.keys(reference.slens_probes);

    // Math isolation: the S read on native's own rows, every forward of every case.
    const isolation = [];
    for (const entry of reference.cases) {
      const hidden = await fetchF32(`${base}/hidden-${entry.id}.bin`);
      let equal = 0;
      let compared = 0;
      let diff = 0;
      let worst = "";
      let fields = 0;
      let equalFields = 0;
      for (let forward = 0; forward < entry.forwards; forward += 1) {
        const offset = forward * layers.length * d;
        const rows = await reader.probeRows((layer) => {
          const index = layers.indexOf(layer);
          return hidden.subarray(offset + index * d, offset + (index + 1) * d);
        }, probeIds);
        probeNames.forEach((name, p) => {
          const result = readingDiff(slensReading(rows[p], layers) as UnitReading, entry.slens[forward][name]);
          compared += 1;
          fields += result.fields;
          equalFields += result.equalFields;
          if (result.equal) equal += 1;
          if (result.diff > diff) worst = result.worst;
          diff = Math.max(diff, result.diff);
        });
      }
      isolation.push({ id: entry.id, compared, equal, maxRel: diff, worst, fields, equalFields });
    }

    // The atom: its footprint K ẽ through the unit source (the token resolved by the runtime's
    // tokenizer, as the backend resolves it) and its raised profile through the core pack's
    // whitener (the compiler's `raisedLensReads`).
    const unitSource = await melatoninUnitSource(model, packs, {
      modelId: reference.model,
      resolveToken: sTokenResolver(
        { tokenizeText: async (text) => runtime.tokenize(text), tokenTexts: async (ids) => ids.map((id) => runtime.decode([id])) },
        () => runtime.vocabSize,
      ),
    });
    await unitSource.prepare(parseSteeringExpression(`1 slens/${reference.atom.word}`, { manifolds: [] }));
    const atom = unitSource.slensAtom(reference.atom.word)!;
    const nativeRaw = await fetchF32(`${base}/atom-raw.bin`);
    const nativeRaised = await fetchF32(`${base}/atom-raised.bin`);
    const whitenerSidecar = await json("core-neutral-whitener.json");
    const whitenerTensors = decodeFp32Safetensors(await bytes("core-neutral-whitener.safetensors"));
    let rawRel = 0;
    let raisedRel = 0;
    layers.forEach((layer, index) => {
      const raw = atom.directions.get(layer)!;
      rawRel = Math.max(rawRel, rel(raw, nativeRaw.subarray(index * d, (index + 1) * d)));
      const prefix = `layer_${layer}`;
      const rank = whitenerTensors.description.shapes.get(`${prefix}.basis`)![0];
      const raised = raiseLensRead({
        columns: d,
        rank,
        ridge: whitenerSidecar.ridge_per_layer[String(layer)],
        mean: Float64Array.from(whitenerTensors.tensor(`${prefix}.mean`, [d]).data),
        basis: Float64Array.from(whitenerTensors.tensor(`${prefix}.basis`, [rank, d]).data),
        eigenvalues: Float64Array.from(whitenerTensors.tensor(`${prefix}.eigenvalues`, [rank]).data),
        inverseScales: Float64Array.from(whitenerTensors.tensor(`${prefix}.inverse_scales`, [rank]).data),
      }, raw);
      const at = reference.atom.raised_layers.indexOf(layer);
      raisedRel = Math.max(raisedRel, rel(raised, nativeRaised.subarray(at * d, (at + 1) * d)));
    });

    // The units: each probe's tap and scale as the compiler serves them, raw firing through
    // drowse-core's UnitGate at scale 1.
    const unitProbes = new Map<string, { unit: { kind: "mlp" | "head"; layer: number; index: number }; scale: ReturnType<typeof unitTapScale> }>();
    const scaleDiff: Record<string, number> = {};
    for (const [name, selector] of Object.entries(reference.unit_probes)) {
      const match = /^L(\d+)\/(mlp|Q)(\d+)$/u.exec(selector)!;
      const unit = { kind: match[2] === "mlp" ? "mlp" as const : "head" as const, layer: Number(match[1]), index: Number(match[3]) };
      const scale = unitTapScale(unitSource.scales!, unitSource.spec!, unit);
      unitProbes.set(name, { unit, scale });
      const values = typeof scale.value === "number" ? [scale.value] : [...scale.value];
      scaleDiff[name] = Math.max(...values.map((value, i) => Math.abs(value - reference.unit_scales[name][i]) / Math.abs(reference.unit_scales[name][i])));
    }
    const rawGates = await runtime.unitGates(rawUnitGateSpecs(unitProbes));
    const sites = melatoninSites(model as unknown as SteeringModelPort);

    const input: MelatoninGenerationPlan["input"] = reference.chat
      ? { kind: "chat", messages: [{ role: "user", content: reference.prompt }] }
      : { kind: "raw", prompt: reference.prompt };
    const thinkingProfile = reference.chat ? runtime.thinkingProfile() : null;
    const thinking = thinkingProfile !== null && reference.thinking !== false;
    const promptIds = runtime.renderPrompt({ input, thinking }).ids;
    const cases = [];
    for (const entry of reference.cases) {
      const program = entry.program_json === null ? null : core.Program.fromJson(entry.program_json);
      const residual = new Map<string, ResidualGatePort>();
      if (program !== null) {
        for (const read of program.reads()) {
          const tokenId = reference.slens_probes[read.probe];
          if (tokenId !== undefined) residual.set(read.probe, slensGatePort(read.probe, tokenId, reader));
        }
      }
      const families = [
        unitReads(unitProbes, rawGates, { live: true, nLayers, sites }),
        slensReads(new Map(Object.entries(reference.slens_probes)), reader, { live: true }),
      ].filter((family) => family !== null);
      const measurements = new GenerationMeasurements(families, {
        bindings: { steering: entry.expr || null, lensSources: { S: "pack:slens" } },
        returnAggregate: true,
        contentSkipIds: runtime.contentSkipIds,
        decode: (id) => runtime.decode([id]),
      });
      let prepared: PreparedSteering | null = null;
      const engine: MelatoninGenerationEngine = Object.create(runtime, {
        prepareSteering: {
          value: async (compiled: CompiledMelatoninSteering | null, extraActions: readonly WireAction[] = []) => {
            prepared?.free();
            prepared = await PreparedSteering.prepare(
              model as unknown as SteeringModelPort,
              compiled?.program ?? null,
              compiled?.gates ?? {},
              { record: true, extraReads: extraActions },
            );
            return prepared;
          },
        },
      });
      const tokens: number[] = [];
      const tokenReadings: { raw: number; units?: Record<string, UnitReading>; lens?: Record<string, UnitReading> }[] = [];
      const result = await streamMelatoninGeneration(engine, {
        input,
        thinking,
        thinkingProfile,
        sampling: { temperature: 0, max_tokens: 32 },
        hookProgram: program === null ? null : { program, gates: { residual } },
        onRawToken: (row) => { if (row.tokenId !== null) tokens.push(row.tokenId); },
      }, (token) => {
        const envelope = token.measurements as { instruments?: Record<string, { readings?: Record<string, UnitReading> }> } | null | undefined;
        tokenReadings.push({
          raw: token.rawIndex ?? -1,
          units: envelope?.instruments?.units?.readings,
          lens: envelope?.instruments?.lens?.readings,
        });
      }, () => false, measurements);
      const firstDivergence = entry.tokens.findIndex((token, index) => tokens[index] !== token);
      const tokensMatch = firstDivergence === -1 && tokens.length === entry.tokens.length;
      // Per-token readings over the tokens both runs emitted alike.
      const agreeing = tokensMatch ? entry.tokens.length : Math.max(firstDivergence, 0);
      type Bucket = { compared: number; equal: number; maxRel: number; worst: string; fields: number; equalFields: number };
      const bucket = (): Bucket => ({ compared: 0, equal: 0, maxRel: 0, worst: "", fields: 0, equalFields: 0 });
      const compare = { units: bucket(), slens: bucket() };
      const add = (into: Bucket, result: ReturnType<typeof readingDiff>) => {
        into.compared += 1;
        into.fields += result.fields;
        into.equalFields += result.equalFields;
        if (result.equal) into.equal += 1;
        if (result.diff > into.maxRel) into.worst = result.worst;
        into.maxRel = Math.max(into.maxRel, result.diff);
      };
      const nativeByRaw = new Map(entry.token_rows.map((row) => [row.raw_index, row]));
      for (const row of tokenReadings) {
        if (row.raw < 0 || row.raw >= agreeing) continue;
        const native = nativeByRaw.get(row.raw);
        for (const name of unitProbes.keys()) add(compare.units, readingDiff(row.units?.[name], native?.units?.[name]));
        for (const name of probeNames) add(compare.slens, readingDiff(row.lens?.[name], entry.slens[row.raw]?.[name]));
      }
      // Gate scores: each forward's, against native's (exact values, not rounded).
      const records = (prepared as PreparedSteering | null)?.records ?? [];
      let gateErr = 0;
      let gatesCompared = 0;
      records.forEach((record, index) => {
        if (index >= agreeing) return;
        for (const [key, value] of Object.entries(record.scores ?? {})) {
          const native = entry.scores[index]?.[key];
          if (native === undefined) {
            gateErr = Number.POSITIVE_INFINITY;
            continue;
          }
          gatesCompared += 1;
          gateErr = Math.max(gateErr, Math.abs(value - native) / Math.max(1, Math.abs(native)));
        }
      });
      // The aggregate (the last content token's forward).
      const aggregate = bucket();
      if (tokensMatch) {
        const browserAggregate = result.measurements as { instruments?: Record<string, { readings?: Record<string, UnitReading> }> } | undefined;
        for (const family of ["units", "lens"]) {
          for (const [name, native] of Object.entries(entry.aggregate?.instruments?.[family]?.readings ?? {})) {
            add(aggregate, readingDiff(browserAggregate?.instruments?.[family]?.readings?.[name], native));
          }
        }
      }
      cases.push({
        id: entry.id,
        expr: entry.expr,
        tokensMatch,
        firstDivergence,
        tokens: tokens.length,
        nativeTokens: entry.tokens.length,
        units: compare.units,
        slens: compare.slens,
        gatesCompared,
        maxGateErr: gateErr,
        gatesFired: program === null ? null : records.slice(1, agreeing).map((record) => record.frame.slice(1).map(Number).join("")).join(""),
        aggregate,
        text: result.text,
      });
      (prepared as PreparedSteering | null)?.free();
      program?.free();
    }
    return {
      model: reference.model,
      adapter: runtime.context.adapterName,
      promptIdsMatch: JSON.stringify(promptIds) === JSON.stringify(reference.prompt_ids),
      isolation,
      atom: { tokenId: atom.tokenId, nativeTokenId: reference.atom.token_id, rawRel, raisedRel },
      scaleDiff,
      cases,
    };
  } finally {
    runtime.free();
  }
}
