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
import { PreparedSteering, type SteeringModelPort, type UnitGatePort } from "../src/hosted/runtime/melatonin/steering";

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
  frames: boolean[][];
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
    for (const entry of reference.cases) {
      // The program native ran (its Program JSON) is the one executed here, so the engines are
      // compared on the same program; the wasm Composer's rebuild from native's PlanBuilder calls
      // is checked against it separately (byte-equal JSON, or its largest numeric difference).
      const rebuilt = entry.calls.length === 0 ? null : buildProgram(core, entry.calls, whitener);
      const program = entry.program_json == null ? rebuilt : core.Program.fromJson(entry.program_json);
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
        const match = /^(neuron|head)\/L(\d+)[nh](\d+)$/u.exec(probe);
        if (match === null) throw new Error(`unparsed unit gate ${probe}`);
        const unit = { kind: match[1] as "neuron" | "head", layer: Number(match[2]), index: Number(match[3]) };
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
      const nativeFrames = entry.controls !== null && entry.controls > 1 ? entry.frames.slice(0, frames.length) : frames;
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
        framesMatch: JSON.stringify(frames) === JSON.stringify(nativeFrames),
        genStepsMatch: program === null ||
          (forwardsAligned && JSON.stringify(genSteps) === JSON.stringify(entry.gen_steps.slice(0, genSteps.length))),
        composerJsonDiff,
        gatesFired: entry.controls !== null && entry.controls > 1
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
