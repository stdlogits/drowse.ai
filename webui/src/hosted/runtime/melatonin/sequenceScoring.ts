// Teacher-forced token scoring on melatonin (native `_score_choice_set`): each sequence runs
// through the model once, in prefill-sized chunks on a fresh session, under its steering at rest
// (`Program.frame()` with no scores, the frame native's hooks hold outside a decode loop), with
// `lm_head` only at the positions that predict a scored token. Each scored token's log-probability
// is the fp32 logits' log-softmax at its predictor, accumulated in f64.

import type { MelatoninModel, PreparedHookProgram } from "@stdlogits/melatonin";
import type { CompiledMelatoninSteering } from "./melatoninGeneration";
import { melatoninFailure } from "./errors";
import { PreparedSteering, type SteeringModelPort } from "./steering";

export interface SequenceScoringEngine {
  readonly model: Pick<MelatoninModel, "forward" | "newSession">;
  readonly prefillChunkSize: number;
  readonly vocabSize: number;
}

export interface SequenceScoringRequest {
  /** Each sequence's token ids. */
  readonly sequences: readonly (readonly number[])[];
  /** Each sequence's first scored position (≥ 1: position 0 has no predictor). */
  readonly cuts: readonly number[];
  readonly hookProgram: CompiledMelatoninSteering | null;
  readonly signal?: AbortSignal;
}

/** Each sequence's log-probabilities of its tokens from its cut on. */
export async function scoreSequences(
  engine: SequenceScoringEngine,
  request: SequenceScoringRequest,
): Promise<number[][]> {
  if (request.sequences.length !== request.cuts.length) {
    throw new TypeError("Each scored sequence needs its cut");
  }
  for (const [index, sequence] of request.sequences.entries()) {
    const cut = request.cuts[index];
    if (!Number.isSafeInteger(cut) || cut < 1) throw new RangeError("A scored span starts at position 1 or later");
    for (const id of sequence) {
      if (!Number.isSafeInteger(id) || id < 0 || id >= engine.vocabSize) {
        throw Object.assign(new Error(`Token ID ${id} is outside the vocabulary`), {
          code: "INVALID_REPLAY_REQUEST", status: 400, recoverable: true,
        });
      }
    }
  }
  const program = request.hookProgram?.program ?? null;
  const steering = program === null
    ? null
    : await PreparedSteering.prepare(
      engine.model as unknown as SteeringModelPort,
      program,
      request.hookProgram!.gates,
    );
  try {
    steering?.applyFrame(program!.frame(false, false, 0, null));
    const hooks = steering === null ? undefined : steering.hooks as unknown as PreparedHookProgram;
    const out: number[][] = [];
    for (const [index, sequence] of request.sequences.entries()) {
      out.push(await scoreOne(engine, sequence, request.cuts[index], hooks, request.signal));
    }
    return out;
  } finally {
    steering?.free();
  }
}

async function scoreOne(
  engine: SequenceScoringEngine,
  sequence: readonly number[],
  cut: number,
  hooks: PreparedHookProgram | undefined,
  signal: AbortSignal | undefined,
): Promise<number[]> {
  const length = sequence.length;
  if (cut >= length) return [];
  const V = engine.vocabSize;
  const scores: number[] = [];
  const session = engine.model.newSession(length);
  try {
    for (let start = 0; start < length - 1; start += engine.prefillChunkSize) {
      signal?.throwIfAborted();
      const stop = Math.min(length, start + engine.prefillChunkSize);
      // Positions p in [cut - 1, length - 2] predict token p + 1.
      const positions: number[] = [];
      for (let p = Math.max(start, cut - 1); p < Math.min(stop, length - 1); p += 1) positions.push(p - start);
      let logits: Float32Array;
      try {
        const forward = await engine.model.forward(Uint32Array.from(sequence.slice(start, stop)), {
          session,
          ...(hooks === undefined ? {} : { hooks }),
          logits: positions.length === 0 ? "none" : { positions },
        });
        logits = forward.logits;
      } catch (error) {
        throw melatoninFailure(error, "MELATONIN_FORWARD_FAILED");
      }
      positions.forEach((relative, row) => {
        const target = sequence[start + relative + 1];
        scores.push(logSoftmaxAt(logits, row * V, V, target));
      });
    }
  } finally {
    session.free();
  }
  return scores;
}

function logSoftmaxAt(logits: Float32Array, offset: number, width: number, target: number): number {
  let max = -Infinity;
  for (let j = 0; j < width; j += 1) max = Math.max(max, logits[offset + j]);
  let total = 0;
  for (let j = 0; j < width; j += 1) total += Math.exp(logits[offset + j] - max);
  return logits[offset + target] - max - Math.log(total);
}
