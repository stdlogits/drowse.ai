// What the melatonin session's KV cache holds that the next generation may keep: the prompt token
// ids a past generation prefilled, and the prefill identity they were computed under. A chat's
// next turn renders the same conversation plus the new turn, so instead of resetting the session
// and prefilling everything again, a generation truncates the session to the part it can reuse and
// prefills only the rest.
//
// The rule is exactness: a reused prefix must leave the session holding exactly the bytes a fresh
// prefill of the new prompt would, so a generation gives the same tokens and logits with reuse on
// or off. melatonin computes a position the same way whatever forward it sits in, with one
// exception: its matmul runs a forward of at most four tokens as a matrix-vector product and a
// longer one through the tiled kernel (`Ops::linear`, melatonin-core `ops/matmul.rs`), and the two
// sum in different orders. Attention, norms, rope and the steering hooks work row by row, and a
// tiled product's row does not depend on the rows beside it. So:
//
// - Only positions a prefill forward of more than four tokens wrote are kept. That leaves out
//   every decode position (one token, matrix-vector, and the decode frame's gates and phases),
//   and a prompt's last forward when it is that short.
// - The prefill after the reused part runs to the next line of the prefill chunk grid, then on the
//   grid, so its last forward is the fresh prefill's last forward. When the first forward would be
//   four tokens or fewer, the reuse backs off until it is five (or starts on the grid line).
// - The prompt's last position is always prefilled: its logits sample the first token. And it is
//   never kept: it is generated position 0, which a generated-scope steering term steers on that
//   row alone, while a later prompt that extends this one reads it as an interior prompt position.
//
// So a turn reuses nearly all the history it shares with the last prompt, at any chunk size. The
// stricter rule of reusing whole chunks on the grid only (the same forwards as a fresh prefill)
// is exact without the row-independence argument, but at drowse.ai's chunk of 2048 it reuses
// nothing until a chat passes 2048 tokens. `melatonin-model-check.mjs --reuse` checks the rule
// bit for bit on real checkpoints; a change to melatonin's kernel dispatch shows up there.
//
// The prefill identity is the steering program's byte-stable JSON (`Program.toJson()`), or ""
// for an unsteered generation. Steering changes the activations every later position attends to,
// so a different program invalidates the whole cache; keying on the JSON rather than on the
// program object means recompiling the same expression (a validation in between hands back a new
// object) still reuses, while any change to the terms, their controls or their gates (which never
// fire in a prefill, so the key is stricter than it must be) resets. A generated-scope term steers
// the prompt's last position only, which the ledger never keeps, so it too could share an
// unsteered prefix; the key stays the JSON all the same. The alternative, resetting
// whenever the program object changes, would lose reuse on every recompile and buy nothing: the
// JSON is what the program computes. A program with declared state (a curved write keeps its foot
// in a state slot that evolves along positions and is not snapshotted at a forward boundary) and
// a generation with position-targeted steering never reuse, and when melatonin refuses the
// truncation (a recurrent layout keeps a running state it can only rewind to 0 or the current
// position) the session resets.
//
// Every other use of the session (fitting capture, replays) goes through `reset`, which empties
// the ledger.

import type { SteeringProgramPort } from "./steering";

/** A melatonin forward of at most this many tokens runs its matmuls as matrix-vector products. */
export const MATRIX_VECTOR_TOKENS = 4;

/** The session calls the ledger makes (melatonin's `MelatoninSession`). */
export interface PrefixSessionPort {
  reset(): void;
  truncate(length: number): void;
}

/** What a generation asks of the ledger (`MelatoninGenerationEngine.sessionPrefix`). */
export interface SessionPrefixPort {
  /** Ready the session to prefill `promptIds` in chunks of `chunkSize` under `identity` (null:
   *  nothing may be reused or kept) and return the position the prefill starts at. */
  begin(promptIds: readonly number[], identity: string | null, chunkSize: number): number;
  /** A prefill forward over the prompt's ids `[start, end)` completed. */
  prefilled(promptIds: readonly number[], start: number, end: number): void;
}

export class SessionPrefix implements SessionPrefixPort {
  private ids: readonly number[] = [];
  private identity: string | null = null;

  constructor(private readonly session: PrefixSessionPort) {}

  /** Reset the session: it holds nothing a generation may reuse. */
  reset(): void {
    this.ids = [];
    this.identity = null;
    this.session.reset();
  }

  begin(promptIds: readonly number[], identity: string | null, chunkSize: number): number {
    let start = identity !== null && identity === this.identity
      ? reusableStart(this.ids, promptIds, chunkSize)
      : 0;
    if (start > 0) {
      try {
        this.session.truncate(start);
      } catch {
        start = 0;
      }
    }
    if (start === 0) this.session.reset();
    this.ids = promptIds.slice(0, start);
    this.identity = identity;
    return start;
  }

  prefilled(promptIds: readonly number[], start: number, end: number): void {
    if (this.identity === null || start !== this.ids.length || end - start <= MATRIX_VECTOR_TOKENS) return;
    this.ids = promptIds.slice(0, Math.min(end, promptIds.length - 1));
  }

  /** How many prompt positions the session holds for reuse (for a check or a trace). */
  get held(): number {
    return this.ids.length;
  }
}

/** The end of the prefill forward that starts at `start`: the next line of the chunk grid. */
export function prefillEnd(start: number, length: number, chunkSize: number): number {
  return Math.min((Math.floor(start / chunkSize) + 1) * chunkSize, length);
}

/** Where the prefill of `promptIds` may start when the session holds `held`: their shared prefix,
 *  below the prompt's last position, backed off so the first forward is not a matrix-vector one
 *  where a fresh prefill's is not. */
export function reusableStart(held: readonly number[], promptIds: readonly number[], chunkSize: number): number {
  const limit = Math.min(held.length, promptIds.length - 1);
  let start = 0;
  while (start < limit && held[start] === promptIds[start]) start += 1;
  const line = Math.floor(start / chunkSize) * chunkSize;
  const end = prefillEnd(start, promptIds.length, chunkSize);
  if (start > line && end - start <= MATRIX_VECTOR_TOKENS) start = Math.max(line, end - MATRIX_VECTOR_TOKENS - 1);
  return start;
}

const identities = new WeakMap<object, string | null>();

/** The prefill identity of a generation: its program's JSON ("" unsteered), or null when the
 *  generation may not reuse or leave a prefix (declared state, position-targeted steering, a
 *  program that cannot write its JSON). */
export function prefillIdentity(plan: {
  readonly hookProgram?: { readonly program: SteeringProgramPort | null } | null;
  readonly position_spans?: unknown;
  readonly position_indices?: unknown;
}): string | null {
  if (plan.position_spans != null || plan.position_indices != null) return null;
  const program = plan.hookProgram?.program ?? null;
  if (program === null) return "";
  if (identities.has(program)) return identities.get(program)!;
  const stateful = program.stateLens === undefined || program.stateLens.length > 0;
  const identity = stateful || program.toJson === undefined ? null : program.toJson();
  identities.set(program, identity);
  return identity;
}
