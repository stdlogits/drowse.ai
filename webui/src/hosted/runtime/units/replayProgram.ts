// The steering a node replay runs under, engine-neutral (native `drowse/loom/replay.py`'s
// controls): what the host needs to split a replay into segments where any control's firing
// changes, and to evaluate each segment's controls as the decode loop did.
//
// drowse-core's `Program` is a `ReplayProgram` as it stands:
//   - `controls` is `program.controls` (drowse-core `Control`, Python's `Trigger`; `controls[0]`
//     is the always-on control);
//   - `frame(prefill, thinking, genStep, scores, endsPrompt, rows)` is `program.frame(...)`: per
//     control `0` off, `1` firing on every row of that forward, `2` on its last row alone (a
//     generated-scope control at the forward that ends the prompt, `endsPrompt`, whose last row
//     produces generated token 0); `genStep` the index of the generated token the forward
//     produces (0 for the prefill, 1 for the first decode step), `scores` the last forward's gate
//     scores by probe name (a missing one leaves its gate shut), `rows` the forward's rows.
// An engine's block-sites backend maps a frame onto its own hooks (melatonin:
// `MelatoninWire.mask(frame)`, through the wire it emitted for the program it was handed in
// `openReplay`), and after each forward scores the program's gates as its generation does
// (melatonin: `PreparedSteering.score`), returning them in `BlockSitesForwardReadback.gateScores`.
import type { Control } from "@stdlogits/drowse/core";

/** One control of a replayed program: when its terms fire. `prompt` / `generated` say which
 *  positions, `thinking` / `response` which decode phase, `first_n` / `after_n` the generated
 *  window, `gate` the probe whose last reading gates it (a gate never fires in the prefill). */
export type ReplayControl =
  & Readonly<Pick<Control, "prompt" | "generated" | "thinking" | "response" | "first_n" | "after_n">>
  & { readonly gate: { readonly probe: string } | null };

/** A steering program as a replay drives it: its controls, and which of them fire on one
 *  forward. The engine's own compiled program travels with it (`openReplay` receives the object
 *  the loom compiled, so an engine reads what else it carries). */
export interface ReplayProgram {
  readonly controls: readonly ReplayControl[];
  /** One fire code per control on a forward in this state: `0` off, `1` every row, `2` the last
   *  row alone. */
  frame(
    prefill: boolean,
    thinking: boolean,
    genStep: number,
    scores?: Map<string, number> | null,
    endsPrompt?: boolean,
    rows?: number,
  ): Uint8Array;
}

/** The program of an unsteered replay: no controls, nothing fires. */
export const EMPTY_REPLAY_PROGRAM: ReplayProgram = Object.freeze({
  controls: Object.freeze([]) as readonly ReplayControl[],
  frame: () => new Uint8Array(0),
});

/** Fires on every prefill and decode token in either phase, with no window and no gate
 *  (drowse-core `Control::BOTH`): its firing never changes along a replay. */
export function alwaysFires(control: ReplayControl): boolean {
  return control.prompt && control.generated && control.thinking && control.response &&
    control.first_n === null && control.after_n === null && control.gate === null;
}

/** Gated on decode steps: its gate reads the previous forward, so a replay steps one position
 *  per forward. (A gated control never fires in the prefill.) */
export function gatedOnDecode(control: ReplayControl): boolean {
  return control.gate !== null && control.generated;
}

/** Fires on one generated phase only (`@thinking`, `@after`): it follows the decode loop's
 *  thinking state, which a node does not record (at the prompt's last position too, generated
 *  position 0, in the phase the prompt ended in). */
export function followsThinkingPhase(control: ReplayControl): boolean {
  return control.generated && control.thinking !== control.response;
}
