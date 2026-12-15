// Choice scoring's token spans, as native drowse cuts them (`drowse.generation.scoring`).

/** The longest common prefix of two id lists (native `shared_prefix_len`): where a candidate's
 *  tokens part from its context's, the last prefix token included when the candidate
 *  retokenizes it ("Monday" against "Tuesday"). */
export function sharedTokenPrefix(left: readonly number[], right: readonly number[]): number {
  const length = Math.min(left.length, right.length);
  let index = 0;
  while (index < length && left[index] === right[index]) index += 1;
  return index;
}

/** Each candidate's scored sequence and the start of its span (native `choice_sequences`): the
 *  context's render, then `assistantPrefix + choice` tokenized after it. A cut of the sequence's
 *  length marks a degenerate candidate (no token of its own); position 0 has no predictor, so a
 *  span never starts there. */
export function choiceSequences(
  renderIds: readonly number[],
  encode: (text: string) => readonly number[],
  assistantPrefix: string,
  choices: readonly string[],
): { seqs: number[][]; cuts: number[] } {
  const ids = (text: string) => (text === "" ? [] : [...encode(text)]);
  const prefixIds = [...renderIds, ...ids(assistantPrefix)];
  const seqs: number[][] = [];
  const cuts: number[] = [];
  for (const choice of choices) {
    const full = [...renderIds, ...ids(assistantPrefix + choice)];
    seqs.push(full);
    cuts.push(Math.max(1, sharedTokenPrefix(prefixIds, full)));
  }
  return { seqs, cuts };
}
