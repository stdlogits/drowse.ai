// Unit activity (native `NodeReplayer._activity`) on drowse-core's replay reducers
// (crates/drowse-core/DESIGN.md §2.5, "Replay reducers"): the B1 request becomes an
// `ActivityPlan`, whose wire (`buildActivityWire`, or `Program.toActivityWire` under steering)
// runs the reductions as melatonin `CustomWgsl` hooks into one session state slot, and the slot
// read back after the replay becomes the B1 result the host ranks (`unitActivity`).
//
// The slot holds, in order: per layer each neuron's `peak_val [dFF]` then `peak_row_p1 [dFF]`;
// per layer each head's `peak_val [H]` then `peak_row_p1 [H]`; the traces `[n_traces, rowCount]`;
// with a population row, per layer `neurons [dFF]` then `heads [H]`; then the reducers' head
// scratch. `peak_row_p1 = 0` is a unit no produced row reached.
import type { ActivityPlan } from "@stdlogits/drowse/core";
import type { DrowseCore } from "../drowseCore";
import { activityStateLayout, unitScalesLayout, type BlockSitesActivityRequest } from "../modelBackend";
import type { BlockSpec } from "../units/blockSpec";

/** The drowse-core kernels the block-sites surface runs: head write grams and unsteered
 *  activity wires (a steered one comes from the program, `toActivityWire`). */
export type ReplayKernels = Pick<DrowseCore, "packHeadGram" | "buildActivityWire">;

export interface ActivityPlanInput {
  readonly spec: BlockSpec;
  readonly layerCount: number;
  readonly request: BlockSitesActivityRequest;
  /** `[L, 2·dFF + H]` (`unitScalesLayout`). */
  readonly scales: Float32Array;
  /** Every head's write gram `[L, H, hd, hd]`. */
  readonly grams: Float32Array;
  /** Each layer's post-attention (sandwich) norm ε, or null without one. */
  readonly attnOutNormEps: readonly (number | null)[];
}

/** The reducers' plan for one replay: every layer, every population layer. */
export function activityPlan(input: ActivityPlanInput): ActivityPlan {
  const { spec, request } = input;
  const F = spec.dFF;
  const H = spec.nHeads;
  const hd = spec.headDim;
  const scales = unitScalesLayout(spec);
  const gramStride = H * hd * hd;
  return {
    layers: Array.from({ length: input.layerCount }, (_, layer) => {
      const base = layer * scales.stride;
      return {
        dFf: F,
        nHeads: H,
        headDim: hd,
        attnOutNormEps: input.attnOutNormEps[layer] ?? null,
        neuronScalePlus: input.scales.subarray(base + scales.positive, base + scales.positive + F),
        neuronScaleMinus: input.scales.subarray(base + scales.negative, base + scales.negative + F),
        headScale: input.scales.subarray(base + scales.head, base + scales.head + H),
        headGrams: input.grams.subarray(layer * gramStride, (layer + 1) * gramStride),
        // The browser's block sites describe softmax attention only: no layer is a Gated DeltaNet's.
        deltanet: false,
      };
    }),
    rowCount: request.rowCount,
    spans: request.spans.map((span) => ({ firstRow: span.firstRow, rows: span.rows, firstPosition: span.firstPosition })),
    traces: request.traces.map((unit) => ({ kind: unit.kind, layer: unit.layer, index: unit.index })),
    populationRow: request.populationRow,
  };
}

/** The B1 activity result from the reducers' state slot: the peaks as `activityStateLayout`
 *  (value, row, rank `|value|`; a unit never reached reads value 0, row −1, rank −1), the traces
 *  `[n_traces, rowCount]` and the population `[L, dFF + H]` (null without a population row). */
export function activityResult(
  state: Float32Array,
  spec: BlockSpec,
  layerCount: number,
  request: BlockSitesActivityRequest,
): { state: Float32Array; traces: Float32Array; population: Float32Array | null } {
  const F = spec.dFF;
  const H = spec.nHeads;
  const L = layerCount;
  const headBase = L * 2 * F;
  const tracesBase = headBase + L * 2 * H;
  const tracesLength = request.traces.length * request.rowCount;
  const populationBase = tracesBase + tracesLength;
  const needed = populationBase + (request.populationRow === null ? 0 : L * (F + H));
  if (state.length < needed) {
    throw new Error(`the replay reducers' state holds ${state.length} values; the plan needs ${needed}`);
  }
  const layout = activityStateLayout(spec);
  const out = new Float32Array(L * layout.stride);
  const peaks = (from: number, width: number, to: number, valueAt: number, rowAt: number, rankAt: number) => {
    for (let unit = 0; unit < width; unit += 1) {
      const value = state[from + unit];
      const rowP1 = state[from + width + unit];
      const seen = rowP1 > 0;
      out[to + valueAt + unit] = seen ? value : 0;
      out[to + rowAt + unit] = seen ? rowP1 - 1 : -1;
      out[to + rankAt + unit] = seen ? Math.abs(value) : -1;
    }
  };
  for (let layer = 0; layer < L; layer += 1) {
    const to = layer * layout.stride;
    peaks(layer * 2 * F, F, to, layout.neuronValue, layout.neuronRow, layout.neuronRank);
    peaks(headBase + layer * 2 * H, H, to, layout.headValue, layout.headRow, layout.headRank);
  }
  return {
    state: out,
    traces: state.slice(tracesBase, tracesBase + tracesLength),
    population: request.populationRow === null ? null : state.slice(populationBase, needed),
  };
}
