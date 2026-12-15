// The unit part of a browser steering program (B1 §2.2, §3.1-§3.3): unit atoms as a steering
// compiler resolves them against the loaded model's block sites, and the neutral mean an
// `α !unit` ablation blends toward.
import { UnsupportedBlockError } from "../modelBackend";
import type { BlockSpec } from "./blockSpec";
import type { UnitScales, UnitStatistics } from "./scales";
import type { SteeringExpression } from "../steeringExpression";
import { checkUnit, parseUnit, type UnitRef } from "./unitReader";

/** What a steering compiler needs to resolve unit atoms, read off the loaded model's block sites
 *  and the core pack (B6): the block spec (null with the model's refusal),
 *  the neutral statistics and their reading scales, and the device-resolved directions the
 *  async preparation step filled (a neuron's write, an `slens/` footprint profile). */
/** The block dimensions unit atoms resolve and read against. */
export type UnitDims = Pick<BlockSpec, "dFF" | "nHeads" | "headDim">;

export interface BrowserUnitProgramSource {
  /** The unit dimensions a compile reads (a block-sites backend's full `BlockSpec`, or what an
   *  engine without unit sites reads off the core pack's neutral statistics). */
  readonly spec: UnitDims | null;
  readonly refusal: string | null;
  readonly layerCount: number;
  readonly statistics: UnitStatistics | null;
  readonly scales: UnitScales | null;
  /** `s·γ_mo ⊙ W_down[:, n]` of a prepared neuron, else null. */
  neuronWrite(layer: number, index: number): Float32Array | null;
  /** `{L: K^{out}_L ẽ_v}` of a prepared `slens/<word>`, else null. */
  slensAtom(word: string): { readonly tokenId: number; readonly directions: ReadonlyMap<number, Float32Array> } | null;
  /** What an attached `slens/` probe's digest binds besides its word (native
   *  `LensInstrument.probe_hash`): the S lens identity, the centring out means' digest at the
   *  probe's layers, the token mask's digest. Null until a `slens/` atom or probe was prepared. */
  slensIdentity(layers: readonly number[]): { lens: string; centre: string; mask: string } | null;
  /** Reads off the device what a parsed expression's `neuron/` pushes and `slens/` atoms and
   *  gates need, so the synchronous compile finds them (`neuronWrite`, `slensAtom`). The compiler
   *  parses it, against the manifolds it resolves bare atoms with. */
  prepare(expression: SteeringExpression): Promise<void>;
  /** The same for one probe selector (`slens/<word>`: its atom and its digest's identity). */
  prepareProbe(selector: string): Promise<void>;
}

/** A unit atom's unit (any unit namespace), refused as native refuses it: 422 on a model
 *  without unit sites, 422 for a kind the browser does not serve (`servedUnit`), 400 for a unit
 *  outside the model. */
export function resolveUnitAtom(source: BrowserUnitProgramSource, namespace: string, concept: string): UnitRef {
  if (source.spec === null) throw new UnsupportedBlockError(source.refusal ?? "the model's blocks have no unit sites");
  return parseUnit(`${namespace}/${concept}`, source.spec, source.layerCount);
}

/** The neutral mean `α !unit` blends toward: `neuron_mean[n]` or `head_mean[h]` `[hd]`. */
export function unitMean(source: BrowserUnitProgramSource, ref: UnitRef): number | Float32Array {
  const stats = source.statistics;
  const spec = source.spec!;
  if (stats === null) {
    throw Object.assign(new Error("the model's neutral cache holds no unit statistics"), {
      code: "UnitsUnavailableError", status: 422, recoverable: false,
    });
  }
  checkUnit(ref, spec, source.layerCount);
  if (ref.kind === "neuron") return stats.neuronMean[ref.layer * spec.dFF + ref.index];
  const at = (ref.layer * spec.nHeads + ref.index) * spec.headDim;
  return stats.headMean.slice(at, at + spec.headDim);
}

/** The soft, floored reading scale a unit's gate or tap divides by (native `stats.reading_scales`):
 *  a neuron's `[+, −]` pole scales, a head's write-norm scale, with the neutral tops beside them. */
export interface UnitTapScale {
  readonly source: "neutral";
  readonly detail: string;
  readonly top: [number, number] | number;
  readonly value: [number, number] | number;
}

/** The soft, floored scale a tap of `ref` divides by (`[+, −]` for a neuron). */
export function unitTapScale(scales: UnitScales, spec: Pick<BlockSpec, "dFF" | "nHeads">, ref: UnitRef): UnitTapScale {
  const round = (x: number) => Math.round(x * 1e6) / 1e6;
  if (ref.kind === "neuron") {
    const plus = (ref.layer * 2) * spec.dFF + ref.index;
    const minus = (ref.layer * 2 + 1) * spec.dFF + ref.index;
    return {
      source: "neutral",
      detail: scales.detail,
      top: [round(scales.neuronTop[plus]), round(scales.neuronTop[minus])],
      value: [Math.max(scales.neuron[plus], 1e-6), Math.max(scales.neuron[minus], 1e-6)],
    };
  }
  const at = ref.layer * spec.nHeads + ref.index;
  return { source: "neutral", detail: scales.detail, top: round(scales.headTop[at]), value: Math.max(scales.head[at], 1e-6) };
}
