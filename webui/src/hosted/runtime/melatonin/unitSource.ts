// Unit atoms (`neuron/…`, `head/…`) for steering on melatonin: the compiler's unit program
// source, read off the core pack's neutral unit statistics and the model melatonin holds.
//
// melatonin has no unit sites (the block-sites surface), but a steering expression's unit terms
// need only what native composes them from: the unit's neutral mean and reading scale (the core
// pack's `neuron_mean`/`neuron_scale`/`head_mean`/`head_scale`), its dimensions (read off those
// tensors' shapes), and for a neuron push its write `s · γ_out ⊙ W_down[:, n]` (native
// `neuron_write`: centred under LayerNorm, times the MLP output norm's gain where one sits before
// the residual add, as Gemma 3's post-feedforward norm). The layer scalar `s` is 1 on every
// family the catalog serves. `slens/` atoms need the S-lens reads and refuse.

import type { MelatoninModel } from "@stdlogits/melatonin";
import type { SteeringExpression } from "../steeringExpression";
import { UnsupportedBlockError } from "../modelBackend";
import { parseUnit } from "../units/unitReader";
import { readingScales } from "../units/scales";
import type { BrowserUnitProgramSource, UnitDims } from "../units/unitProgram";
import type { UnitsPackSource } from "../units/unitsService";

/** The slice of a loaded melatonin model the unit source reads. */
export type UnitWeightsPort = Pick<MelatoninModel, "info" | "neuronWeights" | "normSites" | "normWeights">;

const LAYER_NORM_FAMILIES = new Set(["gpt2", "gpt_neox"]);

const SLENS_REFUSAL = "slens/ atoms read the S lens through the block-sites surface, which does not run on the melatonin engine yet";

export async function melatoninUnitSource(
  model: UnitWeightsPort,
  packs: Pick<UnitsPackSource, "statistics">,
): Promise<BrowserUnitProgramSource> {
  const layerCount = model.info.num_layers;
  const { statistics, absent } = await packs.statistics();
  const dims = statistics === null ? null : unitDims(statistics, layerCount);
  const refusal = statistics === null
    ? absent ?? "the core pack carries no neutral unit statistics"
    : dims === null ? "the core pack's neutral unit statistics do not fit this model's layers" : null;
  const writes = new Map<string, Float32Array>();
  const sites = new Set(model.normSites());
  const centred = LAYER_NORM_FAMILIES.has(model.info.model_type);
  const write = async (layer: number, index: number): Promise<Float32Array> => {
    const weights = await model.neuronWeights(layer, [index]);
    const column = Float32Array.from(weights.down.subarray(0, weights.dModel));
    if (centred) {
      const mean = column.reduce((sum, value) => sum + value, 0) / column.length;
      for (let d = 0; d < column.length; d += 1) column[d] -= mean;
    }
    const site = `blocks.${layer}.mlp.post_norm`;
    if (sites.has(site)) {
      const gain = (await model.normWeights(site)).weight;
      for (let d = 0; d < column.length; d += 1) column[d] *= gain[d];
    }
    return column;
  };
  return {
    spec: refusal === null ? dims : null,
    refusal,
    layerCount,
    statistics: refusal === null ? statistics : null,
    scales: refusal === null && statistics !== null && dims !== null ? readingScales(statistics, dims, layerCount) : null,
    neuronWrite: (layer, index) => writes.get(`${layer}:${index}`) ?? null,
    slensAtom: () => null,
    slensIdentity: () => null,
    async prepare(parsed: SteeringExpression) {
      for (const term of parsed.terms) {
        for (const atom of [term.selector.base, term.selector.onto]) {
          if (atom === null) continue;
          if (atom.namespace === "slens") throw new UnsupportedBlockError(SLENS_REFUSAL);
          if (atom.namespace !== "neuron" || term.ablation || dims === null || refusal !== null) continue;
          const ref = parseUnit(`neuron/${atom.concept}`, dims, layerCount);
          const key = `${ref.layer}:${ref.index}`;
          if (!writes.has(key)) writes.set(key, await write(ref.layer, ref.index));
        }
      }
    },
    async prepareProbe(selector: string) {
      if (selector.trim().startsWith("slens/")) throw new UnsupportedBlockError(SLENS_REFUSAL);
    },
  };
}

/** `[L·F]` neuron and `[L·H]`/`[L·H·hd]` head statistics → `{dFF, nHeads, headDim}`, or null
 *  when they do not divide by the model's layers. */
function unitDims(
  statistics: { neuronMean: ArrayLike<number>; headScale: ArrayLike<number>; headMean: ArrayLike<number> },
  layerCount: number,
): UnitDims | null {
  const dFF = statistics.neuronMean.length / layerCount;
  const nHeads = statistics.headScale.length / layerCount;
  const headDim = nHeads > 0 ? statistics.headMean.length / (layerCount * nHeads) : 0;
  return [dFF, nHeads, headDim].every((value) => Number.isSafeInteger(value) && value > 0)
    ? { dFF, nHeads, headDim }
    : null;
}
