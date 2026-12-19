// Unit atoms (`L8/mlp344`, `L20/Q17`) and `slens/` atoms for steering on melatonin: the compiler's
// unit program source, read off the core pack's neutral unit statistics, the S-lens pack and the
// model melatonin holds.
//
// melatonin has no unit sites (the block-sites surface), but a steering expression's unit terms
// need only what native composes them from: the unit's neutral mean and reading scale (the core
// pack's `neuron_mean`/`neuron_scale`/`head_mean`/`head_scale`), its dimensions (read off those
// tensors' shapes), and for a neuron push its write `s · γ_out ⊙ W_down[:, n]` (native
// `neuron_write`: centred under LayerNorm, times the MLP output norm's gain where one sits before
// the residual add, as Gemma 3's post-feedforward norm). The layer scalar `s` is 1 on every
// family the catalog serves. An `slens/<word>` atom (or probe) is `{L: K_L ẽ_v}` over the S lens's
// `out` layers (native `register_input_direction`, `slensReads.ts`), its token resolved as native
// `resolve_token(word, family="S")` and refused when the S mask drops it; its probe digest binds
// the S lens, the centring out means at its layers and the mask (`slensIdentity`).

import type { MelatoninModel } from "@stdlogits/melatonin";
import type { SteeringExpression } from "../steeringExpression";
import { UnsupportedBlockError } from "../modelBackend";
import { namesMlpNeuron, parseUnit } from "../units/unitReader";
import { readingScales } from "../units/scales";
import { centreDigest } from "../units/probeDigest";
import type { BrowserUnitProgramSource, UnitDims } from "../units/unitProgram";
import type { UnitsPackSource } from "../units/unitsService";
import { requireSLens, SlensReader, slensSource } from "./slensReads";

/** The slice of a loaded melatonin model the unit source reads. */
export type UnitWeightsPort = Pick<MelatoninModel, "info" | "neuronWeights" | "normSites" | "normWeights"> &
  Partial<Pick<MelatoninModel, "embedRows">>;

const LAYER_NORM_FAMILIES = new Set(["gpt2", "gpt_neox"]);

export interface MelatoninUnitSourceOptions {
  /** The session's model id (an S refusal names it). */
  modelId?: string;
  /** Native `resolve_token(word, family="S")` (`sTokenResolver` over the model's tokenizer); without
   *  it `slens/` atoms refuse. */
  resolveToken?: (word: string) => Promise<number>;
}

export async function melatoninUnitSource(
  model: UnitWeightsPort,
  packs: Pick<UnitsPackSource, "statistics"> & Partial<Pick<UnitsPackSource, "band" | "lens" | "means" | "embeddingStatistics">>,
  options: MelatoninUnitSourceOptions = {},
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
  // `slens/` atoms: the S reader is built on first use (the S pack's matrices and statistics are
  // fetched then), each word's atom once.
  const modelId = options.modelId ?? "this model";
  let reader: SlensReader | null = null;
  const sReader = (): SlensReader => {
    if (reader !== null) return reader;
    const { band, lens, means, embeddingStatistics } = packs;
    if (band === undefined || lens === undefined || means === undefined || embeddingStatistics === undefined || model.embedRows === undefined) {
      throw new UnsupportedBlockError("slens/ atoms need the S-lens pack and the model's embedding rows, which this session does not read");
    }
    const embedRows = model.embedRows.bind(model);
    const pack = { band, lens, means, embeddingStatistics };
    requireSLens(pack, modelId);
    reader = new SlensReader(slensSource(pack, { info: model.info, embedRows })!);
    return reader;
  };
  const atoms = new Map<string, { tokenId: number; directions: ReadonlyMap<number, Float32Array> }>();
  let identity: { lens: string; mask: string; means: Float32Array } | null = null;
  const prepareSlens = async (word: string) => {
    const s = sReader();
    if (!atoms.has(word)) {
      if (options.resolveToken === undefined) throw new UnsupportedBlockError("slens/ atoms need the model's tokenizer");
      const tokenId = await options.resolveToken(word);
      await s.requireKept(word, tokenId);
      atoms.set(word, { tokenId, directions: await s.directions(tokenId) });
    }
    if (identity === null) {
      const [means, statistics] = await Promise.all([s.source.outMeans(), s.source.statistics()]);
      identity = { lens: s.source.identity, mask: statistics.maskDigest, means };
    }
  };
  return {
    spec: refusal === null ? dims : null,
    refusal,
    layerCount,
    statistics: refusal === null ? statistics : null,
    scales: refusal === null && statistics !== null && dims !== null ? readingScales(statistics, dims, layerCount) : null,
    neuronWrite: (layer, index) => writes.get(`${layer}:${index}`) ?? null,
    slensAtom: (word) => atoms.get(word) ?? null,
    slensIdentity: (layers) => identity === null
      ? null
      : { lens: identity.lens, centre: centreDigest(identity.means, model.info.hidden_size, layers), mask: identity.mask },
    async prepare(parsed: SteeringExpression) {
      for (const term of parsed.terms) {
        for (const atom of [term.selector.base, term.selector.onto]) {
          if (atom === null) continue;
          if (atom.namespace === "slens") {
            await prepareSlens(atom.concept);
            continue;
          }
          if (!namesMlpNeuron(atom) || term.ablation || dims === null || refusal !== null) continue;
          const ref = parseUnit(`${atom.namespace}/${atom.concept}`, dims, layerCount);
          const key = `${ref.layer}:${ref.index}`;
          if (!writes.has(key)) writes.set(key, await write(ref.layer, ref.index));
        }
      }
    },
    async prepareProbe(selector: string) {
      const trimmed = selector.trim();
      if (trimmed.startsWith("slens/")) await prepareSlens(trimmed.slice("slens/".length));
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
