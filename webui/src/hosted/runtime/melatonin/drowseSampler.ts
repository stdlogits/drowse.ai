// drowse's host sampler over one forward's last-position logits, as the web-llm fork ran it on the
// GPU (`sampleDrowseTopKTopP` and the logit processing before it), now on the host over a
// `logits: "last"` readback.
//
// The logits take `logit_bias`, then the presence and frequency penalties over the tokens this
// generation has emitted. A temperature softmax over the full vocabulary gives the distribution;
// its top-k (default 1024) candidates are the pool, top-p keeps the smallest prefix of the pool
// whose mass reaches `top_p` of the pool's mass, and the draw and every logprob are under that
// support renormalized: drowse's distribution, not the model's. `temperature <= 0` or `top_p == 0`
// is deterministic: the support is the argmax alone (logprob 0, entropy 0) and nothing is drawn.
// A seeded request draws from TVM's Lehmer generator, seeded through murmur3's finalizer, so a
// seed reproduces its draws.

export const DROWSE_DEFAULT_TOP_K = 1024;
const LEHMER_MODULUS = 2147483647;
const LEHMER_MULTIPLIER = 48271;
/** The largest float32 below 1: a draw the float32 store rounds up to 1 lands here instead. */
const BELOW_ONE = 1 - 2 ** -24;

export interface DrowseSamplingParams {
  temperature: number;
  topP: number;
  /** 0 is drowse's default pool of 1024. */
  topK: number;
  presencePenalty: number;
  frequencyPenalty: number;
  logitBias: Readonly<Record<string, number>> | null;
  seed: number | null;
}

export interface SamplerLogprob {
  tokenId: number;
  logprob: number;
}

export interface DrowseSamplerResult {
  /** The token the sampler chose (the argmax when deterministic). */
  sampledTokenId: number;
  sampledLogprob: number;
  /** Each requested id's logprob under the support (-Infinity outside it), in request order. */
  selectedLogprobs: SamplerLogprob[];
  argmax: SamplerLogprob;
  /** The support's head, most probable first, at most the requested count. */
  topLogprobs: SamplerLogprob[];
  entropyNats: number;
  perplexity: number;
}

export class DrowseSamplerError extends Error {
  readonly code = "INVALID_SAMPLING";
}

function fmix32(value: number): number {
  let h = value >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

/**
 * The Lehmer state a request seed starts from. Lehmer's generator takes its seed as its state, so a
 * small seed's first draw is about 2.2e-5 · seed and samples the top token at any temperature; both
 * 32-bit halves of the seed go through murmur3's finalizer into [1, 2^31 − 2] instead.
 */
export function drowseSamplerSeed(seed: number): number {
  if (!Number.isSafeInteger(seed)) {
    throw new DrowseSamplerError("The sampler seed must be a safe integer");
  }
  const magnitude = Math.abs(seed);
  const low = magnitude % 2 ** 32;
  const high = Math.floor(magnitude / 2 ** 32) + (seed < 0 ? 0x80000000 : 0);
  const mixed = fmix32(low ^ fmix32(high + 0x9e3779b9));
  return 1 + (mixed % (LEHMER_MODULUS - 1));
}

/** TVM's generator: `state ← 48271 · state mod (2^31 − 1)`, each draw `state / (2^31 − 1)` stored
 *  as a float32. */
export class LehmerRandom {
  private state: number;

  constructor(state: number) {
    if (!Number.isSafeInteger(state) || state < 1 || state >= LEHMER_MODULUS) {
      throw new DrowseSamplerError("The Lehmer state must lie in [1, 2^31 - 2]");
    }
    this.state = state;
  }

  next(): number {
    // 48271 · (2^31 − 2) < 2^53, so the product is exact.
    this.state = (LEHMER_MULTIPLIER * this.state) % LEHMER_MODULUS;
    const draw = Math.fround(this.state / LEHMER_MODULUS);
    return draw >= 1 ? BELOW_ONE : draw;
  }
}

export function effectiveDrowseTopK(topK: number, vocabSize: number): number {
  if (!Number.isSafeInteger(topK) || topK < 0) {
    throw new DrowseSamplerError("top_k must be a non-negative integer");
  }
  if (!Number.isSafeInteger(vocabSize) || vocabSize < 1) {
    throw new DrowseSamplerError("The vocabulary size must be a positive integer");
  }
  return Math.min(topK > 0 ? topK : DROWSE_DEFAULT_TOP_K, vocabSize);
}

/**
 * The fork's `sampleDrowseTopKTopP`, unchanged: `sortedProbabilities` descending with their ids,
 * at least the pool's worth of them.
 */
export function sampleDrowseTopKTopP(
  sortedProbabilities: ArrayLike<number>,
  sortedTokenIds: ArrayLike<number>,
  topP: number,
  topK: number,
  uniformSample: number,
  selectedTokenIds: readonly number[] = [],
  topLogprobCount = 32,
): DrowseSamplerResult {
  if (sortedProbabilities.length === 0 || sortedProbabilities.length !== sortedTokenIds.length) {
    throw new DrowseSamplerError("The sampler received an invalid sorted distribution");
  }
  if (!Number.isFinite(topP) || topP < 0 || topP > 1) {
    throw new DrowseSamplerError("top_p must lie in [0, 1]");
  }
  if (!Number.isSafeInteger(topLogprobCount) || topLogprobCount < 0) {
    throw new DrowseSamplerError("The alternative count must be a non-negative integer");
  }
  if (!Number.isFinite(uniformSample) || uniformSample < 0 || uniformSample >= 1) {
    throw new DrowseSamplerError("The sampler received an invalid uniform draw");
  }
  const candidateCount = effectiveDrowseTopK(topK, sortedProbabilities.length);
  let topKMass = 0;
  for (let index = 0; index < candidateCount; index += 1) {
    const probability = sortedProbabilities[index];
    if (!Number.isFinite(probability) || probability < 0) {
      throw new DrowseSamplerError("The sampler received an invalid probability");
    }
    topKMass += probability;
  }
  if (!(topKMass > 0) || !Number.isFinite(topKMass)) {
    throw new DrowseSamplerError("The sampler's distribution has no probability mass");
  }
  const nucleusTarget = topP * topKMass;
  let supportMass = 0;
  let supportCount = 0;
  for (let index = 0; index < candidateCount; index += 1) {
    supportMass += sortedProbabilities[index];
    supportCount = index + 1;
    if (topP === 0 || supportMass >= nucleusTarget) break;
  }
  const logprobAt = (index: number) => {
    const probability = sortedProbabilities[index];
    return probability === 0 ? Number.NEGATIVE_INFINITY : Math.log(probability / supportMass);
  };
  const requested = new Set(selectedTokenIds);
  const selectedById = new Map<number, number>();
  let sampledTokenId = sortedTokenIds[supportCount - 1];
  let sampledLogprob = logprobAt(supportCount - 1);
  let entropyNats = 0;
  for (let index = 0; index < supportCount; index += 1) {
    const logprob = logprobAt(index);
    if (requested.has(sortedTokenIds[index])) selectedById.set(sortedTokenIds[index], logprob);
    const normalized = sortedProbabilities[index] / supportMass;
    if (normalized > 0) entropyNats -= normalized * logprob;
  }
  let cumulative = 0;
  for (let index = 0; index < supportCount; index += 1) {
    cumulative += sortedProbabilities[index];
    if (uniformSample < cumulative / supportMass) {
      sampledTokenId = sortedTokenIds[index];
      sampledLogprob = logprobAt(index);
      break;
    }
  }
  return {
    sampledTokenId,
    sampledLogprob,
    selectedLogprobs: selectedTokenIds.map((tokenId) => ({
      tokenId,
      logprob: selectedById.get(tokenId) ?? Number.NEGATIVE_INFINITY,
    })),
    argmax: { tokenId: sortedTokenIds[0], logprob: logprobAt(0) },
    topLogprobs: Array.from({ length: Math.min(topLogprobCount, supportCount) }, (_, index) => ({
      tokenId: sortedTokenIds[index],
      logprob: logprobAt(index),
    })),
    entropyNats,
    perplexity: Math.exp(entropyNats),
  };
}

/** A token's logprob under the support: the sampled one's, a requested one's, a listed one's, or
 *  -Infinity (a forced token outside the support). */
export function samplerLogprobForToken(result: DrowseSamplerResult, tokenId: number): number {
  if (tokenId === result.sampledTokenId) return result.sampledLogprob;
  return result.selectedLogprobs.find((row) => row.tokenId === tokenId)?.logprob ??
    result.topLogprobs.find((row) => row.tokenId === tokenId)?.logprob ??
    Number.NEGATIVE_INFINITY;
}

/**
 * The `count` largest entries of `values`, most probable first (the lower id first on a tie), by a
 * size-`count` min-heap: one pass, and almost every entry is one comparison against the heap's
 * floor.
 */
export function topKIndices(values: ArrayLike<number>, count: number): Int32Array {
  const k = Math.min(count, values.length);
  const heap = new Int32Array(k);
  let size = 0;
  // `a` ranks below `b` (the heap's root is the lowest-ranked kept entry).
  const below = (a: number, b: number) =>
    values[a] < values[b] || (values[a] === values[b] && a > b);
  const siftDown = (start: number) => {
    let index = start;
    for (;;) {
      const left = 2 * index + 1;
      if (left >= size) return;
      const right = left + 1;
      const child = right < size && below(heap[right], heap[left]) ? right : left;
      if (!below(heap[child], heap[index])) return;
      const swap = heap[index];
      heap[index] = heap[child];
      heap[child] = swap;
      index = child;
    }
  };
  for (let id = 0; id < values.length; id += 1) {
    if (Number.isNaN(values[id])) continue;
    if (size < k) {
      let index = size;
      heap[size] = id;
      size += 1;
      while (index > 0) {
        const parent = (index - 1) >> 1;
        if (!below(heap[index], heap[parent])) break;
        const swap = heap[index];
        heap[index] = heap[parent];
        heap[parent] = swap;
        index = parent;
      }
    } else if (k > 0 && below(heap[0], id)) {
      heap[0] = id;
      siftDown(0);
    }
  }
  const out = Array.from(heap.subarray(0, size));
  out.sort((a, b) => values[b] - values[a] || a - b);
  return Int32Array.from(out);
}

/**
 * One generation's sampler: its parameters, its random stream, and the counts of the tokens it has
 * emitted (what the penalties read). `observe` each token the generation keeps.
 */
export class DrowseSampler {
  readonly deterministic: boolean;
  private readonly temperature: number;
  private readonly topP: number;
  private readonly topK: number;
  private readonly random: LehmerRandom | null;
  private readonly appeared = new Map<number, number>();
  private readonly bias: ReadonlyArray<readonly [number, number]>;

  constructor(
    private readonly params: DrowseSamplingParams,
    readonly vocabSize: number,
    unseeded: () => number = randomLehmerState,
  ) {
    const { temperature, topP, topK, presencePenalty, frequencyPenalty } = params;
    if (!Number.isFinite(temperature) || temperature < 0) {
      throw new DrowseSamplerError("temperature must be a non-negative number");
    }
    if (!Number.isFinite(topP) || topP < 0 || topP > 1) {
      throw new DrowseSamplerError("top_p must lie in [0, 1]");
    }
    if (!Number.isFinite(presencePenalty) || !Number.isFinite(frequencyPenalty)) {
      throw new DrowseSamplerError("The penalties must be finite");
    }
    this.topK = effectiveDrowseTopK(topK, vocabSize);
    this.deterministic = temperature <= 0 || topP === 0;
    this.temperature = this.deterministic ? 1 : temperature;
    this.topP = this.deterministic ? 0 : topP;
    this.random = this.deterministic
      ? null
      : new LehmerRandom(params.seed === null ? unseeded() : drowseSamplerSeed(params.seed));
    this.bias = Object.entries(params.logitBias ?? {}).map(([key, value]) => {
      const id = Number(key);
      if (!Number.isSafeInteger(id) || id < 0 || id >= vocabSize || !Number.isFinite(value)) {
        throw new DrowseSamplerError(`logit_bias entry ${key} is outside the vocabulary`);
      }
      return [id, value] as const;
    });
  }

  /** Count an emitted token toward the penalties. */
  observe(tokenId: number): void {
    this.appeared.set(tokenId, (this.appeared.get(tokenId) ?? 0) + 1);
  }

  /**
   * Sample from `logits` (the last position's row, at least `vocabSize` long; a padded tail past
   * the vocabulary is ignored). `selectedTokenIds` are scored under the support (a forced token,
   * replay's scored ids); `topLogprobCount` bounds the support head returned.
   */
  sample(
    logits: Float32Array,
    selectedTokenIds: readonly number[] = [],
    topLogprobCount = 0,
  ): DrowseSamplerResult {
    if (logits.length < this.vocabSize) {
      throw new DrowseSamplerError("The logits row is shorter than the vocabulary");
    }
    const row = new Float32Array(logits.subarray(0, this.vocabSize));
    for (const [id, value] of this.bias) row[id] += value;
    const { presencePenalty, frequencyPenalty } = this.params;
    if (presencePenalty !== 0 || frequencyPenalty !== 0) {
      for (const [id, count] of this.appeared) {
        if (id < this.vocabSize) row[id] -= presencePenalty + frequencyPenalty * count;
      }
    }
    const pool = this.deterministic ? 1 : this.topK;
    const ids = topKIndices(row, pool);
    if (ids.length === 0) throw new DrowseSamplerError("The logits row has no finite entry");
    const top = row[ids[0]];
    // The full-vocabulary normalizer; a deterministic support is the argmax alone, whose
    // renormalized probability is 1 whatever the normalizer.
    let normalizer = 1;
    if (!this.deterministic) {
      normalizer = 0;
      const inverse = 1 / this.temperature;
      for (let id = 0; id < row.length; id += 1) {
        const value = row[id];
        if (value === value) normalizer += Math.exp((value - top) * inverse);
      }
    }
    const inverse = 1 / this.temperature;
    const probabilities = Float64Array.from(
      ids,
      (id) => Math.exp((row[id] - top) * inverse) / normalizer,
    );
    const uniform = this.random === null ? 0 : this.random.next();
    return sampleDrowseTopKTopP(
      probabilities,
      ids,
      this.topP,
      this.topK,
      uniform,
      selectedTokenIds,
      topLogprobCount,
    );
  }
}

function randomLehmerState(): number {
  const word = new Uint32Array(1);
  crypto.getRandomValues(word);
  return 1 + (word[0] % (LEHMER_MODULUS - 1));
}
