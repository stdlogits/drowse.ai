import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const server = await createServer({
  root,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});

const close = (a, b, tolerance = 1e-9) =>
  assert.ok(Math.abs(a - b) <= tolerance * Math.max(1, Math.abs(b)), `${a} != ${b}`);

try {
  const {
    DrowseSampler,
    LehmerRandom,
    drowseSamplerSeed,
    effectiveDrowseTopK,
    sampleDrowseTopKTopP,
    samplerLogprobForToken,
    topKIndices,
  } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/drowseSampler.ts");

  // The seed mixing is the fork's: murmur3's finalizer over both halves, into [1, 2^31 - 2]. These
  // values pin it (computed from the fork's `drowseSamplerSeed`).
  const fmix32 = (value) => {
    let h = value >>> 0;
    h ^= h >>> 16;
    h = Math.imul(h, 0x85ebca6b);
    h ^= h >>> 13;
    h = Math.imul(h, 0xc2b2ae35);
    h ^= h >>> 16;
    return h >>> 0;
  };
  const forkSeed = (seed) => {
    const magnitude = Math.abs(seed);
    const low = magnitude % 2 ** 32;
    const high = Math.floor(magnitude / 2 ** 32) + (seed < 0 ? 0x80000000 : 0);
    return 1 + (fmix32(low ^ fmix32(high + 0x9e3779b9)) % (2147483647 - 1));
  };
  for (const seed of [0, 1, 2, 42, -1, -42, 2 ** 32, 2 ** 32 + 7, Number.MAX_SAFE_INTEGER, -Number.MAX_SAFE_INTEGER]) {
    const state = drowseSamplerSeed(seed);
    assert.equal(state, forkSeed(seed));
    assert.ok(state >= 1 && state <= 2147483646);
  }
  assert.notEqual(drowseSamplerSeed(1), drowseSamplerSeed(2));
  assert.notEqual(drowseSamplerSeed(1), drowseSamplerSeed(-1));
  assert.throws(() => drowseSamplerSeed(0.5), /safe integer/u);

  // Lehmer's generator: state <- 48271 * state mod (2^31 - 1), each draw a float32 in [0, 1).
  const random = new LehmerRandom(1);
  assert.equal(random.next(), Math.fround(48271 / 2147483647));
  assert.equal(random.next(), Math.fround((48271 * 48271 % 2147483647) / 2147483647));
  // A state whose draw rounds to 1 in float32 stays below 1: the state before p - 1 is
  // p - 48271^-1 (mod p).
  const p = 2147483647n;
  let inverse = 1n;
  for (let e = p - 2n, b = 48271n; e > 0n; e /= 2n, b = (b * b) % p) {
    if (e % 2n === 1n) inverse = (inverse * b) % p;
  }
  const draw = new LehmerRandom(Number(p - inverse)).next();
  assert.ok(draw < 1 && draw > 0.9999999);

  assert.equal(effectiveDrowseTopK(0, 50257), 1024);
  assert.equal(effectiveDrowseTopK(0, 100), 100);
  assert.equal(effectiveDrowseTopK(5, 50257), 5);
  assert.throws(() => effectiveDrowseTopK(-1, 10), /top_k/u);

  // The support: the smallest prefix of the pool whose mass reaches top_p of the pool's mass,
  // renormalized; the draw walks it.
  {
    const probs = [0.5, 0.3, 0.15, 0.05];
    const ids = [7, 3, 9, 1];
    const result = sampleDrowseTopKTopP(probs, ids, 0.8, 4, 0.7, [9, 1], 2);
    // 0.5 + 0.3 = 0.8 >= 0.8 · 1.0: support {7, 3}, mass 0.8.
    assert.equal(result.sampledTokenId, 3); // 0.7 >= 0.5/0.8, < 0.8/0.8.
    close(result.sampledLogprob, Math.log(0.3 / 0.8));
    assert.deepEqual(result.selectedLogprobs.map((row) => row.tokenId), [9, 1]);
    assert.equal(result.selectedLogprobs[0].logprob, Number.NEGATIVE_INFINITY);
    assert.deepEqual(result.argmax, { tokenId: 7, logprob: Math.log(0.5 / 0.8) });
    assert.deepEqual(result.topLogprobs.map((row) => row.tokenId), [7, 3]);
    const p = [0.5 / 0.8, 0.3 / 0.8];
    close(result.entropyNats, -p.reduce((sum, value) => sum + value * Math.log(value), 0));
    close(result.perplexity, Math.exp(result.entropyNats));
    assert.equal(samplerLogprobForToken(result, 7), result.argmax.logprob);
    assert.equal(samplerLogprobForToken(result, 1), Number.NEGATIVE_INFINITY);
  }
  {
    // top_k cuts the pool before top_p reads its mass.
    const result = sampleDrowseTopKTopP([0.4, 0.3, 0.2, 0.1], [0, 1, 2, 3], 1, 2, 0.99);
    assert.equal(result.sampledTokenId, 1);
    close(result.sampledLogprob, Math.log(0.3 / 0.7));
  }
  assert.throws(() => sampleDrowseTopKTopP([0.5], [0], 0.5, 1, 1), /uniform/u);

  // The top of a row, most probable first, the lower id first on a tie.
  assert.deepEqual([...topKIndices(new Float32Array([1, 5, 3, 5, -2, 4]), 3)], [1, 3, 5]);
  assert.deepEqual([...topKIndices(new Float32Array([1, Number.NaN, 2]), 5)], [2, 0]);
  {
    const values = Float32Array.from({ length: 5000 }, (_, i) => Math.sin(i * 12.9898) * 43758.5453 % 1);
    const expected = [...values.keys()].sort((a, b) => values[b] - values[a] || a - b).slice(0, 1024);
    assert.deepEqual([...topKIndices(values, 1024)], expected);
  }

  const params = (overrides = {}) => ({
    temperature: 1,
    topP: 1,
    topK: 0,
    presencePenalty: 0,
    frequencyPenalty: 0,
    logitBias: null,
    seed: 7,
    ...overrides,
  });
  const logits = Float32Array.from([2, 1, 0.5, -1, 3, 0]);

  // Greedy: the support is the argmax alone, logprob 0, nothing drawn.
  {
    const sampler = new DrowseSampler(params({ temperature: 0 }), 6);
    assert.equal(sampler.deterministic, true);
    const result = sampler.sample(logits, [], 4);
    assert.equal(result.sampledTokenId, 4);
    assert.equal(result.sampledLogprob, 0);
    assert.equal(result.entropyNats, 0);
    assert.equal(result.perplexity, 1);
    assert.deepEqual(result.topLogprobs, [{ tokenId: 4, logprob: 0 }]);
    // top_p 0 is greedy too.
    assert.equal(new DrowseSampler(params({ topP: 0 }), 6).sample(logits).sampledTokenId, 4);
  }

  // Temperature sampling is the full-vocabulary softmax, top-k'd, under the seeded stream.
  {
    const sampler = new DrowseSampler(params({ temperature: 0.7, topK: 3 }), 6);
    const draw = new LehmerRandom(drowseSamplerSeed(7)).next();
    const scaled = [...logits].map((value) => Math.exp((value - 3) / 0.7));
    const total = scaled.reduce((sum, value) => sum + value, 0);
    const order = [4, 0, 1];
    const pool = order.map((id) => scaled[id] / total);
    const expected = sampleDrowseTopKTopP(pool, order, 1, 3, draw, [], 3);
    const result = sampler.sample(logits, [], 3);
    assert.equal(result.sampledTokenId, expected.sampledTokenId);
    close(result.sampledLogprob, expected.sampledLogprob, 1e-6);
    close(result.entropyNats, expected.entropyNats, 1e-6);
    // The same seed reproduces the stream; a different one need not.
    const again = new DrowseSampler(params({ temperature: 0.7, topK: 3 }), 6);
    assert.equal(again.sample(logits, [], 3).sampledTokenId, result.sampledTokenId);
  }

  // logit_bias adds before the softmax; presence and frequency penalties subtract per emitted count.
  {
    const biased = new DrowseSampler(params({ temperature: 0, logitBias: { 3: 10 } }), 6);
    assert.equal(biased.sample(logits).sampledTokenId, 3);
    const penalized = new DrowseSampler(params({ temperature: 0, presencePenalty: 0.5, frequencyPenalty: 0.3 }), 6);
    penalized.observe(4);
    // 3 - 0.5 - 0.3 = 2.2 > 2: still 4.
    assert.equal(penalized.sample(logits).sampledTokenId, 4);
    penalized.observe(4);
    // 3 - 0.5 - 0.6 = 1.9 < 2: now 0.
    assert.equal(penalized.sample(logits).sampledTokenId, 0);
    assert.throws(() => new DrowseSampler(params({ logitBias: { 99: 1 } }), 6), /vocabulary/u);
  }

  // A padded logits row past the vocabulary is ignored.
  {
    const padded = Float32Array.from([...logits, 100, 100]);
    assert.equal(new DrowseSampler(params({ temperature: 0 }), 6).sample(padded).sampledTokenId, 4);
  }

  // A forced token is scored under the support.
  {
    const sampler = new DrowseSampler(params({ temperature: 1 }), 6);
    const result = sampler.sample(logits, [3], 6);
    const scaled = [...logits].map((value) => Math.exp(value - 3));
    const total = scaled.reduce((sum, value) => sum + value, 0);
    close(samplerLogprobForToken(result, 3), Math.log(scaled[3] / total), 1e-6);
  }
  console.log("drowse sampler: ok");
} finally {
  await server.close();
}
