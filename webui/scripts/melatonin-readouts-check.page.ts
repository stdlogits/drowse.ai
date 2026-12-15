// The live R-lens and SAE readouts on a real checkpoint in Chromium's WebGPU, against native
// drowse (browser-runtime/melatonin_lens_reference.py), in two layers:
//
//   math   native's own residual rows (`hidden.bin`) through the browser's readout code on the
//          loaded model (resident J matrices, melatonin's lensRead, the two-pass aggregate; the
//          SAE encoder), compared with native's helpers on the same rows: the readout alone.
//   e2e    a greedy generation with both families live and the probes attached, through the host
//          loop and the instrument families: each token's envelope against native's readout of
//          its own forward (the model's drift included), and the reply's aggregate readings.
//
// Ids compare tie-insensitively (a swap of two entries whose native probabilities are within
// 1e-6 is a tie); probabilities, strengths and activations by relative error; readings after the
// wire's rounding (6 significant digits, which fp32 readouts on two devices rarely share), and
// beyond a 1e-3 relative tolerance.

import { HttpRangeWeightSource } from "@stdlogits/melatonin";
import type { MeasurementsEnvelopeJSON, ProbeInfo, ScalarReadingJSON } from "@stdlogits/drowse/webui/lib/types";
import type { BrowserSaeFeature, BrowserSaeWeights } from "../src/hosted/runtime/browserInstrumentPacks";
import { roundReading } from "../src/hosted/runtime/measurementRows";
import { generationMeasurements, type InstrumentFamilyContext } from "../src/hosted/runtime/melatonin/instrumentFamilies";
import { streamMelatoninGeneration, type MelatoninGenerationPlan } from "../src/hosted/runtime/melatonin/melatoninGeneration";
import { MelatoninRuntime } from "../src/hosted/runtime/melatonin/melatoninRuntime";
import { lastContentIndex } from "../src/hosted/runtime/melatonin/promptIds";
import { ResidentReadouts, type ReadoutPacks } from "../src/hosted/runtime/melatonin/residentReadouts";
import { lensReadout, rlensFamily } from "../src/hosted/runtime/melatonin/rlensReads";
import { saeFamily, saeProbeValue } from "../src/hosted/runtime/melatonin/saeReads";

interface NativeLensForward {
  layers: { layer: number; ids: number[]; probs: number[] }[];
  aggregate: { id: number; strength: number; com: number; spread: number }[];
  readings: Record<string, { value: number; per_layer: Record<string, number>; center: number; spread: number }>;
}

interface NativeSaeForward {
  features: { id: number; activation: number }[];
  probes: Record<string, number>;
}

interface Reference {
  model: string;
  prompt: string;
  chat: boolean;
  tokens: number[];
  prompt_ids: number[];
  forwards: number;
  layers: number;
  hidden_size: number;
  lens: { fitted: number[]; probes: { name: string; word: string; token_id: number }[]; forwards: NativeLensForward[] } | null;
  sae: { layer: number; activation: "relu" | "jump_relu"; apply_b_dec_to_input: boolean; probe_ids: number[]; forwards: NativeSaeForward[] } | null;
  text: Record<string, string>;
}

const TIE = 1e-6;
/** A reading field off by more than this (relative) is a difference, not rounding. */
const READING_TOLERANCE = 1e-3;

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.arrayBuffer();
}

/** The F32 tensors of a safetensors file. */
async function safetensors(url: string): Promise<Record<string, Float32Array>> {
  const bytes = await fetchBytes(url);
  const length = Number(new DataView(bytes).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, length))) as Record<string, { dtype: string; data_offsets: [number, number] }>;
  const out: Record<string, Float32Array> = {};
  for (const [name, entry] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (entry.dtype !== "F32") throw new Error(`${url}: ${name} is ${entry.dtype}`);
    const [start, end] = entry.data_offsets;
    out[name] = new Float32Array(bytes.slice(8 + length + start, 8 + length + end));
  }
  return out;
}

const relErr = (actual: number, expected: number) => Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-30);

/** Rank-by-rank id comparison, a swap within `TIE` of native's probabilities forgiven. */
function compareIds(browser: readonly number[], native: readonly number[], nativeValues: readonly number[]) {
  let exact = true;
  let mismatched = 0;
  const byId = new Map(native.map((id, i) => [id, nativeValues[i]]));
  browser.forEach((id, i) => {
    if (id === native[i]) return;
    exact = false;
    const value = byId.get(id);
    if (value === undefined || Math.abs(value - nativeValues[i]) > TIE * Math.max(1, Math.abs(nativeValues[i]))) mismatched += 1;
  });
  if (browser.length !== native.length) mismatched += Math.abs(browser.length - native.length);
  return { exact, mismatched };
}

/** The largest relative error over ids both sides list (by id). */
function maxRel(browser: readonly [number, number][], native: readonly [number, number][]): number {
  const expected = new Map(native);
  let worst = 0;
  for (const [id, value] of browser) {
    const reference = expected.get(id);
    if (reference !== undefined) worst = Math.max(worst, relErr(value, reference));
  }
  return worst;
}

class Tally {
  layerRows = 0;
  layerIdsExact = 0;
  layerIdsMismatched = 0;
  aggregateRows = 0;
  aggregateIdsExact = 0;
  aggregateIdsMismatched = 0;
  maxProbRel = 0;
  maxStrengthRel = 0;
  maxComAbs = 0;
  maxSpreadAbs = 0;
  textMismatches = 0;
  readings = 0;
  readingDiffs = 0;
  readingsOff = 0;
  maxReadingRel = 0;
  saeRows = 0;
  saeIdsExact = 0;
  saeIdsMismatched = 0;
  maxActRel = 0;
  saeProbeDiffs = 0;
  saeProbesOff = 0;
  maxSaeProbeRel = 0;
  uncertified = 0;
  ms: number[] = [];
}

function compareLens(
  tally: Tally,
  reference: Reference,
  native: NativeLensForward,
  readout: { layers?: { layer: number; tokens: { token: string; id: number; logprob: number }[] }[]; aggregate: { token: string; id: number; strength: number; com: number; spread: number }[] },
  readings: Record<string, ScalarReadingJSON> | undefined,
) {
  native.layers.forEach((row, l) => {
    const browser = readout.layers?.[l];
    if (browser === undefined || browser.layer !== row.layer) throw new Error(`layer ${row.layer} missing`);
    const ids = compareIds(browser.tokens.map((t) => t.id), row.ids, row.probs);
    tally.layerRows += 1;
    if (ids.exact) tally.layerIdsExact += 1;
    tally.layerIdsMismatched += ids.mismatched;
    tally.maxProbRel = Math.max(tally.maxProbRel, maxRel(browser.tokens.map((t) => [t.id, Math.exp(t.logprob)]), row.ids.map((id, i) => [id, row.probs[i]])));
    for (const token of browser.tokens) if (reference.text[String(token.id)] !== undefined && reference.text[String(token.id)] !== token.token) tally.textMismatches += 1;
  });
  const ids = compareIds(readout.aggregate.map((c) => c.id), native.aggregate.map((c) => c.id), native.aggregate.map((c) => c.strength));
  tally.aggregateRows += 1;
  if (ids.exact) tally.aggregateIdsExact += 1;
  tally.aggregateIdsMismatched += ids.mismatched;
  tally.maxStrengthRel = Math.max(tally.maxStrengthRel, maxRel(readout.aggregate.map((c) => [c.id, c.strength]), native.aggregate.map((c) => [c.id, c.strength])));
  const nativeChip = new Map(native.aggregate.map((c) => [c.id, c]));
  for (const chip of readout.aggregate) {
    const expected = nativeChip.get(chip.id);
    if (expected === undefined) continue;
    tally.maxComAbs = Math.max(tally.maxComAbs, Math.abs(chip.com - expected.com));
    tally.maxSpreadAbs = Math.max(tally.maxSpreadAbs, Math.abs(chip.spread - expected.spread));
  }
  if (readings !== undefined) compareReadings(tally, native.readings, readings);
}

function compareReadings(tally: Tally, native: NativeLensForward["readings"], readings: Record<string, ScalarReadingJSON>) {
  for (const [name, expected] of Object.entries(native)) {
    const browser = readings[name];
    tally.readings += 1;
    if (browser === undefined) {
      tally.readingDiffs += 1;
      continue;
    }
    const pairs: [number, number][] = [
      [browser.value, roundReading(expected.value)],
      [browser.depth!.center[0], roundReading(expected.center)],
      [browser.depth!.spread[0], roundReading(expected.spread)],
      ...Object.entries(expected.per_layer).map(([layer, p]) => [browser.per_layer[layer], roundReading(p)] as [number, number]),
    ];
    if (pairs.some(([a, b]) => a !== b)) tally.readingDiffs += 1;
    // Depth center and spread are in [0, 1]: absolute.
    if (pairs.some(([a, b], i) => a === undefined || Math.abs(a - b) > READING_TOLERANCE * (i === 1 || i === 2 ? 1 : Math.abs(b)))) {
      tally.readingsOff += 1;
    }
    tally.maxReadingRel = Math.max(tally.maxReadingRel, relErr(browser.value, expected.value));
  }
}

function compareSae(tally: Tally, native: NativeSaeForward, features: { id: number; activation: number }[], probes: Record<string, number>) {
  const ids = compareIds(features.map((f) => f.id), native.features.map((f) => f.id), native.features.map((f) => f.activation));
  tally.saeRows += 1;
  if (ids.exact) tally.saeIdsExact += 1;
  tally.saeIdsMismatched += ids.mismatched;
  tally.maxActRel = Math.max(tally.maxActRel, maxRel(features.map((f) => [f.id, f.activation]), native.features.map((f) => [f.id, f.activation])));
  for (const [name, value] of Object.entries(native.probes)) {
    const browser = probes[name];
    if (browser === undefined || roundReading(browser) !== roundReading(value)) tally.saeProbeDiffs += 1;
    if (browser === undefined || Math.abs(browser - value) > READING_TOLERANCE * Math.max(Math.abs(value), 1e-6)) tally.saeProbesOff += 1;
    if (browser !== undefined && Math.abs(value) > 1e-6) tally.maxSaeProbeRel = Math.max(tally.maxSaeProbeRel, relErr(browser, value));
  }
}

function summary(tally: Tally) {
  const { ms, ...rest } = tally;
  const sorted = [...ms].sort((a, b) => a - b);
  return { ...rest, medianMs: sorted.length === 0 ? null : sorted[Math.floor(sorted.length / 2)] };
}

export async function readouts(base: string, options: { prefillChunk: number; contextTokens: number }) {
  const reference = await (await fetch(`${base}/readouts-reference.json`)).json() as Reference;
  const runtime = await MelatoninRuntime.load(new HttpRangeWeightSource(base), {
    maxSequence: options.contextTokens,
    prefillChunkSize: options.prefillChunk,
  });
  const tokenText = (id: number) => runtime.decode([id]);
  const d = reference.hidden_size;
  const nLayers = reference.layers;
  try {
    const saeTensors = reference.sae === null ? null : await safetensors(`${base}/sae.safetensors`);
    const sae: BrowserSaeWeights | null = reference.sae === null || saeTensors === null ? null : {
      source: "parity-sae",
      layer: reference.sae.layer,
      hiddenSize: d,
      featureCount: saeTensors.b_enc.length,
      activation: reference.sae.activation,
      encoder: saeTensors.W_enc,
      decoder: saeTensors.W_dec,
      encoderBias: saeTensors.b_enc,
      threshold: saeTensors.threshold ?? new Float32Array(saeTensors.b_enc.length),
      decoderBias: saeTensors.b_dec,
      subtractDecoderBias: reference.sae.apply_b_dec_to_input,
    };
    const fitted = reference.lens?.fitted ?? [];
    const packs = {
      lensSource: (family: string) => family === "R" && reference.lens !== null ? "parity-r" : null,
      lensIdentity: () => "parity",
      lensSiteLayers: () => fitted,
      lensMatrix: async (_family: string, _site: string, layer: number) =>
        fitted.includes(layer) ? (await safetensors(`${base}/jlens-out.layer-${layer}.safetensors`))[`layer_${layer}`] : null,
      saeWeights: () => sae,
    } as unknown as ReadoutPacks;
    const readoutsState = new ResidentReadouts(runtime.model, () => packs);
    const feature = (id: number): BrowserSaeFeature => {
      const direction = new Float32Array(d);
      for (let i = 0; i < d; i += 1) direction[i] = sae!.encoder[i * sae!.featureCount + id];
      return {
        key: `sae/${id}`, layer: sae!.layer, label: null, maxAct: null, activation: sae!.activation,
        threshold: sae!.threshold[id], direction: new Float32Array(d), encoderDirection: direction,
        encoderInputBias: sae!.subtractDecoderBias ? sae!.decoderBias : new Float32Array(d), featureBias: sae!.encoderBias[id],
      };
    };
    const probeIds = (reference.lens?.probes ?? []).map((probe) => probe.token_id);
    const saeProbes = (reference.sae?.probe_ids ?? []).map((id) => ({ name: `sae/${id}`, feature: feature(id) }));

    // Math: native's rows through the browser's readouts.
    const hidden = new Float32Array(await fetchBytes(`${base}/hidden.bin`));
    const math = new Tally();
    const lens = readoutsState.rlens();
    const encoder = readoutsState.saeEncoder();
    // What one token's lens reads cost: one read, every fitted layer's at once, and the reads a
    // readout made (melatonin's lensRead calls, counted).
    let lensReads = 0;
    const lensRead = runtime.model.lensRead.bind(runtime.model);
    runtime.model.lensRead = ((...args: Parameters<typeof lensRead>) => {
      lensReads += 1;
      return lensRead(...args);
    }) as typeof lensRead;
    const timing = { singleMs: 0, concurrentMs: 0, multiRowMs: 0, readsPerToken: 0 };
    if (lens !== null) {
      const row = hidden.subarray(0, d);
      for (const layer of fitted) await lens.read(layer, row, 64, probeIds, false);
      let started = performance.now();
      for (let i = 0; i < 5; i += 1) await lens.read(fitted[0], row, 64, probeIds, false);
      timing.singleMs = (performance.now() - started) / 5;
      started = performance.now();
      await Promise.all(fitted.map((layer) => lens.read(layer, row, 64, probeIds, false)));
      timing.concurrentMs = performance.now() - started;
      // The logit lens over every fitted layer's row in one call (no matrix: what one multi-layer
      // read would cost, transport aside).
      const rows = new Float32Array(fitted.length * d);
      fitted.forEach((layer, i) => rows.set(hidden.subarray(layer * d, (layer + 1) * d), i * d));
      await runtime.model.lensRead(rows, { nRows: fitted.length, topK: 64, probeTokenIds: probeIds });
      started = performance.now();
      for (let i = 0; i < 3; i += 1) await runtime.model.lensRead(rows, { nRows: fitted.length, topK: 64, probeTokenIds: probeIds });
      timing.multiRowMs = (performance.now() - started) / 3;
      lensReads = 0;
    }
    for (let k = 0; k < reference.forwards; k += 1) {
      const row = (layer: number) => hidden.subarray((k * nLayers + layer) * d, (k * nLayers + layer + 1) * d);
      if (lens !== null && reference.lens !== null) {
        const started = performance.now();
        const measured = await lensReadout(lens, { layers: fitted, row, width: 8, probeIds, nLayers, tokenText });
        math.ms.push(performance.now() - started);
        if (!measured.certified) math.uncertified += 1;
        const readings: Record<string, ScalarReadingJSON> = {};
        for (const probe of reference.lens.probes) {
          const p = fitted.map((layer) => measured.probeProbs.get(layer)!.get(probe.token_id)!);
          const mass = Math.max(p.reduce((a, b) => a + b, 0), 1e-12);
          const depths = fitted.map((layer) => layer / (nLayers - 1));
          const center = p.reduce((a, v, i) => a + v * depths[i], 0) / mass;
          const spread = Math.sqrt(Math.max(p.reduce((a, v, i) => a + v * (depths[i] - center) ** 2, 0) / mass, 0));
          readings[probe.name] = {
            value: roundReading(p.reduce((a, b) => a + b, 0) / p.length), unit: "mean_token_probability",
            per_layer: Object.fromEntries(fitted.map((layer, i) => [String(layer), roundReading(p[i])])),
            depth: { center: [roundReading(center)], spread: [roundReading(spread)], basis: "readout_probability_mass" },
          };
        }
        compareLens(math, reference, reference.lens.forwards[k], measured.readout, readings);
      }
      if (encoder !== null && reference.sae !== null) {
        const top = await encoder.encodeTopK(row(reference.sae.layer), 8);
        const features = Array.from(top.ids, (id, i) => ({ id, activation: top.acts[i] }));
        const probes = Object.fromEntries(saeProbes.map(({ name, feature }) => [name, saeProbeValue(feature, row(reference.sae!.layer)).value]));
        compareSae(math, reference.sae.forwards[k], features, probes);
      }
    }

    timing.readsPerToken = reference.forwards === 0 ? 0 : lensReads / reference.forwards;

    // End to end: a generation with both families live.
    const input: MelatoninGenerationPlan["input"] = reference.chat
      ? { kind: "chat", messages: [{ role: "user", content: reference.prompt }] }
      : { kind: "raw", prompt: reference.prompt };
    const thinkingProfile = reference.chat ? runtime.thinkingProfile() : null;
    const thinking = thinkingProfile !== null;
    const promptIds = runtime.renderPrompt({ input, thinking }).ids;
    const plan: MelatoninGenerationPlan = {
      input, thinking, thinkingProfile, sampling: { temperature: 0, max_tokens: reference.tokens.length },
    };
    const plain = await streamMelatoninGeneration(runtime, plan, () => {});
    const attached: ProbeInfo[] = [
      ...(reference.lens?.probes ?? []).map((probe) => ({
        family: "lens" as const, namespace: "jlens" as const, name: probe.name, layers: fitted, intrinsic_dim: 1,
        feature_space: "R", word: probe.word, token_id: probe.token_id,
      })),
      ...saeProbes.map(({ name, feature }) => ({
        family: "sae" as const, name, layers: [feature.layer], intrinsic_dim: 1, feature_space: "sae",
        feature_id: Number(name.slice(4)), label: null, max_act: null,
      })),
    ];
    const compiler = {
      listProbes: () => attached,
      layerCount: () => nLayers,
      instrumentDescriptor: () => ({
        jlens: reference.lens === null ? null : { source: "parity-r", layers: fitted },
        sae: sae === null ? null : { source: "parity-sae", layer: sae.layer },
      }),
      instrumentRegistry: () => ({ lensSource: () => null, saeFeature: (value: string) => feature(Number(value)), saeFeatureMetadata: () => ({}) }),
    } as unknown as InstrumentFamilyContext["compiler"];
    const instruments = { lensLiveEnabled: () => true, lensLiveLayers: () => null, saeLiveEnabled: () => true } as unknown as InstrumentFamilyContext["instruments"];
    const measurements = await generationMeasurements(
      { compiler, instruments, model: runtime.model, plan, readouts: readoutsState, tokenText },
      { skipIds: runtime.contentSkipIds, decode: (id) => runtime.decode([id]) },
      [rlensFamily, saeFamily],
    );
    const rows: { tokenId: number | null; measurements?: MeasurementsEnvelopeJSON; ms: number }[] = [];
    let last = performance.now();
    const measured = await streamMelatoninGeneration(runtime, {
      ...plan,
      onRawToken: (row) => {
        const now = performance.now();
        rows.push({ tokenId: row.tokenId, measurements: row.measurements, ms: now - last });
        last = now;
      },
    }, () => {}, () => false, measurements);
    const tokens = rows.map((row) => row.tokenId);
    const firstDivergence = reference.tokens.findIndex((token, index) => tokens[index] !== token);
    // A model without the pack measures nothing of the family (no readout, no empty block).
    const absent = {
      lens: reference.lens !== null || rows.every((row) => row.measurements?.instruments.lens === undefined),
      sae: reference.sae !== null || rows.every((row) => row.measurements?.instruments.sae === undefined),
    };
    const e2e = new Tally();
    const compared = firstDivergence === -1 ? rows.length : firstDivergence + 1;
    for (let k = 0; k < Math.min(compared, rows.length); k += 1) {
      const envelope = rows[k].measurements?.instruments;
      e2e.ms.push(rows[k].ms);
      if (reference.lens !== null) {
        if (envelope?.lens?.readout === undefined) throw new Error(`token ${k} carries no lens readout`);
        compareLens(e2e, reference, reference.lens.forwards[k], envelope.lens.readout, envelope.lens.readings);
      }
      if (reference.sae !== null) {
        if (envelope?.sae?.readout === undefined) throw new Error(`token ${k} carries no SAE readout`);
        const probes = Object.fromEntries(Object.entries(envelope.sae.readings ?? {}).map(([name, reading]) => [name, reading.value]));
        compareSae(e2e, reference.sae.forwards[k], envelope.sae.readout.features, probes);
      }
    }
    // The aggregate: native's last content token's forward (`last_content_index`), every probe layer.
    const aggregateIndex = lastContentIndex(reference.tokens, runtime.contentSkipIds, (id) => runtime.decode([id]));
    const aggregate = new Tally();
    if (firstDivergence === -1 && measured.measurements !== undefined) {
      if (reference.lens !== null) compareReadings(aggregate, reference.lens.forwards[aggregateIndex].readings, measured.measurements.instruments.lens?.readings ?? {});
      if (reference.sae !== null) {
        for (const [name, value] of Object.entries(reference.sae.forwards[aggregateIndex].probes)) {
          const browser = measured.measurements.instruments.sae?.readings?.[name]?.value;
          if (browser === undefined || browser !== roundReading(value)) aggregate.saeProbeDiffs += 1;
          if (browser === undefined || Math.abs(browser - value) > READING_TOLERANCE * Math.max(Math.abs(value), 1e-6)) aggregate.saeProbesOff += 1;
        }
      }
    }
    readoutsState.free();
    return {
      model: reference.model,
      adapter: runtime.context.adapterName,
      promptIdsMatch: JSON.stringify(promptIds) === JSON.stringify(reference.prompt_ids),
      lens: reference.lens !== null,
      sae: reference.sae !== null,
      honestAbsence: absent.lens && absent.sae,
      fitted: fitted.length,
      timing,
      math: summary(math),
      e2e: {
        tokens: tokens.length,
        tokensMatch: firstDivergence === -1 && tokens.length === reference.tokens.length,
        firstDivergence,
        compared: Math.min(compared, rows.length),
        plainDecodeTokPerS: plain.decodeTokensPerSecond,
        measuredDecodeTokPerS: measured.decodeTokensPerSecond,
        ...summary(e2e),
      },
      aggregate: {
        index: aggregateIndex,
        readings: aggregate.readings,
        readingDiffs: aggregate.readingDiffs,
        readingsOff: aggregate.readingsOff,
        saeProbeDiffs: aggregate.saeProbeDiffs,
        saeProbesOff: aggregate.saeProbesOff,
      },
    };
  } finally {
    runtime.free();
  }
}
