#!/usr/bin/env node
// Real-model checks of the melatonin runtime in headless Chromium (WebGPU):
//
//   --parity ID=DIR   DIR holds a checkpoint and native drowse's references (reference.json,
//                     logits-*.bin, neutral-*.bin); every case runs the program native ran (its
//                     Program JSON), and its greedy tokens, frames, gen_steps, gate scores and logits
//                     are compared with native drowse (torch CPU fp32); the wasm Composer's rebuild of
//                     the program is compared with native's JSON. Then position spans (`vector`'s
//                     program spanned over the prompt against native `@prompt`), forced replay of
//                     native's tokens and their teacher-forced scores against native's logits (errors
//                     over the row's logit scale), and
//                     template scoring against native `score_choices`.
//   --units ID=DIR    the block-sites surface against `units.json` (the reference's `--units`): the
//                     anatomy taps, attention rows and attributions of a replay, unit activity over
//                     each reply on drowse-core's replay reducers, and the weight and vocabulary
//                     reads.
//   --perf ID=DIR     prefill and decode tokens per second and peak GPU memory, unsteered and under a
//                     vector-plus-ablation program on every layer.
//   --reuse ID=DIR    prefix reuse: a three-turn conversation's later turns with the session's
//                     prefix kept and fresh, at each prefill chunk of --reuse-chunks (default
//                     16,lock: "lock" is the runtime lock's), and turn 2 under the naive
//                     longest-prefix rule (a finding); tokens and every forward's logits are
//                     compared with the fresh run, bit for bit.
//   --readouts ID=DIR the live R-lens and SAE readouts against native drowse
//                     (browser-runtime/melatonin_lens_reference.py's readouts-reference.json,
//                     hidden.bin and the linked pack files): native's residual rows through the
//                     browser's readout code, then a generation with both families live.
//   --unit-readings ID=DIR
//                     DIR holds a checkpoint and browser-runtime/melatonin_units_reference.py's output
//                     (units-reference.json, hidden-*.bin, atom-*.bin, the core and S-lens pack files
//                     linked flat): the S read on native's rows (math isolation), the slens/ atom's
//                     footprint and raised profile, and per case a greedy generation with two unit
//                     probes and two slens/ probes measuring (the steered case under native's
//                     program, gated on an slens/ probe): tokens, per-token readings, gate scores and
//                     the aggregate against native's.
//   --out FILE        the report as JSON (it is printed either way).
//
// ID names the runtime-lock model whose context and prefill chunk the run uses. The checkpoint is
// served over HTTP Range requests and loads through MelatoninRuntime, as the app's does.

import { createReadStream } from "node:fs";
import { readFile, stat, writeFile } from "node:fs/promises";
import { createServer as createHttpServer } from "node:http";
import { extname, resolve } from "node:path";
import { createServer as createViteServer } from "vite";
import { launchReleaseToolContext, releaseToolGpuArgs } from "./release-tool-storage-quota.mjs";

const webuiRoot = resolve(import.meta.dirname, "..");
const lock = JSON.parse(await readFile(resolve(webuiRoot, "../browser-runtime/runtime-lock.json"), "utf8"));
const options = parseArguments(process.argv.slice(2));

const vite = await createViteServer({
  root: webuiRoot,
  configFile: false,
  appType: "custom",
  logLevel: "warn",
  server: { middlewareMode: true, hmr: false, watch: null },
  // Both packages find their wasm beside their module (`new URL(…, import.meta.url)`), which a
  // prebundle would move away from.
  optimizeDeps: { exclude: ["@stdlogits/drowse", "@stdlogits/melatonin"] },
});
const directories = [...options.parity, ...options.perf, ...options.units, ...options.reuse, ...options.readouts, ...options.unitReadings].map((entry) => entry.directory);
const server = createHttpServer(async (request, response) => {
  try {
    const url = new URL(request.url ?? "/", "http://127.0.0.1");
    if (url.pathname === "/") {
      response.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      response.end("<!doctype html><meta charset=utf-8><link rel=icon href=data:,><title>melatonin model check</title>");
      return;
    }
    const match = /^\/m\/(\d+)\/([^/]+)$/u.exec(url.pathname);
    if (match) return await serveFile(request, response, resolve(directories[Number(match[1])], match[2]));
    vite.middlewares(request, response);
  } catch (error) {
    console.error(error);
    response.writeHead(500).end();
  }
});
await new Promise((done, fail) => {
  server.once("error", fail);
  server.listen(0, "127.0.0.1", done);
});
const origin = `http://127.0.0.1:${server.address().port}`;
const browser = await launchReleaseToolContext({
  headless: true,
  channel: options.channel,
  args: releaseToolGpuArgs(),
});
const report = { browser: browser.version(), parity: [], perf: [], units: [], reuse: [], readouts: [], unitReadings: [] };
let failed = false;
try {
  const page = browser.page;
  page.setDefaultTimeout(options.timeoutMs);
  page.on("console", (message) => {
    if (message.type() === "error" || message.type() === "warning") process.stderr.write(`browser ${message.type()}: ${message.text()}\n`);
  });
  page.on("pageerror", (error) => process.stderr.write(`pageerror: ${error.message}\n`));
  await page.goto(origin, { waitUntil: "load" });
  const run = (kind, index, settings) => page.evaluate(async ({ kind, base, settings }) => {
    const module = await import("/scripts/melatonin-model-check.page.ts");
    return module[kind](base, settings);
  }, { kind, base: `${origin}/m/${index}`, settings });
  for (const [index, entry] of options.parity.entries()) {
    const result = await run("parity", index, profile(entry.id));
    report.parity.push({ id: entry.id, ...result });
    printParity(entry.id, result);
    printReplay(result);
    printCapture(result);
    if (
      !result.promptIdsMatch ||
      result.replay.some((item) => !item.forcedMatch || !(item.maxForcedErr <= 2e-5) ||
        (item.teacherForcedErr !== null && !(item.teacherForcedErr <= 2e-5))) ||
      result.choices.some((item) => !item.sequencesMatch || !(item.maxSumErr <= 1e-2)) ||
      result.cases.some((item) =>
        !item.tokensMatch || !item.framesMatch || !item.genStepsMatch || item.maxScoreErr > 1e-3 ||
        item.nativeBoundGates.length > 0) ||
      result.capture.some((item) => !item.idsMatch || !item.positionMatch || !(item.maxRel <= 1e-3))
    ) {
      failed = true;
    }
  }
  for (const [index, entry] of options.perf.entries()) {
    const result = await run("perf", options.parity.length + index, {
      ...profile(entry.id),
      decodeTokens: options.decodeTokens,
      prefillTokens: options.prefillTokens,
      repeats: options.repeats,
    });
    report.perf.push({ id: entry.id, ...result });
    printPerf(entry.id, result);
  }
  for (const [index, entry] of options.units.entries()) {
    const result = await run("units", options.parity.length + options.perf.length + index, profile(entry.id));
    report.units.push({ id: entry.id, ...result });
    printUnits(entry.id, result);
    if (result.refusal !== null) continue;
    const s = result.static;
    if (
      result.cases.some((item) =>
        Object.values(item.tapErr).some((err) => !(err <= 5e-3)) || !(item.patternMaxAbs <= 2e-3) ||
        !(item.neuronRel <= 5e-3) || !(item.headRel <= 5e-3) || !(item.normRel <= 5e-3) ||
        !item.topNeuronsMatch || !item.topHeadsMatch ||
        // Unit activity: native's top 32 of each kind with their peak rows exactly; peaks and
        // traces within 5e-4 (drowse's replay-reducer tolerance on full checkpoints), the
        // population within 2e-3 of native's float16 payload.
        (item.activity !== null && (!item.activity.topMatch || !(item.activity.peakRel <= 5e-4) ||
          !(item.activity.traceRel <= 5e-4) || !(item.activity.populationRel <= 2e-3)))) ||
      [s.neuronWrite, s.neuronRead, s.headWrite, s.headRead, s.gramRel, s.readoutRel, s.readoutLseRel,
        s.tokenLogitsRel, s.tokenLseRel, s.rowsTimesRel, s.writeScoresRel, s.readScoresRel].some((err) => !(err <= 1e-3)) ||
      !s.readoutIdsMatch
    ) {
      failed = true;
    }
  }
  for (const [index, entry] of options.reuse.entries()) {
    const result = await run("reuse", options.parity.length + options.perf.length + options.units.length + index, {
      contextTokens: profile(entry.id).contextTokens,
      chunks: options.reuseChunks.map((chunk) => (chunk === "lock" ? profile(entry.id).prefillChunk : Number(chunk))),
      maxTokens: options.reuseTokens,
    });
    report.reuse.push({ id: entry.id, ...result });
    printReuse(entry.id, result);
    if (result.variants.some((item) => item.turns.some((turn) => !turn.tokensMatch || !turn.logitsBitwise || turn.reuseStart <= 0))) failed = true;
  }
  for (const [index, entry] of options.readouts.entries()) {
    const result = await run("readouts", options.parity.length + options.perf.length + options.units.length + options.reuse.length + index, profile(entry.id));
    report.readouts.push({ id: entry.id, ...result });
    printReadouts(entry.id, result);
    const { math } = result;
    if (!result.honestAbsence || math.layerIdsMismatched > 0 || math.aggregateIdsMismatched > 0 || math.saeIdsMismatched > 0 ||
      math.maxProbRel > 1e-3 || math.maxStrengthRel > 1e-3 || math.maxActRel > 1e-3 || math.readingsOff > 0 ||
      math.saeProbesOff > 0 || math.uncertified > 0) failed = true;
  }
  for (const [index, entry] of options.unitReadings.entries()) {
    const result = await run("unitReadings", options.parity.length + options.perf.length + options.units.length + options.reuse.length + options.readouts.length + index, profile(entry.id));
    report.unitReadings.push({ id: entry.id, ...result });
    printUnitReadings(entry.id, result);
    if (
      !result.promptIdsMatch || result.atom.tokenId !== result.atom.nativeTokenId ||
      result.cases.some((item) => !item.tokensMatch || item.maxGateErr > 1e-3)
    ) {
      failed = true;
    }
  }
} finally {
  await browser.close();
  await vite.close();
  server.close();
}
if (options.out) await writeFile(options.out, `${JSON.stringify(report, null, 2)}\n`);
if (failed) {
  console.error("melatonin model check: parity FAILED");
  process.exit(1);
}
console.log("melatonin model check: ok");

function profile(id) {
  const model = lock.models.find((entry) => entry.id === id);
  if (!model) throw new Error(`unknown runtime-lock model ${id}`);
  return { contextTokens: model.contextProfiles[0], prefillChunk: model.prefillChunkSize };
}

function printParity(id, result) {
  console.log(`${id} parity (${result.adapter}): prompt ids ${result.promptIdsMatch ? "=" : "≠"}`);
  for (const item of result.cases) {
    console.log(
      `  ${item.id.padEnd(9)} tokens ${item.tokensMatch ? "=" : `≠ at ${item.firstDivergence}`} (${item.tokens}) ` +
      `logits rel ≤ ${item.maxLogitRel.toExponential(1)} frames ${item.framesMatch ? "=" : "≠"} ` +
      `gen_step ${item.genStepsMatch ? "=" : "≠"} ` +
      (item.composerJsonDiff === null ? "" : `program ${item.composerJsonDiff === 0 ? "=" : `≈${item.composerJsonDiff.toExponential(1)}`} `) +
      `scores ${item.scoresCompared} ≤ ${item.maxScoreErr.toExponential(1)}` +
      (item.nativeBoundGates?.length ? ` [native-bound ${item.nativeBoundGates.join(",")}]` : "") +
      (item.gatesFired === null ? "" : ` gates ${item.gatesFired}`),
    );
  }
}

function printReplay(result) {
  for (const item of result.replay) {
    console.log(
      `  replay    ${item.id.padEnd(9)} forced ${item.forcedMatch ? "=" : "≠"} (${item.tokens}) ` +
      `logprob |Δ|/max|logit| ≤ ${item.maxForcedErr.toExponential(1)}` +
      (item.teacherForcedErr === null ? "" : ` teacher-forced ≤ ${item.teacherForcedErr.toExponential(1)}`),
    );
  }
  for (const item of result.choices) {
    console.log(
      `  choices   ${item.id.padEnd(13)} sequences ${item.sequencesMatch ? "=" : "≠"} sum logprob ≤ ${item.maxSumErr.toExponential(1)}`,
    );
  }
}

function printUnits(id, result) {
  if (result.refusal !== null) {
    console.log(`${id} units (${result.adapter}): refused: ${result.refusal}`);
    return;
  }
  console.log(`${id} units (${result.adapter})`);
  const e = (value) => value.toExponential(1);
  for (const item of result.cases) {
    console.log(
      `  ${item.id.padEnd(7)} taps ${Object.entries(item.tapErr).map(([key, value]) => `${key} ${e(value)}`).join(" ")}`,
    );
    console.log(
      `          patterns |Δ| ≤ ${e(item.patternMaxAbs)} argmax ${item.patternArgmax}; neurons ${e(item.neuronRel)} ` +
      `heads ${e(item.headRel)} norms ${e(item.normRel)} top neurons ${item.topNeuronsMatch ? "=" : "≠"} top heads ${item.topHeadsMatch ? "=" : "≠"}`,
    );
    if (item.activity !== null) {
      const a = item.activity;
      console.log(
        `          activity top ${a.top} ${a.topMatch ? "=" : `≠ ${JSON.stringify(a.firstDiff)}`} peaks ${e(a.peakRel)} ` +
        `traces ${e(a.traceRel)} population ${e(a.populationRel)}`,
      );
    }
  }
  const s = result.static;
  console.log(
    `  static  rows nw ${e(s.neuronWrite)} nr ${e(s.neuronRead)} hw ${e(s.headWrite)} hr ${e(s.headRead)} gram ${e(s.gramRel)}; ` +
    `readout ids ${s.readoutIdsMatch ? "=" : "≠"} logits ${e(s.readoutRel)} lse ${e(s.readoutLseRel)}; token logits ${e(s.tokenLogitsRel)} ` +
    `lse ${e(s.tokenLseRel)}; rows×F ${e(s.rowsTimesRel)}; write ${e(s.writeScoresRel)} read ${e(s.readScoresRel)}`,
  );
}

function printCapture(result) {
  if (result.capture.length === 0) return;
  console.log(
    "  capture   " + result.capture.map((item) =>
      item.error === undefined
        ? `#${item.index} ids ${item.idsMatch ? "=" : "≠"} pos ${item.positionMatch ? "=" : "≠"} rel ≤ ${item.maxRel.toExponential(1)}`
        : `#${item.index} ${item.error}`).join(", "),
  );
}

function printPerf(id, result) {
  const line = (label, entry) =>
    `  ${label.padEnd(9)} prefill-${options.prefillTokens} ${entry.prefillTokPerS.toFixed(0)} tok/s, decode ` +
    `${entry.decodeTokPerS.toFixed(1)} tok/s, peak GPU ${entry.peakGpuMiB.toFixed(0)} MiB ` +
    `(weights ${entry.weightsMiB.toFixed(0)} + cache ${entry.sessionCacheMiB.toFixed(0)} + pool ${entry.poolPeakMiB.toFixed(0)})`;
  console.log(`${id} perf (${result.adapter}, load ${result.loadMs.toFixed(0)} ms)`);
  console.log(line("unsteered", result.unsteered));
  console.log(line("steered", result.steered));
}

async function serveFile(request, response, path) {
  let size;
  try {
    size = (await stat(path)).size;
  } catch {
    response.writeHead(404).end();
    return;
  }
  const type = extname(path) === ".json" ? "application/json" : "application/octet-stream";
  const range = /^bytes=(\d+)-(\d*)$/u.exec(request.headers.range ?? "");
  if (range) {
    const start = Number(range[1]);
    const end = range[2] === "" ? size - 1 : Math.min(Number(range[2]), size - 1);
    response.writeHead(206, {
      "Content-Type": type,
      "Content-Length": end - start + 1,
      "Content-Range": `bytes ${start}-${end}/${size}`,
      "Accept-Ranges": "bytes",
    });
    createReadStream(path, { start, end }).pipe(response);
    return;
  }
  response.writeHead(200, { "Content-Type": type, "Content-Length": size, "Accept-Ranges": "bytes" });
  createReadStream(path).pipe(response);
}

function printReuse(id, result) {
  console.log(`${id} prefix reuse (${result.adapter})`);
  const logits = (item) => (item.logitsBitwise ? "bitwise =" : `rel ≤ ${item.maxLogitRel.toExponential(1)}`);
  for (const item of result.variants) {
    const turns = item.turns.map((turn) =>
      `turn ${turn.turn} ${turn.prompt} (shares ${turn.sharedWithLast}, holds ${turn.held}) reused ${turn.reuseStart} → tokens ` +
      `${turn.tokensMatch ? "=" : "≠"} (${turn.tokens}), logits ${logits(turn)}`).join("; ");
    console.log(`  ${item.label.padEnd(9)} chunk ${item.chunk}: turn 1 ${item.turn1.prompt}+${item.turn1.tokens}; ${turns}`);
    console.log(
      `  ${"".padEnd(9)} naive turn 2 reused ${item.naive.reuseStart} (${item.naive.decodePositions} decode) → tokens ` +
      `${item.naive.tokensMatch ? "=" : `≠ at ${item.naive.firstDivergence}`}, logits ${logits(item.naive)}`,
    );
  }
}

function printReadouts(id, result) {
  const line = (label, tally) =>
    `  ${label.padEnd(5)} lens rows ${tally.layerRows} ids exact ${tally.layerIdsExact} (non-tie ${tally.layerIdsMismatched}), ` +
    `p rel ≤ ${tally.maxProbRel.toExponential(1)}; aggregate ${tally.aggregateRows} exact ${tally.aggregateIdsExact} ` +
    `(non-tie ${tally.aggregateIdsMismatched}) strength rel ≤ ${tally.maxStrengthRel.toExponential(1)} ` +
    `com ≤ ${tally.maxComAbs.toExponential(1)} spread ≤ ${tally.maxSpreadAbs.toExponential(1)}; readings ${tally.readings} ` +
    `rounded ≠ ${tally.readingDiffs}, off > 1e-3 ${tally.readingsOff} (rel ≤ ${tally.maxReadingRel.toExponential(1)}); token text ≠ ${tally.textMismatches}; ` +
    `sae ${tally.saeRows} exact ${tally.saeIdsExact} (non-tie ${tally.saeIdsMismatched}) act rel ≤ ${tally.maxActRel.toExponential(1)} ` +
    `probes rounded ≠ ${tally.saeProbeDiffs}, off ${tally.saeProbesOff} (rel ≤ ${tally.maxSaeProbeRel.toExponential(1)}); uncertified ${tally.uncertified}; ` +
    `median ${tally.medianMs === null ? "-" : tally.medianMs.toFixed(1)} ms`;
  console.log(
    `${id} readouts (${result.adapter}): lens ${result.lens} (${result.fitted} layers), sae ${result.sae}, ` +
    `prompt ids ${result.promptIdsMatch ? "=" : "≠"}, absent families measure nothing ${result.honestAbsence ? "yes" : "NO"}`,
  );
  if (!result.lens && !result.sae) {
    console.log(`  e2e   tokens ${result.e2e.tokensMatch ? "=" : `≠ at ${result.e2e.firstDivergence}`} (${result.e2e.tokens})`);
    return;
  }
  console.log(
    `  reads one lensRead ${result.timing.singleMs.toFixed(2)} ms, ${result.fitted} at once ${result.timing.concurrentMs.toFixed(1)} ms, ` +
    `${result.timing.readsPerToken.toFixed(1)} per token; logit lens over ${result.fitted} rows in one read ${result.timing.multiRowMs.toFixed(1)} ms`,
  );
  console.log(line("math", result.math));
  console.log(
    `  e2e   tokens ${result.e2e.tokensMatch ? "=" : `≠ at ${result.e2e.firstDivergence}`} (${result.e2e.tokens}, compared ${result.e2e.compared}); ` +
    `decode ${result.e2e.plainDecodeTokPerS?.toFixed(1)} → ${result.e2e.measuredDecodeTokPerS?.toFixed(1)} tok/s live`,
  );
  console.log(line("e2e", result.e2e));
  const aggregate = result.aggregate;
  console.log(
    `  aggregate (token ${aggregate.index}): readings rounded ≠ ${aggregate.readingDiffs}/${aggregate.readings}, off ${aggregate.readingsOff}; ` +
    `sae probes rounded ≠ ${aggregate.saeProbeDiffs}, off ${aggregate.saeProbesOff}`,
  );
}

function printUnitReadings(id, result) {
  const share = (bucket) =>
    `${bucket.equal}/${bucket.compared} equal (fields ${bucket.equalFields}/${bucket.fields}), rel ≤ ${bucket.maxRel.toExponential(1)}`;
  console.log(`${id} unit readings (${result.adapter}): prompt ids ${result.promptIdsMatch ? "=" : "≠"}`);
  for (const item of result.isolation) console.log(`  isolation ${item.id.padEnd(8)} slens on native rows: ${share(item)}`);
  console.log(
    `  atom      token ${result.atom.tokenId}${result.atom.tokenId === result.atom.nativeTokenId ? "=" : "≠"} ` +
    `footprint rel ≤ ${result.atom.rawRel.toExponential(1)}, raised rel ≤ ${result.atom.raisedRel.toExponential(1)}; ` +
    `scales ${Object.entries(result.scaleDiff).map(([name, diff]) => `${name} ${diff.toExponential(1)}`).join(", ")}`,
  );
  for (const item of result.cases) {
    console.log(
      `  ${item.id.padEnd(9)} tokens ${item.tokensMatch ? "=" : `≠ at ${item.firstDivergence}`} (${item.tokens}/${item.nativeTokens}) ` +
      `units ${share(item.units)}; slens ${share(item.slens)}; aggregate ${share(item.aggregate)}` +
      (item.gatesFired === null ? "" : `; gates ${item.gatesCompared} ≤ ${item.maxGateErr.toExponential(1)} fired ${item.gatesFired}`),
    );
  }
}

function parseArguments(argv) {
  const parsed = {
    parity: [], perf: [], units: [], reuse: [], readouts: [], unitReadings: [], out: null, channel: "chromium", timeoutMs: 600_000,
    reuseChunks: ["16", "lock"], reuseTokens: 24,
    decodeTokens: 128, prefillTokens: 512, repeats: 3,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const value = argv[index + 1];
    if (flag === "--parity" || flag === "--perf" || flag === "--units" || flag === "--reuse" || flag === "--readouts" || flag === "--unit-readings") {
      const [id, directory] = (value ?? "").split("=");
      if (!id || !directory) throw new Error(`${flag} takes ID=DIRECTORY`);
      parsed[flag.slice(2).replace(/-([a-z])/gu, (_, letter) => letter.toUpperCase())].push({ id, directory: resolve(directory) });
    } else if (flag === "--out") parsed.out = resolve(value);
    else if (flag === "--channel") parsed.channel = value;
    else if (flag === "--decode-tokens") parsed.decodeTokens = Number(value);
    else if (flag === "--prefill-tokens") parsed.prefillTokens = Number(value);
    else if (flag === "--repeats") parsed.repeats = Number(value);
    else if (flag === "--reuse-chunks") parsed.reuseChunks = value.split(",");
    else if (flag === "--reuse-tokens") parsed.reuseTokens = Number(value);
    else throw new Error(`unknown argument ${flag}`);
    index += 1;
  }
  if (parsed.parity.length + parsed.perf.length + parsed.units.length + parsed.reuse.length + parsed.readouts.length + parsed.unitReadings.length === 0) {
    throw new Error("nothing to check: pass --parity, --perf, --units, --reuse, --readouts or --unit-readings");
  }
  return parsed;
}
