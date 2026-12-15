#!/usr/bin/env node
// Real-model checks of the melatonin runtime in headless Chromium (WebGPU):
//
//   --parity ID=DIR   DIR holds a checkpoint and native drowse's references (reference.json,
//                     logits-*.bin, neutral-*.bin); every case runs the program native ran (its
//                     Program JSON), and its greedy tokens, frames, gen_steps, gate scores and logits
//                     are compared with native drowse (torch CPU fp32); the wasm Composer's rebuild of
//                     the program is compared with native's JSON.
//   --perf ID=DIR     prefill and decode tokens per second and peak GPU memory, unsteered and under a
//                     vector-plus-ablation program on every layer.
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
const directories = [...options.parity, ...options.perf].map((entry) => entry.directory);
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
const report = { browser: browser.version(), parity: [], perf: [] };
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
    printCapture(result);
    if (
      !result.promptIdsMatch ||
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

function parseArguments(argv) {
  const parsed = {
    parity: [], perf: [], out: null, channel: "chromium", timeoutMs: 600_000,
    decodeTokens: 128, prefillTokens: 512, repeats: 3,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const value = argv[index + 1];
    if (flag === "--parity" || flag === "--perf") {
      const [id, directory] = (value ?? "").split("=");
      if (!id || !directory) throw new Error(`${flag} takes ID=DIRECTORY`);
      parsed[flag.slice(2)].push({ id, directory: resolve(directory) });
    } else if (flag === "--out") parsed.out = resolve(value);
    else if (flag === "--channel") parsed.channel = value;
    else if (flag === "--decode-tokens") parsed.decodeTokens = Number(value);
    else if (flag === "--prefill-tokens") parsed.prefillTokens = Number(value);
    else if (flag === "--repeats") parsed.repeats = Number(value);
    else throw new Error(`unknown argument ${flag}`);
    index += 1;
  }
  if (parsed.parity.length + parsed.perf.length === 0) throw new Error("nothing to check: pass --parity or --perf");
  return parsed;
}
