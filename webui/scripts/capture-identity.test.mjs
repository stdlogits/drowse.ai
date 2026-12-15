// The browser fitter's capture identity against the pinned drowse package's
// tests/fixtures/capture_identity.json, the digests native drowse computes through
// drowse._core. Each fixture render goes through the browser's own call
// (prepareActivationCaptureRows: rows as the runtime prepares them, the node partition as the
// fitter's group offsets), so the layout it hands drowse-core is checked, not only the core:
// the golden/* renders are every capture row native renders for a tokenizer's prompt goldens.
// Then recordedCaptureMatches, the check an extraction's cached fit passes: a version-4 sidecar
// by its digest, a version-3 one in the browser's own pre-v4 form, any other version stale.

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";
import { drowsePath } from "./drowse-package.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const fixture = JSON.parse(await readFile(drowsePath("tests/fixtures/capture_identity.json"), "utf8"));
const bundledBaseline = JSON.parse(await readFile(drowsePath("drowse/data/baseline_prompts.json"), "utf8"));
const server = await createServer({
  root,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});

try {
  const { prepareActivationCaptureRows, recordedCaptureMatches } = await server.ssrLoadModule(
    "/src/hosted/runtime/activationCapture.ts",
  );
  const FINGERPRINT = fixture.captures[0].model_fingerprint;
  const BASELINE = fixture.prompts.find((entry) => entry.name === "baseline_prompts.json");

  // A runtime whose renderer returns the fixture's rows, `[ids, pool]` each, as prepared rows.
  const runtimeFor = (rows) => ({
    async prepareCaptureRows(captureRows) {
      assert.equal(captureRows.length, rows.length);
      return rows.map(([inputIds, position]) => ({ inputIds: [...inputIds], position }));
    },
    async capturePreparedRow() {
      throw new Error("identity checks capture nothing");
    },
  });
  const captureRows = (count) => Array.from({ length: count }, () => ({ system: "s", messages: [] }));
  const offsets = (nodeSizes) => {
    const out = new Uint32Array(nodeSizes.length + 1);
    nodeSizes.forEach((size, node) => { out[node + 1] = out[node] + size; });
    return out;
  };
  const prepare = (render, binding = { modelFingerprint: FINGERPRINT, prompts: [] }) =>
    prepareActivationCaptureRows(
      runtimeFor(render.rows),
      captureRows(render.rows.length),
      offsets(render.node_sizes),
      binding,
    );

  let renders = 0;
  for (const render of fixture.renders) {
    if (render.node_sizes.includes(0)) {
      // The fitter refuses a node with no statements before it renders, so its partition is
      // strictly increasing; an empty node is refused here rather than digested.
      await assert.rejects(prepare(render), /does not match its node partition/u, render.name);
      continue;
    }
    const prepared = await prepare(render);
    assert.equal(prepared.identity.captureVersion, fixture.capture_version, render.name);
    assert.equal(prepared.identity.captureRenderSha256, render.capture_render_sha256, render.name);
    assert.deepEqual(prepared.preparedRows, render.rows.map(([inputIds, position]) => ({ inputIds, position })));
    renders += 1;
  }
  assert.ok(fixture.renders.some((render) => render.name.startsWith("golden/")));

  for (const capture of fixture.captures) {
    const render = fixture.renders.find((entry) => entry.name === capture.render);
    const prepared = await prepare(render, { modelFingerprint: capture.model_fingerprint, prompts: [] });
    assert.equal(prepared.identity.captureSha256, capture.capture_sha256, `${capture.render} ${capture.model_fingerprint}`);
  }

  const oneRow = fixture.renders.find((entry) => entry.name === "one_row");
  for (const prompts of fixture.prompts) {
    const prepared = await prepare(oneRow, { modelFingerprint: FINGERPRINT, prompts: prompts.prompts });
    assert.equal(prepared.identity.baselinePromptsSha256, prompts.baseline_prompts_sha256, prompts.name);
  }
  // The prompts the fitter answers by default are the package's own, so their digest is native's.
  assert.deepEqual(bundledBaseline, BASELINE.prompts);

  // A cached fit's recorded capture, checked as native's CaptureIdentity.matches checks it.
  const three = fixture.renders.find((entry) => entry.name === "three_nodes");
  const prepared = await prepare(three, { modelFingerprint: FINGERPRINT, prompts: bundledBaseline });
  const current = {
    capture_version: fixture.capture_version,
    capture_sha256: prepared.identity.captureSha256,
    model_fingerprint: FINGERPRINT,
    context_binding_sha256: "b".repeat(64),
  };
  assert.equal(await recordedCaptureMatches(current, prepared), true);
  assert.equal(await recordedCaptureMatches({ ...current, capture_sha256: "0".repeat(64) }, prepared), false);
  // The digest binds the fingerprint the sidecar records, so another model's fit of the same rows
  // records another capture.
  assert.equal(await recordedCaptureMatches({ ...current, model_fingerprint: "another-model" }, prepared), false);
  const regrouped = await prepare(fixture.renders.find((entry) => entry.name === "three_nodes_regrouped"));
  assert.equal(await recordedCaptureMatches(current, regrouped), false, "the partition is part of the capture");

  // Version 3, the browser's own form before drowse-core held the identity: JSON of the render,
  // then JSON of that digest with the version, the context binding and the model identity.
  const json = (value) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  const legacy = {
    capture_version: 3,
    model_fingerprint: "9".repeat(64),
    context_binding_sha256: "b".repeat(64),
    capture_sha256: json({
      captureRenderSha256: json({
        schemaVersion: 1,
        groupOffsets: [0, 2, 3, 5],
        rows: three.rows.map(([inputIds, position]) => ({ inputIds, position })),
      }),
      captureVersion: 3,
      contextBindingSha256: "b".repeat(64),
      runtimeIdentitySha256: "9".repeat(64),
    }),
  };
  assert.equal(await recordedCaptureMatches(legacy, prepared), true, "a version-3 fit of these rows stays current");
  assert.equal(await recordedCaptureMatches(legacy, regrouped), false, "a version-3 fit of other rows is stale");
  assert.equal(
    await recordedCaptureMatches({ ...legacy, context_binding_sha256: "c".repeat(64) }, prepared),
    false,
    "version 3 bound the context binding",
  );
  for (const version of [2, 5, null, undefined, "4"]) {
    assert.equal(await recordedCaptureMatches({ ...current, capture_version: version }, prepared), false, String(version));
  }
  assert.equal(await recordedCaptureMatches({ ...current, model_fingerprint: null }, prepared), false);

  console.log(`Capture identity: ${renders} renders, ${fixture.captures.length} captures and ${fixture.prompts.length} prompt lists match native drowse; v3 and v4 sidecars verify`);
} finally {
  await server.close();
}
