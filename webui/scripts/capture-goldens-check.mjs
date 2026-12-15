#!/usr/bin/env node
// The Python halves of fit capture and choice scoring, ported, against native drowse's
// tests/fixtures/prompt_goldens.json (format 2): each capture row's pooling index
// (`last_content_index`, its `content_end`), a template-less model's capture-row join, and each
// scoring context's sequences and cuts (`choice_sequences`). Tokenizers come from the HF cache at
// the fixture's pinned revisions; a family whose files are not cached is reported and skipped.
// A base row is checked through the runtime's own encoder (`plainCaptureIds`).
//
// Usage: capture-goldens-check.mjs [GOLDENS.json] [HF_HUB_DIR]
//   GOLDENS.json defaults to the pinned drowse package's fixture, HF_HUB_DIR to
//   ~/.cache/huggingface/hub.

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { resolve } from "node:path";
import { createServer } from "vite";

const root = resolve(import.meta.dirname, "..");
const goldensPath = resolve(process.argv[2] ?? resolve(root, "../node_modules/@stdlogits/drowse/tests/fixtures/prompt_goldens.json"));
const hub = resolve(process.argv[3] ?? resolve(homedir(), ".cache/huggingface/hub"));

const server = await createServer({
  root,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});
try {
  const { Tokenizer } = await server.ssrLoadModule("@stdlogits/melatonin");
  const { tokenizerSettings } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/melatoninRuntime.ts");
  const { lastContentIndex, plainCaptureIds, plainCaptureText } = await server.ssrLoadModule("/src/hosted/runtime/melatonin/promptIds.ts");
  const { choiceSequences } = await server.ssrLoadModule("/src/hosted/runtime/choiceScoring.ts");
  const goldens = JSON.parse(await readFile(goldensPath, "utf8"));
  if (goldens.format !== 2) throw new Error(`${goldensPath} is format ${goldens.format}; this check reads format 2`);
  let checked = 0;
  let skipped = 0;
  let refusals = 0;
  for (const family of goldens.families) {
    const directory = resolve(hub, `models--${family.repo.replaceAll("/", "--")}`, "snapshots", family.revision);
    const optional = (name) => readFile(resolve(directory, name), "utf8").catch(() => null);
    const tokenizerJson = await optional("tokenizer.json");
    if (tokenizerJson === null) {
      console.log(`${family.name}: SKIPPED (${family.repo}@${family.revision.slice(0, 8)} is not cached)`);
      skipped += 1;
      continue;
    }
    const tokenizerConfig = await optional("tokenizer_config.json");
    const tokenizer = Tokenizer.fromJson(tokenizerJson, tokenizerConfig ?? undefined);
    const settings = tokenizerSettings(tokenizerJson, tokenizerConfig, (await optional("config.json")) ?? "{}", null, null);
    const skip = new Set([...settings.specialTokenIds, ...settings.addedTokens.values()]);
    const decode = (id) => tokenizer.decode([id]);
    // HF `tokenizer(text, add_special_tokens=...)`: the post-processor's BOS when asked for.
    const encode = (text, special = false) => {
      const ids = [...tokenizer.encode(text)];
      return special && settings.bosTokenId !== null ? [settings.bosTokenId, ...ids] : ids;
    };
    for (const row of family.capture) {
      const name = `${family.name} capture ${row.case.name}`;
      // A shape the family's template refuses (gemma2's system turn) has nothing to pool.
      if (row.error !== undefined) {
        refusals += 1;
        continue;
      }
      assert.equal(lastContentIndex(row.ids, skip, decode), row.content_end, name);
      if (family.kind === "base") {
        const history = typeof row.case.prompt === "string"
          ? [{ role: "user", content: row.case.prompt }]
          : row.case.prompt;
        const text = plainCaptureText({
          system: "Answer in one short paragraph.",
          messages: [...history, { role: "assistant", content: row.case.response }],
        });
        assert.equal(text, row.text, name);
        const captureRow = {
          system: "Answer in one short paragraph.",
          messages: [...history, { role: "assistant", content: row.case.response }],
        };
        assert.deepEqual(plainCaptureIds(captureRow, { encode: (value) => encode(value), bosTokenId: settings.bosTokenId }), row.ids, name);
      }
      checked += 1;
    }
    for (const context of family.score) {
      const name = `${family.name} score ${context.case.name}`;
      if (context.error !== undefined) {
        refusals += 1;
        continue;
      }
      const renderIds = encode(context.text, context.add_special_tokens);
      const { seqs, cuts } = choiceSequences(renderIds, (text) => encode(text), context.case.assistant_prefix, context.case.choices);
      assert.deepEqual(seqs, context.seqs, name);
      assert.deepEqual(cuts, context.cuts, name);
      checked += 1;
    }
    console.log(`${family.name}: ${family.capture.length} capture rows, ${family.score.length} scoring contexts`);
  }
  console.log(
    `capture goldens: ok (${checked} checked, ${refusals} template refusals` +
    `${skipped ? `, ${skipped} families not cached` : ""})`,
  );
} finally {
  await server.close();
}
