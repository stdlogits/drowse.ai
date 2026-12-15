// Tiny converted model directories for the release-tool tests, in both weight formats melatonin
// reads (`MODEL_FILE_LAYOUT`): an f16 safetensors model (config.json, model.safetensors or index-
// named shards) and an MLC q4f32_1 model (mlc-chat-config.json, tensor-cache.json closing its
// params shards), each with its tokenizer side. The expected digests are computed here by hand
// (`expectedWeightsSha256`), not through the tools' own helpers, so a test compares two routes.

import { createHash } from "node:crypto";
import { mkdir, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";

export function sha256Hex(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

const DTYPE_BYTES = { F16: 2, BF16: 2, F32: 4 };

/** A safetensors file: an 8-byte little-endian header length, the JSON header (space-padded to 8
 *  bytes, as writers do) and the tensors' bytes. `tensors` is `[name, dtype, shape]`. */
export function safetensorsBytes(tensors, { seed = 1 } = {}) {
  const header = { __metadata__: { format: "pt" } };
  const data = [];
  let offset = 0;
  tensors.forEach(([name, dtype, shape], index) => {
    const bytes = shape.reduce((product, size) => product * size, 1) * DTYPE_BYTES[dtype];
    header[name] = { dtype, shape, data_offsets: [offset, offset + bytes] };
    data.push(Buffer.alloc(bytes, (seed * 31 + index * 7) & 0xff));
    offset += bytes;
  });
  const json = Buffer.from(JSON.stringify(header));
  const padded = Buffer.concat([json, Buffer.alloc((8 - (json.length % 8)) % 8, 0x20)]);
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(padded.length));
  return Buffer.concat([prefix, padded, ...data]);
}

/** A GPT-2-shaped f16 model (hidden 4, two layers) whose largest tensor is the 4×16 MLP weight
 *  (128 bytes). */
export const F16_TENSORS = Object.freeze([
  ["transformer.wte.weight", "F16", [8, 4]],
  ["transformer.h.0.mlp.c_fc.weight", "F16", [4, 16]],
  ["transformer.h.1.attn.c_attn.weight", "F16", [4, 12]],
]);
export const F16_LARGEST_BINDING = 4 * 16 * 2;

const TOKENIZER = JSON.stringify({ version: "1.0", model: { type: "BPE", vocab: { a: 0, b: 1 } } });
const TOKENIZER_CONFIG = JSON.stringify({ added_tokens_decoder: {}, eos_token: "b" });

/** `{path: bytes}` of an f16 model. `sharded` splits the weights over two index-named shards
 *  with their `model.safetensors.index.json`. */
export function f16ModelFiles({
  modelType = "gpt2",
  hidden = 4,
  layers = 2,
  tensors = F16_TENSORS,
  sharded = false,
  seed = 1,
  tokenizer = TOKENIZER,
  tokenizerConfig = TOKENIZER_CONFIG,
  extra = {},
} = {}) {
  const config = modelType === "gpt2"
    ? { model_type: modelType, n_embd: hidden, n_layer: layers, vocab_size: 8 }
    : { model_type: modelType, hidden_size: hidden, num_hidden_layers: layers, vocab_size: 8 };
  const files = { "config.json": Buffer.from(JSON.stringify(config)) };
  if (sharded) {
    const halves = [tensors.slice(0, 1), tensors.slice(1)];
    const names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
    const weightMap = {};
    halves.forEach((half, index) => {
      files[names[index]] = safetensorsBytes(half, { seed: seed + index });
      for (const [name] of half) weightMap[name] = names[index];
    });
    files["model.safetensors.index.json"] = Buffer.from(JSON.stringify({ metadata: {}, weight_map: weightMap }));
  } else {
    files["model.safetensors"] = safetensorsBytes(tensors, { seed });
  }
  files["tokenizer.json"] = Buffer.from(tokenizer);
  files["tokenizer_config.json"] = Buffer.from(tokenizerConfig);
  for (const [path, value] of Object.entries(extra)) files[path] = Buffer.from(value);
  return files;
}

/** Per-shard tensor byte counts of the q4 fixture; the largest tensor is 72 bytes. */
export const Q4_SHARDS = Object.freeze([[40, 24], [72]]);
export const Q4_LARGEST_BINDING = 72;

/** `{path: bytes}` of an MLC q4f32_1 model whose `tensor-cache.json` closes its shards. */
export function q4ModelFiles({
  modelType = "qwen3",
  quantization = "q4f32_1",
  hidden = 4,
  layers = 2,
  shards = Q4_SHARDS,
  textConfig = false,
  seed = 1,
  tokenizer = TOKENIZER,
  tokenizerConfig = TOKENIZER_CONFIG,
  chatTemplate = null,
  extra = {},
} = {}) {
  const shape = { hidden_size: hidden, num_hidden_layers: layers };
  const config = {
    model_type: modelType,
    quantization,
    model_config: textConfig ? { text_config: shape } : shape,
  };
  const files = { "mlc-chat-config.json": Buffer.from(JSON.stringify(config)) };
  const records = shards.map((tensors, shard) => {
    let byteOffset = 0;
    const tensorRecords = tensors.map((nbytes, index) => {
      const record = {
        name: `model.layers.${shard}.weight_${index}`,
        shape: [nbytes / 4],
        dtype: "uint32",
        format: "raw",
        nbytes,
        byteOffset,
      };
      byteOffset += nbytes;
      return record;
    });
    const path = `params_shard_${shard}.bin`;
    files[path] = Buffer.alloc(byteOffset, (seed * 13 + shard) & 0xff);
    return { dataPath: path, format: "raw-shard", nbytes: byteOffset, records: tensorRecords };
  });
  files["tensor-cache.json"] = Buffer.from(JSON.stringify({ metadata: { ParamSize: records.length }, records }));
  files["tokenizer.json"] = Buffer.from(tokenizer);
  files["tokenizer_config.json"] = Buffer.from(tokenizerConfig);
  if (chatTemplate !== null) files["chat_template.jinja"] = Buffer.from(chatTemplate);
  for (const [path, value] of Object.entries(extra)) files[path] = Buffer.from(value);
  return files;
}

/** Writes `files` into a fresh `directory`. */
export async function writeModelDirectory(directory, files) {
  await rm(directory, { recursive: true, force: true });
  await mkdir(directory, { recursive: true });
  for (const [path, bytes] of Object.entries(files)) await writeFile(join(directory, path), bytes);
}

const WEIGHT_PATH = /^(?:config\.json|mlc-chat-config\.json|model\.safetensors\.index\.json|tensor-cache\.json|model(?:-\d{5}-of-\d{5})?\.safetensors|params_shard_\d+\.bin)$/;

/** The weights digest of `files`, by hand: SHA-256 of the JSON list of `{path, sha256}` of the
 *  configuration, weight manifest and weight files, sorted by path (keys already in canonical
 *  order). */
export function expectedWeightsSha256(files) {
  return sha256Hex(JSON.stringify(Object.keys(files)
    .filter((path) => WEIGHT_PATH.test(path))
    .sort()
    .map((path) => ({ path, sha256: sha256Hex(files[path]) }))));
}

/** A schema-3 lock entry for `files`: its tokenizer side's digests and shape, the rest given. */
export function lockModelFor(files, {
  id,
  architecture,
  weightFormat,
  hiddenSize = 4,
  layers = 2,
  published = true,
  convertedRevision = "b".repeat(40),
  contextProfiles = [2048, 4096],
  prefillChunkSize = Math.min(...contextProfiles),
  thinkingProfile = null,
  modelType,
  sourceRepository = "fixture/source-model",
  convertedRepository = `stdlogits/drowse-web-${id}`,
} = {}) {
  const digest = (path) => (files[path] === undefined ? null : sha256Hex(files[path]));
  return {
    id,
    ...(modelType === undefined ? {} : { modelType }),
    architecture,
    weightFormat,
    thinkingProfile,
    sourceRepository,
    sourceRevision: "a".repeat(40),
    convertedRepository,
    convertedRevision: published ? convertedRevision : null,
    weightsSha256: published ? expectedWeightsSha256(files) : null,
    tokenizerSha256: digest("tokenizer.json"),
    tokenizerConfigSha256: digest("tokenizer_config.json"),
    chatTemplateSha256: digest("chat_template.jinja"),
    hiddenSize,
    layerMap: Array.from({ length: layers }, (_, index) => index),
    contextProfiles,
    prefillChunkSize,
    legacyRuntimeIdentitySha256: null,
  };
}
