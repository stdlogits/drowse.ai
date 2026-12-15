// A converted model's files as melatonin reads them, by the layout drowse defines for each weight
// format (`MODEL_FILE_LAYOUT` in `@stdlogits/drowse/webui/lib/runtime/modelFiles`): what the
// publisher uploads and records in the lock, and what the catalog builder lists. The layout is
// loaded from drowse itself (through Vite, since it is TypeScript), so the tools and the app read
// one definition.

import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { lstat, open, opendir, readFile, stat } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";
import { weightsSha256 } from "./hosted-runtime-identity.mjs";

const webuiRoot = fileURLToPath(new URL("..", import.meta.url));
const MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024;

/** `{MODEL_FILE_LAYOUT, modelFileProblems}` from drowse's modelFiles.ts. */
export async function loadModelFileLayout() {
  const path = fileURLToPath(import.meta.resolve("@stdlogits/drowse/webui/lib/runtime/modelFiles.ts"));
  const server = await createServer({
    root: webuiRoot,
    configFile: false,
    appType: "custom",
    logLevel: "silent",
    server: { middlewareMode: true, watch: null },
  });
  try {
    const module = await server.ssrLoadModule(`/@fs${path}`);
    return { MODEL_FILE_LAYOUT: module.MODEL_FILE_LAYOUT, modelFileProblems: module.modelFileProblems };
  } finally {
    await server.close();
  }
}

/**
 * The model files of `directory` for the lock entry `model`, checked against the lock:
 *
 * - the files are the top-level ones a rule of the model's weight format names. `strict` (a
 *   directory about to be published) refuses anything else but `sidecars`; otherwise (a snapshot of
 *   a published repository, which also holds packs, licenses and older formats) the rest is
 *   ignored, and a link to a regular file is read through (a Hugging Face cache snapshot);
 * - the tokenizer side's digests are the lock's, and its configuration's shape (architecture,
 *   hidden size, depth) too;
 * - the weights are closed: an f16 model's safetensors are all F16, a q4f32_1 model's
 *   `tensor-cache.json` names exactly its shards;
 * - `weightsSha256` is the lock's, unless the lock's is null (pending) or `fill` is set (the
 *   publisher recording new weights).
 *
 * Returns `{files, weightsSha256, largestWeightBindingBytes}`: `files` as `{path, role, bytes,
 * sha256}`, sorted by path; `largestWeightBindingBytes` the largest tensor melatonin binds.
 */
export async function readModelDirectory(directory, model, layout, { strict = false, sidecars = [], fill = false } = {}) {
  await requireDirectory(directory);
  const rules = layout.MODEL_FILE_LAYOUT[model.weightFormat];
  if (!rules) throw new Error(`${model.id} has an unsupported weight format ${String(model.weightFormat)}`);
  const files = [];
  const entries = [];
  for await (const entry of await opendir(directory)) entries.push(entry.name);
  entries.sort();
  for (const name of entries) {
    const path = resolve(directory, name);
    const info = strict ? await lstat(path) : await stat(path).catch(() => null);
    const rule = rules.find((candidate) => candidate.pattern.test(name));
    if (info === null || !info.isFile() || info.isSymbolicLink() || rule === undefined) {
      if (strict && !(sidecars.includes(name) && info?.isFile() && !info.isSymbolicLink())) {
        throw new Error(`${model.id} publish directory holds ${name}, which is not a ${model.weightFormat} model file`);
      }
      continue;
    }
    files.push({ path: name, role: rule.role, bytes: info.size, sha256: await sha256(path) });
  }
  const problems = layout.modelFileProblems(model.weightFormat, files);
  if (problems.length > 0) {
    throw new Error(`${model.id} files do not match the ${model.weightFormat} layout: ${problems.join("; ")}`);
  }
  const digestOf = (role) => files.find((file) => file.role === role)?.sha256 ?? null;
  for (const [role, field] of [
    ["tokenizer", "tokenizerSha256"],
    ["tokenizer_config", "tokenizerConfigSha256"],
    ["chat_template", "chatTemplateSha256"],
  ]) {
    if (digestOf(role) !== model[field]) {
      throw new Error(`${model.id} ${role} digest ${digestOf(role)} differs from the lock's ${field} ${model[field]}`);
    }
  }
  const weights = weightsSha256(files);
  if (model.weightsSha256 !== null && !fill && weights !== model.weightsSha256) {
    throw new Error(`${model.id} weights digest ${weights} differs from the lock's ${model.weightsSha256}`);
  }
  const largestWeightBindingBytes = model.weightFormat === "safetensors-f16"
    ? await checkSafetensorsModel(directory, files, model)
    : await checkMlcModel(directory, files, model);
  return { files, weightsSha256: weights, largestWeightBindingBytes };
}

/** config.json's shape against the lock; every weight tensor F16. Returns the largest tensor. */
async function checkSafetensorsModel(directory, files, model) {
  const config = await readJson(resolve(directory, "config.json"), `${model.id} config.json`);
  const shape = config.text_config ?? config;
  const hidden = shape.hidden_size ?? shape.n_embd;
  const layers = shape.num_hidden_layers ?? shape.n_layer;
  if (config.model_type !== model.architecture && shape.model_type !== model.architecture) {
    throw new Error(`${model.id} config.json model_type ${String(config.model_type)} is not ${model.architecture}`);
  }
  checkShape(model, hidden, layers, "config.json");
  let largest = 0;
  for (const file of files.filter((entry) => entry.role === "weight")) {
    const { header, dataStart } = await safetensorsHeader(resolve(directory, file.path), file.bytes);
    let dataEnd = 0;
    for (const [name, tensor] of Object.entries(header)) {
      if (name === "__metadata__") continue;
      if (tensor?.dtype !== "F16") {
        throw new Error(`${model.id} ${file.path} tensor ${name} is ${String(tensor?.dtype)}, not F16`);
      }
      const [begin, end] = tensor.data_offsets ?? [];
      const elements = Array.isArray(tensor.shape) &&
        tensor.shape.every((dimension) => Number.isSafeInteger(dimension) && dimension >= 0)
        ? tensor.shape.reduce((product, dimension) => product * dimension, 1)
        : NaN;
      if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || end - begin !== elements * 2 || begin < 0) {
        throw new Error(`${model.id} ${file.path} tensor ${name} has offsets that do not hold its shape`);
      }
      largest = Math.max(largest, end - begin);
      dataEnd = Math.max(dataEnd, end);
    }
    // The tensors fill the data section exactly: a truncated or padded file is not the model.
    if (dataStart + dataEnd !== file.bytes) {
      throw new Error(`${model.id} ${file.path} is ${file.bytes} bytes, but its tensors end at ${dataStart + dataEnd}`);
    }
  }
  if (largest === 0) throw new Error(`${model.id} has no weight tensors`);
  return largest;
}

/** mlc-chat-config.json's shape against the lock; tensor-cache.json closes the shards. Returns
 *  the largest tensor in any shard. */
async function checkMlcModel(directory, files, model) {
  const config = await readJson(resolve(directory, "mlc-chat-config.json"), `${model.id} mlc-chat-config.json`);
  const shape = config.model_config?.text_config ?? config.model_config;
  if (config.model_type !== model.architecture || config.quantization !== "q4f32_1") {
    throw new Error(`${model.id} mlc-chat-config.json is not a q4f32_1 ${model.architecture} model`);
  }
  checkShape(model, shape?.hidden_size, shape?.num_hidden_layers, "mlc-chat-config.json");
  const cache = await readJson(resolve(directory, "tensor-cache.json"), `${model.id} tensor-cache.json`);
  const shards = new Map(files.filter((file) => file.role === "weight").map((file) => [file.path, file]));
  const records = Array.isArray(cache.records) ? cache.records : [];
  if (
    records.length !== shards.size ||
    new Set(records.map((record) => record?.dataPath)).size !== records.length ||
    records.some((record) => shards.get(record?.dataPath)?.bytes !== record?.nbytes)
  ) {
    throw new Error(`${model.id} tensor-cache.json does not close its params shards`);
  }
  let largest = 0;
  for (const record of records) {
    for (const tensor of record.records ?? []) {
      if (!Number.isSafeInteger(tensor?.nbytes) || tensor.nbytes < 1) {
        throw new Error(`${model.id} tensor-cache.json has an invalid tensor ${String(tensor?.name)}`);
      }
      largest = Math.max(largest, tensor.nbytes);
    }
  }
  if (largest === 0) throw new Error(`${model.id} has no weight tensors`);
  return largest;
}

function checkShape(model, hidden, layers, label) {
  if (hidden !== model.hiddenSize || layers !== model.layerMap.length ||
    model.layerMap.some((layer, index) => layer !== index)) {
    throw new Error(`${model.id} ${label} shape (hidden ${hidden}, ${layers} layers) differs from the lock`);
  }
}

/** The JSON header of a safetensors file and where its data section starts. */
export async function safetensorsHeader(path, bytes) {
  const handle = await open(path, "r");
  try {
    const prefix = Buffer.alloc(8);
    await handle.read(prefix, 0, 8, 0);
    const length = Number(prefix.readBigUInt64LE(0));
    if (!Number.isSafeInteger(length) || length < 2 || length > MAX_SAFETENSORS_HEADER_BYTES || 8 + length > bytes) {
      throw new Error(`${path} has an invalid safetensors header length`);
    }
    const header = Buffer.alloc(length);
    await handle.read(header, 0, length, 8);
    return { header: JSON.parse(header.toString("utf8")), dataStart: 8 + length };
  } finally {
    await handle.close();
  }
}

async function readJson(path, label) {
  try {
    return JSON.parse(await readFile(path, "utf8"));
  } catch (error) {
    throw new Error(`${label} is not readable JSON`, { cause: error });
  }
}

export async function sha256(path) {
  const digest = createHash("sha256");
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest("hex");
}

async function requireDirectory(path) {
  const info = await lstat(path);
  if (!info.isDirectory() || info.isSymbolicLink()) throw new Error(`${path} is not a regular directory`);
}
