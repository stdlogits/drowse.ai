import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { generateKeyPairSync } from "node:crypto";
import { mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import {
  installedEngine,
  parseArguments as parseCheckArguments,
  pendingRuntimeModels,
  validateInstalledEngine,
} from "./check-runtime-lock.mjs";
import { lockedModelIdentity, digestCanonical } from "./hosted-runtime-identity.mjs";
import { validateRuntimeLock } from "./runtime-lock-document.mjs";

const exec = promisify(execFile);
const script = (name) => new URL(`./${name}`, import.meta.url).pathname;
const dir = await mkdtemp(join(tmpdir(), "drowse-catalog-test-"));

// A signed catalog verifies, and the same signature refuses an edited catalog.
{
  const catalog = join(dir, "catalog.json");
  const signature = join(dir, "catalog.sig.json");
  const privateKeyPath = join(dir, "private.pem");
  const publicKeyPath = join(dir, "public.pem");
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  await Promise.all([
    writeFile(catalog, '{"schemaVersion":1,"sequence":7}\n'),
    writeFile(privateKeyPath, privateKey.export({ type: "pkcs8", format: "pem" })),
    writeFile(publicKeyPath, publicKey.export({ type: "spki", format: "pem" })),
  ]);
  await exec(process.execPath, [script("sign-catalog.mjs"), catalog, privateKeyPath, "test-key", signature]);
  const verified = await exec(process.execPath, [script("verify-catalog.mjs"), catalog, signature, publicKeyPath]);
  assert.match(verified.stdout, /Verified catalog sequence 7/);
  await writeFile(catalog, '{"schemaVersion":1,"sequence":8}\n');
  await assert.rejects(
    exec(process.execPath, [script("verify-catalog.mjs"), catalog, signature, publicKeyPath]),
    /catalog signature verification failed/,
  );
  const envelope = JSON.parse(await readFile(signature, "utf8"));
  assert.equal(envelope.algorithm, "Ed25519");
  assert.equal(envelope.keyId, "test-key");
}

// The repository's locks pass the checker; a release refuses pending models.
{
  const { stdout } = await exec(process.execPath, [script("check-runtime-lock.mjs")]);
  assert.match(stdout, /Browser runtime lock: verified, melatonin /);
  assert.match(stdout, /Browser distribution lock: /);
  assert.deepEqual(parseCheckArguments([]), { release: false });
  assert.deepEqual(parseCheckArguments(["--release"]), { release: true });
  assert.throws(() => parseCheckArguments(["--force"]), /usage/);
}

// The lock (schema 3): its engine is the installed build; pending models are listed, not offered;
// the legacy alias is the MLC catalog's identity for each model.
{
  const lock = JSON.parse(await readFile(new URL("../../browser-runtime/runtime-lock.json", import.meta.url), "utf8"));
  assert.doesNotThrow(() => validateRuntimeLock(lock));
  validateInstalledEngine(lock.engine, await installedEngine());
  assert.throws(
    () => validateInstalledEngine(lock.engine, { ...lock.engine, melatoninWasmSha256: "0".repeat(64) }),
    /melatoninWasmSha256 locks/,
  );
  const withModel = (id, edit) => {
    const candidate = structuredClone(lock);
    edit(candidate.models.find((model) => model.id === id));
    return candidate;
  };
  assert.throws(() => validateRuntimeLock({ ...lock, wireFormat: "block-sites-v6" }), /unsupported schema or wire format/);
  assert.throws(() => validateRuntimeLock({ ...lock, schemaVersion: 2 }), /unsupported schema/);
  assert.throws(
    () => validateRuntimeLock(withModel("qwen3-1.7b", (model) => { model.weightFormat = "q4f32_1"; })),
    /qwen3-1.7b is invalid/,
  );
  assert.throws(
    () => validateRuntimeLock(withModel("qwen3-1.7b", (model) => { model.weightsSha256 = null; })),
    /qwen3-1.7b is invalid/,
  );
  assert.throws(
    () => validateRuntimeLock(withModel("gpt2-base", (model) => { model.prefillChunkSize = 2048; })),
    /prefill chunk size is invalid/,
  );
  assert.throws(
    () => validateRuntimeLock(withModel("gpt2-base", (model) => { model.blockSpec = {}; })),
    /unknown or missing fields/,
  );
  const pending = pendingRuntimeModels(lock);
  assert.deepEqual(
    pending,
    lock.models.filter((model) => model.convertedRevision === null).map((model) => model.id),
  );
  assert.throws(() => lockedModelIdentity(lock, pending[0] ?? "none"), /pending|unknown/);
  // Every published model carries its v3 catalog identity as the legacy alias.
  for (const model of lock.models) assert.match(model.legacyRuntimeIdentitySha256, /^[0-9a-f]{64}$/);
  const offered = lock.models.find((model) => model.convertedRevision !== null);
  const identity = lockedModelIdentity(lock, offered.id);
  assert.equal(identity.wireFormat, "melatonin-hook-program-v1");
  assert.match(digestCanonical(identity), /^[0-9a-f]{64}$/);
}

// An artifact manifest lists every file, sorted, with its size and digest.
{
  const artifacts = join(dir, "artifacts");
  await mkdir(join(artifacts, "nested"), { recursive: true });
  await Promise.all([
    writeFile(join(artifacts, "b.bin"), Buffer.from([2, 3])),
    writeFile(join(artifacts, "nested", "a.bin"), Buffer.from([1])),
  ]);
  const { stdout } = await exec(process.execPath, [
    script("manifest-artifacts.mjs"),
    artifacts,
    "a9lim/drowse-web-fixture",
    "0123456789abcdef0123456789abcdef01234567",
  ]);
  const manifest = JSON.parse(stdout);
  assert.deepEqual(manifest.files.map((file) => file.path), ["b.bin", "nested/a.bin"]);
  assert.deepEqual(manifest.files.map((file) => file.bytes), [2, 1]);
  assert.match(manifest.files[0].sha256, /^[0-9a-f]{64}$/);
}

console.log("Hosted catalog tools passed");
