import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";
import { createServer } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const server = await createServer({
  root,
  configFile: false,
  appType: "spa",
  logLevel: "silent",
  server: { host: "127.0.0.1", port: 0, watch: null },
});

let browser;
try {
  await server.listen();
  const origin = server.resolvedUrls?.local[0];
  assert.ok(origin);
  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext();

  const first = await context.newPage();
  await first.goto(origin, { waitUntil: "domcontentloaded" });
  const seeded = await first.evaluate(async () => {
    const { BrowserContentStore } = await import(
      "/src/hosted/runtime/contentStore.ts"
    );
    const bytes = [
      Uint8Array.of(1, 2, 3, 4),
      Uint8Array.of(5, 6, 7, 8),
    ];
    const digests = [];
    const hex = (value) => [...new Uint8Array(value)]
      .map((byte) => byte.toString(16).padStart(2, "0"))
      .join("");
    const store = new BrowserContentStore();
    await store.initialize();
    for (let index = 0; index < bytes.length; index += 1) {
      const sha256 = hex(await crypto.subtle.digest("SHA-256", bytes[index]));
      digests.push(sha256);
      const id = `fixture-model-${index}`;
      await store.beginPartial({
        sha256,
        expectedBytes: bytes[index].byteLength,
        url: `https://example.invalid/${sha256}`,
        revision: "a".repeat(40),
        etag: null,
        partialOwners: [{ id, kind: "model", catalogSequence: 1 }],
      });
      const writer = await store.openWrite(sha256, 0);
      await writer.write(bytes[index]);
      await writer.checkpoint();
      await store.commitVerified(sha256, sha256, bytes[index].byteLength);
      await store.registerInstall({
        id,
        kind: "model",
        objectHashes: [sha256],
        installedAt: Date.now(),
      });
      await store.removeInstall(id, "model");
    }
    const ownerId = crypto.randomUUID();
    const now = Date.now();
    await store.reserveObjects({
      id: `download:${ownerId}`,
      ownerId,
      ownerKind: "download",
      targetId: "fixture-model-1",
      targetKind: "model",
      objectHashes: [digests[1]],
      createdAt: now,
      updatedAt: now,
      expiresAt: now + 60_000,
    });
    const staleBytes = Uint8Array.of(9, 10, 11, 12);
    const staleDigest = hex(await crypto.subtle.digest("SHA-256", staleBytes));
    await store.beginPartial({
      sha256: staleDigest,
      expectedBytes: staleBytes.byteLength,
      url: `https://example.invalid/${staleDigest}`,
      revision: "a".repeat(40),
      etag: null,
      partialOwners: [{
        id: "superseded-model",
        kind: "model",
        catalogSequence: 1,
      }],
    });
    const staleWriter = await store.openWrite(staleDigest, 0);
    await staleWriter.write(staleBytes.slice(0, 2));
    await staleWriter.checkpoint();
    const reconciled = await store.collectGarbage({ validPartialOwners: [] });

    const activeBytes = Uint8Array.of(13, 14, 15, 16);
    const activeDigest = hex(await crypto.subtle.digest("SHA-256", activeBytes));
    await store.beginPartial({
      sha256: activeDigest,
      expectedBytes: activeBytes.byteLength,
      url: `https://example.invalid/${activeDigest}`,
      revision: "a".repeat(40),
      etag: null,
      partialOwners: [{
        id: "superseded-active-model",
        kind: "model",
        catalogSequence: 1,
      }],
    });
    let releaseObjectLock;
    let objectLockHeld;
    const held = new Promise((resolve) => { objectLockHeld = resolve; });
    const released = new Promise((resolve) => { releaseObjectLock = resolve; });
    const objectLock = navigator.locks.request(
      `drowse-content-object-v1:${activeDigest}`,
      { mode: "exclusive" },
      async () => {
        objectLockHeld();
        await released;
      },
    );
    await held;
    const whileActive = await store.collectGarbage({ validPartialOwners: [] });
    const activeWriterProtected = !whileActive.includes(activeDigest) &&
      await store.inspectObject(activeDigest) !== null;
    releaseObjectLock();
    await objectLock;
    const afterRelease = await store.collectGarbage({ validPartialOwners: [] });
    return {
      digests,
      staleOwnerReclaimed: reconciled.includes(staleDigest) &&
        await store.inspectObject(staleDigest) === null,
      activeWriterProtected,
      inactiveWriterReclaimed: afterRelease.includes(activeDigest) &&
        await store.inspectObject(activeDigest) === null,
    };
  });
  assert.equal(seeded.staleOwnerReclaimed, true);
  assert.equal(seeded.activeWriterProtected, true);
  assert.equal(seeded.inactiveWriterReclaimed, true);
  await first.close();

  const second = await context.newPage();
  await second.goto(origin, { waitUntil: "domcontentloaded" });
  const afterRestart = await second.evaluate(async (digests) => {
    const { BrowserContentStore } = await import(
      "/src/hosted/runtime/contentStore.ts"
    );
    const store = new BrowserContentStore();
    await store.initialize();
    const objects = await Promise.all(digests.map(async (sha256) => {
      const object = await store.inspectObject(sha256);
      return object ? { state: object.state, refCount: object.refCount } : null;
    }));
    const database = await new Promise((resolve, reject) => {
      const request = indexedDB.open("drowse-hosted-runtime", 5);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const transaction = database.transaction("reservations", "readwrite");
    const reservations = transaction.objectStore("reservations");
    const records = await new Promise((resolve, reject) => {
      const request = reservations.getAll();
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const expiredAt = Date.now() - 1_000;
    for (const record of records) {
      reservations.put({
        ...record,
        createdAt: expiredAt - 2_000,
        updatedAt: expiredAt - 1_000,
        expiresAt: expiredAt,
      });
    }
    await new Promise((resolve, reject) => {
      transaction.oncomplete = resolve;
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
    database.close();
    return objects;
  }, seeded.digests);
  assert.deepEqual(afterRestart, [null, { state: "verified", refCount: 0 }]);
  await second.close();

  const third = await context.newPage();
  await third.goto(origin, { waitUntil: "domcontentloaded" });
  const crashedReservationReclaimed = await third.evaluate(async (sha256) => {
    const { BrowserContentStore } = await import(
      "/src/hosted/runtime/contentStore.ts"
    );
    const store = new BrowserContentStore();
    await store.initialize();
    return await store.inspectObject(sha256) === null;
  }, seeded.digests[1]);
  assert.equal(crashedReservationReclaimed, true);

  const failedWrites = await third.evaluate(async () => {
    const { BrowserContentStore } = await import("/src/hosted/runtime/contentStore.ts");
    const store = new BrowserContentStore();
    await store.initialize();
    const data = Uint8Array.of(21, 22, 23, 24);
    const sha256 = [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))]
      .map((byte) => byte.toString(16).padStart(2, "0")).join("");
    const descriptor = {
      sha256, expectedBytes: data.length, url: "https://example.invalid/cleanup",
      revision: "b".repeat(40), etag: null,
      partialOwners: [{ id: "cleanup-model", kind: "model", catalogSequence: 1 }],
    };
    const results = [];
    for (const operation of ["seek", "truncate", "close"]) {
      await store.resetPartial(descriptor);
      const originalCreate = FileSystemFileHandle.prototype.createWritable;
      const retained = [];
      let aborts = 0;
      FileSystemFileHandle.prototype.createWritable = async function (...args) {
        const writer = await originalCreate.apply(this, args);
        const abort = writer.abort.bind(writer);
        retained.push(abort);
        writer.abort = async (...abortArgs) => { aborts += 1; return abort(...abortArgs); };
        writer[operation] = async () => { throw new Error(`${operation} failed`); };
        return writer;
      };
      try {
        let message;
        try {
          if (operation === "truncate") await store.resetPartial(descriptor);
          else {
            const writer = await store.openWrite(sha256, 0);
            await writer.write(data);
            await writer.checkpoint();
          }
        } catch (error) { message = error.message; }
        results.push({ operation, message, aborts });
      } finally {
        FileSystemFileHandle.prototype.createWritable = originalCreate;
        for (const abort of retained) await abort().catch(() => undefined);
      }
      const writer = await store.openWrite(sha256, 0);
      await writer.write(data);
      await writer.checkpoint();
      const file = await store.partialFile(sha256);
      results.at(-1).retry = [...new Uint8Array(await file.arrayBuffer())];
    }
    return results;
  });
  assert.deepEqual(failedWrites, ["seek", "truncate", "close"].map((operation) => ({
    operation, message: `${operation} failed`, aborts: 1, retry: [21, 22, 23, 24],
  })));

  const runtimeStorageCleanup = await third.evaluate(async () => {
    const {
      LEGACY_WEBLLM_CACHE_STORAGE_NAMES,
      LEGACY_WEBLLM_INDEXED_DB_NAMES,
      clearOwnedRuntimeStorage,
    } = await import("/src/hosted/runtime/legacyRuntimeStorage.ts");
    const unrelatedCache = "unrelated-app-cache";
    const unrelatedDatabase = "unrelated-app-database";
    for (const name of [
      ...LEGACY_WEBLLM_CACHE_STORAGE_NAMES,
      "drowse-hosted-shell-v1",
      unrelatedCache,
    ]) {
      await caches.open(name);
    }
    const openDatabase = (name) => new Promise((resolve, reject) => {
      const request = indexedDB.open(name, 1);
      request.onsuccess = () => {
        request.result.close();
        resolve();
      };
      request.onerror = () => reject(request.error);
    });
    for (const name of [...LEGACY_WEBLLM_INDEXED_DB_NAMES, unrelatedDatabase]) {
      await openDatabase(name);
    }
    await clearOwnedRuntimeStorage();
    return {
      cacheNames: await caches.keys(),
      databaseNames: (await indexedDB.databases())
        .map(({ name }) => name)
        .filter((name) => typeof name === "string"),
      legacyCacheNames: [...LEGACY_WEBLLM_CACHE_STORAGE_NAMES],
      legacyDatabaseNames: [...LEGACY_WEBLLM_INDEXED_DB_NAMES],
      unrelatedCache,
      unrelatedDatabase,
    };
  });
  assert.equal(runtimeStorageCleanup.cacheNames.includes(
    runtimeStorageCleanup.unrelatedCache,
  ), true);
  assert.equal(runtimeStorageCleanup.databaseNames.includes(
    runtimeStorageCleanup.unrelatedDatabase,
  ), true);
  assert.deepEqual(
    runtimeStorageCleanup.cacheNames.filter((name) =>
      runtimeStorageCleanup.legacyCacheNames.includes(name) ||
      name === "drowse-hosted-shell-v1"
    ),
    [],
  );
  assert.deepEqual(
    runtimeStorageCleanup.databaseNames.filter((name) =>
      runtimeStorageCleanup.legacyDatabaseNames.includes(name)
    ),
    [],
  );
  await context.close();

  console.log("content-store restart, orphan, reservation, and cleanup regressions passed");

  // An on-demand pack layer joins its install in the commit's transaction: two layers fetched
  // from the same starting record both stay referenced, and a removed install is not revived.
  const mergeContext = await browser.newContext();
  const mergePage = await mergeContext.newPage();
  await mergePage.goto(origin, { waitUntil: "domcontentloaded" });
  const merged = await mergePage.evaluate(async () => {
    const { BrowserContentStore } = await import("/src/hosted/runtime/contentStore.ts");
    const store = new BrowserContentStore();
    await store.initialize();
    const hex = (value) => [...new Uint8Array(value)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
    const put = async (bytes) => {
      const sha256 = hex(await crypto.subtle.digest("SHA-256", bytes));
      await store.beginPartial({
        sha256, expectedBytes: bytes.byteLength, url: `https://example.invalid/${sha256}`,
        revision: "a".repeat(40), etag: null,
        partialOwners: [{ id: "fixture-pack", kind: "pack", catalogSequence: 1 }],
      });
      const writer = await store.openWrite(sha256, 0);
      await writer.write(bytes);
      await writer.checkpoint();
      await store.commitVerified(sha256, sha256, bytes.byteLength);
      return sha256;
    };
    const [base, layerA, layerB] = [
      await put(Uint8Array.of(21, 22)), await put(Uint8Array.of(23, 24)), await put(Uint8Array.of(25, 26)),
    ];
    await store.registerInstall({ id: "fixture-pack", kind: "pack", objectHashes: [base], installedAt: 1 });
    await Promise.all([layerA, layerB].map((hash) => store.registerInstall(
      { id: "fixture-pack", kind: "pack", objectHashes: [hash], installedAt: 2 },
      { mergeObjectHashes: true },
    )));
    const install = (await store.listInstalls()).find((candidate) => candidate.id === "fixture-pack");
    await store.collectGarbage({ validPartialOwners: [] });
    const kept = await Promise.all([base, layerA, layerB].map(async (hash) => (await store.verifiedFile(hash)) !== null));
    await store.removeInstall("fixture-pack", "pack");
    let revived = null;
    try {
      await store.registerInstall(
        { id: "fixture-pack", kind: "pack", objectHashes: [base], installedAt: 3 },
        { mergeObjectHashes: true },
      );
      revived = true;
    } catch {
      revived = false;
    }
    return { hashes: [...install.objectHashes].sort(), expected: [base, layerA, layerB].sort(), kept, revived };
  });
  assert.deepEqual(merged.hashes, merged.expected);
  assert.deepEqual(merged.kept, [true, true, true]);
  assert.equal(merged.revived, false);
  await mergeContext.close();
  console.log("content-store install merges keep concurrently fetched pack layers");

  // Catalog acceptance after the switch to melatonin: the q4 install keeps the weights, manifest,
  // tokenizer and core pack the new catalog lists and drops its TVM library and MLC-only files; a
  // listed pack drops a file its pack no longer lists; the retired q0f32 install goes; an unlisted
  // pack and an unlisted q4 variant stand; an object a kept install shares stays; a partial
  // download the catalog no longer owns goes and one it owns stays. It runs only while no tab
  // holds the GPU runtime or the destructive lock.
  const reclaimContext = await browser.newContext();
  const reclaimPage = await reclaimContext.newPage();
  await reclaimPage.goto(origin, { waitUntil: "domcontentloaded" });
  const reclaimed = await reclaimPage.evaluate(async () => {
    const { BrowserContentStore } = await import("/src/hosted/runtime/contentStore.ts");
    const { reclaimRetiredContent } = await import("/src/hosted/runtime/contentReclamation.ts");
    const { withIdleHostedDestructiveLock, GPU_RUNTIME_LOCK, HOSTED_DESTRUCTIVE_LOCK } =
      await import("/src/hosted/runtime/ownership.ts");
    const store = new BrowserContentStore();
    await store.initialize();
    const hex = (value) => [...new Uint8Array(value)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
    let seed = 30;
    const put = async (name, { verified = true, owner = { id: "fixture", kind: "model" } } = {}) => {
      const bytes = Uint8Array.of(seed++, seed++, seed++);
      const sha256 = hex(await crypto.subtle.digest("SHA-256", bytes));
      await store.beginPartial({
        sha256, expectedBytes: bytes.byteLength, url: `https://example.invalid/${name}`,
        revision: "a".repeat(40), etag: null,
        partialOwners: [{ ...owner, catalogSequence: 12 }],
      });
      const writer = await store.openWrite(sha256, 0);
      await writer.write(verified ? bytes : bytes.slice(0, 1));
      await writer.checkpoint();
      if (verified) await store.commitVerified(sha256, sha256, bytes.byteLength);
      return sha256;
    };
    const h = {};
    for (const name of [
      "params_shard_0.bin", "params_shard_1.bin", "tensor-cache.json", "mlc-chat-config.json",
      "tokenizer.json", "model.wasm", "vocab.json", "drowse-build.json", "core.drowse",
      "q0f32-params_shard_0.bin", "q0f32-core.drowse", "rlens-a", "rlens-b", "rlens-retired",
      "units-a", "other-q4-weights",
    ]) h[name] = await put(name);
    h["rlens-partial"] = await put("rlens-partial", { verified: false, owner: { id: "q4-rlens", kind: "pack" } });
    h["q0f32-partial"] = await put("q0f32-partial", { verified: false, owner: { id: "gemma3-270m-instruct-q0f32", kind: "model" } });
    const q4Current = ["params_shard_0.bin", "params_shard_1.bin", "tensor-cache.json",
      "mlc-chat-config.json", "tokenizer.json", "core.drowse"].map((name) => h[name]);
    await store.registerInstall({ id: "q4", kind: "model", installedAt: 1, objectHashes: [
      ...q4Current, h["model.wasm"], h["vocab.json"], h["drowse-build.json"],
    ] });
    // The retired variant shares the tokenizer with the q4 one.
    await store.registerInstall({ id: "gemma3-270m-instruct-q0f32", kind: "model", installedAt: 2, objectHashes: [
      h["q0f32-params_shard_0.bin"], h["q0f32-core.drowse"], h["tokenizer.json"],
    ] });
    await store.registerInstall({ id: "q4-rlens", kind: "pack", installedAt: 3, objectHashes: [h["rlens-a"], h["rlens-b"], h["rlens-retired"]] });
    await store.registerInstall({ id: "q4-units", kind: "pack", installedAt: 4, objectHashes: [h["units-a"]] });
    await store.registerInstall({ id: "other-q4f32_1", kind: "model", installedAt: 5, objectHashes: [h["other-q4-weights"], h["tokenizer.json"]] });
    const file = (name) => ({ path: name, sha256: h[name] });
    const catalog = { document: { sequence: 13, models: [{ variants: [{
      id: "q4",
      files: ["params_shard_0.bin", "params_shard_1.bin", "tensor-cache.json", "mlc-chat-config.json", "tokenizer.json"].map(file),
      packs: [
        { id: "q4-core", kind: "core", required: true, files: [file("core.drowse")] },
        { id: "q4-rlens", kind: "jlens", required: false, files: ["rlens-a", "rlens-b", "rlens-partial"].map(file) },
      ],
    }] }] } };
    const snapshot = async () => ({
      installs: Object.fromEntries((await store.listInstalls()).map((install) => [install.id, [...install.objectHashes].sort()])),
      present: Object.fromEntries(await Promise.all(Object.entries(h).map(async ([name, sha256]) =>
        [name, (await store.inspectObject(sha256)) !== null]))),
    });
    const before = await snapshot();
    const hold = (name, mode) => {
      let release;
      let held;
      const acquired = new Promise((resolve) => { held = resolve; });
      const done = navigator.locks.request(name, { mode }, () => { held(); return new Promise((resolve) => { release = resolve; }); });
      return acquired.then(() => async () => { release(); await done; });
    };
    let releaseLock = await hold(GPU_RUNTIME_LOCK, "exclusive");
    const withModelLoaded = await withIdleHostedDestructiveLock(() => reclaimRetiredContent(store, catalog));
    await releaseLock();
    releaseLock = await hold(HOSTED_DESTRUCTIVE_LOCK, "shared");
    const duringDownload = await withIdleHostedDestructiveLock(() => reclaimRetiredContent(store, catalog));
    await releaseLock();
    const untouched = await snapshot();
    let result;
    const idle = await withIdleHostedDestructiveLock(async () => {
      result = await reclaimRetiredContent(store, catalog);
    });
    const after = await snapshot();
    const again = await reclaimRetiredContent(store, catalog);
    return { h, q4Current, before, untouched, withModelLoaded, duringDownload, idle, result, after, again };
  });
  assert.equal(reclaimed.withModelLoaded, false);
  assert.equal(reclaimed.duringDownload, false);
  assert.deepEqual(reclaimed.untouched, reclaimed.before);
  assert.equal(reclaimed.idle, true);
  assert.deepEqual(reclaimed.result.narrowed, ["q4", "q4-rlens"]);
  assert.deepEqual(reclaimed.result.removed, ["gemma3-270m-instruct-q0f32"]);
  assert.deepEqual(reclaimed.result.skipped, []);
  assert.deepEqual(reclaimed.after.installs, {
    q4: [...reclaimed.q4Current].sort(),
    "q4-rlens": [reclaimed.h["rlens-a"], reclaimed.h["rlens-b"]].sort(),
    "q4-units": [reclaimed.h["units-a"]],
    "other-q4f32_1": [reclaimed.h["other-q4-weights"], reclaimed.h["tokenizer.json"]].sort(),
  });
  const gone = ["model.wasm", "vocab.json", "drowse-build.json", "q0f32-params_shard_0.bin", "q0f32-core.drowse", "rlens-retired", "q0f32-partial"];
  for (const [name, present] of Object.entries(reclaimed.after.present)) {
    assert.equal(present, !gone.includes(name), `${name} should ${gone.includes(name) ? "be reclaimed" : "stay"}`);
  }
  assert.deepEqual(reclaimed.result.collected.sort(), gone.map((name) => reclaimed.h[name]).sort());
  assert.deepEqual(reclaimed.again, { narrowed: [], removed: [], skipped: [], collected: [] });
  await reclaimContext.close();
  console.log("catalog reconciliation reclaims retired MLC objects and keeps what the catalog lists");
} finally {
  await browser?.close();
  await server.close();
}
