import assert from "node:assert/strict";
import test from "node:test";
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

try {
  const {
    LEGACY_WEBLLM_CACHE_STORAGE_NAMES,
    LEGACY_WEBLLM_INDEXED_DB_NAMES,
    LEGACY_PRODUCT_INDEXED_DB_NAMES,
    LEGACY_WEBLLM_OPFS_DIRECTORY,
    RETIRED_CATALOG_INDEXED_DB_NAME,
    RETIRED_RUNTIME_STORAGE_KEY,
    clearOwnedRuntimeStorage,
    retireOldRuntimeStorageOnce,
  } = await server.ssrLoadModule("/src/hosted/runtime/legacyRuntimeStorage.ts");

  function opfsDirectory(entries = []) {
    const children = new Map(entries);
    const removed = [];
    return {
      kind: "directory", children, removed,
      async *values() { for (const [name, child] of children) yield { ...child, name }; },
      async getDirectoryHandle(name) {
        if (children.has(name)) return children.get(name);
        throw new DOMException("missing", "NotFoundError");
      },
      async removeEntry(name, options) {
        if (!children.has(name)) throw new DOMException("missing", "NotFoundError");
        removed.push({ name, recursive: options?.recursive === true });
        children.delete(name);
      },
    };
  }

  function memoryStorage(initial = {}) {
    const values = new Map(Object.entries(initial));
    return {
      values,
      getItem: (key) => values.get(key) ?? null,
      setItem: (key, value) => values.set(key, String(value)),
    };
  }

  function indexedDbStub(outcome = () => "success") {
    const deleted = [];
    return {
      deleted,
      deleteDatabase(name) {
        deleted.push(name);
        const request = {};
        queueMicrotask(() => request[`on${outcome(name)}`]?.());
        return request;
      },
    };
  }

  // A browser that ran the old build and the current one: the retired engine's names beside the
  // app's own caches, databases and OPFS tree (verified model files, chats, fitted artifacts).
  function populatedProfile() {
    const cacheNames = [
      ...LEGACY_WEBLLM_CACHE_STORAGE_NAMES,
      "webllm/model-other",
      "tvmjs-other",
      "drowse-hosted-precache-v2-https://drowse.ai/",
      "drowse-hosted-on-demand-wasm-v1",
      "drowse-hosted-sae-descriptions-v1",
      "unrelated-app-cache",
    ];
    const deletedCaches = [];
    const cacheStorage = {
      async keys() { return [...cacheNames]; },
      async delete(name) {
        deletedCaches.push(name);
        cacheNames.splice(cacheNames.indexOf(name), 1);
        return true;
      },
    };
    const file = { kind: "file" };
    const objects = opfsDirectory([["0f".repeat(32), file], ["ab".repeat(32), file]]);
    const artifacts = opfsDirectory([["stages", opfsDirectory([["manifold-1", file]])]]);
    const drowse = opfsDirectory([["objects", objects], ["artifacts", artifacts], ["fitting", opfsDirectory()]]);
    const tvm = opfsDirectory([["webllm", opfsDirectory([["model", opfsDirectory([["params_shard_0.bin", file]])]])]]);
    const root = opfsDirectory([["drowse", drowse], [LEGACY_WEBLLM_OPFS_DIRECTORY, tvm], ["unrelated", opfsDirectory([["private.txt", file]])]]);
    return {
      cacheNames, deletedCaches, cacheStorage, root, drowse, objects, artifacts,
      storage: { async getDirectory() { return root; } },
    };
  }

  test("the one-time cleanup deletes only the retired WebLLM names and catalog database and keeps the app's storage", async () => {
    const profile = populatedProfile();
    const indexedDb = indexedDbStub();
    const marker = memoryStorage({ "drowse.saved-data": "chats" });
    assert.equal(await retireOldRuntimeStorageOnce({
      cacheStorage: profile.cacheStorage, indexedDb, storage: profile.storage, marker,
    }), true);
    assert.deepEqual(profile.deletedCaches, [...LEGACY_WEBLLM_CACHE_STORAGE_NAMES]);
    assert.deepEqual(profile.cacheNames, [
      "webllm/model-other",
      "tvmjs-other",
      "drowse-hosted-precache-v2-https://drowse.ai/",
      "drowse-hosted-on-demand-wasm-v1",
      "drowse-hosted-sae-descriptions-v1",
      "unrelated-app-cache",
    ]);
    // WebLLM's databases and the signed catalog's; no other drowse-hosted-* (runtime, sessions,
    // artifacts, ...).
    assert.equal(RETIRED_CATALOG_INDEXED_DB_NAME, "drowse-hosted-catalog");
    assert.deepEqual(indexedDb.deleted, [...LEGACY_WEBLLM_INDEXED_DB_NAMES, RETIRED_CATALOG_INDEXED_DB_NAME]);
    assert.ok(indexedDb.deleted.every((name) => !LEGACY_PRODUCT_INDEXED_DB_NAMES.includes(name)));
    assert.ok(indexedDb.deleted.every((name) =>
      !name.startsWith("drowse-") || name === RETIRED_CATALOG_INDEXED_DB_NAME
    ));
    // TVM's OPFS store goes whole; the verified model objects, artifacts and other roots stay.
    assert.deepEqual(profile.root.removed, [{ name: LEGACY_WEBLLM_OPFS_DIRECTORY, recursive: true }]);
    assert.deepEqual([...profile.root.children.keys()], ["drowse", "unrelated"]);
    assert.deepEqual([...profile.drowse.children.keys()], ["objects", "artifacts", "fitting"]);
    assert.equal(profile.objects.children.size, 2);
    assert.equal(profile.objects.removed.length + profile.drowse.removed.length + profile.artifacts.removed.length, 0);
    assert.match(marker.values.get(RETIRED_RUNTIME_STORAGE_KEY), /^\d{4}-\d{2}-\d{2}T/u);
    assert.equal(marker.values.get("drowse.saved-data"), "chats");
  });

  test("the one-time cleanup does not run again once its marker is set", async () => {
    const profile = populatedProfile();
    const indexedDb = indexedDbStub();
    const marker = memoryStorage({ [RETIRED_RUNTIME_STORAGE_KEY]: "2026-12-15T00:00:00.000Z" });
    assert.equal(await retireOldRuntimeStorageOnce({
      cacheStorage: profile.cacheStorage, indexedDb, storage: profile.storage, marker,
    }), false);
    assert.deepEqual(profile.deletedCaches, []);
    assert.deepEqual(indexedDb.deleted, []);
    assert.deepEqual(profile.root.removed, []);
  });

  test("an empty profile is marked done after a few lookups", async () => {
    const deleted = [];
    const indexedDb = indexedDbStub();
    const marker = memoryStorage();
    const root = opfsDirectory([["drowse", opfsDirectory()]]);
    assert.equal(await retireOldRuntimeStorageOnce({
      cacheStorage: { async keys() { return ["drowse-hosted-precache-v2-x/"]; }, async delete(name) { deleted.push(name); return true; } },
      indexedDb,
      storage: { async getDirectory() { return root; } },
      marker,
    }), true);
    assert.deepEqual(deleted, []);
    assert.deepEqual(root.removed, []);
    assert.ok(marker.values.has(RETIRED_RUNTIME_STORAGE_KEY));
  });

  test("a blocked or failed deletion leaves the marker unset so the next load retries", async () => {
    const marker = memoryStorage();
    const profile = populatedProfile();
    await assert.rejects(
      retireOldRuntimeStorageOnce({
        cacheStorage: profile.cacheStorage,
        indexedDb: indexedDbStub((name) => name === "webllm/wasm" ? "blocked" : "success"),
        storage: profile.storage,
        marker,
      }),
      /blocking deletion of legacy database webllm\/wasm/u,
    );
    assert.equal(marker.values.has(RETIRED_RUNTIME_STORAGE_KEY), false);
    await assert.rejects(
      retireOldRuntimeStorageOnce({
        cacheStorage: { async keys() { throw new DOMException("denied", "SecurityError"); }, async delete() { return true; } },
        indexedDb: null, storage: null, marker,
      }),
      /denied/u,
    );
    assert.equal(marker.values.has(RETIRED_RUNTIME_STORAGE_KEY), false);
    const retry = indexedDbStub();
    assert.equal(await retireOldRuntimeStorageOnce({
      cacheStorage: profile.cacheStorage, indexedDb: retry, storage: profile.storage, marker,
    }), true);
    assert.deepEqual(retry.deleted, [...LEGACY_WEBLLM_INDEXED_DB_NAMES, RETIRED_CATALOG_INDEXED_DB_NAME]);
    assert.ok(marker.values.has(RETIRED_RUNTIME_STORAGE_KEY));
  });

  test("unreadable marker storage still cleans up, and no storage APIs means nothing to do", async () => {
    const profile = populatedProfile();
    const throwing = {
      getItem() { throw new DOMException("denied", "SecurityError"); },
      setItem() { throw new DOMException("denied", "SecurityError"); },
    };
    assert.equal(await retireOldRuntimeStorageOnce({
      cacheStorage: profile.cacheStorage, indexedDb: null, storage: profile.storage, marker: throwing,
    }), true);
    assert.deepEqual(profile.deletedCaches, [...LEGACY_WEBLLM_CACHE_STORAGE_NAMES]);
    const marker = memoryStorage();
    assert.equal(await retireOldRuntimeStorageOnce({ cacheStorage: null, indexedDb: null, storage: null, marker }), false);
    assert.equal(marker.values.size, 0);
  });

  test("clear-all removes only Drowse and exact pinned WebLLM CacheStorage names", async () => {
    const deleted = [];
    await clearOwnedRuntimeStorage({
      cacheStorage: {
        async keys() {
          return [
            "drowse-hosted",
            "drowse-hosted-shell-v1",
            "saklas-hosted",
            "polythetic-hosted-shell-v1",
            "saklas-hostedother",
            ...LEGACY_WEBLLM_CACHE_STORAGE_NAMES,
            "webllm/model-other",
            "tvmjs-other",
            "unrelated-app-cache",
          ];
        },
        async delete(name) {
          deleted.push(name);
          return true;
        },
      },
      indexedDb: null,
    });
    assert.deepEqual(deleted, [
      "drowse-hosted",
      "drowse-hosted-shell-v1",
      "saklas-hosted",
      "polythetic-hosted-shell-v1",
      ...LEGACY_WEBLLM_CACHE_STORAGE_NAMES,
    ]);
  });

  test("clear-all deletes only exact owned legacy IndexedDB database names", async () => {
    const deleted = [];
    const indexedDb = {
      deleteDatabase(name) {
        deleted.push(name);
        const request = {};
        queueMicrotask(() => request.onsuccess?.());
        return request;
      },
    };
    await clearOwnedRuntimeStorage({ cacheStorage: null, indexedDb });
    assert.deepEqual(deleted, [
      ...LEGACY_WEBLLM_INDEXED_DB_NAMES,
      RETIRED_CATALOG_INDEXED_DB_NAME,
      ...LEGACY_PRODUCT_INDEXED_DB_NAMES,
    ]);
  });

  test("clear-all removes legacy product databases that can restore cleared conversations", async () => {
    const deleted = [];
    const indexedDb = {
      deleteDatabase(name) {
        deleted.push(name);
        const request = {};
        queueMicrotask(() => request.onsuccess?.());
        return request;
      },
    };
    await clearOwnedRuntimeStorage({ cacheStorage: null, indexedDb, storage: null });
    for (const slug of ["polythetic", "saklas"]) {
      for (const suffix of ["runtime", "sessions", "catalog", "artifacts", "authoring", "activation-spool"]) {
        assert.ok(deleted.includes(`${slug}-hosted-${suffix}`), `${slug}-hosted-${suffix} must not survive clear-all`);
      }
    }
    assert.ok(!deleted.includes("drowse-hosted-sessions"));
    assert.ok(!deleted.includes("unrelated-app"));
  });

  test("clear-all erases legacy OPFS files while keeping active fallback directory handles usable", async () => {
    function directory(entries = []) {
      const children = new Map(entries);
      return {
        kind: "directory", children,
        async *values() { for (const [name, child] of children) yield { ...child, name }; },
        async getDirectoryHandle(name) {
          if (children.has(name)) return children.get(name);
          throw new DOMException("missing", "NotFoundError");
        },
        async removeEntry(name) { children.delete(name); },
      };
    }
    const file = { kind: "file" };
    const fallback = directory([["chat.json", file]]);
    const old = directory([["sessions", fallback], ["model.bin", file]]);
    const unrelated = directory([["private.txt", file]]);
    const current = directory([["active.bin", file]]);
    const root = directory([["polythetic", old], ["saklas", directory([["chat.json", file]])], ["unrelated", unrelated], ["drowse", current]]);
    await clearOwnedRuntimeStorage({ cacheStorage: null, indexedDb: null, storage: { async getDirectory() { return root; } } });
    assert.equal(fallback.children.size, 0);
    assert.equal(old.children.size, 1);
    assert.equal(root.children.get("saklas").children.size, 0);
    assert.equal(await old.getDirectoryHandle("sessions"), fallback);
    assert.equal(unrelated.children.size, 1);
    assert.equal(current.children.size, 1);
  });

  test("clear-all removes TVM's OPFS store with the other retired WebLLM storage", async () => {
    const profile = populatedProfile();
    await clearOwnedRuntimeStorage({ cacheStorage: null, indexedDb: null, storage: profile.storage });
    assert.deepEqual(profile.root.removed, [{ name: LEGACY_WEBLLM_OPFS_DIRECTORY, recursive: true }]);
    assert.deepEqual([...profile.root.children.keys()], ["drowse", "unrelated"]);
    assert.equal(profile.objects.children.size, 2);
  });

  test("blocked legacy database cleanup fails instead of reporting clear-all success", async () => {
    const indexedDb = {
      deleteDatabase(name) {
        const request = {};
        queueMicrotask(() => request.onblocked?.());
        return request;
      },
    };
    await assert.rejects(
      clearOwnedRuntimeStorage({ cacheStorage: null, indexedDb }),
      /blocking deletion of legacy database webllm\/model/u,
    );
  });
} finally {
  await server.close();
}
