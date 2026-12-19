import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { createServer } from "vite";
import { dashboardSource } from "./drowse-package.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
// Shared dashboard modules sit in the drowse package, outside this root; the page imports them by file path.
const dashboard = `/@fs${dashboardSource}`;
const server = await createServer({
  root, configFile: false, appType: "custom", logLevel: "error",
  optimizeDeps: { noDiscovery: true },
  server: { host: "127.0.0.1", port: 0, watch: null },
  plugins: [{ name: "legacy-storage-fixture", configureServer(server) {
    server.middlewares.use((req, res, next) => {
      if (req.url !== "/") return next();
      res.setHeader("Content-Type", "text/html");
      res.end("<!doctype html><title>Storage regression</title>");
    });
  } }],
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext();
  const page = await context.newPage();
  await page.goto(server.resolvedUrls.local[0]);
  const initial = await page.evaluate(async (dashboard) => {
    const { BrowserSessionStateStore } = await import(`${dashboard}/lib/sessionPersistence.ts`);
    const { clearOwnedRuntimeStorage } = await import("/src/hosted/runtime/legacyRuntimeStorage.ts");
    const { drowseStorageRoot } = await import(`${dashboard}/lib/brandMigration.ts`);
    async function seed(name, value) {
      const database = await new Promise((resolve, reject) => {
        const request = indexedDB.open(name, 2);
        request.onupgradeneeded = () => request.result.createObjectStore("sessions", { keyPath: "modelVariantId" });
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      await new Promise((resolve, reject) => {
        const transaction = database.transaction("sessions", "readwrite");
        transaction.objectStore("sessions").put({ modelVariantId: "private-fixture", text: value });
        transaction.oncomplete = resolve;
        transaction.onerror = () => reject(transaction.error);
      });
      database.close();
    }
    await seed("polythetic-hosted-sessions", "private legacy conversation");
    await seed("saklas-hosted-sessions", "second legacy conversation");
    await seed("unrelated-app", "preserve me");
    const root = await navigator.storage.getDirectory();
    for (const name of ["polythetic", "saklas", "unrelated"]) {
      const directory = await root.getDirectoryHandle(name, { create: true });
      const file = await directory.getFileHandle("private.txt", { create: true });
      const writer = await file.createWritable();
      await writer.write(name);
      await writer.close();
    }
    // On browsers without directory move, the app can still own a legacy handle.
    const active = await drowseStorageRoot(root);
    const store = new BrowserSessionStateStore();
    await store.initialize();
    const restored = await store.read("private-fixture");
    await store.clear();
    await clearOwnedRuntimeStorage();
    const writable = await active.getFileHandle("after-clear.txt", { create: true });
    const writer = await writable.createWritable();
    await writer.write("still usable");
    await writer.close();
    await active.removeEntry("after-clear.txt");
    store.close();
    return restored;
  }, dashboard);
  assert.equal(initial.text, "private legacy conversation");
  await page.reload();
  const final = await page.evaluate(async (dashboard) => {
    const { BrowserSessionStateStore } = await import(`${dashboard}/lib/sessionPersistence.ts`);
    const store = new BrowserSessionStateStore();
    await store.initialize();
    const restored = await store.read("private-fixture");
    store.close();
    const databases = (await indexedDB.databases()).map(row => row.name);
    const root = await navigator.storage.getDirectory();
    const files = {};
    for (const name of ["polythetic", "saklas", "unrelated"]) {
      try {
        const directory = await root.getDirectoryHandle(name);
        files[name] = [];
        for await (const entry of directory.values()) files[name].push(entry.name);
      } catch (error) {
        if (error.name !== "NotFoundError") throw error;
        files[name] = [];
      }
    }
    return { restored, databases, files };
  }, dashboard);
  assert.equal(final.restored, undefined);
  assert.ok(!final.databases.includes("polythetic-hosted-sessions"));
  assert.ok(!final.databases.includes("saklas-hosted-sessions"));
  assert.ok(final.databases.includes("unrelated-app"));
  assert.deepEqual(final.files.polythetic, []);
  assert.deepEqual(final.files.saklas, []);
  assert.deepEqual(final.files.unrelated, ["private.txt"]);

  // drowse 6.2.1's unit names: a saved chat and a loom session from before it name units the old
  // way; each store's upgrade renames them once in the snapshot and the tree, and nothing else.
  const units = await (await browser.newContext()).newPage();
  await units.goto(server.resolvedUrls.local[0]);
  const upgraded = await units.evaluate(async (dashboard) => {
    async function seed(name, version, store, keyPath, record) {
      const database = await new Promise((resolve, reject) => {
        const request = indexedDB.open(name, version);
        request.onupgradeneeded = () => request.result.createObjectStore(store, { keyPath });
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      await new Promise((resolve, reject) => {
        const transaction = database.transaction(store, "readwrite");
        transaction.objectStore(store).put(record);
        transaction.oncomplete = resolve;
        transaction.onerror = () => reject(transaction.error);
      });
      database.close();
    }
    await seed("drowse-saved-conversations", 1, "conversations", "id", {
      id: "unit-chat", name: "about neuron/L1n2",
      snapshot: { steerRack: [{ name: "neuron/L8n344", mode: "unit", ablate: false, alpha: 0.3 }], readOnlyRecipe: null },
    });
    await seed("drowse-hosted-sessions", 2, "sessions", "modelVariantId", {
      modelVariantId: "unit-model", settings: { system_prompt: "neuron/L1n2" },
      tree: { nodes: [{ steering: "0.3 neuron/L8n344 + !head/L2h1" }] },
    });
    const { BrowserSavedConversationStore } = await import(`${dashboard}/lib/conversationLibrary.ts`);
    const { BrowserSessionStateStore } = await import(`${dashboard}/lib/sessionPersistence.ts`);
    const chats = new BrowserSavedConversationStore();
    const sessions = new BrowserSessionStateStore();
    await chats.initialize();
    await sessions.initialize();
    const result = { chat: await chats.read("unit-chat"), session: await sessions.read("unit-model") };
    chats.close?.();
    sessions.close();
    return result;
  }, dashboard);
  assert.equal(upgraded.chat.name, "about neuron/L1n2");
  assert.deepEqual(upgraded.chat.snapshot.steerRack, [{ name: "L8/mlp344", mode: "unit", ablate: false, alpha: 0.3 }]);
  assert.equal(upgraded.session.settings.system_prompt, "neuron/L1n2");
  assert.deepEqual(upgraded.session.tree, { nodes: [{ steering: "0.3 L8/mlp344 + !L2/Q1" }] });

  // The one-time cleanup in a fresh profile that holds the retired engine's storage and the signed
  // catalog's database beside the app's.
  const retirement = await (await browser.newContext()).newPage();
  await retirement.goto(server.resolvedUrls.local[0]);
  const retired = await retirement.evaluate(async () => {
    const { retireOldRuntimeStorageOnce, RETIRED_RUNTIME_STORAGE_KEY, LEGACY_WEBLLM_OPFS_DIRECTORY } =
      await import("/src/hosted/runtime/legacyRuntimeStorage.ts");
    async function seedDatabase(name) {
      const database = await new Promise((resolve, reject) => {
        const request = indexedDB.open(name, 1);
        request.onupgradeneeded = () => request.result.createObjectStore("rows");
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      database.close();
    }
    async function writeFile(directory, name, text) {
      const writer = await (await directory.getFileHandle(name, { create: true })).createWritable();
      await writer.write(text);
      await writer.close();
    }
    for (const name of ["webllm/model", "webllm/wasm", "tvmjs", "drowse-hosted-on-demand-wasm-v1", "unrelated-cache"]) {
      await (await caches.open(name)).put(`/${encodeURIComponent(name)}`, new Response(name));
    }
    for (const name of ["webllm/model", "tvmjs", "drowse-hosted-catalog", "drowse-hosted-runtime", "drowse-hosted-sessions", "unrelated-app"]) {
      await seedDatabase(name);
    }
    const root = await navigator.storage.getDirectory();
    const tvm = await (await (await root.getDirectoryHandle(LEGACY_WEBLLM_OPFS_DIRECTORY, { create: true }))
      .getDirectoryHandle("webllm", { create: true })).getDirectoryHandle("model", { create: true });
    await writeFile(tvm, "params_shard_0.bin", "retired copy");
    const objects = await (await root.getDirectoryHandle("drowse", { create: true })).getDirectoryHandle("objects", { create: true });
    await writeFile(objects, "ab".repeat(32), "verified shard");
    localStorage.setItem("drowse.saved-data-test", "keep");

    // A connection that does not yield (as another tab holding the database would) blocks the
    // deletion: the call fails, the marker stays unset, and the next attempt finishes the job.
    const holder = await new Promise((resolve, reject) => {
      const request = indexedDB.open("webllm/model", 1);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const blocked = await retireOldRuntimeStorageOnce().then(() => "resolved", (error) => error.message);
    const markerAfterBlock = localStorage.getItem(RETIRED_RUNTIME_STORAGE_KEY);
    holder.close();
    const first = await retireOldRuntimeStorageOnce();
    const second = await retireOldRuntimeStorageOnce();
    const rootNames = [];
    for await (const name of root.keys()) rootNames.push(name);
    return {
      blocked, markerAfterBlock, first, second,
      marker: localStorage.getItem(RETIRED_RUNTIME_STORAGE_KEY),
      saved: localStorage.getItem("drowse.saved-data-test"),
      caches: (await caches.keys()).sort(),
      databases: (await indexedDB.databases()).map((row) => row.name).sort(),
      rootNames: rootNames.sort(),
      verified: await (await objects.getFileHandle("ab".repeat(32))).getFile().then((file) => file.text()),
    };
  });
  assert.match(retired.blocked, /blocking deletion of legacy database webllm\/model/u);
  assert.equal(retired.markerAfterBlock, null);
  assert.equal(retired.first, true);
  assert.equal(retired.second, false);
  assert.match(retired.marker, /^\d{4}-\d{2}-\d{2}T/u);
  assert.equal(retired.saved, "keep");
  assert.deepEqual(retired.caches, ["drowse-hosted-on-demand-wasm-v1", "unrelated-cache"]);
  assert.deepEqual(retired.databases, ["drowse-hosted-runtime", "drowse-hosted-sessions", "unrelated-app"]);
  assert.deepEqual(retired.rootNames, ["drowse"]);
  assert.equal(retired.verified, "verified shard");
  console.log("legacy conversation clear/reload, OPFS reuse and the one-time retired-runtime cleanup passed in Chromium");
} finally {
  await browser?.close();
  await server.close();
}
