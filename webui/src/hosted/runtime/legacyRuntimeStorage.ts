import { LEGACY_PRODUCT_SLUGS, legacyDatabaseNames } from "@stdlogits/drowse/webui/lib/brandMigration";

const PRODUCT_CACHE_SCOPES = ["drowse", ...LEGACY_PRODUCT_SLUGS].map((slug) => `${slug}-hosted`);

export const LEGACY_PRODUCT_INDEXED_DB_NAMES = Object.freeze([
  "runtime", "sessions", "catalog", "artifacts", "authoring", "activation-spool",
].flatMap((suffix) => legacyDatabaseNames(`drowse-hosted-${suffix}`)));

// Exact scopes the retired WebLLM engine (the @drowse/web-llm fork and its pinned TVM runtime)
// stored model files and compiled libraries in. No build reads them since the melatonin engine;
// clearing runtime storage still removes what earlier builds left on the device.
export const LEGACY_WEBLLM_CACHE_STORAGE_NAMES = Object.freeze([
  "webllm/model",
  "webllm/config",
  "webllm/wasm",
  "tvmjs",
  "tvmjs-cos-hash-meta",
] as const);

export const LEGACY_WEBLLM_INDEXED_DB_NAMES = Object.freeze([
  "webllm/model",
  "webllm/config",
  "webllm/wasm",
  "tvmjs",
] as const);

/** The OPFS root directory of TVM's ArtifactOPFSCache, in the same fork. */
export const LEGACY_WEBLLM_OPFS_DIRECTORY = "tvmjs-opfs-store";

/** The database the signed remote catalog was kept in (its bytes, signature and sequence floor).
 *  The catalog now ships inside the app, so no build reads it. */
export const RETIRED_CATALOG_INDEXED_DB_NAME = "drowse-hosted-catalog";

/** Set once the retired runtime's storage is gone; a `drowse.` key, so clearing local data
 *  resets it. */
export const RETIRED_RUNTIME_STORAGE_KEY = "drowse.retired-runtime-storage.v1";

interface RuntimeStorageCleanupDependencies {
  cacheStorage?: Pick<CacheStorage, "keys" | "delete"> | null;
  indexedDb?: Pick<IDBFactory, "deleteDatabase"> | null;
  storage?: Pick<StorageManager, "getDirectory"> | null;
}

export async function clearOwnedRuntimeStorage(
  dependencies: RuntimeStorageCleanupDependencies = {},
): Promise<void> {
  const { cacheStorage, indexedDb, storage } = resolveDependencies(dependencies);

  if (cacheStorage !== null) {
    const legacyNames = new Set<string>(LEGACY_WEBLLM_CACHE_STORAGE_NAMES);
    for (const name of await cacheStorage.keys()) {
      if (
        PRODUCT_CACHE_SCOPES.some((scope) => name === scope || name.startsWith(`${scope}-`)) ||
        legacyNames.has(name)
      ) {
        await cacheStorage.delete(name);
      }
    }
  }

  if (indexedDb !== null) {
    for (const name of [
      ...LEGACY_WEBLLM_INDEXED_DB_NAMES,
      RETIRED_CATALOG_INDEXED_DB_NAME,
      ...LEGACY_PRODUCT_INDEXED_DB_NAMES,
    ]) {
      await deleteIndexedDatabase(indexedDb, name);
    }
  }
  if (storage !== null) {
    const root = await storage.getDirectory();
    for (const slug of LEGACY_PRODUCT_SLUGS) {
      let directory: FileSystemDirectoryHandle;
      try {
        directory = await root.getDirectoryHandle(slug);
      } catch (error) {
        if (error instanceof DOMException && error.name === "NotFoundError") continue;
        throw error;
      }
      await clearDirectoryFiles(directory);
    }
    await removeRootEntry(root, LEGACY_WEBLLM_OPFS_DIRECTORY);
  }
}

interface RuntimeStorageRetirementDependencies extends RuntimeStorageCleanupDependencies {
  /** Where completion is recorded (localStorage by default; null when it is unavailable). */
  marker?: Pick<Storage, "getItem" | "setItem"> | null;
}

/**
 * Deletes what the retired MLC/WebLLM runtime could have stored under its own names: the exact
 * WebLLM and TVM Cache Storage scopes and IndexedDB databases, TVM's OPFS store, and the database
 * its signed catalog was accepted into. Nothing else is touched: the content store's verified
 * model files (melatonin reads the q4 shards from them), the app's own caches and databases, and
 * chats, sessions, fitted artifacts and settings stay.
 *
 * The drowse.ai builds handed WebLLM a read-only view of those verified files, so its names are
 * usually absent and the call costs a few lookups. It runs once per browser profile: a marker in
 * localStorage records success, and any failure (a database another tab still holds open
 * included) leaves the marker unset, so the next model load retries. Returns whether it ran.
 */
export async function retireOldRuntimeStorageOnce(
  dependencies: RuntimeStorageRetirementDependencies = {},
): Promise<boolean> {
  const { cacheStorage, indexedDb, storage } = resolveDependencies(dependencies);
  if (cacheStorage === null && indexedDb === null && storage === null) return false;
  let marker = dependencies.marker === undefined ? browserLocalStorage() : dependencies.marker;
  try {
    if (marker !== null && marker.getItem(RETIRED_RUNTIME_STORAGE_KEY) !== null) return false;
  } catch {
    // Unreadable storage cannot hold the marker; the deletions below are idempotent and cheap.
    marker = null;
  }

  if (cacheStorage !== null) {
    const retired = new Set<string>(LEGACY_WEBLLM_CACHE_STORAGE_NAMES);
    for (const name of await cacheStorage.keys()) {
      if (retired.has(name)) await cacheStorage.delete(name);
    }
  }
  if (indexedDb !== null) {
    for (const name of [...LEGACY_WEBLLM_INDEXED_DB_NAMES, RETIRED_CATALOG_INDEXED_DB_NAME]) {
      await deleteIndexedDatabase(indexedDb, name);
    }
  }
  if (storage !== null) {
    await removeRootEntry(await storage.getDirectory(), LEGACY_WEBLLM_OPFS_DIRECTORY);
  }
  try {
    marker?.setItem(RETIRED_RUNTIME_STORAGE_KEY, new Date().toISOString());
  } catch {
    // The storage is gone either way; without the marker the next load repeats the lookups.
  }
  return true;
}

function resolveDependencies(dependencies: RuntimeStorageCleanupDependencies): {
  cacheStorage: Pick<CacheStorage, "keys" | "delete"> | null;
  indexedDb: Pick<IDBFactory, "deleteDatabase"> | null;
  storage: Pick<StorageManager, "getDirectory"> | null;
} {
  return {
    cacheStorage: dependencies.cacheStorage === undefined
      ? typeof caches === "undefined" ? null : caches
      : dependencies.cacheStorage,
    indexedDb: dependencies.indexedDb === undefined
      ? typeof indexedDB === "undefined" ? null : indexedDB
      : dependencies.indexedDb,
    storage: dependencies.storage === undefined
      ? typeof navigator === "undefined" || typeof navigator.storage?.getDirectory !== "function" ? null : navigator.storage
      : dependencies.storage,
  };
}

function browserLocalStorage(): Storage | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

async function removeRootEntry(root: FileSystemDirectoryHandle, name: string): Promise<void> {
  try {
    await root.removeEntry(name, { recursive: true });
  } catch (error) {
    if (error instanceof DOMException && error.name === "NotFoundError") return;
    throw error;
  }
}

async function clearDirectoryFiles(directory: FileSystemDirectoryHandle): Promise<void> {
  // Older OPFS implementations reuse legacy roots; keep their open directory handles valid.
  const iterable = directory as FileSystemDirectoryHandle & { values(): AsyncIterable<FileSystemHandle> };
  for await (const entry of iterable.values()) {
    if (entry.kind === "directory") await clearDirectoryFiles(entry as FileSystemDirectoryHandle);
    else await directory.removeEntry(entry.name);
  }
}

function deleteIndexedDatabase(
  factory: Pick<IDBFactory, "deleteDatabase">,
  name: string,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const request = factory.deleteDatabase(name);
    let settled = false;
    const rejectOnce = (error: Error): void => {
      if (settled) return;
      settled = true;
      reject(error);
    };
    request.onsuccess = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    request.onerror = () => rejectOnce(
      request.error ?? new Error(`IndexedDB deletion failed for ${name}`),
    );
    request.onblocked = () => rejectOnce(
      new Error(`Another Drowse tab is blocking deletion of legacy database ${name}`),
    );
  });
}
