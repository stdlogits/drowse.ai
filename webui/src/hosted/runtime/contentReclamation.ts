import type { VerifiedCatalog } from "@stdlogits/drowse/webui/lib/runtime/contracts";
import type { ContentAddressedStore } from "./contentStore";
import { validPartialOwnersForCatalog } from "./downloader";

export interface ContentReclamation {
  /** Installs kept with only the objects the catalog still lists for them. */
  narrowed: string[];
  /** Installs the catalog no longer lists, or lists with none of their objects. */
  removed: string[];
  /** Installs left as they were because the store refused the change (a missing object). */
  skipped: string[];
  /** The objects the garbage collection then deleted. */
  collected: string[];
}

/**
 * Keeps the content store to what the accepted catalog owns, through its own install records and
 * garbage collection. Each install keeps exactly the objects the catalog lists for its id (a
 * model install: the variant's files and its required core pack's; a pack install: the pack's
 * files); an install the catalog no longer lists, or lists with none of its objects, is removed.
 * The collection then deletes every object no install references, unless a live download
 * reserves it or holds its object lock, and drops partial downloads the catalog no longer owns.
 *
 * A catalog that retires a runtime retires its files: the switch to melatonin drops the q0f32
 * variants (their MLC weights and core packs) and each q4 variant's TVM library and MLC-only
 * configuration files, while the q4 weights, tensor-cache.json and tokenizer, which the new
 * catalog lists with the same digests, stay and leave the install current. An object another
 * install still references stays, through its reference count.
 */
export async function reclaimRetiredContent(
  store: Pick<ContentAddressedStore, "listInstalls" | "registerInstall" | "removeInstall" | "collectGarbage">,
  catalog: VerifiedCatalog,
): Promise<ContentReclamation> {
  const owners = validPartialOwnersForCatalog(catalog);
  const closures = new Map<string, Set<string>>();
  for (const owner of owners) {
    const key = `${owner.kind}:${owner.id}`;
    const closure = closures.get(key) ?? new Set<string>();
    for (const hash of owner.objectHashes) closure.add(hash);
    closures.set(key, closure);
  }
  const result: ContentReclamation = { narrowed: [], removed: [], skipped: [], collected: [] };
  for (const install of await store.listInstalls()) {
    const closure = closures.get(`${install.kind}:${install.id}`);
    const held = [...new Set(install.objectHashes)];
    const kept = closure === undefined ? [] : held.filter((hash) => closure.has(hash));
    if (kept.length === held.length) continue;
    try {
      if (kept.length === 0) {
        await store.removeInstall(install.id, install.kind);
        result.removed.push(install.id);
      } else {
        await store.registerInstall({ ...install, objectHashes: kept });
        result.narrowed.push(install.id);
      }
    } catch {
      result.skipped.push(install.id);
    }
  }
  result.collected = await store.collectGarbage({ validPartialOwners: owners });
  return result;
}
