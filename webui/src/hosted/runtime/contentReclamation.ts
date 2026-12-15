import type { VerifiedCatalog } from "@stdlogits/drowse/webui/lib/runtime/contracts";
import type { ContentAddressedStore } from "./contentStore";
import { validPartialOwnersForCatalog } from "./downloader";

/** A model variant in MLC's unquantized q0f32 format. Melatonin serves those models as `-f16`
 *  variants instead, so no catalog after the switch lists a q0f32 id again. */
const RETIRED_MODEL_VARIANT = /-q0f32$/u;

export interface ContentReclamation {
  /** Installs kept with only the objects the catalog still lists for them. */
  narrowed: string[];
  /** Retired q0f32 model installs, and listed installs holding none of their id's objects. */
  removed: string[];
  /** Installs left as they were because the store refused the change (a missing object). */
  skipped: string[];
  /** The objects the garbage collection then deleted. */
  collected: string[];
}

/**
 * Keeps the content store to what the accepted catalog owns, through its own install records and
 * garbage collection. An install whose id the catalog lists keeps exactly the objects the catalog
 * lists for that id (a model install: the variant's files and its required core pack's; a pack
 * install: the pack's files), and is removed if that leaves none. An install whose id the catalog
 * does not list stands as it is, so a catalog that omits a variant or pack, even by mistake, costs
 * nobody a download; the one exception is a model install of a retired q0f32 variant (an id
 * ending in `-q0f32`), which is removed with its core pack. The collection then deletes every
 * object no install references, unless a live download reserves it or holds its object lock, and
 * drops partial downloads the catalog no longer owns.
 *
 * On the switch to melatonin this frees the q0f32 variants (their MLC weights and core packs) and
 * each q4 variant's TVM library and MLC-only configuration files, while the q4 weights,
 * tensor-cache.json and tokenizer, which the new catalog lists with the same digests, stay and
 * leave the install current. An object another install still references stays, through its
 * reference count.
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
    if (closure === undefined && !(install.kind === "model" && RETIRED_MODEL_VARIANT.test(install.id))) {
      continue;
    }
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
