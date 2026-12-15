import catalogDocument from "../../../../browser-runtime/catalog.json";
import { parseCatalog } from "../../lib/runtime/catalog";
import { CATALOG_RUNTIME_LOCK } from "./runtimeLock";

/** The models this deploy offers: `browser-runtime/catalog.json`, which ships inside the app. The
 *  deploy is its trust root, as it is for the code; each file it lists is checked against its
 *  digest before use. check-runtime-lock.mjs parses the committed file the same way, so a build
 *  never carries a catalog this parse would refuse. */
export const BUNDLED_CATALOG = parseCatalog(catalogDocument, CATALOG_RUNTIME_LOCK);
