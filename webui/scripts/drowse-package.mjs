// Where the drowse package (`@stdlogits/drowse`, the whole drowse repository at the pinned commit)
// is installed, for code that reads its files rather than importing them: configs, tests, release
// tools. Imports use the package's exports instead (`@stdlogits/drowse/webui/lib/theme`).
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, resolve, sep } from "node:path";

const manifestPath = createRequire(import.meta.url).resolve("@stdlogits/drowse/package.json");

/** The installed package's root directory. */
export const drowseRoot = dirname(manifestPath);

/** A path inside the drowse repository, e.g. `drowsePath("drowse/data/baseline_prompts.json")`. */
export const drowsePath = (...segments) => resolve(drowseRoot, ...segments);

/** The shared dashboard source, which `@stdlogits/drowse/webui/*` names. */
export const dashboardSource = drowsePath("webui", "src");

/** drowse's one version: package.json mirrors pyproject's `[project] version`. */
export const drowseVersion = JSON.parse(readFileSync(manifestPath, "utf8")).version;

/** Resolves a package specifier, e.g. `@stdlogits/drowse/webui/svelte.config`, to its file. */
export const resolveDrowse = (specifier) => createRequire(import.meta.url).resolve(specifier);

// Vite's module ids are POSIX paths.
const sourceId = dashboardSource.split(sep).join("/");
const sourcePrefix = `${sourceId}/`;
const versionQuery = /([?&])v=[\w.-]+(&|$)/;

/** Vite serves files under node_modules with its dependency version query (`?v=<hash>`); this plugin
 *  serves the dashboard source without it, as a source file of this repository. A page or test that
 *  imports a shared module by its `/@fs` path then gets the instance the app uses, not a second copy. */
export function dashboardSourcePlugin() {
  return {
    name: "drowse-dashboard-source",
    enforce: "pre",
    async resolveId(id, importer, options) {
      if (!id.startsWith("@stdlogits/drowse/") && !id.startsWith(`/@fs${sourceId}`) && !importer?.startsWith(sourcePrefix)) return;
      const resolved = await this.resolve(id, importer, { ...options, skipSelf: true });
      if (!resolved || resolved.external || !resolved.id.startsWith(sourcePrefix)) return resolved;
      return { ...resolved, id: resolved.id.replace(versionQuery, (_, lead, tail) => (tail ? lead : "")) };
    },
  };
}
