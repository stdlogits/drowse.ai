import { defineConfig, loadConfigFromFile, mergeConfig } from "vite";
import { dashboardSourcePlugin, resolveDrowse } from "./scripts/drowse-package.mjs";

// Ad-hoc Vite servers in scripts/ (createServer without a configFile) resolve
// this file, so shared modules load with the dashboard's own plugins and runtime
// seams. Builds go to an ignored local directory, never into the package.
// The dashboard config is TypeScript inside node_modules, which Vite's config
// bundler would leave to Node, so it is loaded the way Vite loads a config file.
export default defineConfig(async (env) => {
  const dashboard = await loadConfigFromFile(env, resolveDrowse("@stdlogits/drowse/webui/vite.config"));
  if (!dashboard) throw new Error("drowse's dashboard Vite config did not load");
  // The dashboard is compiled from source, never prebundled as a dependency, and neither are its
  // runtime seams, which alias into it.
  const seams = Object.keys(dashboard.config.resolve?.alias ?? {});
  return mergeConfig(dashboard.config, {
    plugins: [dashboardSourcePlugin()],
    optimizeDeps: { exclude: ["@stdlogits/drowse", ...seams] },
    build: { outDir: "dist-local", emptyOutDir: true },
  });
});
