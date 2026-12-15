# AGENTS.md

## What this is

The source of [drowse.ai](https://drowse.ai), the browser edition of drowse: the
drowse dashboard running inference, steering, probes, SAE features, and the
J-lens on the device through WebGPU, plus the landing and content pages and the
`/api/contact` Worker. (The Neuron Lens explorer that lived at `/neuron-lens` is now its own site,
`stdlogits/neuron-lens.com`; `_redirects` sends `/neuron-lens*` and `/neurons*` there with their
query strings, so keep those lines.)

It is built on [stdlogits/drowse](https://github.com/stdlogits/drowse), taken
as the npm package `@stdlogits/drowse` the way Ledger is taken: `webui/package.json`
pins a codeload tarball of one drowse commit, and npm installs the whole repository
at the root's `node_modules/@stdlogits/drowse`. There is no submodule. That
repository owns the Python engine, the CLI and server, and the dashboard source
both editions share (its `webui/src`, exported as `@stdlogits/drowse/webui/*`).
Its `AGENTS.md` and `ARCHITECTURE.md` (in the installed package, or on GitHub at
the pinned commit) describe the engine; read them before touching anything that
crosses the runtime seam.

## Layout

- `@stdlogits/drowse` — the drowse package, pinned in `webui/package.json` as
  `https://codeload.github.com/stdlogits/drowse/tar.gz/<ref>`: a release tag
  (`refs/tags/vX.Y.Z`), or a commit on drowse's `main` until a release tags it.
  Never edit it in `node_modules`; see "Changing shared code" below.
- `package.json` — npm workspace root. `npm ci` installs everything here, the
  drowse package among them, so its shared sources resolve the same
  `node_modules` (it installs no dependencies of its own). Scripts live in
  `webui/package.json`; run them from `webui/` (or `npm run <script> -w webui`).
- `webui/` — the hosted shell and everything site-only:
  - `hosted/` — Vite root (`index.html`, `main.ts`, shell controller).
  - `src/hosted/` — site UI, browser runtime client, artifact store, fitting
    workers. `src/drawers/LocalRuntimeDrawer.svelte` and the `src/lib/runtime/`
    files here are the browser halves of dashboard seams.
  - `vite.hosted.config.ts` — the build. Its `@runtime-*` aliases pick the
    browser implementations of the seams the shared app imports.
  - `vite.config.ts` — what ad-hoc Vite servers in `scripts/` load when they pass
    no config: the dashboard's own config from the package, loaded with Vite's
    `loadConfigFromFile` (Vite's config bundler would hand TypeScript inside
    `node_modules` to Node, which strips no types there).
  - `scripts/drowse-package.mjs` — where the package is installed (`drowseRoot`,
    `drowsePath`, `dashboardSource`), its version, and the Vite plugin that serves
    its source as source.
  - `scripts/` — unit tests, release and catalog tooling.
  - `e2e/` — Playwright specs against the hosted dev and preview servers.
  - `contact-worker/` — separate Cloudflare Worker with its own package.
- `browser-runtime/` — runtime and distribution locks, the f16 artifact
  converter, the q4 oracle (`mlc_q4_torch.py`), parity references, release
  inputs.
  `browser-runtime/README.md` is the reference for artifacts and release.
- `tests/` — Python tests for the browser-runtime tools (`pytest`, with
  `pip install "./node_modules/@stdlogits/drowse[dev]"` after `npm ci`; the
  install builds drowse's Rust core, so it needs a Rust toolchain).

## Referencing shared dashboard code

Site code reaches shared modules through the package's exports: `./webui/*` is
drowse's `webui/src/*`, `./data/*` its `drowse/data/*`, and `./webui/vite.config`
and `./webui/svelte.config` its dashboard configs.

- Source imports: the package specifier, e.g. `@stdlogits/drowse/webui/lib/stores.svelte`.
  TypeScript adds no extension to an exports target, so `webui/tsconfig.json`
  (and the contact worker's) maps `@stdlogits/drowse/webui/*` with `paths`.
- `ssrLoadModule` in scripts: the same specifier.
- Imports evaluated in a browser page: `/@fs${dashboardSource}/...`. Vite gives
  files under `node_modules` a `?v=` dependency query; `dashboardSourcePlugin`
  serves the dashboard source without it, so the page gets the app's instance.
- File reads in tests and release tools: `drowsePath(...)` from
  `scripts/drowse-package.mjs`.
- Node strips no types under `node_modules`, so a test that runs shared
  TypeScript loads it through Vite.
- A Vite config that serves pages excludes `@stdlogits/drowse`, and any alias
  that resolves into it, from `optimizeDeps`; otherwise the optimizer tries to
  prebundle the dashboard's `.svelte.ts` modules.

### drowse-core

The steering grammar and the fit are drowse's own: `@stdlogits/drowse/core`
is drowse-core's wasm build (wasm-bindgen, `--target web`), the same Rust the
Python engine calls as `drowse._core`. `src/hosted/runtime/drowseCore.ts` loads
it once per context: the workers fetch the `.wasm` from beside the module (Vite
emits it as an asset that loads on demand, and offline setup caches it with the
runtime's app code), and Vite's SSR runner, which the script tests use, reads the
bytes instead. The page itself never loads it. `steeringExpression.ts` awaits the load at the top level, so a runtime worker
entry imports `src/hosted/runtime/workerInbox.ts` first: with that await in its
graph the worker receives messages before the runtime listens, and the inbox
holds them until it does. The fitting worker loads the core on its first job.
A browser fit is the browser's capture and drowse's geometry: the coordinator
(`src/hosted/fitting/coordinator.ts`) captures into the activation spool, pools
each node's centroid, and hands the worker one `geometry` job
(`src/hosted/fitting/geometry.ts`), which runs the core's `fitGeometry` as
`drowse._core.fit_geometry` runs it for Python: the whitener from the core
pack's low-rank factors, and for a curved raw fit the σ-field from the retained
capture, streamed through the core's covariance accumulator. One builder,
`browserFittedPack`, writes the pack from the core's `Manifold` and its
provenance, as drowse writes its tensors and sidecar. The core's errors carry
drowse's Python error class as `name` and `kind`, and the fitting worker reports
them as `DROWSE_CORE_<KIND>`. A fit's capture identity is the core's too
(`src/hosted/runtime/activationCapture.ts`, capture version 4): the render of its rows
(each row's ids and pool position, in the fit's node partition) bound to the model identity
the sidecar records as `model_fingerprint`, with the context binding recorded beside it, so a
browser fit is current for native drowse when a load records the same fingerprint, and the
reverse. An extraction reuses a cached fit only when its recorded capture is the one a fit
would make now, as native's registry checks it on load; a version-3 fit, the browser's own
form before, is checked in that form and stays current. The core is the reference: where the
browser disagrees with it, the browser changes.

A Python check that imports drowse uses the installed drowse (CI installs the
pinned package; a dev machine has its drowse checkout), never the package's
source tree, which lacks the compiled `drowse._core`.

A change that only touches shared code belongs in drowse, with its tests there.
Site tests that read shared files exist to check how the hosted shell uses them.

## Changing shared code

A change to the shared dashboard (or anything else in drowse) lands in three
steps: commit it in drowse, push it to drowse's `main` (a release tags it), then
bump the pin here. To bump, set `@stdlogits/drowse` in `webui/package.json` to the
new ref's codeload URL, run `npm install` at the root so `package-lock.json`
records the tarball's integrity, rerun `webui/scripts/sync-core-concepts.mjs`,
run the gates, and commit the pin with whatever the sync changed. Pins must be
commits on drowse's `main`. To try unpushed drowse work, install a tarball of it
laid out as codeload's is (`npm install -w webui @stdlogits/drowse@file:<tarball>`),
not a `file:` directory: npm links a directory, and Vite treats a linked package
as source rather than as a dependency, so dev servers and tests would not behave
as they do with a real install.

## Parity

There are no parity goldens. The browser runtime matches the engine by reading
the pinned drowse source; when a change moves numerics, check it once against the
pinned Python engine on a tiny model, in scratch, and commit nothing from that
comparison. Tests here check invariants and quiet-regression risks. Small input
data a test needs may live in `browser-runtime/fixtures/` or beside the code that
imports it; recorded engine outputs may not.

## Release

Release builds record this repository's exact HEAD as the source revision
(`drowse-source-url` points at `stdlogits/drowse.ai/tree/<sha>`); the
`@stdlogits/drowse` pin at that commit (its URL in `webui/package.json`, its
integrity in `package-lock.json`) pins the drowse source. `./deploy.sh` checks for a clean HEAD pushed to `main`,
reinstalls exactly the pinned packages with `npm ci` (its clean-tree check cannot see
`node_modules`), and builds the release (`build:hosted:release`: the lock check, the signed catalog at the distribution lock's URL,
the build and its output checks), uploads `webui/dist-hosted` to the `drowse-web` Pages project
with Wrangler and verifies the live site; `--dry-run` stops before the upload. The Cloudflare
account is not a9's: deploying needs access granted by its owner. Publishing models, packs and a
catalog is `browser-runtime/README.md#release`.

## Commands

```bash
npm ci
cd webui
npm run dev:hosted
npm run check && npm run check:hosted && npm run test:hosted
npm run test:e2e
npm run build:hosted:release   # release gate; needs verified locks
../deploy.sh                   # deploy; see Release provenance
```
