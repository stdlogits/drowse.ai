# Architecture

The engine-wide design (extraction, composition, injection, reads, and the
dashboard) is in drowse's [ARCHITECTURE.md](https://github.com/stdlogits/drowse/blob/main/ARCHITECTURE.md)
(installed with the pinned package at `node_modules/@stdlogits/drowse`). This file
covers what the browser edition adds on top of it.

## Hosted browser build

The hosted Svelte entry is isolated from the Python dashboard: it has its own
Vite configuration and public assets and writes only to `webui/dist-hosted`.
It compiles the dashboard source from the drowse package (`@stdlogits/drowse`,
the whole drowse repository at the commit `webui/package.json` pins) as source,
never as a prebundled dependency; the `@runtime-*` aliases in
`webui/vite.hosted.config.ts` select the browser implementations of the runtime
seams.
`HostedController` owns compatibility, catalog, download, storage, and model
lifecycle; the workbench talks through the same `RuntimeClient` contract used by
the HTTP implementation. Browser orchestration is assigned to a dedicated
worker, and the fitting boundary targets a separate Rust/WASM worker so large
tensors do not cross the UI thread.

Hosted authoring covers manifold and template math only. SAE training and
J-lens fitting remain Python/developer-release workflows and are neither
imported by the PWA nor exposed through its worker protocol. The browser can
download, validate and activate compatible precomputed SAE and J-lens packs and
steer with their directions; live lens and SAE readouts, the units room's
replays and position-targeted steering are not served on the melatonin engine
yet and refuse in their own words (`browser-runtime/README.md`, "melatonin
backend contract").

The runtime lock is `verified`, with pinned runtime artifacts. The model catalog
ships inside the app (`browser-runtime/catalog.json`, imported at build time), so
the deploy is its trust root. The deterministic fixture backend remains limited to
tests and local UI development. Release checks reject an unverified lock, an empty
catalog or one the lock does not describe, and incompatible artifact closures. These release checks do
not certify numerical accuracy across every model, device, or prompt; model-specific
validation evidence remains separate. No hosted path may substitute cloud inference
or CPU-only inference when
WebGPU, the pinned melatonin engine, verified artifacts, or a compatible device
is unavailable.

The model runs on melatonin, Standard Logits' WebGPU engine, which the worker
imports lazily with the first model load. Drowse validates each model's files
against the bundled catalog and the runtime lock (the file layout drowse's
`modelFiles.ts` names: an f16 safetensors checkpoint or a q4f32_1 MLC-format
repository, its tokenizer and configuration, their digests and sizes)
before melatonin reads those verified OPFS `File` objects directly; it cannot
populate a second persistent cache or request an unknown URL. A lost device or
an uncaptured out-of-memory error reaches the worker through melatonin's
`onDeviceLost`/`onOutOfMemory`, which reloads on a fresh device or records the
memory refusal. Release builds require the exact engine the lock pins
(melatonin's version and wasm digest, drowse-core's) and immutable production
artifacts.

The browser owns a transport-neutral parser for the complete Python steering
syntax, including projections, ablations, manifold positions, phase windows,
probe gates, SAE selectors, and J-lens selectors. Python and TypeScript consume
the same accept/reject fixture. Parsing does not imply execution support: the
session's core pack compiler resolves each expression's atoms and drowse-core
composes them (native `SteeringComposer.compose`) into a melatonin hook program
(`melatonin-hook-program-v1`): affine and curved steering, residual probe gates
and unit gates, ablations and phase windows. The worker validates the model
identity, context binding and required instrument packs before a program is
installed; unsupported or incompatible combinations fail before generation. Production downloads require
the verified runtime lock and the catalog's immutable model closure: files come
only from Hugging Face (and the CDN it redirects to) at the catalog's revisions,
and each is checked against its catalog digest.
