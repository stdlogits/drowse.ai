# Drowse browser runtime

The hosted application runs every model on melatonin, Standard Logits' WebGPU engine
(`@stdlogits/melatonin`), with drowse-core's wasm (`@stdlogits/drowse`) for the steering
grammar and geometry. Production loading is enabled only when `runtime-lock.json` has
`status: "verified"`.

The runtime lock (`runtime-lock.json`, schema 3, `runtime-lock.schema.json`) binds two things.
The engine: the melatonin and drowse-core versions and the SHA-256 of each wasm binary, which
`check-runtime-lock.mjs` compares with the installed packages. And per model, its identity
(contracts.ts `ModelIdentity`): the source repository and revision, the weight format
(`safetensors-f16`, or `mlc-q4f32_1` for the published q4 conversions melatonin reads
directly), `weightsSha256` over the configuration and weight files, the tokenizer,
tokenizer-config and chat-template digests, the wire format (`melatonin-hook-program-v1`),
hidden size and layer map; and beside it the converted repository and revision, contexts,
prefill chunk and thinking profile. A model whose `convertedRevision` and `weightsSha256` are
null is pending: the lock lists it, the app does not offer it, and a catalog that lists it
neither builds nor parses.

A model's identity digest (`modelIdentitySha256`) binds what depends only on the model: packs,
context profiles and saved sessions, so they survive engine releases. Device load records bind
the whole runtime identity (model and engine). A pack bound to any other identity does not
load.

The browser core-pack compiler loads each release model's required neutral whitener and seed
manifold pack. Steering expressions parse with drowse-core's grammar (the
`@stdlogits/drowse/core` wasm), so the browser accepts exactly what Python does, and every
expression composes on drowse-core (native `SteeringComposer.compose` over the browser's
resolved atoms) into one melatonin hook program: affine pushes and mean-replacement ablations
with native's Mahalanobis normalization, mean-normalized per-layer share and gain; `~`/`|`
projections; response, prompt, count and thinking phases; prior-step gates on residual
(geometry) probes and on neuron and head taps; and curved manifold steering over bounded,
unbounded, periodic or spherical domains of up to four intrinsic dimensions. `jlens/`, `sae/`
and `slens/` atoms steer with directions read from their packs on the CPU (a `jlens/` word's
direction is its unembedding row, read from melatonin, through each fitted layer's R lens).
drowse's `attn/`, `query/` and `expert/` units parse, and the browser refuses them as
unavailable (`UnitsUnavailableError`). Every published pack passes the semantic validator
(`validate-hosted-core-pack.mjs`, `validate-hosted-instrument-pack.mjs`) before catalog
inclusion.

Optional instrument packs are checked against the catalog closure, schema, tensor keys, fp32
shapes, layer map and digests when they load. An SAE v1 fp32 pack provides `W_dec[id]`
steering directions and may include `packs/sae/features.json`, an exact v1 sidecar with
`{format_version, model_id, release, features}` and sparse `{label, max_act}` rows; the loader
rejects the whole pack when any row is malformed or outside the SAE width. An R-lens v7 pack
provides its per-layer Jacobians. Live R-lens and SAE readouts (per-token top rows, lens and
SAE probes and gates) do not run on melatonin yet; they return with resident lens matrices.

Qwen chat models carry tokenizer-derived `<think>` delimiter IDs in the runtime lock. Loading
retokenizes the delimiters with the installed tokenizer and attests the result before the
generation state machine enables thinking, which permits exact `@thinking` and `@after`
control changes at streamed token boundaries. Models without an attested thinking profile
reject thinking-specific programs before generation.

## melatonin backend contract

drowse.ai runs on melatonin through `webui/src/hosted/runtime/melatonin/` (`MelatoninRuntime`,
`MelatoninBackend`); the worker imports it lazily with the first model load. The lock pins the
engine as `engine.melatoninVersion` and `engine.melatoninWasmSha256` (with drowse-core's
version and wasm digest beside them), and the hook program wire format as `wireFormat`
(`melatonin-hook-program-v1`, drowse-core's `HOOK_WIRE_FORMAT`); `check-runtime-lock.mjs`
compares both engines with the installed packages. What drowse.ai asks of melatonin:

- **Loading.** One context per page (`initMelatonin`, replaced after a lost device);
  `MelatoninModel.load` over a `WeightSource` (`BlobWeightSource` over the verified OPFS
  files, by catalog path), reading an f16 safetensors checkpoint as published on Hugging Face
  (GPT-2 and Pythia unmodified) or a q4f32_1 MLC-format repository; `Tokenizer.fromJson` over
  `tokenizer.json` and `tokenizer_config.json`.
- **Forward with hook programs.** `model.forward` with the program drowse-core lowers steering
  to (`Program.toMelatoninWire` → `MelatoninWire`: its JSON and buffers, prepared once per
  program with `prepareHooks`, and each forward's mask from `Program.frame(prefill, thinking,
  genStep, scores)`), and `read` actions for residual capture and probes. The host loop reads
  the last row's logits back and samples with drowse's decode.
- **Weight reads.** `headWeights` (a head gate's write gram), `normWeights` (the gain of
  `blocks.{L}.attn.post_norm`, so Gemma 3 head gates read the head's write as the residual
  sees it, as native's `head_write_matrix` does), `unembedRows` (`jlens/` words).
- **Errors.** `MelatoninGpuError` (`DEVICE_LOST`, `OUT_OF_MEMORY`, `GPU_ERROR`), and the
  context's `onDeviceLost` and `onOutOfMemory`, which reach the worker through the load
  request's `onDeviceLost` (a lost device reloads on a fresh one; an out-of-memory error is
  recorded as the device's memory refusal).
- **Next.** `runCustomWgsl` for drowse-owned reductions (the replay and block sites),
  resident lens matrices for live readouts, and exact device-side top-K for the sampler.

Not served on melatonin yet, each refused in its own words: the block-sites surface (the
units room's token anatomy, unit activity, attention patterns and static unit reads, 422
`UnsupportedBlockError`), live lens and SAE readouts (422 `LIVE_READOUT_UNAVAILABLE`), forced
replay and replay scoring (so fitting's template scoring), measurement envelopes,
position-targeted steering, and named-role, user-seat and scene-stitched generation.

## Hosted repository provisioning

The runtime lock targets the `stdlogits` Hugging Face namespace.
Changing this configuration does not transfer repositories or publish artifacts.
The pinned revisions must exist there, and the catalog must be rebuilt for the new
artifact URLs before downloads can work. Check repositories without mutation, or
create any missing public repositories with the authenticated owner account:

```bash
cd webui
npm run provision:hosted:check
npm run provision:hosted:create
```

A model's files are Hugging Face's layout for its weight format (`MODEL_FILE_LAYOUT` in drowse's
`webui/src/lib/runtime/modelFiles.ts`). An f16 model is `config.json`, one `model.safetensors`
whose every tensor is F16 (or index-named shards with `model.safetensors.index.json`),
`tokenizer.json`, `tokenizer_config.json` and, when present, `chat_template.jinja` and
`generation_config.json`. A q4 model is MLC's `mlc-chat-config.json`, `tensor-cache.json` and
its `params_shard_*.bin`, with the same tokenizer files. melatonin stores weights as f16 or q4
and computes in f32, so no variant needs `shader-f16`.

`convert_f16_artifacts.py` writes an f16 model from its source checkpoint: `config.json` and
`generation_config.json` from the lock's source repository at `sourceRevision`, byte for byte;
every floating tensor cast to F16 under its Hugging Face name (mask buffers and rotary caches
dropped; a value that does not fit F16 refuses the model); and the tokenizer files the
converted repository already publishes, checked against the lock's digests. Beside them it
writes `lock-entry.json` (the files, `weightsSha256`, the model identity and its digest, and
the conversion report); `--logit-check` compares the source at fp32 against the F16 weights in
transformers. Read downloaded checkpoints with `python3 -I`:

```bash
hf download SOURCE_REPO config.json model.safetensors [generation_config.json] --revision SOURCE_REVISION
hf download CONVERTED_REPO tokenizer.json tokenizer_config.json --revision PUBLISHED_REVISION
python3 -I browser-runtime/convert_f16_artifacts.py MODEL_ID --source SOURCE_SNAPSHOT \
  --tokenizer CONVERTED_SNAPSHOT --output PUBLISH_DIR --logit-check
```

The q4 models (Gemma 3 1B and 4B, Qwen3 1.7B and 4B, Gemma 3 1B PT, Qwen3.5 2B base) keep the
MLC conversions already published at their locked revisions; melatonin reads `params_shard_*`
through `tensor-cache.json`, so they need no new upload.

`publish:hosted:model` checks a publish directory against the lock (strictly: only the layout's
files and `lock-entry.json`; tokenizer digests, config shape, F16 tensors whose data fills the
file, and the weights digest unless the entry is pending) and, with `--upload`, uploads it to
the converted repository without `lock-entry.json` and writes the new `convertedRevision` and
`weightsSha256` into `runtime-lock.json` (or the lock `--runtime-lock` names). For a model
uploaded some other way, `--record REVISION` writes the same two fields from SNAPSHOT, the
converted repository at that commit (read as a snapshot: licenses and packs beside the model
files are fine, and the weights may be new), after checking that the repository serves every
model file at that commit:

```bash
npm run publish:hosted:model -- MODEL_ID PUBLISH_DIR [--runtime-lock LOCK.json]
npm run publish:hosted:model -- MODEL_ID PUBLISH_DIR --upload
npm run publish:hosted:model -- MODEL_ID SNAPSHOT --record REVISION
```

The packs (core, R and S lenses, units, SAE) are built and published with their own tools:

```bash
DROWSE_HOME=FITS_HOME ../browser-runtime/build-hosted-packs.sh MODEL_ID   # R, S, units, core statistics
npm run build:hosted:whitener -- MODEL_ID MODEL_DIR CORE_DIR \
  --manifold-source ../browser-runtime/release-inputs/core-manifolds/NAME ... \
  [--neutral-statistics PACKS/MODEL_ID/SHA16/core]   # Gemma 3 and Qwen 3
npm run validate:hosted:core-pack -- MODEL_ID CORE_DIR
npm run assemble:hosted:pack -- PACK_DIR
npm run validate:hosted:instrument-pack -- MODEL_ID sae|jlens|slens PACK_DIR
npm run validate:hosted:instrument-pack -- MODEL_ID units UNITS_DIR --with JLENS_DIR --with SLENS_DIR
npm run publish:hosted:pack -- MODEL_ID core|sae|jlens|slens|units PACK_DIR
```

Instrument builders can optionally record a corpus closure produced by
`prepare_hosted_release_corpus.py` for research bookkeeping:

```bash
npm run build:hosted:sae -- MODEL_ID MODEL_DIR \
  RELEASE_DIR/sae-corpus.json SAE_DIR \
  --release-corpus RELEASE_DIR/release-corpus.json \
  --release-corpus-source APPROVED-SOURCE.json \
  --release-license-evidence LICENSE-EVIDENCE
npm run validate:hosted:instrument-pack -- MODEL_ID sae|jlens|slens PACK_DIR --release
```

When supplied, the builders verify and copy those bookkeeping files. They are
not required for catalog generation or upload. Production admission instead
uses the ordinary instrument validator: exact runtime/context compatibility,
safe tensor shapes and dtypes, finite values, readable manifests, and successful
loading by the browser instrument registry.

The offline SAE pack builder mirrors Python's local-training default: it rounds 65%
model depth with Python's ties-to-even rule, then resolves that slot through the
runtime lock's `layerMap`. The current locks select layer 18 for Qwen3-1.7B and
layer 23 for Qwen3-4B. An explicit `--layer` overrides the default and must name
a layer in that map.

The pack publisher is check-only unless `--upload` is supplied. Uploading creates a
Hugging Face commit, so it must be an explicit release action. Model publication alone is
insufficient: the matching required core pack must be published too, and a catalog that lists
both built and deployed, before production loading is enabled. Precomputed R-lens, S-lens, units and SAE
packs are optional model-specific capabilities and are listed only when a compatible release
already exists.

The pack builders that run the model (whitener, SAE capture, residual capture) take
`MODEL_DIR`, the converted model's files: a publish directory or a snapshot of the
published repository (`hf download stdlogits/drowse-web-MODEL --revision REV`); files the
weight format's layout does not name are ignored. The directory is checked against the
runtime lock (tokenizer digests, configuration shape, weights digest) and served to a
headless Chromium page over HTTP Range requests, where a worker loads it on melatonin
through `MelatoninRuntime`, as the app does (`scripts/melatonin-builder.mjs`,
`scripts/melatonin-builder-runtime.ts`). A model still pending in the lock (its
conversion not yet uploaded) builds from its directory's own weights digest; its
packs bind the same model identity the uploaded model will have, since the identity
does not name the converted revision. The validators take that digest as
`--weights-sha256` (`convert_f16_artifacts.py`'s `lock-entry.json`). Builders write
`modelIdentitySha256` and its context bindings, the only binding the validators and the app
accept.

The whitener builder is a physical WebGPU release tool. It fits the reduced
Mahalanobis representation with the shipped Rust/WASM kernel
(`src/hosted/fitting/neutralWhitener.ts`) and writes separately bound 2K and 4K
`neutral-whitener` pairs. For every model whose neutral pass drowse runs natively (Gemma 3,
Qwen 3, GPT-2 and Pythia: the families its layer anatomy reads), `--neutral-statistics` is
required: it names `build_hosted_packs.py`'s `core/`
(unit statistics and the `out` and `mid` means of drowse's neutral pass, and the pass's
activation rows, `neutral-rows.safetensors`), and the whitener is fitted from those
native rows, the ones drowse's own whitener and so the units pack's write norms are built
from. The shipped `neutral-statistics.json` then names the rows and each context's
whitener digest (`whitener`), and the units pack binds the rows' digest, so the browser
refuses units over any other whitener (GPT-2 and Pythia ship no units pack: native lens
transport refuses them, so their unit reads stop at activity, anatomy and steering). For
Qwen3.5 base, whose hybrid stack drowse refuses, the builder renders the bundled 96-row
neutral corpus on melatonin and fits from those captures. `--browser-neutral-rows` does the same for a natively
fitted model, as an engine comparison: its output carries no neutral statistics, so it
is not a releasable core pack. The model loads once, in the largest context (residuals
do not depend on the session's length); every context shares the whitener and each
concept's fit and differs only in the context binding its sidecars and archives carry.
The builder refuses an existing output directory and checks the model files, model
identity, layer map, transfer digest, and context bindings. Each `--manifold-source`
(repeat it, one per concept) names a v10 PCA discover folder; the builder captures its
nodes through the same runtime and fits
them as the in-app fit does, through drowse-core's geometry (a one-node concept folds
against the neutral mean, as drowse's `_fit_monopolar` does), producing one browser-fitted
`.drowse` per concept and context, the core concepts first-run steering and the probe
rack start from. The independent validator (`validate:hosted:core-pack`) checks every
context closure, that each context carries exactly the core roster
(`release-inputs/core-manifolds/`), that a natively fitted model carries the neutral
statistics bound to every context's whitener, and every browser archive before the pack
manifest is assembled; `--neutral-rows PACKS/MODEL_ID/SHA16/core/neutral-rows.safetensors`
also refits the whitener from the rows and requires the pack's.

The core concepts are drowse 6.0's default roster: every bundled concept tagged in a
default probe category (epistemic, alignment, register, cultural; `session.py`
`PROBE_CATEGORIES`), seventeen in all, among them the one-node `deceptive`,
`refusing` and `manipulative`, which fold against the neutral mean.
`webui/scripts/sync-core-concepts.mjs` copies them from the pinned drowse package into
`release-inputs/core-manifolds/` (rerun it after a pin bump; the release-tool tests
fail while the copies drift). Beside them sits the hosted starter `welcoming.detached`
(original text, CC0-1.0), which the recorded landing demo steers. Every source's
responses are aligned to the canonical baseline prompts, carry machine-readable
authorship and license provenance, and contain no fitted model tensors. Each build
fits them on melatonin itself, so every archive is bound to the model identity and
context and to the whitener the same build writes. Each fit records drowse-core's capture
identity (capture version 4, bound to the model identity), so native drowse accepts the
archive as current for a load that claims that fingerprint
(`melatonin_app_compile_reference.py` does, over the q4 oracle); a pack built before version 4
records the browser's own digests, which native cannot reproduce, until a build refits it.

The SAE builder is offline developer release tooling and is never shipped as a
hosted user feature. It renders a release
corpus on melatonin (the app's capture render), captures explicit token
positions at the selected layer's `resid_post`, streams the fp32 activations to a
bounded local file, trains only the ReLU SAE parameters outside the hosted
application, emits the existing local-v1 schema, assembles its immutable file
closure, and reopens the first and last features through the production browser
registry. `--feature-metadata FEATURES.json` adds the validated optional
sidecar to that closure. Raw activation rows remain local and are removed after
the validated pack is produced.

The residual capture (`npm run capture:hosted:residuals -- MODEL_ID MODEL_DIR INPUT.json
OUTPUT_DIR`, capture schema 6) is the browser half of a cross-engine check of a converted
model: every layer's residual at the requested positions of a fixed input, the greedy
continuation of a raw prompt, and optionally how a capture row with named roles renders.
The other half is a native reference over the same weights (for a q4f32_1 model, drowse on
`mlc_q4_torch.py`'s dequantized weights).

The Gemma 3 instruct models' SAE packs are not trained here: they are Google's Gemma Scope 2
JumpReLU SAEs (`resid_post`, 16k, `l0_medium`, the layer at 65% depth), packaged unchanged as
fp32 tensors and bound to the runtime identity by `import-provider-sae.py` (`--runtime-fingerprint`
from `hosted-runtime-identity.mjs`). A new runtime identity takes the same provider files to the
same tensor bytes; only the manifest's `model_fingerprint` changes.

## Lens, units and core packs

Hosted lenses are drowse's own fits. For each model with units (the six whose blocks
drowse 6.0 describes: the four Gemma 3 and two Qwen3 models), drowse fits R and S at
`out` and `mid` (`drowse lens fit`, `fit_lens`) over the pinned FineWeb-Edu corpus
(`release-corpus/native-lens-corpus.json`: 64 documents of 128 tokens), counts the
corpus's tokens (`lens counts`) and runs the neutral pass (`unit stats`), all in fp32 on
the weights the browser runs: the dequantized q4 export, or for the q0f32 Gemma 3 270M
its source checkpoint, bit for bit. The recipe and its runbook are in the parity
handoff (`B2-fits.md`); lens fitting is never part of the hosted application.

`build_hosted_packs.py` turns one model's native artifacts into packs bound to one
runtime identity, without refitting; `build-hosted-packs.sh MODEL_ID` runs it with the
identity `webui/scripts/hosted-runtime-identity.mjs` reads from the runtime lock,
assembles each pack, reads it back through the browser registry and records sizes
(`hosted-pack-sizes.mjs`). Output goes to a staging directory,
`~/.drowse-parity/packs/MODEL_ID/<runtime sha256 prefix>/`; nothing is published.
W4's recompiled libraries change the runtime identity: rerun the script with the new
lock. The costly part, the units contrast statistics, is cached by drowse in its home,
so a rebind takes seconds.

- **`jlens`** (the R family): every layer of R, `out` L0..n−2 (the last block's `out`
  read is the logit lens) and `mid` L0..n−1, one shard per (site, layer)
  (`<site>.layer-<L>.safetensors`, key `layer_<L>`), the native files byte for byte, so
  each shard's digest is the native manifest's. The v7 manifest is drowse's with three
  fields bound to the runtime: `model_fingerprint` (the runtime identity's digest),
  `model_source_fingerprint` (its source revision) and `model_layer_count`. The pack's
  `pack.json` keeps the native identities. The curated browser vocabulary rides along.
- **`slens`** (the S family): every layer of S at both sites, and the S embedding
  statistics (B1 §5.1): `mean_E`, `Σ_E` (`embedding-statistics.safetensors`), the token
  mask as little-endian u32 words, bit `v & 31` of word `v >> 5` set when token `v` is
  kept (`embedding-statistics.mask.u32`), and `embedding-statistics.json` with the mask's
  description (`{source: "corpus", detail, kept}`), the counting tokenizer's
  fingerprint and file digest (`tokenizer_sha256`, the runtime's: the browser refuses the
  statistics under another tokenizer) and the embedding scale. They are exactly the
  session's `TokenEmbeddings`.
- **`units`**: per layer `reads.layer-<L>` (population scalars per lens and population,
  head-norm derivatives, whitened write norms) and `contrast.layer-<L>` (the `[V]`
  statistics only `hide_hubs` reads), both straight from
  `UnitReader.population_artifacts(layer)`; the null basis model-wide; `units.json` binds
  the runtime, the R and S packs (`lens_identity` of their manifests), the S statistics
  and the neutral pass every statistic averages over, with the digest of its rows (the
  write norms' whitener, and the core pack's, are built from them). `build_hosted_packs.py`
  refuses a layer without `neurons.write_norms`. Rank-3 tensors are stored
  `[prod(shape[:-1]), shape[-1]]` with their logical shapes recorded.
- **core statistics**: `core/neutral-statistics.*` (unit statistics, `out` and `mid`
  means, stacked over layers) and `core/neutral-rows.safetensors` (the neutral pass's
  rows, a build input that does not ship), added to the core pack by the whitener
  builder above, which fits the core whitener from the rows.

**Full depth.** Every layer of R and S at both sites ships, so unit reads, the anatomy
and every head read reach every layer as natively; the eight-layer cap is gone. A lens or
units pack installs its manifests, model-wide statistics and the live readout's R:out
layers (up to eight, evenly spaced over the blocks before the last, within 448 MiB:
`lensReadoutLayers`, the readout's rule since the first lens packs), so the readout runs
offline after an install as before. Every other layer file is fetched the first time a
read needs it, verified against the catalog closure and added to the pack's
install (`packFileResidency`, `VerifiedArtifactDownloader.downloadPackFile`, the
worker's `fetchFile`); the registry keeps recently read layers decoded
(`BrowserInstrumentRegistry.lensMatrix`, `embeddingStatistics`, `unitsLayer`).

| model | R pack (installs) | S pack (installs) | units | core statistics |
|---|---|---|---|---|
| gemma3-270m-instruct | 55.0 MiB (12.8) | 57.9 MiB (1.6) | 230 MiB (0.1) | 0.6 MiB |
| gemma3-1b-instruct, gemma3-1b-pt | 259 MiB (41.1) | 268 MiB (5.1) | 339 MiB (0.1) | 2.4 MiB |
| qwen3-1.7b | 881 MiB (129) | 912 MiB (16) | 240 MiB (0.2) | 2.6 MiB |

One lens layer is `d² · 4` bytes (1.6, 5.1, 16 and 25 MiB for d = 640, 1152, 2048, 2560); a
units layer is about 11.4 MiB of contrast statistics on Gemma's 262k vocabulary (6 MiB on
Qwen's 152k) plus its reads. The 4B models' rows follow their fits (the parity handoff's
`lanes/B6.md`).

## The catalog

The app's model list is `browser-runtime/catalog.json`, which the build imports
(`src/hosted/runtime/bundledCatalog.ts`): the deploy is its trust root, and the app never
fetches a catalog. Every file the app downloads is still checked against the catalog's size
and SHA-256 before it is installed.

`build:hosted:catalog` writes it from a release spec, `{"schemaVersion": 1, "models": [...]}`,
whose models name each model's snapshot of its converted repository at the locked revision and
each pack's directory and published revision. It lists each variant's files from
`MODEL_FILE_LAYOUT` (other files in the snapshot are ignored), rehashes every file, closes every
runtime-lock context profile, validates every pack, derives each variant's `maxBufferSize` and
`maxStorageBufferBindingSize` from its largest weight binding (the largest F16 tensor, or the
largest q4 tensor record; the spec's `requirements` name only features and the other limits),
and parses the result with the app's own parser (`parseCatalog`) before it replaces the
committed file. A model the lock still has pending fails the build.

```bash
npm run build:hosted:catalog -- RELEASE_SPEC.json
```

The document is `{"models": [...]}`. Each model has its `id`, `modelType` (base models
only), `displayName`, `description`, `sourceUrl`, `license`, `languages` and `variants`; each
variant its `id`, `tier`, `thinkingProfile`, `contextProfiles`, `downloadBytes`,
`requiredCorePackBytes`, `requirements`, `modelIdentity`, `modelIdentitySha256`, `files` and
`packs`. A variant names only its model identity: the app pairs it with the engine the lock
pins for the runtime identity load records bind, so repinning the engine needs no new catalog.

`license` is `{name, url, notice}`. The name is the spec's; the URL is the license text in the
converted repository at the locked revision (`GEMMA-TERMS.html` for Gemma, `LICENSE.model`
otherwise), which the snapshot must hold; `notice` is null except for Gemma, whose terms ask
that a notice travel with the weights: the line its `NOTICE.txt` carries, "Gemma is provided
under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms". The app shows
the notice and the link wherever a Gemma model is offered or downloaded.

`modelIdentitySha256` is SHA-256 over canonical, recursively key-sorted JSON of the model
identity, and the app's `runtimeIdentitySha256` the same over `{model, engine}`. A context
binding is the same digest over `{"contextTokens":N,"modelIdentitySha256":"..."}`. The parser
recomputes every value, checks the variant's files against the layout, the tokenizer side
against the identity and `weightsSha256` against the configuration and weight files, and
checks each variant against the runtime lock (a published model with the lock's identity,
contexts, thinking profile and converted revision; the license link at that revision).
`check-runtime-lock.mjs` parses the committed catalog on every check; with `--release` an
empty catalog fails too.

## Release

1. Publish each model and its packs. `publish:hosted:model -- MODEL_ID DIR --upload` uploads a
   converted model and writes its revision and weights digest into `runtime-lock.json`;
   `--record REVISION` does the same for a model uploaded another way. `publish:hosted:pack`
   prints each pack's revision for the release spec.
2. `npm run build:hosted:catalog -- RELEASE_SPEC.json` writes `browser-runtime/catalog.json`
   (`npm run check:hosted` parses it against the lock again).
3. Commit, merge to `main`, run `./deploy.sh`.

Packs bind the model identity, so a model's packs are rebuilt whenever its identity changes
(new weights, tokenizer or shape). Packs fitted from native torch captures reproduce on
melatonin: gemma3-1b's whitener rebuilt from melatonin captures matches the torch-fitted one to
1.9e-6. Packs fitted from MLC browser captures did not: gpt2's differed by 5–24% in its means
while melatonin's captures match torch to 1.1e-6, so qwen35-2b-base refits with
`build:hosted:whitener` on melatonin, and gpt2-base and pythia-70m-base fit from their native
neutral rows.

## Cloudflare Pages deployment

Cloudflare credentials, Pages project creation, Access policy, DNS, deployment,
and production publication are external release gates. The repository builds and
verifies static output but does not perform any of those actions automatically.
`webui/wrangler.jsonc` names `webui/dist-hosted` as the upload directory and
contains no credentials.

### Access-controlled preview

1. From the repository root, run `npm ci`, then `npm run build:hosted` from `webui`. This always emits the
   feasibility-preview copy, `X-Robots-Tag: noindex, nofollow`, and a blocking
   `robots.txt`.
2. Upload `webui/dist-hosted` to a Cloudflare Pages preview deployment and put
   the preview hostname behind a Cloudflare Access policy. Do not promote this
   build to the public production hostname.
3. Verify the deployed hostname, including Pages-applied headers, protection of
   `/`, `/app`, the manifest, and service worker from unauthenticated requests,
   and offline navigation:

   ```bash
   npx playwright install chromium
   export CF_ACCESS_CLIENT_ID=...
   export CF_ACCESS_CLIENT_SECRET=...
   npm run verify:hosted:deployment -- https://PREVIEW_HOST --channel preview
   ```

   For non-interactive verification behind Access, provision a scoped service
   token outside the repository and expose both `CF_ACCESS_CLIENT_ID` and
   `CF_ACCESS_CLIENT_SECRET` only to this command. The verifier sends the pair
   to same-origin requests, browser navigation, and service-worker requests;
   cross-origin browser requests are blocked so the token cannot leave the
   preview origin, and the verifier never prints it.

### Public release

`./deploy.sh` from a clean `main` that is pushed: it runs `build:hosted:release` (the lock and
catalog check, the build and its output checks), uploads
`webui/dist-hosted` to the `drowse-web` Pages project with Wrangler, and verifies the live site
anonymously with `verify:hosted:deployment --channel release --revision HEAD`. `--dry-run` stops
before the upload.

The post-deploy verifier accepts only an HTTPS origin. Preview and candidate
checks require Access service credentials and prove that the shell's entry
routes and bootstrap assets deny unauthenticated requests. Candidates must have
release metadata, an independently supplied source revision, and noindex.
Public release checks forbid Access credentials and noindex. `--revision` is an
optional spot check, not a release prerequisite. Every mode checks `/`, `/app`,
the complete deployed COOP/COEP/CORP/CSP/Permissions-Policy set,
indexing policy, the exact required PWA icon set, asset MIME and cache headers,
route rendering, `crossOriginIsolated`, service-worker readiness, and a
never-before-fetched offline `/app` URL. A successful local build does not
substitute for this check.
