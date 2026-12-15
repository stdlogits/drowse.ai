// The app-path check's page: one catalog model loaded through the app's own backend
// (`createMelatoninBrowserModelBackend` over the lazily imported melatonin module), with the
// variant's verified files, its required core pack and its R-lens pack as the worker would hand
// them over, then driven through the requests the UI sends (submits steered and spanned, a token
// fork, the units room). Files are served by
// melatonin-app-check.mjs; nothing here touches the network beyond that origin.

import type {
  CatalogFile,
  CatalogInstrumentPack,
  CatalogModel,
  ModelVariant,
  RuntimeProgressEvent,
  RuntimeServiceRequest,
} from "@stdlogits/drowse/webui/lib/runtime/contracts";
import type { WSGenerateRequest, WSServerMessage, WSSubmitRequest } from "@stdlogits/drowse/webui/lib/types";
import type { ManifoldInfo } from "@stdlogits/drowse/webui/lib/types.gen";
import { BrowserActivationSpool, type ActivationSpool } from "../src/hosted/fitting/activationSpool";
import { readVerifiedDrowseArchiveFile, validateDrowseArchive } from "../src/hosted/artifacts/drowseArchive";
import { createMelatoninBrowserModelBackend } from "../src/hosted/runtime/browserModelBackend";
import type { BrowserManifoldArtifactPort } from "../src/hosted/runtime/browserManifoldFitting";
import type { BrowserModelArtifact, BrowserModelLoadRequest } from "../src/hosted/runtime/modelBackend";
import { packInstallFiles } from "../src/hosted/runtime/optionalPackCompatibility";

export interface AppCheckSettings {
  readonly model: CatalogModel;
  readonly base: string;
  readonly prefillChunkSize: number | null;
  readonly legacyRuntimeIdentitySha256: string | null;
  readonly maxTokens: number;
  readonly prompt: string;
  /** Extra expressions to try besides the ones picked from the core pack. */
  readonly expressions: readonly string[];
  /** Run only `expressions` (with `probes` attached), not the ones picked from the core pack. */
  readonly onlyExpressions?: boolean;
  /** The probes attached before the submits (default: one on the picked two-pole manifold). */
  readonly probes?: readonly { selector: string; name: string }[];
  /** Keep every submit's measurement envelopes (each token's and the reply's aggregate). */
  readonly envelopes?: boolean;
  /** Fitted archives installed as local manifolds (`local/NAME`) before the load. */
  readonly manifolds?: readonly { name: string; url: string }[];
}

interface Outcome {
  ok: boolean;
  code?: string;
  status?: number;
  message?: string;
}

/** The local manifold repository: empty (no user-fitted manifolds). */
const emptyRepository: BrowserManifoldArtifactPort = {
  async request(request) {
    if (request.service === "manifolds" && request.method === "drowseArchiveList") return { packs: [] };
    throw Object.assign(new Error(`app check repository: ${request.service}.${request.method}`), {
      code: "ARTIFACT_REPOSITORY_INVALID", status: 409, recoverable: true,
    });
  },
};

/** A local manifold repository holding one manifold, `detail`, and whatever fit of it the backend
 *  installs. */
function fitRepository(detail: ManifoldInfo): BrowserManifoldArtifactPort & { installed: Blob | null } {
  const id = `manifolds/${detail.namespace}/${detail.name}`;
  const repository = {
    installed: null as Blob | null,
    async request(request: RuntimeServiceRequest) {
      if (request.service === "manifolds" && request.method === "drowseArchiveList") {
        return { packs: repository.installed === null ? [] : [{ id, installedAt: 1 }] };
      }
      if (request.service === "manifolds" && request.method === "get") return detail;
      if (request.service === "manifolds" && request.method === "drowseArchiveInstall") {
        repository.installed = request.args[0] as Blob;
        return { installed: true };
      }
      throw Object.assign(new Error(`app check repository: ${request.service}.${request.method}`), {
        code: "ARTIFACT_REPOSITORY_INVALID", status: 409, recoverable: true,
      });
    },
    async withDrowseArchiveArchives<T>(
      ids: readonly string[],
      _signal: AbortSignal,
      consumer: (archives: readonly Blob[]) => Promise<T>,
    ): Promise<T> {
      return consumer(ids.map(() => repository.installed!));
    },
  };
  return repository;
}

/** A local manifold repository holding fitted archives as installed local manifolds. */
async function archiveRepository(entries: readonly { name: string; url: string }[]): Promise<BrowserManifoldArtifactPort> {
  const archives = new Map<string, Blob>();
  for (const entry of entries) {
    const response = await fetch(entry.url);
    if (!response.ok) throw new Error(`${entry.url}: HTTP ${response.status}`);
    archives.set(`manifolds/local/${entry.name}`, await response.blob());
  }
  return {
    async request(request) {
      if (request.service === "manifolds" && request.method === "drowseArchiveList") {
        return { packs: [...archives.keys()].map((id) => ({ id, installedAt: 1 })) };
      }
      if (request.service === "manifolds" && request.method === "drowseArchiveExport") {
        return archives.get(String(request.args[0])) ?? null;
      }
      throw Object.assign(new Error(`app check repository: ${request.service}.${request.method}`), {
        code: "ARTIFACT_REPOSITORY_INVALID", status: 409, recoverable: true,
      });
    },
  };
}

async function fetchArtifact(base: string, kind: string, manifest: CatalogFile): Promise<BrowserModelArtifact> {
  const response = await fetch(`${base}/${kind}/${manifest.path}`);
  if (!response.ok) throw new Error(`${kind}/${manifest.path}: HTTP ${response.status}`);
  const blob = await response.blob();
  if (blob.size !== manifest.bytes) throw new Error(`${manifest.path}: ${blob.size} bytes, catalog says ${manifest.bytes}`);
  return { manifest, file: new File([blob], manifest.path.split("/").at(-1)!) };
}

function failure(error: unknown): Outcome {
  const value = error as { code?: string; status?: number; message?: string };
  return { ok: false, code: value?.code, status: value?.status, message: String(value?.message ?? error).slice(0, 300) };
}

export async function check(settings: AppCheckSettings): Promise<Record<string, unknown>> {
  const report: Record<string, unknown> = { model: settings.model.id };
  const variant: ModelVariant = settings.model.variants[0];
  const contextTokens = variant.contextProfiles[0].contextTokens;
  const core = variant.packs.find((pack) => pack.kind === "core" && pack.required)!;
  const jlens = variant.packs.find((pack) => pack.kind === "jlens" &&
    pack.compatibleContextBindingSha256.includes(variant.contextProfiles[0].bindingSha256));

  const fetchStart = performance.now();
  const artifacts: BrowserModelArtifact[] = [];
  for (const manifest of variant.files) artifacts.push(await fetchArtifact(settings.base, "model", manifest));
  for (const manifest of core.files) artifacts.push(await fetchArtifact(settings.base, "core", manifest));
  const optionalPacks = [];
  if (jlens !== undefined) {
    const installed = [];
    for (const manifest of packInstallFiles(jlens, variant)) installed.push(await fetchArtifact(settings.base, "jlens", manifest));
    optionalPacks.push({
      pack: jlens as CatalogInstrumentPack,
      artifacts: installed,
      fetchFile: async (manifest: CatalogFile) => (await fetchArtifact(settings.base, "jlens", manifest)).file,
    });
  }
  report.fetchMs = Math.round(performance.now() - fetchStart);

  const melatonin = await import("../src/hosted/runtime/melatonin/melatoninBackend");
  const backend = createMelatoninBrowserModelBackend(
    melatonin,
    settings.manifolds?.length ? await archiveRepository(settings.manifolds) : emptyRepository,
  );
  const progress: string[] = [];
  const deviceLost: unknown[] = [];
  const request: BrowserModelLoadRequest = {
    model: settings.model,
    variant,
    requiredCorePack: core,
    contextTokens,
    adapter: null,
    artifacts,
    optionalPacks,
    activationSpool: {} as ActivationSpool,
    signal: new AbortController().signal,
    prefillChunkSize: settings.prefillChunkSize,
    legacyRuntimeIdentitySha256: settings.legacyRuntimeIdentitySha256,
    onProgress: (event: RuntimeProgressEvent) => {
      const phase = (event as { data?: { phase?: string } }).data?.phase;
      if (phase && progress.at(-1) !== phase) progress.push(phase);
    },
    onDeviceLost: (failure) => deviceLost.push(failure),
  };
  const loadStart = performance.now();
  await backend.load(request);
  report.loadMs = Math.round(performance.now() - loadStart);
  report.loadPhases = progress;

  const signal = new AbortController().signal;
  const ask = (service: string, method: string, args: unknown[] = []) =>
    backend.request({ service, method, args } as RuntimeServiceRequest, () => undefined, signal);
  const attempt = async (service: string, method: string, args: unknown[] = []): Promise<Outcome & { value?: unknown }> => {
    try {
      return { ok: true, value: await ask(service, method, args) };
    } catch (error) {
      return failure(error);
    }
  };

  const session = await ask("sessions", "get", ["default"]) as Record<string, unknown>;
  report.session = {
    dtype: session.dtype, isBase: session.is_base_model, thinking: session.supports_thinking,
    instruments: (session.instruments as { family: string; live?: { enabled: boolean }; capabilities?: Record<string, unknown> }[] | undefined)
      ?.map((row) => `${row.family}${row.live?.enabled ? "+live" : ""}`),
  };
  const manifolds = (await ask("manifolds", "list") as {
    manifolds: { namespace: string; name: string; node_labels: string[]; node_count: number; fit_mode: string; intrinsic_dim: number }[];
  }).manifolds;
  const profiles = (await ask("profiles", "list") as { profiles: { name: string }[] }).profiles;
  report.manifolds = manifolds.length;
  report.profiles = profiles.length;

  // A two-pole manifold drives the vector, the pole and the probe; a one-node one the ablation.
  const twoPole = manifolds.find((entry) => entry.node_count === 2) ?? manifolds[0];
  const oneNode = manifolds.find((entry) => entry.node_count === 1);
  const curved = manifolds.find((entry) => entry.fit_mode !== "pca" || entry.intrinsic_dim > 1 || entry.node_count > 2);
  report.picked = {
    twoPole: `${twoPole.namespace}/${twoPole.name}`, labels: twoPole.node_labels,
    oneNode: oneNode?.node_labels ?? null, curved: curved === undefined ? null : `${curved.name} (${curved.fit_mode}, ${curved.node_count} nodes)`,
  };

  const attachments = settings.probes?.length ? settings.probes : [{ selector: twoPole.name, name: "app-check" }];
  let probe: Outcome = { ok: true };
  for (const item of attachments) {
    const outcome = await attempt("probes", "attach", [{ selector: item.selector, name: item.name }]);
    if (!outcome.ok && probe.ok) probe = outcome;
  }
  const geometry = probe.ok ? await attempt("probes", "geometry", [attachments[0].name]) : null;
  report.probe = {
    attach: probe.ok ? "ok" : probe,
    geometry: geometry === null ? null : geometry.ok
      ? Object.keys(geometry.value as Record<string, unknown>).slice(0, 8)
      : geometry,
  };

  const base = session.is_base_model === true;
  // Every case starts its own conversation under the tree's root: a submit continues the active
  // node otherwise, and case k's prompt would carry the k earlier exchanges.
  const rootId = (await ask("tree", "get") as { root_id: string }).root_id;
  const submit = async (steering: string | null, extra: Partial<WSSubmitRequest> = {}, generate: WSGenerateRequest | null = null) => {
    const events: WSServerMessage[] = [];
    const body: WSSubmitRequest | WSGenerateRequest = generate ?? {
      type: "submit",
      parent_node_id: rootId,
      text: settings.prompt,
      authored_role: "user",
      generated_role: "assistant",
      ...(base ? { raw: true } : {}),
      steering,
      thinking: false,
      sampling: { temperature: 0, max_tokens: settings.maxTokens, return_top_k: 5 },
      ...extra,
    };
    const started = performance.now();
    try {
      const performanceResult = await backend.generate(body, (event) => { events.push(event); });
      const tokens = events.filter((event) => event.type === "token");
      const done = events.findLast((event) => event.type === "done") as Record<string, unknown> | undefined;
      const error = events.find((event) => event.type === "error") as Record<string, unknown> | undefined;
      const text = tokens.map((event) => {
        const value = event as unknown as { text?: string; data?: { text?: string } };
        return value.data?.text ?? value.text ?? "";
      }).join("");
      const measurementKeys = [
        ...Object.keys(done ?? {}),
        ...Object.keys((tokens.at(-1) as unknown as { data?: object })?.data ?? tokens.at(-1) ?? {}).map((key) => `token.${key}`),
      ];
      return {
        ok: error === undefined,
        steering,
        text,
        tokens: tokens.length,
        ids: tokens.map((event) => (event as unknown as { token_id: number }).token_id),
        // Each token's logprob and its runners-up, to tell a near-tie flip from a real divergence.
        alts: tokens.map((event) => {
          const value = event as unknown as { logprob: number; top_alts: { token_id?: number; id?: number; logprob: number }[] | null };
          return [value.logprob, ...(value.top_alts ?? []).slice(0, 5).map((alt) => [alt.token_id ?? alt.id, alt.logprob])];
        }),
        ms: Math.round(performance.now() - started),
        decodeTokPerS: performanceResult?.decodeTokensPerSecond ?? null,
        prefillTokPerS: performanceResult?.prefillTokensPerSecond ?? null,
        measurementKeys,
        usage: (done as { result?: { usage?: unknown } } | undefined)?.result?.usage ?? null,
        probeScore: probeScore(tokens.at(-1) as unknown as Record<string, unknown> | undefined),
        nodeId: (await ask("tree", "get") as { nodes: { id: string }[] }).nodes.at(-1)?.id ?? null,
        ...(settings.envelopes ? {
          envelopes: tokens.map((event) => {
            const value = event as unknown as { raw_index?: number | null; token_id: number | null; measurements?: unknown };
            return { raw_index: value.raw_index ?? null, token_id: value.token_id, measurements: value.measurements ?? null };
          }),
          aggregate: (done as { result?: { measurements?: unknown } } | undefined)?.result?.measurements ?? null,
        } : {}),
        ...(error === undefined ? {} : { error: JSON.stringify(error).slice(0, 300) }),
      };
    } catch (error) {
      return { steering, ...failure(error) };
    }
  };

  const unsteered = await submit(null);
  report.unsteered = unsteered;
  const tree = await ask("tree", "get") as { nodes: { id: string }[] };
  // The rendered prompt as the loom recorded it (its usage) beside the last reply's token ids.
  report.promptUsage = (unsteered as { usage?: unknown }).usage ?? null;
  report.treeNodes = (tree.nodes as unknown as Record<string, unknown>[]).map((node) =>
    Object.fromEntries(Object.entries(node).filter(([key]) => /role|token|prompt|text/u.test(key)).map(([key, value]) => [key, JSON.stringify(value).slice(0, 400)])));
  const lastNode = tree.nodes.at(-1)!.id;
  const [pole0, pole1] = twoPole.node_labels;
  const expressions = settings.onlyExpressions ? [...settings.expressions] : [
    `0.8 ${twoPole.name}`,
    `0.8 ${pole1}`,
    ...(oneNode === undefined ? [] : [`!${oneNode.node_labels[0]}`]),
    `0.8 ${pole0}@when:neuron/L4n10>0.05`,
    `0.8 ${pole1}@when:head/L2h0>0.5`,
    `0.8 ${pole0}@first:8`,
    ...(jlens === undefined ? [] : ["0.5 jlens/ocean"]),
    ...(curved === undefined ? [] : [`0.6 ${curved.name}`]),
    ...settings.expressions,
  ];
  const steered = [];
  for (const expression of expressions) {
    const result = await submit(expression);
    // The program the backend runs for it (its private compile: unit writes and jlens directions
    // read off the loaded model first), for compile parity against native.
    let program: Record<string, unknown> = {};
    if (settings.onlyExpressions) {
      try {
        const compiled = await (backend as unknown as {
          compile(expression: string): Promise<{ program: { toJson(): string } | null; unitGates: Map<string, unknown> }>;
        }).compile(expression);
        program = { program_json: compiled.program?.toJson() ?? null, unitGates: [...compiled.unitGates.keys()] };
      } catch (error) {
        program = { compileError: failure(error) };
      }
    }
    steered.push({ ...result, ...program, differs: "text" in result ? result.text !== (unsteered as { text?: string }).text : null });
  }
  report.steered = steered;

  // A token fork at the fourth generated token onto another token (a greedy reply carries no
  // runner-up: the first steered reply's token there, or the unsteered reply's next one), which
  // replays the kept prefix forced, and the first steered expression spanned over the prompt's
  // first tokens.
  const unsteeredIds = (unsteered as { ids?: number[] }).ids ?? [];
  const forkAt = Math.min(3, Math.max(0, unsteeredIds.length - 2));
  const steeredIds = steered.map((item) => (item as { ids?: number[] }).ids ?? []);
  const runnerUp = steeredIds.map((ids) => ids[forkAt]).find((id) => id !== undefined && id !== unsteeredIds[forkAt]) ??
    unsteeredIds[forkAt + 1] ?? null;
  if (runnerUp !== null && unsteeredIds.length > forkAt) {
    const fork = await submit(null, {}, {
      type: "generate",
      fork_node_id: lastNode,
      fork_raw_index: forkAt,
      fork_alt_token_id: runnerUp,
      input: null,
      thinking: false,
      ...(base ? { raw: true } : {}),
      sampling: { temperature: 0, max_tokens: settings.maxTokens, return_top_k: 5 },
    });
    // The fork streams from its alternative on; its node holds the kept prefix, the alternative,
    // then its own continuation.
    const nodes = (await ask("tree", "get") as { nodes: { id: string; raw_token_ids?: number[] | null }[] }).nodes;
    const raw = (id: string | null) => nodes.find((node) => node.id === id)?.raw_token_ids ?? [];
    const forked = raw((fork as { nodeId?: string | null }).nodeId ?? null);
    const source = raw(lastNode);
    report.fork = {
      ...fork,
      at: forkAt,
      alt: runnerUp,
      prefixKept: forked.length > forkAt && JSON.stringify(forked.slice(0, forkAt)) === JSON.stringify(source.slice(0, forkAt)),
      altAt: forked[forkAt] === runnerUp && (fork as { ids?: number[] }).ids?.[0] === runnerUp,
    };
  }
  report.spanned = await submit(expressions[1] ?? expressions[0], { position_spans: [[0, 4]] });

  // The units room on the unsteered reply and on the first steered one (token anatomy with its
  // attention patterns, unit activity on drowse-core's replay reducers, the unit reads; a unit
  // read needs an S-lens pack, which a catalog may not carry).
  const firstSteered = steered.find((item) => (item as { ok?: boolean }).ok && (item as { nodeId?: string }).nodeId);
  const anatomyIndex = Math.min(2, Math.max(0, unsteeredIds.length - 1));
  const anatomy = async (nodeId: string, steeredReplay: boolean) => {
    const outcome = await attempt("instruments", "tokenAnatomy", [nodeId, anatomyIndex, { k: 4, units: 4, patterns: 2, steered: steeredReplay }]);
    if (!outcome.ok) return outcome;
    const record = (outcome.value as { measurements: { anatomy: Record<string, unknown> } }).measurements.anatomy;
    const layers = record.layers as { reads_as: { tokens?: { token: string }[] } | null; neurons: unknown[]; heads: unknown[] }[];
    const patterns = (record.patterns as { unit: string; weights: number[] }[] | null) ?? [];
    return {
      ok: true,
      token: record.token,
      layers: layers.length,
      units: (record.units as { unit?: string; name?: string; value?: number; contribution?: number }[] | null)?.slice(0, 4) ?? null,
      patterns: patterns.map((row) => ({ unit: row.unit, argmax: row.weights.indexOf(Math.max(...row.weights)), length: row.weights.length })),
      lastReadsAs: JSON.stringify(layers.at(-1)?.reads_as ?? null).slice(0, 160),
    };
  };
  const activity = async (nodeId: string) => {
    const outcome = await attempt("instruments", "unitActivity", [nodeId, { units: ["neuron/L1n3", "head/L1h1"], top: 4, rawIndex: 1 }]);
    if (!outcome.ok) return outcome;
    const value = outcome.value as {
      top: { unit: string; peak: number; raw_index: number }[];
      traces: Record<string, number[]>;
      population: { layers: unknown[] } | null;
      scale: unknown;
    };
    return {
      ok: true,
      top: value.top.map((entry) => `${entry.unit}@${entry.raw_index} ${entry.peak}`),
      traces: Object.fromEntries(Object.entries(value.traces).map(([name, trace]) => [name, trace.slice(0, 4)])),
      populationLayers: value.population?.layers.length ?? null,
      scale: value.scale,
    };
  };
  report.units = {
    anatomy: await anatomy(lastNode, false),
    anatomySteered: firstSteered === undefined ? null : await anatomy((firstSteered as { nodeId: string }).nodeId, true),
    top: await attempt("instruments", "unitTop", ["sea", { k: 4 }]),
    read: await attempt("instruments", "unitRead", ["neuron/L0n0", { k: 4 }]),
    activity: await activity(lastNode),
    activitySteered: firstSteered === undefined ? null : await activity((firstSteered as { nodeId: string }).nodeId),
  };
  report.refusals = {
    lensLive: await attempt("instruments", "setLive", ["lens", { enabled: true }]),
    lensReadout: await attempt("instruments", "tokenReadout", ["lens", lastNode, 0, { topK: 1, layers: "all" }]),
  };
  report.deviceLost = deviceLost;
  await backend.unload();
  report.afterUnload = await attempt("sessions", "get", ["default"]);
  return report;
}

/** The in-app fit of one manifold, `detail` (a native folder's corpus, read by the driver), on
 *  the loaded model: the backend's own `manifolds.fit` over a real activation spool and fitting
 *  worker, as the UI's Fit button runs it. Returns the installed archive and its fitted sidecar's
 *  identity fields, for native drowse to check the capture against (`--fit` in the driver). */
export async function fit(settings: AppCheckSettings & { detail: ManifoldInfo }): Promise<Record<string, unknown>> {
  const variant: ModelVariant = settings.model.variants[0];
  const contextTokens = variant.contextProfiles[0].contextTokens;
  const core = variant.packs.find((pack) => pack.kind === "core" && pack.required)!;
  const artifacts: BrowserModelArtifact[] = [];
  for (const manifest of variant.files) artifacts.push(await fetchArtifact(settings.base, "model", manifest));
  for (const manifest of core.files) artifacts.push(await fetchArtifact(settings.base, "core", manifest));
  const melatonin = await import("../src/hosted/runtime/melatonin/melatoninBackend");
  const repository = fitRepository(settings.detail);
  const backend = createMelatoninBrowserModelBackend(melatonin, repository);
  await backend.load({
    model: settings.model,
    variant,
    requiredCorePack: core,
    contextTokens,
    adapter: null,
    artifacts,
    optionalPacks: [],
    activationSpool: new BrowserActivationSpool(),
    signal: new AbortController().signal,
    prefillChunkSize: settings.prefillChunkSize,
    legacyRuntimeIdentitySha256: settings.legacyRuntimeIdentitySha256,
    onDeviceLost: () => undefined,
  });
  const started = performance.now();
  const stages: string[] = [];
  try {
    await backend.request(
      { service: "manifolds", method: "fit", args: [settings.detail.namespace, settings.detail.name, {}] } as RuntimeServiceRequest,
      (event) => {
        const stage = (event as { data?: { stage?: string } }).data?.stage;
        if (stage && stages.at(-1) !== stage) stages.push(stage);
      },
      new AbortController().signal,
    );
  } catch (error) {
    // The fit installs its archive before the backend refreshes its compiler with it; a refresh
    // failure is reported, and the archive is still what the capture check reads.
    if (repository.installed === null) throw error;
    stages.push(`after install: ${failure(error).message}`);
  }
  const fitMs = Math.round(performance.now() - started);
  await backend.unload();
  const archive = repository.installed!;
  const verified = await validateDrowseArchive(archive);
  const fitted = verified.fittedArtifacts[0];
  const sidecar = JSON.parse(new TextDecoder().decode(
    await readVerifiedDrowseArchiveFile(verified, fitted.sidecarPath, new AbortController().signal),
  )) as Record<string, unknown>;
  const bytes = new Uint8Array(await archive.arrayBuffer());
  let binary = "";
  for (let at = 0; at < bytes.length; at += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(at, at + 0x8000));
  }
  return {
    model: settings.model.id,
    manifold: `${settings.detail.namespace}/${settings.detail.name}`,
    fitMs,
    stages,
    modelIdentitySha256: variant.modelIdentitySha256,
    sidecar: Object.fromEntries([
      "capture_version", "capture_render_sha256", "capture_sha256", "baseline_prompts_sha256",
      "model_fingerprint", "context_binding_sha256", "nodes_sha256", "fitted_layers", "fit_policy_version",
    ].map((key) => [key, sidecar[key]])),
    archiveBase64: btoa(binary),
  };
}

/** The attached probe's reading on the last generated token, if the done event carries one. */
function probeScore(done: Record<string, unknown> | undefined): unknown {
  if (done === undefined) return null;
  const text = JSON.stringify(done);
  const at = text.indexOf("app-check");
  return at < 0 ? null : text.slice(Math.max(0, at - 40), at + 160);
}

/** The core-pack compiler alone (no model, no device): each expression composed for melatonin as
 *  the backend composes it, with `probe` attached first, as drowse-core Program JSON. */
export async function compile(settings: AppCheckSettings) {
  const variant: ModelVariant = settings.model.variants[0];
  const core = variant.packs.find((pack) => pack.kind === "core" && pack.required)!;
  const artifacts: BrowserModelArtifact[] = [];
  for (const manifest of core.files) artifacts.push(await fetchArtifact(settings.base, "core", manifest));
  const { BrowserFeasibilityCorePackCompiler } = await import("../src/hosted/runtime/browserCorePack");
  const compiler = await BrowserFeasibilityCorePackCompiler.load({
    model: settings.model,
    variant,
    requiredCorePack: core,
    contextTokens: variant.contextProfiles[0].contextTokens,
    adapter: null,
    artifacts,
    optionalPacks: [],
    activationSpool: {} as ActivationSpool,
    signal: new AbortController().signal,
    prefillChunkSize: settings.prefillChunkSize,
    legacyRuntimeIdentitySha256: settings.legacyRuntimeIdentitySha256,
    onDeviceLost: () => undefined,
  });
  for (const probe of settings.probes ?? []) compiler.attachProbe({ selector: probe.selector, name: probe.name });
  const cases = [];
  for (const expression of settings.expressions) {
    try {
      const steering = compiler.compileMelatonin(expression);
      cases.push({
        expr: expression,
        program_json: steering.program?.toJson() ?? null,
        residualGates: [...steering.residualGates.keys()],
        unitGates: [...steering.unitGates.keys()],
      });
    } catch (error) {
      cases.push({ expr: expression, error: failure(error) });
    }
  }
  return { model: settings.model.id, cases };
}
