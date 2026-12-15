import {
  rejectingBlockSitesBackend,
  type BrowserModelLoadRequest,
  type BrowserModelBackend,
} from "./modelBackend";
import type {
  BrowserManifoldArtifactPort,
  BrowserManifoldFittingDependencies,
} from "./browserManifoldFitting";
import { BrowserManifoldFitting } from "./browserManifoldFitting";
import { BrowserFeasibilityCorePackCompiler } from "./browserCorePack";
import { BrowserInstrumentRuntime } from "./browserInstrumentRuntime";
import { browserArtifactProducer } from "./buildProvenance";
import type { LensBand } from "./units/lensReads";

export { BROWSER_MODEL_BACKEND_INTEGRATED } from "./integrationFlags";

/** The melatonin backend's module, loaded lazily: it carries melatonin's package and wasm. */
export type MelatoninBackendModule = typeof import("./melatonin/melatoninBackend");

export function compilerBackedFittingDependencies(
  compilerFor: (
    loadRequest: BrowserModelLoadRequest,
  ) => Promise<BrowserFeasibilityCorePackCompiler>,
): Pick<BrowserManifoldFittingDependencies, "loadWhiteners" | "loadExactSae" | "validateFittedPack"> {
  return {
    async loadWhiteners(loadRequest) {
      return (await compilerFor(loadRequest)).fittingWhiteners();
    },
    async loadExactSae(loadRequest, selector) {
      return (await compilerFor(loadRequest)).exactSaeFitting(selector);
    },
    async validateFittedPack(loadRequest, archive) {
      await (await compilerFor(loadRequest)).withInstalledManifolds([archive], loadRequest.signal);
    },
  };
}

export function createLazyBrowserModelBackend(
  loadModule: () => Promise<MelatoninBackendModule>,
  artifacts: BrowserManifoldArtifactPort,
  options: BrowserModelBackendOptions = {},
): BrowserModelBackend {
  let backend: BrowserModelBackend | null = null;
  let pending: Promise<BrowserModelBackend> | null = null;
  const getBackend = (): Promise<BrowserModelBackend> => {
    if (backend !== null) return Promise.resolve(backend);
    if (pending !== null) return pending;
    pending = loadModule()
      .then((module) => {
        backend = createMelatoninBrowserModelBackend(module, artifacts, options);
        return backend;
      })
      .catch((error) => {
        pending = null;
        throw error;
      });
    return pending;
  };
  return {
    async load(request) {
      return (await getBackend()).load(request);
    },
    async unload() {
      if (backend !== null) await backend.unload();
      else if (pending !== null) await (await pending).unload();
    },
    async refreshManifolds(signal) {
      await (await getBackend()).refreshManifolds(signal);
    },
    async request(request, onProgress, signal) {
      return (await getBackend()).request(request, onProgress, signal);
    },
    async generate(request, emit, onAdmitted) {
      return (await getBackend()).generate(request, emit, onAdmitted);
    },
    async stop(reason) {
      if (backend !== null) await backend.stop(reason);
      else if (pending !== null) await (await pending).stop(reason);
    },
    blockSites() {
      return backend?.blockSites() ?? notLoadedBlockSites;
    },
  };
}

const notLoadedBlockSites = rejectingBlockSitesBackend(() =>
  Object.assign(new Error("No browser model session is loaded"), {
    code: "MODEL_NOT_LOADED",
    status: 409,
    recoverable: true,
  }),
);

/** Backend options a harness sets; the app passes none. */
export interface BrowserModelBackendOptions {
  /** The S→R crossover band of the units reads (native `session.lens.band`; default 0.15–0.35). */
  readonly lensBand?: LensBand;
}

/** The app's backend: melatonin running the model, the session's core pack compiler (its
 *  installed manifolds included) compiling steering and serving the instruments, fitting
 *  writing to the local manifold repository. */
export function createMelatoninBrowserModelBackend(
  module: MelatoninBackendModule,
  artifacts: BrowserManifoldArtifactPort,
  options: BrowserModelBackendOptions = {},
): BrowserModelBackend {
  const producer = browserArtifactProducer();
  type CompilerEntry = {
    artifactSignature: string;
    compiler: BrowserFeasibilityCorePackCompiler;
  };
  const compilers = new WeakMap<BrowserModelLoadRequest, CompilerEntry>();
  let activeLoadRequest: BrowserModelLoadRequest | null = null;
  let activeCompiler: CompilerEntry | null = null;
  let activeInstruments: BrowserInstrumentRuntime | null = null;
  const loadCompiler = async (
    loadRequest: BrowserModelLoadRequest,
    signal: AbortSignal,
  ): Promise<CompilerEntry> => {
    const installed = await installedManifoldIndex(artifacts, signal);
    const request = signal === loadRequest.signal ? loadRequest : { ...loadRequest, signal };
    return withInstalledManifoldArchives(artifacts, installed.ids, signal, async (archives) => ({
      artifactSignature: installed.signature,
      compiler: await BrowserFeasibilityCorePackCompiler.load(request, {
        installedManifoldArchives: archives,
      }),
    }));
  };
  const compilerEntryFor = async (
    loadRequest: BrowserModelLoadRequest,
  ): Promise<CompilerEntry> => {
    if (loadRequest === activeLoadRequest && activeCompiler !== null) {
      return activeCompiler;
    }
    let cached = compilers.get(loadRequest);
    if (cached === undefined) {
      cached = await loadCompiler(loadRequest, loadRequest.signal);
      compilers.set(loadRequest, cached);
    }
    return cached;
  };
  const compilerFor = async (
    loadRequest: BrowserModelLoadRequest,
  ): Promise<BrowserFeasibilityCorePackCompiler> => {
    return (await compilerEntryFor(loadRequest)).compiler;
  };
  const refreshCompiler = async (
    loadRequest: BrowserModelLoadRequest,
    signal: AbortSignal,
  ): Promise<BrowserFeasibilityCorePackCompiler> => {
    if (loadRequest !== activeLoadRequest || activeCompiler === null) {
      throw backendError(
        "STEERING_COMPILER_UNAVAILABLE",
        "The verified core pack has not been loaded for this browser session",
      );
    }
    const installed = await installedManifoldIndex(artifacts, signal);
    const compiler = activeCompiler.compiler;
    const next = await withInstalledManifoldArchives(artifacts, installed.ids, signal, async (archives) => ({
      artifactSignature: installed.signature,
      compiler: await compiler.withInstalledManifolds(archives, signal),
    }));
    signal.throwIfAborted();
    await activeInstruments?.replaceCompiler(next.compiler);
    activeCompiler = next;
    compilers.set(loadRequest, next);
    return next.compiler;
  };
  let fitting: BrowserManifoldFitting | null = null;
  return new module.MelatoninBackend({
    drowseVersion: producer.drowseVersion,
    async compilerFor(loadRequest) {
      const entry = await compilerEntryFor(loadRequest);
      activeLoadRequest = loadRequest;
      activeCompiler = entry;
      return entry.compiler;
    },
    instrumentsFor(loadRequest, compiler, resolver) {
      activeInstruments = new BrowserInstrumentRuntime(
        compiler,
        resolver,
        loadRequest.variant.contextProfiles.find(
          (profile) => profile.contextTokens === loadRequest.contextTokens,
        )?.bindingSha256 ?? null,
        options.lensBand,
      );
      return activeInstruments;
    },
    onUnload() {
      fitting?.dispose();
      fitting = null;
      activeLoadRequest = null;
      activeCompiler = null;
      activeInstruments = null;
    },
    authoringRequest(context) {
      fitting ??= new BrowserManifoldFitting(artifacts, producer, {
        ...compilerBackedFittingDependencies(compilerFor),
        allowAutomaticTopologyDiscovery: false,
      });
      return fitting.request(context);
    },
    async refreshAfterAuthoring(context) {
      if (!refreshesInstalledManifolds(context.request)) return;
      return refreshCompiler(context.loadRequest, context.signal);
    },
    refreshManifolds: refreshCompiler,
  });
}

function refreshesInstalledManifolds(request: { service: string; method: string }): boolean {
  return request.service === "manifolds" && request.method === "fit" ||
    request.service === "profiles" && request.method === "extract";
}

async function installedManifoldIndex(
  artifacts: BrowserManifoldArtifactPort,
  signal: AbortSignal,
): Promise<{ signature: string; ids: string[] }> {
  signal.throwIfAborted();
  const result = await artifacts.request(
    { service: "manifolds", method: "drowseArchiveList", args: [] },
    () => undefined,
  );
  if (!isRecord(result) || !Array.isArray(result.packs)) {
    throw backendError("ARTIFACT_REPOSITORY_INVALID", "The local manifold repository returned an invalid index");
  }
  const packs = result.packs.map((value) => {
    if (
      !isRecord(value) || typeof value.id !== "string" ||
      !Number.isSafeInteger(value.installedAt) || Number(value.installedAt) < 0
    ) {
      throw backendError("ARTIFACT_REPOSITORY_INVALID", "The local manifold repository returned an invalid entry");
    }
    return { id: value.id, installedAt: Number(value.installedAt) };
  }).sort((left, right) => left.id.localeCompare(right.id));
  return { signature: JSON.stringify(packs), ids: packs.map((pack) => pack.id) };
}

async function installedManifoldArchives(
  artifacts: BrowserManifoldArtifactPort,
  ids: readonly string[],
  signal: AbortSignal,
): Promise<Blob[]> {
  const archives: Blob[] = [];
  for (const id of ids) {
    signal.throwIfAborted();
    const archive = await artifacts.request(
      { service: "manifolds", method: "drowseArchiveExport", args: [id] },
      () => undefined,
    );
    if (!(archive instanceof Blob)) {
      throw backendError(
        "ARTIFACT_REPOSITORY_INVALID",
        `The local manifold repository could not read ${id}`,
      );
    }
    archives.push(archive);
  }
  return archives;
}

export async function withInstalledManifoldArchives<T>(
  artifacts: BrowserManifoldArtifactPort,
  ids: readonly string[],
  signal: AbortSignal,
  consumer: (archives: readonly Blob[]) => Promise<T>,
): Promise<T> {
  if (artifacts.withDrowseArchiveArchives !== undefined) {
    return artifacts.withDrowseArchiveArchives(ids, signal, consumer);
  }
  return consumer(await installedManifoldArchives(artifacts, ids, signal));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function backendError(code: string, message: string): Error & {
  code: string;
  status: number;
  recoverable: boolean;
} {
  return Object.assign(new Error(message), { code, status: 409, recoverable: true });
}
