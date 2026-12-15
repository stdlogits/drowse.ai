import type {
  RuntimeProgressEvent,
  RuntimeServiceRequest,
} from "@stdlogits/drowse/webui/lib/runtime/contracts";
import type {
  ProbeRequest,
  WSGenerateRequest,
  WSServerMessage,
  WSSubmitRequest,
} from "@stdlogits/drowse/webui/lib/types";
import { BrowserLoomRuntime, type BrowserGenerationPort } from "./browserLoom";
import {
  rejectingBlockSitesBackend,
  UnsupportedBlockError,
  type BlockSitesCapabilities,
  type BrowserBlockSitesBackend,
  type BrowserGenerationPerformance,
  type BrowserGenerationStopReason,
  type BrowserModelBackend,
  type BrowserModelLoadRequest,
  type BrowserModelLoadResult,
} from "./modelBackend";
import { runtimeServiceRoute } from "./operationPolicy";
import type { StructuredHookProgramBuffers } from "./structuredHookProgram";
import type { SteeringManifoldEntry } from "./steeringExpression";
import { DrowseWebLlmRuntime, type DrowseWebLlmModule } from "./webLlmEngine";
import { webLlmBlockSitesBackend, type WebLlmBlockSitesDevice } from "./webLlmBlockSites";
import type { WebLlmCaptureRuntimePort } from "./webLlmActivationCapture";
import type { BrowserInstrumentRuntime } from "./browserInstrumentRuntime";
import { BrowserUnitsService } from "./units/unitsService";
import { sTokenResolver } from "./units/packSource";
import { geometryGateScores, type WebLlmRuntimeCapabilities, type WebLlmThinkingProfile } from "./webLlmGeneration";
import { outputTokenLimitForRuntime } from "@stdlogits/drowse/webui/lib/runtime/outputTokenPolicy";
import {
  backendCleanupError,
  backendError,
  browserSession,
  reportLoadProgress,
  throwIfAborted,
} from "./browserBackendSession";

interface DrowseWebLlmRuntimePort extends BrowserGenerationPort, WebLlmCaptureRuntimePort {
  load(request: BrowserModelLoadRequest): Promise<BrowserModelLoadResult>;
  unload(): Promise<void>;
  runtimeCapabilities(): WebLlmRuntimeCapabilities;
  thinkingProfileForSession(): WebLlmThinkingProfile | null;
  tokenizeText(text: string): Promise<number[]>;
  decodeTokens(tokenIds: readonly number[]): Promise<string>;
  /** Each id's own text (`decode([id])`). */
  tokenTexts(tokenIds: readonly number[]): Promise<string[]>;
  resolveJlensTokenDirections(
    bindingId: string,
    layerIndices: readonly number[],
    tokenIds: readonly number[],
  ): Promise<Float32Array>;
  generationPerformance(): BrowserGenerationPerformance;
  /** Hook ABI v6's attested surface, or null when the loaded library predates it. */
  blockSitesCapabilities?(): BlockSitesCapabilities | null;
  /** The loaded model's block-sites bridge (replay, residents), or null without one. */
  blockSitesDevice?(): WebLlmBlockSitesDevice | null;
}

export interface BrowserAuthoringRequestContext {
  request: RuntimeServiceRequest;
  loadRequest: BrowserModelLoadRequest;
  runtime: DrowseWebLlmRuntimePort;
  onProgress: (event: RuntimeProgressEvent) => void;
  signal: AbortSignal;
  compileSteering?: (expression: string) => Promise<StructuredHookProgramBuffers>;
}

export interface BrowserSteeringCompileContext {
  expression: string;
  loadRequest: BrowserModelLoadRequest;
  probeRequests?: readonly ProbeRequest[];
}

export interface BrowserSteeringDeltaContext {
  parent: string | null;
  child: string | null;
  loadRequest: BrowserModelLoadRequest;
}

export interface DrowseWebLlmBackendOptions {
  drowseVersion: string;
  runtime?: DrowseWebLlmRuntimePort;
  compileSteering?: (
    context: BrowserSteeringCompileContext,
  ) => Promise<StructuredHookProgramBuffers> | StructuredHookProgramBuffers;
  steeringDelta?: (context: BrowserSteeringDeltaContext) => string;
  /** The installed manifolds the session's compiler resolves bare atoms against. */
  steeringManifolds?: (loadRequest: BrowserModelLoadRequest) => readonly SteeringManifoldEntry[];
  prepareLoad?: (
    request: BrowserModelLoadRequest,
  ) => Promise<BrowserInstrumentRuntime> | BrowserInstrumentRuntime;
  authoringRequest?: (context: BrowserAuthoringRequestContext) => Promise<unknown>;
  refreshAfterAuthoring?: (context: BrowserAuthoringRequestContext) => Promise<void>;
  refreshManifolds?: (
    loadRequest: BrowserModelLoadRequest,
    signal: AbortSignal,
  ) => Promise<void>;
  onUnload?: () => void;
  now?: () => number;
  createId?: (kind: "generation" | "node") => string;
}

export class DrowseWebLlmBackend implements BrowserModelBackend {
  private readonly runtime: DrowseWebLlmRuntimePort;
  private readonly options: DrowseWebLlmBackendOptions;
  private loom: BrowserLoomRuntime | null = null;
  private loadRequest: BrowserModelLoadRequest | null = null;
  /** Aborts the units members' pack reads when the model unloads. */
  private unitsAbort: AbortController | null = null;

  constructor(module: DrowseWebLlmModule, options: DrowseWebLlmBackendOptions) {
    if (!options.drowseVersion) throw new TypeError("Drowse browser source version is required");
    this.runtime = options.runtime ?? new DrowseWebLlmRuntime(module);
    this.options = options;
  }

  async load(request: BrowserModelLoadRequest): Promise<BrowserModelLoadResult> {
    if (this.loom !== null || this.loadRequest !== null) await this.unload();
    const result = await this.runtime.load(request);
    try {
      if (request.signal.aborted) {
        throw request.signal.reason ?? new DOMException("Model loading was cancelled", "AbortError");
      }
      reportLoadProgress(request, "runtime_ready", "Model runtime ready");
      let instruments: BrowserInstrumentRuntime | undefined;
      if (this.options.prepareLoad !== undefined) {
        reportLoadProgress(
          request,
          "workbench_preparing",
          "Preparing response controls and insights",
        );
        instruments = await this.options.prepareLoad(request);
        request.signal.throwIfAborted();
        reportLoadProgress(request, "workbench_ready", "Workbench ready");
      }
      const loom = new BrowserLoomRuntime({
        session: browserSession(
          request,
          this.options.now?.(),
          instruments,
          this.runtime.runtimeCapabilities(),
          this.runtime.thinkingProfileForSession(),
        ),
        generation: this.runtime,
        drowseVersion: this.options.drowseVersion,
        now: this.options.now,
        createId: this.options.createId,
        maxOutputTokens: outputTokenLimitForRuntime(request.runtimeClass, request.contextTokens),
        ...(instruments ? { instruments } : {}),
        ...(instruments ? { probeHashes: () => instruments.probeHashes() } : {}),
        ...(this.options.compileSteering
          ? {
              compileSteering: async (expression: string, probeRequests?: readonly ProbeRequest[]) =>
                this.boundProgram(await this.options.compileSteering!({
                  expression,
                  loadRequest: request,
                  ...(probeRequests === undefined ? {} : { probeRequests }),
                })),
            }
          : {}),
        ...(this.options.steeringDelta
          ? {
              steeringDelta: (parent: string | null, child: string | null) =>
                this.options.steeringDelta!({ parent, child, loadRequest: request }),
            }
          : {}),
        ...(this.options.steeringManifolds
          ? { steeringManifolds: () => this.options.steeringManifolds!(request) }
          : {}),
      });
      this.loom = loom;
      this.loadRequest = request;
      if (instruments) {
        await this.configureUnits(request, instruments, loom);
        // The session names the units family once its members are configured.
        loom.refreshInstrumentSession();
      }
      return result;
    } catch (error) {
      try {
        await this.runtime.unload();
        this.clearLoadedState();
      } catch (cleanupError) {
        throw backendCleanupError(error, cleanupError);
      }
      throw error;
    }
  }

  async unload(): Promise<void> {
    await this.runtime.unload();
    this.clearLoadedState();
  }

  private readonly v4BlockSites = rejectingBlockSitesBackend(
    () => new UnsupportedBlockError("the loaded model library predates hook ABI block-sites-v6"),
  );
  private blockSitesSurface: {
    capabilities: BlockSitesCapabilities;
    backend: BrowserBlockSitesBackend;
  } | null = null;

  /** Every program a generation installs or a replay runs leaves the compiler here: one with a
   *  unit section is bound to the loaded library first, which fills each tapped head's gram
   *  (`G_h`, B1 §2.2; install and replay refuse an unbound one with TAP_GRAMS_UNBOUND). */
  private async boundProgram(
    program: StructuredHookProgramBuffers,
  ): Promise<StructuredHookProgramBuffers> {
    return program.unitMeta === undefined
      ? program
      : this.blockSites().bindStructuredProgram(program);
  }

  blockSites(): BrowserBlockSitesBackend {
    const capabilities = this.runtime.blockSitesCapabilities?.() ?? null;
    if (capabilities === null) return this.v4BlockSites;
    if (this.blockSitesSurface?.capabilities !== capabilities) {
      this.blockSitesSurface = {
        capabilities,
        backend: webLlmBlockSitesBackend(capabilities, this.runtime.blockSitesDevice?.() ?? null),
      };
    }
    return this.blockSitesSurface.backend;
  }

  /** The units members over the loaded library (B5's host ports): its block sites, the
   *  session's packs through the instrument runtime's compiler, the engine's tokenizer and the
   *  loom's node replays. The instrument runtime hands the compiler its unit source too. */
  private async configureUnits(
    request: BrowserModelLoadRequest,
    instruments: BrowserInstrumentRuntime,
    loom: BrowserLoomRuntime,
  ): Promise<void> {
    this.unitsAbort = new AbortController();
    const packs = instruments.unitsPackSource(request.model.id, this.unitsAbort.signal);
    const runtime = this.runtime;
    await instruments.configureUnits(new BrowserUnitsService({
      modelId: request.model.id,
      blockSites: () => this.blockSites(),
      packs: () => packs,
      tokenTexts: (tokenIds) => runtime.tokenTexts(tokenIds),
      resolveToken: sTokenResolver(runtime, () => this.blockSites().capabilities()?.vocabSize ?? 0),
      resolveSelector: (selector) => instruments.selectorDirections(selector),
      replay: () => loom.unitsNodeReplay(),
      geometryGateScores,
    }));
  }

  private clearLoadedState(): void {
    this.unitsAbort?.abort(new DOMException("The browser model was unloaded", "AbortError"));
    this.unitsAbort = null;
    this.loom = null;
    this.loadRequest = null;
    this.options.onUnload?.();
  }

  async refreshManifolds(signal: AbortSignal): Promise<void> {
    throwIfAborted(signal);
    await this.options.refreshManifolds?.(this.requireLoadRequest(), signal);
    throwIfAborted(signal);
    this.requireLoom().refreshInstrumentSession();
  }

  async request(
    request: RuntimeServiceRequest,
    onProgress: (event: RuntimeProgressEvent) => void,
    signal: AbortSignal,
  ): Promise<unknown> {
    throwIfAborted(signal);
    let result: unknown;
    if (isBrowserAuthoringRequest(request) && this.options.authoringRequest) {
      const context: BrowserAuthoringRequestContext = {
        request,
        loadRequest: this.requireLoadRequest(),
        runtime: this.runtime,
        onProgress,
        signal,
        ...(this.options.compileSteering
          ? {
              compileSteering: async (expression: string) =>
                this.boundProgram(await this.options.compileSteering!({
                  expression,
                  loadRequest: this.requireLoadRequest(),
                })),
            }
          : {}),
      };
      result = await this.options.authoringRequest(context);
      await this.options.refreshAfterAuthoring?.(context);
      this.requireLoom().refreshInstrumentSession();
    } else {
      result = await this.requireLoom().request(request, onProgress);
    }
    throwIfAborted(signal);
    return result;
  }

  async generate(
    request: WSSubmitRequest | WSGenerateRequest,
    emit: (message: WSServerMessage) => void | Promise<void>,
    onAdmitted: () => void = () => undefined,
  ): Promise<BrowserGenerationPerformance | void> {
    const generation = this.requireLoom().generate(request, emit);
    onAdmitted();
    await generation;
    if (
      request.type === "submit" && request.text !== null &&
      request.text !== undefined && request.generated_role == null
    ) return;
    return this.runtime.generationPerformance();
  }

  stop(reason: BrowserGenerationStopReason = "internal"): Promise<void> {
    if (this.loom === null) return this.runtime.stop();
    return this.loom.stop(reason === "user");
  }

  steeringManifolds(): readonly SteeringManifoldEntry[] | null {
    return this.loom?.installedSteeringManifolds() ?? null;
  }

  private requireLoom(): BrowserLoomRuntime {
    if (!this.loom) {
      throw backendError("MODEL_NOT_LOADED", "No browser model session is loaded");
    }
    return this.loom;
  }

  private requireLoadRequest(): BrowserModelLoadRequest {
    if (!this.loadRequest) {
      throw backendError("MODEL_NOT_LOADED", "No browser model session is loaded");
    }
    return this.loadRequest;
  }
}


function isBrowserAuthoringRequest(request: RuntimeServiceRequest): boolean {
  return runtimeServiceRoute(request) === "fitting";
}
