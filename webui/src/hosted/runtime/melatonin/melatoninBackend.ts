// The browser model backend on melatonin: a catalog model's verified files loaded into a
// `MelatoninRuntime`, its session's loom generating through the host loop
// (`streamMelatoninGeneration`), and steering compiled by the session's core pack compiler on
// drowse-core (`compileMelatonin`) with its unit gates bound on the loaded model.
//
// Fitting (manifold authoring) runs through `authoringRequest` with this runtime as its port:
// capture as melatonin `read` actions, generation through the host loop, steering bound here.
//
// Not served yet, and refused in their own words: the block-sites surface (unit members'
// replays), lens and SAE instruments, measurement envelopes, forced replay and replay scoring
// (so fitting's template scoring), and position-targeted steering.

import type { RuntimeProgressEvent, RuntimeServiceRequest } from "@stdlogits/drowse/webui/lib/runtime/contracts";
import type { WSGenerateRequest, WSServerMessage, WSSubmitRequest } from "@stdlogits/drowse/webui/lib/types";
import type { SteeringManifoldEntry } from "../steeringExpression";
import { outputTokenLimitForRuntime } from "@stdlogits/drowse/webui/lib/runtime/outputTokenPolicy";
import { runtimeServiceRoute } from "../operationPolicy";
import {
  rejectingBlockSitesBackend,
  UnsupportedBlockError,
  type BrowserBlockSitesBackend,
  type BrowserGenerationPerformance,
  type BrowserGenerationStopReason,
  type BrowserModelBackend,
  type BrowserModelLoadRequest,
  type BrowserModelLoadResult,
} from "../modelBackend";
import { BrowserLoomRuntime, type BrowserGenerationPort } from "../browserLoom";
import type { BrowserManifoldFittingContext } from "../browserManifoldFitting";
import type { BrowserFeasibilityCorePackCompiler, BrowserMelatoninSteering } from "../browserCorePack";
import {
  backendCleanupError,
  backendError,
  browserSession,
  reportLoadProgress,
  throwIfAborted,
} from "../browserBackendSession";
import { BlobWeightSource, MelatoninRuntime } from "./melatoninRuntime";
import { streamMelatoninGeneration, type CompiledMelatoninSteering } from "./melatoninGeneration";

/** The slice of a `MelatoninRuntime` the backend drives (a test hands in a scripted one). */
export type MelatoninBackendRuntime = Pick<
  MelatoninRuntime,
  | "vocabSize" | "maxSequence" | "prefillChunkSize" | "stopTokenIds" | "specialTokenIds" | "baseModel"
  | "renderPrompt" | "stopStrings" | "decode" | "tokenize" | "resetSession" | "forward" | "prepareSteering"
  | "capabilities" | "thinkingProfile" | "unitGates" | "prepareCaptureRows" | "capturePreparedRow" | "free"
>;

/** A fitting request's context on melatonin. */
export type MelatoninAuthoringContext = BrowserManifoldFittingContext<CompiledMelatoninSteering>;

export interface MelatoninBackendOptions {
  drowseVersion: string;
  /** The session's core pack compiler, its installed manifolds included. */
  compilerFor(request: BrowserModelLoadRequest): Promise<BrowserFeasibilityCorePackCompiler>;
  /** Reinstall the session's manifolds after the local repository changed. */
  refreshManifolds?(request: BrowserModelLoadRequest, signal: AbortSignal): Promise<void>;
  /** Load the request's model (default: its verified files as a `BlobWeightSource`). */
  loadRuntime?(request: BrowserModelLoadRequest): Promise<MelatoninBackendRuntime>;
  /** Serve a fitting request (manifold authoring); without it fitting refuses. */
  authoringRequest?(context: MelatoninAuthoringContext): Promise<unknown>;
  /** After a fitting request: reinstall what it changed. */
  refreshAfterAuthoring?(context: MelatoninAuthoringContext): Promise<void>;
  onUnload?(): void;
  now?: () => number;
  createId?: (kind: "generation" | "node") => string;
}

export class MelatoninBackend implements BrowserModelBackend {
  private runtime: MelatoninBackendRuntime | null = null;
  private loom: BrowserLoomRuntime<CompiledMelatoninSteering> | null = null;
  private compiler: BrowserFeasibilityCorePackCompiler | null = null;
  private loadRequest: BrowserModelLoadRequest | null = null;
  private stopRequested = false;
  private performance: BrowserGenerationPerformance = { prefillTokensPerSecond: null, decodeTokensPerSecond: null };
  private readonly bound = new WeakMap<BrowserMelatoninSteering, Promise<CompiledMelatoninSteering>>();
  private readonly unavailableBlockSites = rejectingBlockSitesBackend(
    () => new UnsupportedBlockError("the block-sites surface does not run on melatonin yet"),
  );

  constructor(private readonly options: MelatoninBackendOptions) {
    if (!options.drowseVersion) throw new TypeError("Drowse browser source version is required");
  }

  async load(request: BrowserModelLoadRequest): Promise<BrowserModelLoadResult> {
    if (this.runtime !== null || this.loom !== null) await this.unload();
    reportLoadProgress(request, "runtime_loading", "Loading the model onto the GPU");
    const runtime = await (this.options.loadRuntime ?? loadFromArtifacts)(request);
    try {
      throwIfAborted(request.signal);
      reportLoadProgress(request, "runtime_ready", "Model runtime ready");
      reportLoadProgress(request, "core_pack_preparing", "Preparing response controls");
      const compiler = await this.options.compilerFor(request);
      throwIfAborted(request.signal);
      reportLoadProgress(request, "core_pack_ready", "Response controls ready");
      const capabilities = runtime.capabilities(runtime.baseModel);
      this.loom = new BrowserLoomRuntime<CompiledMelatoninSteering>({
        session: browserSession(request, this.options.now?.(), undefined, capabilities, runtime.thinkingProfile()),
        generation: this.generationPort(runtime),
        drowseVersion: this.options.drowseVersion,
        now: this.options.now,
        createId: this.options.createId,
        maxOutputTokens: outputTokenLimitForRuntime(request.runtimeClass, request.contextTokens),
        compileSteering: (expression, probeRequests) =>
          this.bind(runtime, compiler.compileMelatonin(expression, probeRequests)),
        steeringDelta: (parent, child) => compiler.steeringDelta(parent, child),
        steeringManifolds: () => compiler.steeringManifolds(),
      });
      this.runtime = runtime;
      this.compiler = compiler;
      this.loadRequest = request;
      return { prefillTokensPerSecond: null, decodeTokensPerSecond: null };
    } catch (error) {
      try {
        runtime.free();
        this.clearLoadedState();
      } catch (cleanupError) {
        throw backendCleanupError(error, cleanupError);
      }
      throw error;
    }
  }

  async unload(): Promise<void> {
    this.runtime?.free();
    this.clearLoadedState();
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
    if (runtimeServiceRoute(request) === "fitting") {
      if (this.options.authoringRequest === undefined) {
        throw Object.assign(new Error("Fitting does not run on melatonin yet"), {
          code: "FITTING_UNAVAILABLE", status: 422, recoverable: true,
        });
      }
      const context = this.authoringContext(request, onProgress, signal);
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
    return { ...this.performance };
  }

  async stop(reason: BrowserGenerationStopReason = "internal"): Promise<void> {
    if (this.loom === null) {
      this.stopRequested = true;
      return;
    }
    await this.loom.stop(reason === "user");
  }

  steeringManifolds(): readonly SteeringManifoldEntry[] | null {
    return this.loom?.installedSteeringManifolds() ?? null;
  }

  blockSites(): BrowserBlockSitesBackend {
    return this.unavailableBlockSites;
  }

  /** Fitting's port: capture rows read through melatonin `read` actions, generations through the
   *  host loop, steering compiled by the session's compiler and bound on the loaded model. */
  private authoringContext(
    request: RuntimeServiceRequest,
    onProgress: (event: RuntimeProgressEvent) => void,
    signal: AbortSignal,
  ): MelatoninAuthoringContext {
    const runtime = this.runtime;
    const compiler = this.compiler;
    if (runtime === null || compiler === null) throw backendError("MODEL_NOT_LOADED", "No browser model session is loaded");
    const generation = this.generationPort(runtime);
    return {
      request,
      loadRequest: this.requireLoadRequest(),
      runtime: {
        prepareCaptureRows: (rows) => runtime.prepareCaptureRows(rows),
        capturePreparedRow: (row) => runtime.capturePreparedRow(row),
        tokenizeText: async (text) => runtime.tokenize(text),
        streamGeneration: (plan, onToken) => generation.streamGeneration(plan, onToken),
      },
      onProgress,
      signal,
      compileSteering: (expression) => this.bind(runtime, compiler.compileMelatonin(expression)),
    };
  }

  /** The loom's generation port over `runtime`: the host loop, with the backend's stop flag. */
  private generationPort(runtime: MelatoninBackendRuntime): BrowserGenerationPort<CompiledMelatoninSteering> {
    const capabilities = runtime.capabilities(runtime.baseModel);
    return {
      streamGeneration: async (plan, onToken) => {
        this.stopRequested = false;
        const result = await streamMelatoninGeneration(runtime, plan, onToken, () => this.stopRequested);
        this.performance = {
          prefillTokensPerSecond: result.prefillTokensPerSecond,
          decodeTokensPerSecond: result.decodeTokensPerSecond,
        };
        return result;
      },
      stop: async () => {
        this.stopRequested = true;
      },
      runtimeCapabilities: () => capabilities,
      tokenizeText: async (text) => runtime.tokenize(text),
      decodeTokens: async (tokenIds) => runtime.decode(tokenIds),
      renderPromptTokenIds: async (plan) => runtime.renderPrompt(plan).ids,
    };
  }

  /** A compiled steering with its unit gates bound on the loaded model, once per program. */
  private bind(runtime: MelatoninBackendRuntime, steering: BrowserMelatoninSteering): Promise<CompiledMelatoninSteering> {
    const cached = this.bound.get(steering);
    if (cached !== undefined) return cached;
    const bound = runtime.unitGates(steering.unitGates).then((units): CompiledMelatoninSteering => ({
      program: steering.program,
      gates: { units, residual: steering.residualGates },
      activeRole: steering.activeRole,
      steeringExpression: steering.steeringExpression,
      steeringParts: steering.steeringParts,
      steeringTerms: steering.steeringTerms,
      steeringDepth: steering.steeringDepth,
    }));
    bound.catch(() => this.bound.delete(steering));
    this.bound.set(steering, bound);
    return bound;
  }

  private clearLoadedState(): void {
    this.runtime = null;
    this.compiler = null;
    this.loom = null;
    this.loadRequest = null;
    this.options.onUnload?.();
  }

  private requireLoom(): BrowserLoomRuntime<CompiledMelatoninSteering> {
    if (this.loom === null) throw backendError("MODEL_NOT_LOADED", "No browser model session is loaded");
    return this.loom;
  }

  private requireLoadRequest(): BrowserModelLoadRequest {
    if (this.loadRequest === null) throw backendError("MODEL_NOT_LOADED", "No browser model session is loaded");
    return this.loadRequest;
  }
}

/** The request's verified files, by catalog path, as melatonin's weight source. */
async function loadFromArtifacts(request: BrowserModelLoadRequest): Promise<MelatoninRuntime> {
  const files = new Map<string, Blob>();
  for (const artifact of request.artifacts) files.set(artifact.manifest.path, artifact.file);
  return MelatoninRuntime.load(new BlobWeightSource(files), {
    maxSequence: request.contextTokens,
    prefillChunkSize: request.prefillChunkSize ?? 512,
    signal: request.signal,
    onProgress: (progress) => request.onProgress?.({
      event: "progress",
      data: { kind: "model_load", phase: "weights_streaming", message: "Loading model weights", progress },
    } as RuntimeProgressEvent),
  });
}
