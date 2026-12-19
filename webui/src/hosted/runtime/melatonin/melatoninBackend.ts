// The browser model backend on melatonin: a catalog model's verified files loaded into a
// `MelatoninRuntime`, its session's loom generating through the host loop
// (`streamMelatoninGeneration`), and steering compiled by the session's core pack compiler on
// drowse-core (`compileMelatonin`) with its unit gates bound on the loaded model.
//
// Fitting (manifold authoring) runs through `authoringRequest` with this runtime as its port:
// capture as melatonin `read` actions, generation through the host loop, template scoring
// teacher-forced (`scoreSequences`), steering bound here.
//
// The session's instruments (profiles, probes, manifolds, instrument packs read on the CPU) serve
// through a `BrowserInstrumentRuntime` over the same compiler. A lost device or an uncaptured
// out-of-memory error reaches the worker through the load request's `onDeviceLost`.
//
// The units members (anatomy, activity, attention patterns, unit reads) run on the block-sites
// surface over the loaded model (`melatoninBlockSitesBackend`), through a units service whose
// program source also gives the compiler its unit atoms; a model without unit sites keeps the
// core pack's unit source for steering. Unit activity runs on drowse-core's replay reducers.
//
// Each generation measures what the session's instruments read (`instrumentFamilies.ts`): the
// attached probes' readings per token and in the reply's aggregate, as drowse's measurement
// envelopes.
//
// The live R-lens and SAE readouts run on the loaded model's resident lens matrices and SAE
// encoder (`residentReadouts.ts`), freed with the model.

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
import type { BrowserInstrumentRuntime } from "../browserInstrumentRuntime";
import type { BrowserJlensRuntimeResolver } from "../browserInstrumentPacks";
import {
  backendCleanupError,
  backendError,
  browserSession,
  reportLoadProgress,
  throwIfAborted,
} from "../browserBackendSession";
import { BlobWeightSource, MelatoninRuntime } from "./melatoninRuntime";
import { streamMelatoninGeneration, type CompiledMelatoninSteering } from "./melatoninGeneration";
import { melatoninUnitSource } from "./unitSource";
import {
  melatoninBlockSitesBackend,
  melatoninBlockSpec,
  melatoninReplayProgram,
} from "./blockSites";
import { BrowserUnitsService, type UnitsNodeReplayPort } from "../units/unitsService";
import { sTokenResolver } from "../units/packSource";
import { scoreSequences, type SequenceScoringRequest } from "./sequenceScoring";
import { loadDrowseCore } from "../drowseCore";
import { generationMeasurements, probeGateSource } from "./instrumentFamilies";
import { ResidentReadouts } from "./residentReadouts";
import type { ProbeRequest } from "@stdlogits/drowse/webui/lib/types";

/** The slice of a `MelatoninRuntime` the backend drives (a test hands in a scripted one). */
export type MelatoninBackendRuntime = Pick<
  MelatoninRuntime,
  | "vocabSize" | "maxSequence" | "prefillChunkSize" | "stopTokenIds" | "specialTokenIds" | "baseModel"
  | "renderPrompt" | "stopStrings" | "decode" | "tokenize" | "resetSession" | "forward" | "prepareSteering"
  | "capabilities" | "thinkingProfile" | "unitGates" | "prepareCaptureRows" | "capturePreparedRow" | "free"
  | "unembeddingRows"
> & Partial<Pick<MelatoninRuntime, "context" | "model" | "modelConfig" | "contentSkipIds">>;

/** A fitting request's context on melatonin. */
export type MelatoninAuthoringContext = BrowserManifoldFittingContext<CompiledMelatoninSteering>;

export interface MelatoninBackendOptions {
  drowseVersion: string;
  /** The session's core pack compiler, its installed manifolds included. */
  compilerFor(request: BrowserModelLoadRequest): Promise<BrowserFeasibilityCorePackCompiler>;
  /** The session's instruments over `compiler` (profiles, probes, manifolds, instrument packs);
   *  without it the loom serves none. `resolver` reads tokens and unembedding rows off the model. */
  instrumentsFor?(
    request: BrowserModelLoadRequest,
    compiler: BrowserFeasibilityCorePackCompiler,
    resolver: BrowserJlensRuntimeResolver,
  ): BrowserInstrumentRuntime;
  /** Reinstall the session's manifolds after the local repository changed: the compiler that
   *  now serves the session (its instruments already moved onto it). */
  refreshManifolds?(request: BrowserModelLoadRequest, signal: AbortSignal): Promise<BrowserFeasibilityCorePackCompiler>;
  /** Load the request's model (default: its verified files as a `BlobWeightSource`). */
  loadRuntime?(request: BrowserModelLoadRequest): Promise<MelatoninBackendRuntime>;
  /** Serve a fitting request (manifold authoring); without it fitting refuses. */
  authoringRequest?(context: MelatoninAuthoringContext): Promise<unknown>;
  /** After a fitting request: reinstall what it changed (the new compiler, when it did). */
  refreshAfterAuthoring?(context: MelatoninAuthoringContext): Promise<BrowserFeasibilityCorePackCompiler | void>;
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
  private releaseDevice: (() => void) | null = null;
  private resolver: BrowserJlensRuntimeResolver | null = null;
  private instruments: BrowserInstrumentRuntime | null = null;
  private readouts: ResidentReadouts | null = null;
  private performance: BrowserGenerationPerformance = { prefillTokensPerSecond: null, decodeTokensPerSecond: null };
  private readonly bound = new WeakMap<BrowserMelatoninSteering, Promise<CompiledMelatoninSteering>>();
  private readonly unavailableBlockSites = rejectingBlockSitesBackend(
    () => new UnsupportedBlockError("the loaded model's engine does not serve unit sites"),
  );
  private blockSitesBackend: BrowserBlockSitesBackend | null = null;
  private unitsAbort: AbortController | null = null;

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
      const resolver: BrowserJlensRuntimeResolver = {
        tokenizeText: async (text) => runtime.tokenize(text),
        vocabularySize: () => runtime.vocabSize,
        decodeTokens: async (tokenIds) => runtime.decode(tokenIds),
        unembeddingRows: (tokenIds) => runtime.unembeddingRows(tokenIds),
      };
      const instruments = this.options.instrumentsFor?.(request, compiler, resolver);
      const blockSites = runtime.model !== undefined && runtime.context !== undefined
        ? await melatoninBlockSites(runtime as MelatoninBackendRuntime & Pick<MelatoninRuntime, "model" | "context">)
        : null;
      throwIfAborted(request.signal);
      this.blockSitesBackend = blockSites;
      const readouts = runtime.model === undefined
        ? null
        : new ResidentReadouts(runtime.model, () => (this.compiler ?? compiler).instrumentRegistry());
      this.readouts = readouts;
      instruments?.configureReadouts(readouts === null ? null : {
        lens: true,
        sae: true,
        release: (family) => readouts.release(family),
      });
      // Gates on attached lens and SAE probes read them through their families on this model.
      compiler.setProbeGates(probeGateSource({
        compiler: () => this.compiler ?? compiler,
        model: runtime.model ?? null,
        readouts: () => this.readouts,
      }));
      // Unit atoms compile from the core pack's neutral unit statistics and the loaded weights
      // (the compiler carries the source across manifold refreshes); the units service replaces
      // it below on a model with unit sites.
      if (instruments !== undefined && runtime.model !== undefined) {
        compiler.setUnitSource(
          await melatoninUnitSource(runtime.model, instruments.unitsPackSource(request.model.id, request.signal), {
            modelId: request.model.id,
            resolveToken: sTokenResolver(
              {
                tokenizeText: async (text) => runtime.tokenize(text),
                tokenTexts: async (tokenIds) => tokenIds.map((id) => runtime.decode([id])),
              },
              () => runtime.vocabSize,
            ),
          }),
        );
        throwIfAborted(request.signal);
      }
      this.loom = new BrowserLoomRuntime<CompiledMelatoninSteering>({
        session: browserSession(request, this.options.now?.(), undefined, capabilities, runtime.thinkingProfile()),
        generation: this.generationPort(runtime),
        drowseVersion: this.options.drowseVersion,
        now: this.options.now,
        createId: this.options.createId,
        maxOutputTokens: outputTokenLimitForRuntime(request.runtimeClass, request.contextTokens),
        // Through `this.compiler`: a manifold refresh replaces the session's compiler.
        compileSteering: async (expression, probeRequests) =>
          this.bind(runtime, await this.compile(expression, probeRequests)),
        steeringDelta: (parent, child) => this.requireCompiler().steeringDelta(parent, child),
        steeringManifolds: () => this.requireCompiler().steeringManifolds(),
        ...(instruments === undefined ? {} : { instruments }),
      });
      if (instruments !== undefined && blockSites !== null) {
        await this.configureUnits(request, runtime, instruments, this.loom);
        throwIfAborted(request.signal);
      }
      this.runtime = runtime;
      this.compiler = compiler;
      this.loadRequest = request;
      this.resolver = resolver;
      this.instruments = instruments ?? null;
      this.releaseDevice = watchDevice(runtime, request);
      return { prefillTokensPerSecond: null, decodeTokensPerSecond: null };
    } catch (error) {
      try {
        this.readouts?.free();
        runtime.free();
        this.clearLoadedState();
      } catch (cleanupError) {
        throw backendCleanupError(error, cleanupError);
      }
      throw error;
    }
  }

  async unload(): Promise<void> {
    this.releaseDevice?.();
    this.readouts?.free();
    this.runtime?.free();
    this.clearLoadedState();
  }

  async refreshManifolds(signal: AbortSignal): Promise<void> {
    throwIfAborted(signal);
    const compiler = await this.options.refreshManifolds?.(this.requireLoadRequest(), signal);
    throwIfAborted(signal);
    if (compiler !== undefined) this.compiler = compiler;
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
      const compiler = await this.options.refreshAfterAuthoring?.(context);
      if (compiler) this.compiler = compiler;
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
    return this.blockSitesBackend ?? this.unavailableBlockSites;
  }

  /** The units members over the loaded model (the units room): its block sites, the session's
   *  packs through the instrument runtime's compiler, the tokenizer and the loom's node replays,
   *  whose compiled steering a replay prepares. The instrument runtime hands the compiler the
   *  service's unit source (`slens/` atoms included); a model without unit sites keeps the core
   *  pack's (`melatoninUnitSource`) and its units members answer the model's refusal. */
  private async configureUnits(
    request: BrowserModelLoadRequest,
    runtime: MelatoninBackendRuntime,
    instruments: BrowserInstrumentRuntime,
    loom: BrowserLoomRuntime<CompiledMelatoninSteering>,
  ): Promise<void> {
    this.unitsAbort = new AbortController();
    const packs = instruments.unitsPackSource(request.model.id, this.unitsAbort.signal);
    const tokenizer = {
      tokenizeText: async (text: string) => runtime.tokenize(text),
      tokenTexts: async (tokenIds: readonly number[]) => tokenIds.map((id) => runtime.decode([id])),
    };
    const replay = (): UnitsNodeReplayPort | null => {
      const port = loom.unitsNodeReplay();
      if (port === null) return null;
      return {
        nodeForward: async (nodeId, rawIndex, options) => {
          const node = await port.nodeForward(nodeId, rawIndex, options);
          return { ...node, program: melatoninReplayProgram(node.program) };
        },
      };
    };
    await instruments.configureUnits(new BrowserUnitsService({
      modelId: request.model.id,
      blockSites: () => this.blockSites(),
      packs: () => packs,
      tokenTexts: tokenizer.tokenTexts,
      resolveToken: sTokenResolver(tokenizer, () => this.blockSites().capabilities()?.vocabSize ?? 0),
      resolveSelector: (selector) => instruments.selectorDirections(selector),
      replay,
      ...(runtime.model === undefined
        ? {}
        : { fallbackUnitSource: () => melatoninUnitSource(runtime.model!, packs) }),
    }));
  }

  /** Fitting's port: capture rows read through melatonin `read` actions, generations through the
   *  host loop, steering compiled by the session's compiler and bound on the loaded model. */
  private authoringContext(
    request: RuntimeServiceRequest,
    onProgress: (event: RuntimeProgressEvent) => void,
    signal: AbortSignal,
  ): MelatoninAuthoringContext {
    const runtime = this.runtime;
    if (runtime === null || this.compiler === null) throw backendError("MODEL_NOT_LOADED", "No browser model session is loaded");
    const generation = this.generationPort(runtime);
    return {
      request,
      loadRequest: this.requireLoadRequest(),
      runtime: {
        prepareCaptureRows: (rows) => runtime.prepareCaptureRows(rows),
        capturePreparedRow: (row) => runtime.capturePreparedRow(row),
        tokenizeText: async (text) => runtime.tokenize(text),
        streamGeneration: (plan, onToken) => generation.streamGeneration(plan, onToken),
        renderScoringContext: async (input) => runtime.renderPrompt({ input, thinking: false }).ids,
        ...(runtime.model === undefined
          ? {}
          : {
              scoreSequences: (scoring: SequenceScoringRequest) =>
                scoreSequences({ model: runtime.model!, prefillChunkSize: runtime.prefillChunkSize, vocabSize: runtime.vocabSize }, scoring),
            }),
      },
      onProgress,
      signal,
      compileSteering: async (expression) => this.bind(runtime, await this.compile(expression)),
    };
  }

  /** The loom's generation port over `runtime`: the host loop, with the backend's stop flag. */
  private generationPort(runtime: MelatoninBackendRuntime): BrowserGenerationPort<CompiledMelatoninSteering> {
    const capabilities = runtime.capabilities(runtime.baseModel);
    return {
      streamGeneration: async (plan, onToken) => {
        this.stopRequested = false;
        const measurements = this.compiler === null ? null : await generationMeasurements(
          {
            compiler: this.compiler,
            instruments: this.instruments,
            model: runtime.model ?? null,
            plan,
            readouts: this.readouts,
            tokenText: (id) => runtime.decode([id]),
            unitGates: (specs) => runtime.unitGates(specs),
          },
          { skipIds: runtime.contentSkipIds ?? runtime.specialTokenIds, decode: (id) => runtime.decode([id]) },
        );
        const result = await streamMelatoninGeneration(runtime, plan, onToken, () => this.stopRequested, measurements);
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

  /** Compile `expression` on the session's compiler, after reading off the model what its
   *  synchronous compile needs: `jlens/` token directions (the R lens over unembedding rows) and
   *  MLP neurons' writes, for the expression and for any probe requests it gates on. */
  private async compile(expression: string, probeRequests?: readonly ProbeRequest[]): Promise<BrowserMelatoninSteering> {
    const compiler = this.requireCompiler();
    const resolver = this.resolver;
    if (resolver !== null) await compiler.prepareJlensSelectors(expression, resolver);
    await compiler.prepareUnitSelectors(expression);
    if (probeRequests !== undefined) {
      const words = probeRequests.flatMap((request) => {
        const selector = request.selector.trim();
        return selector.startsWith("jlens/") ? [selector.slice("jlens/".length)] : [];
      });
      if (resolver !== null && words.length > 0) await compiler.prepareJlensWords(words, resolver);
      for (const request of probeRequests) await compiler.prepareUnitProbe(request.selector);
    }
    return compiler.compileMelatonin(expression, probeRequests);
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
    this.unitsAbort?.abort(new DOMException("The browser model was unloaded", "AbortError"));
    this.unitsAbort = null;
    this.blockSitesBackend = null;
    this.releaseDevice = null;
    this.resolver = null;
    this.instruments = null;
    this.readouts = null;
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

  private requireCompiler(): BrowserFeasibilityCorePackCompiler {
    if (this.compiler === null) throw backendError("MODEL_NOT_LOADED", "No browser model session is loaded");
    return this.compiler;
  }

  private requireLoadRequest(): BrowserModelLoadRequest {
    if (this.loadRequest === null) throw backendError("MODEL_NOT_LOADED", "No browser model session is loaded");
    return this.loadRequest;
  }
}

/** Report the session's device ending to the worker, once: a lost device (the worker reloads),
 *  or an uncaptured out-of-memory error (confirmed OOM: the worker records it and refuses the
 *  context rather than retrying). Returns the unsubscribe. */
function watchDevice(runtime: MelatoninBackendRuntime, request: BrowserModelLoadRequest): () => void {
  const context = runtime.context;
  if (context === undefined) return () => undefined;
  let reported = false;
  const report = (code: string, message: string, confirmedOom: boolean) => {
    if (reported) return;
    reported = true;
    request.onDeviceLost({ code, message, confirmedOom });
  };
  const offLost = context.onDeviceLost((info) =>
    report(
      "WEBGPU_DEVICE_LOST",
      info.message || `The WebGPU device was lost (${info.reason})`,
      context.lastOomError !== null,
    )
  );
  const offOom = context.onOutOfMemory((error) => report("WEBGPU_OUT_OF_MEMORY", error.message, true));
  return () => {
    offLost();
    offOom();
  };
}

/** The block-sites surface over the loaded model: its block spec from the checkpoint's config
 *  and melatonin's sites, or the refusal of a model without unit sites. */
async function melatoninBlockSites(
  runtime: MelatoninBackendRuntime & Pick<MelatoninRuntime, "model" | "context">,
): Promise<BrowserBlockSitesBackend> {
  const { spec, refusal } = await melatoninBlockSpec(runtime.model, runtime.modelConfig ?? {});
  return melatoninBlockSitesBackend({
    model: runtime.model,
    context: runtime.context,
    spec,
    unitRefusal: refusal,
    contextTokens: runtime.maxSequence,
    prefillChunkSize: runtime.prefillChunkSize,
    core: await loadDrowseCore(),
  });
}

/** The request's verified files, by catalog path, as melatonin's weight source. */
async function loadFromArtifacts(request: BrowserModelLoadRequest): Promise<MelatoninRuntime> {
  const files = new Map<string, Blob>();
  for (const artifact of request.artifacts) files.set(artifact.manifest.path, artifact.file);
  return MelatoninRuntime.load(new BlobWeightSource(files), {
    // The catalog's word on a base model (Qwen3.5-2B-Base ships a chat template).
    baseModel: request.model.modelType === "base" ? true : undefined,
    maxSequence: request.contextTokens,
    prefillChunkSize: request.prefillChunkSize ?? 512,
    signal: request.signal,
    onProgress: (progress) => request.onProgress?.({
      event: "progress",
      data: { kind: "model_load", phase: "weights_streaming", message: "Loading model weights", progress },
    } as RuntimeProgressEvent),
  });
}
