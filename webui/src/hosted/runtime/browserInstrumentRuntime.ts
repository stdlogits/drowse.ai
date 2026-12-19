import type {
  InstalledInstrumentPackActivationResult,
  RuntimeProgressEvent,
  RuntimeServiceRequest,
} from "@stdlogits/drowse/webui/lib/runtime/contracts";
import type {
  InstrumentFamily,
  InstrumentFamilyBlock,
  InstrumentSourceJSON,
  MeasurementsEnvelopeJSON,
  PreparationStatusJSON,
  ProbeInfo,
  ProbeRequest,
} from "@stdlogits/drowse/webui/lib/types";
import type { BrowserFeasibilityCorePackCompiler } from "./browserCorePack";
import type { BrowserJlensRuntimeResolver } from "./browserInstrumentPacks";
import {
  BROWSER_EXACT_READOUT_TOP_K_CAPACITY,
} from "./generationPlan";
import { loadSaeDescription } from "@stdlogits/drowse/webui/lib/saeDescriptions";
import { UnsupportedBlockError } from "./modelBackend";
import { isUnitsServiceMethod, type BrowserUnitsService, type UnitsPackSource } from "./units/unitsService";
import { compilerUnitsPackSource } from "./units/packSource";
import { DEFAULT_LENS_BAND, LensNotFittedError, type LensBand } from "./units/lensReads";
import { noLensText } from "./units/referenceContext";

type TokenLookup = (
  nodeId: string,
  rawIndex: number,
) => MeasurementsEnvelopeJSON | null;

export interface BrowserTokenReplayRequest {
  family: InstrumentFamily;
  nodeId: string;
  rawIndex: number;
  options: TokenReadoutOptions;
  /** An R-lens readout's layers, resolved against the fitted lens. */
  layers?: number[];
}

/** What the engine reads live beyond geometry (the melatonin backend's resident readouts): which
 *  families it can serve, and how to free a family's device state. */
export interface BrowserLiveReadouts {
  readonly lens: boolean;
  readonly sae: boolean;
  release(family: "lens" | "sae"): void;
}

type TokenReplay = (
  request: BrowserTokenReplayRequest,
  onProgress: (event: RuntimeProgressEvent) => void,
) => Promise<MeasurementsEnvelopeJSON>;

export class BrowserInstrumentRuntime {
  private readonly preparation = new Map<string, PreparationStatusJSON>();
  private tokenReplay: TokenReplay | null = null;
  private units: BrowserUnitsService | null = null;
  /** Per-token unit readings (native `UnitsInstrument` live, on by default). */
  private unitsLive = true;
  private readouts: BrowserLiveReadouts | null = null;
  /** The R-lens live readout's layers (null: every fitted layer), or null when it is off. */
  private lensLive: { layers: number[] | null } | null = null;
  private saeLive = false;

  constructor(
    private compiler: BrowserFeasibilityCorePackCompiler,
    private readonly jlensResolver: BrowserJlensRuntimeResolver | null = null,
    private readonly contextBindingSha256: string | null = null,
    /** The S→R crossover band the units reads weigh by (native `session.lens.band`): the
     *  default, unless a harness sets another. */
    private readonly lensBand: LensBand = DEFAULT_LENS_BAND,
  ) {}

  async replaceCompiler(compiler: BrowserFeasibilityCorePackCompiler): Promise<void> {
    if (compiler === this.compiler) return;
    const geometryLive = this.compiler.geometryLiveEnabled();
    const probes = this.compiler.listProbes();
    const lensWords = probes
      .filter((probe): probe is Extract<ProbeInfo, { family: "lens" }> =>
        probe.family === "lens" && probe.namespace === "jlens"
      )
      .map((probe) => probe.word);
    if (lensWords.length > 0 && this.jlensResolver !== null) {
      await compiler.prepareJlensWords(lensWords, this.jlensResolver);
    }
    for (const probe of probes) {
      if (probe.family === "lens" && probe.namespace === "slens") await compiler.prepareUnitProbe(`slens/${probe.word}`);
      compiler.attachProbe(probeRefreshRequest(probe));
    }
    compiler.setGeometryLive(geometryLive);
    this.compiler = compiler;
  }

  configureTokenReplay(replay: TokenReplay | null): void {
    this.tokenReplay = replay;
  }

  /** The engine's live lens and SAE readouts. Each family the engine serves starts live when its
   *  pack is installed, every fitted layer for the lens (`drowse serve` turns both on). */
  configureReadouts(readouts: BrowserLiveReadouts | null): void {
    this.readouts = readouts;
    const descriptor = this.compiler.instrumentDescriptor();
    this.lensLive = readouts?.lens === true && descriptor.jlens !== null ? { layers: null } : null;
    this.saeLive = readouts?.sae === true && descriptor.sae !== null;
  }

  /** The units members (`tokenAnatomy`, `unitActivity`, `unitRead`, `unitTop`, `unitFind`,
   *  `unitCatalog`, `unitLabels`) over the loaded library's block sites, and the compiler's unit
   *  source (unit atoms, `L8/mlp344` and `L20/Q17`, and `slens/` atoms, unit probes and gates) from the same service;
   *  without a service every member answers native's 422 for a library that has none. */
  async configureUnits(service: BrowserUnitsService | null): Promise<void> {
    this.units = service;
    this.compiler.setUnitSource(service === null ? null : await service.programSource());
  }

  /** The units members' packs over the session's compiler (the current one, as a manifold
   *  refresh replaces it): core statistics and whitener, the lens packs, the units pack. */
  unitsPackSource(modelId: string, signal: AbortSignal): UnitsPackSource {
    return compilerUnitsPackSource(() => this.compiler, modelId, signal, this.lensBand);
  }

  /** `find`'s selector: its instrument atoms prepared on the device, then its per-layer
   *  directions (`compiler.selectorDirections`). */
  async selectorDirections(selector: string): Promise<ReadonlyMap<number, Float32Array>> {
    if (this.jlensResolver !== null) await this.compiler.prepareJlensSelectors(selector, this.jlensResolver);
    await this.compiler.prepareUnitSelectors(selector);
    return this.compiler.selectorDirections(selector);
  }

  /** A pack change under a configured service (the R source): its resident reads go, the
   *  compiler takes a unit source over the new packs, and the attached `slens/` probes are
   *  prepared again over it (their directions and identity, which their probe hash reads). */
  private async resetUnits(): Promise<void> {
    if (this.units === null) return;
    await this.units.reset();
    this.compiler.setUnitSource(await this.units.programSource());
    for (const probe of this.compiler.listProbes()) {
      if (probe.family === "lens" && probe.namespace === "slens") await this.compiler.prepareUnitProbe(`slens/${probe.word}`);
    }
  }

  /** Whether each token carries the R-lens readout and the attached `jlens/` and `slens/`
   *  probes' readings (native's lens live switch). */
  lensLiveEnabled(): boolean {
    return this.lensLive !== null && this.lensServed();
  }

  /** The layers the live R-lens readout reads, or null for every fitted one. */
  lensLiveLayers(): number[] | null {
    return this.lensLive?.layers === null || this.lensLive === null ? null : [...this.lensLive.layers];
  }

  /** Whether each token carries the SAE readout and the attached `sae/` probes' readings (native's
   *  SAE live switch). */
  saeLiveEnabled(): boolean {
    return this.saeLive && this.saeServed();
  }

  hasLiveReadout(): boolean {
    if (this.lensLiveEnabled() || this.saeLiveEnabled()) return true;
    const geometryLive = this.compiler.geometryLiveEnabled();
    return this.compiler.listProbes().some((probe) => probe.family !== "geometry" || geometryLive);
  }

  /** The engine reads the installed R lens live. */
  private lensServed(): boolean {
    return this.readouts?.lens === true && this.compiler.instrumentDescriptor().jlens !== null;
  }

  private saeServed(): boolean {
    return this.readouts?.sae === true && this.compiler.instrumentDescriptor().sae !== null;
  }

  /** The live layers native reports: the selection, else every fitted layer. */
  private lensLiveState(): { enabled: boolean; layers: number[] | null } {
    if (!this.lensLiveEnabled()) return { enabled: false, layers: null };
    return { enabled: true, layers: this.lensLiveLayers() ?? [...this.compiler.instrumentDescriptor().jlens!.layers] };
  }

  jlensFitted(): boolean {
    return this.compiler.instrumentDescriptor().jlens !== null;
  }

  profileNames(): string[] {
    return this.compiler.listProfiles().profiles.map((profile) => profile.name);
  }

  probeHashes(): Record<string, string> {
    return this.compiler.probeHashes();
  }

  /** Whether the generation loop fills the units channel (B4): the family served and live. */
  unitsLiveEnabled(): boolean {
    return this.unitsServed() && this.unitsLive;
  }

  /** Whether the units family is served: a configured units service, or (on melatonin, which has
   *  none) a compiler that reads unit probes off the core pack's neutral unit statistics. Its
   *  live switch and family block follow. */
  private unitsServed(): boolean {
    return this.units !== null || this.compiler.unitsReadable();
  }

  blocks(): InstrumentFamilyBlock[] {
    const descriptor = this.compiler.instrumentDescriptor();
    const probes = this.compiler.listProbes();
    // Native `family_block("units")` wherever the family is served (`unitsServed`): no source
    // (the model's own parts); no preparations (the browser fetches no unit catalogs); no token
    // readout (the units channel rides generation and the anatomy replay).
    const units: InstrumentFamilyBlock[] = !this.unitsServed() ? [] : [{
      family: "units",
      live: { enabled: this.unitsLive },
      source: null,
      probes: probes.filter((probe) => probe.family === "units").map((probe) => probe.name),
      capabilities: { sources: false, preparations: [], token_readout: false, source_switch: false },
    }];
    return [
      {
        family: "geometry",
        live: { enabled: this.compiler.geometryLiveEnabled() },
        source: null,
        probes: probes.filter((probe) => probe.family === "geometry").map((probe) => probe.name),
        capabilities: {
          sources: false,
          preparations: [],
          token_readout: this.tokenReplay !== null,
          source_switch: false,
        },
      },
      // A token readout answers from the token's captured envelope (the family live when it was
      // generated) or replays the token with the family's readout on.
      {
        family: "lens",
        live: this.lensLiveState(),
        source: descriptor.jlens?.source ?? null,
        probes: probes.filter((probe) => probe.family === "lens").map((probe) => probe.name),
        capabilities: {
          sources: descriptor.jlens !== null,
          preparations: [],
          token_readout: this.lensServed() && (this.lensLiveEnabled() || this.tokenReplay !== null),
          source_switch: this.lensSources().length > 1,
        },
      },
      {
        family: "sae",
        live: {
          enabled: this.saeLiveEnabled(),
          layer: descriptor.sae?.layer ?? null,
          source: descriptor.sae?.source ?? null,
        },
        source: descriptor.sae?.source ?? null,
        probes: probes.filter((probe) => probe.family === "sae").map((probe) => probe.name),
        capabilities: {
          sources: descriptor.sae !== null,
          preparations: [],
          token_readout: this.saeServed() && (this.saeLiveEnabled() || this.tokenReplay !== null),
          source_switch: false,
        },
      },
      ...units,
    ];
  }

  request(
    request: RuntimeServiceRequest,
    tokenLookup: TokenLookup,
    onProgress: (event: RuntimeProgressEvent) => void = () => undefined,
  ): unknown {
    const { method, args } = request;
    if (request.service === "profiles") return this.profileRequest(method, args);
    if (request.service === "probes") return this.probeRequest(method, args);
    if (request.service === "manifolds") return this.manifoldRequest(method, args);
    if (method === "setLive") return this.setLive(args);
    if (method === "sources") return this.sources(args);
    if (method === "setLensSource") return this.setLensSource(args);
    if (method === "activateInstalledPack") return this.activateInstalledPack(args);
    if (method === "startPreparation") return this.startPreparation(args);
    if (method === "preparationStatus") return this.preparationStatus(args);
    if (method === "cancelPreparation") return this.cancelPreparation(args);
    if (method === "tokenReadout") return this.tokenReadout(args, tokenLookup, onProgress);
    if (method === "validateLensToken") return this.validateLensToken(args);
    if (method === "validateSaeFeature") return this.validateSaeFeature(args);
    if (method === "saeFeaturesMetadata") return this.saeFeaturesMetadata(args);
    if (isUnitsServiceMethod(method)) {
      if (this.units === null) {
        return Promise.reject(new UnsupportedBlockError(
          "unit sites (anatomy, activity, attention patterns) do not run on the melatonin engine yet",
        ));
      }
      return this.units.request(method, args, {
        lensProbes: this.compiler.listProbes().filter((probe) => probe.family === "lens"),
      });
    }
    throw instrumentError(
      "BROWSER_SERVICE_UNAVAILABLE",
      `Browser runtime service instruments.${method} is not implemented`,
    );
  }

  private profileRequest(method: string, args: unknown[]): unknown {
    if (method === "list") return this.compiler.listProfiles();
    if (method === "get") {
      return this.compiler.getProfile(nonemptyString(args[0], "profile name"));
    }
    if (method === "correlation") {
      const value = args[0];
      if (value === undefined || value === null) return this.compiler.profileCorrelation();
      if (
        !Array.isArray(value) ||
        value.some((name) => typeof name !== "string" || name.trim() === "")
      ) {
        throw instrumentError(
          "INVALID_INSTRUMENT_REQUEST",
          "Correlation profile names must be a list of non-empty strings",
        );
      }
      return this.compiler.profileCorrelation(value);
    }
    if (method === "pairwise") {
      return this.compiler.profilePairwise(
        nonemptyString(args[0], "first profile name"),
        nonemptyString(args[1], "second profile name"),
      );
    }
    throw instrumentError(
      "BROWSER_SERVICE_UNAVAILABLE",
      `Browser runtime service profiles.${method} is not implemented`,
    );
  }

  private probeRequest(method: string, args: unknown[]): unknown {
    if (method === "list") return { probes: this.compiler.listProbes() };
    if (method === "attach") {
      const request = record(args[0], "probe request");
      return this.attachProbe(request as unknown as ProbeRequest);
    }
    if (method === "detach") {
      this.compiler.detachProbe(nonemptyString(args[0], "probe name"));
      return undefined;
    }
    if (method === "geometry") {
      return this.compiler.probeGeometry(nonemptyString(args[0], "probe name"));
    }
    throw instrumentError(
      "BROWSER_SERVICE_UNAVAILABLE",
      `Browser runtime service probes.${method} is not implemented`,
    );
  }

  private async attachProbe(request: ProbeRequest): Promise<ReturnType<BrowserFeasibilityCorePackCompiler["attachProbe"]>> {
    const selector = request.selector?.trim();
    if (selector?.startsWith("jlens/") && this.jlensResolver !== null) {
      await this.compiler.prepareJlensWords(
        [selector.slice("jlens/".length)],
        this.jlensResolver,
      );
    }
    if (selector?.startsWith("slens/")) await this.compiler.prepareUnitProbe(selector);
    return this.compiler.attachProbe(request);
  }

  private manifoldRequest(method: string, args: unknown[]): unknown {
    if (method === "list") return { manifolds: this.compiler.listManifolds() };
    if (method === "get") {
      return this.compiler.getManifold(
        nonemptyString(args[0], "manifold namespace"),
        nonemptyString(args[1], "manifold name"),
      );
    }
    throw instrumentError(
      "BROWSER_SERVICE_UNAVAILABLE",
      `Browser runtime service manifolds.${method} is not implemented`,
    );
  }

  private setLive(args: unknown[]): unknown {
    if (args[0] === "units" && this.unitsServed()) {
      // Native `UnitsInstrument.set_live`: all or nothing, no extras.
      const body = record(args[1], "instrument live settings");
      if (typeof body.enabled !== "boolean") {
        throw instrumentError("INVALID_INSTRUMENT_REQUEST", "Instrument live state must be a boolean");
      }
      const extras = Object.keys(body).filter((key) => key !== "enabled");
      if (extras.length > 0) {
        throw instrumentError("INVALID_INSTRUMENT_REQUEST", `units live does not accept ${extras.sort().join(", ")}`);
      }
      this.unitsLive = body.enabled;
      return { enabled: this.unitsLive };
    }
    const family = instrumentFamily(args[0]);
    const body = record(args[1], "instrument live settings");
    if (typeof body.enabled !== "boolean") {
      throw instrumentError("INVALID_INSTRUMENT_REQUEST", "Instrument live state must be a boolean");
    }
    const allowed = family === "lens" ? new Set(["enabled", "layers"]) : new Set(["enabled"]);
    const extras = Object.keys(body).filter((key) => !allowed.has(key));
    if (extras.length > 0) {
      throw instrumentError(
        "INVALID_INSTRUMENT_REQUEST",
        `${family} live does not accept ${extras.sort().join(", ")}`,
      );
    }
    if (family === "geometry") {
      this.compiler.setGeometryLive(body.enabled);
      return this.blocks().find((block) => block.family === family)!.live;
    }
    const descriptor = this.compiler.instrumentDescriptor();
    if (family === "lens") {
      const hasLayers = body.layers !== undefined && body.layers !== null;
      if (!body.enabled && hasLayers) {
        throw instrumentError(
          "INVALID_INSTRUMENT_REQUEST",
          "R-lens live disable does not accept layers",
        );
      }
      const requested = liveLensLayers(body.layers);
      if (!body.enabled) {
        this.lensLive = null;
        this.readouts?.release("lens");
        return this.lensLiveState();
      }
      if (descriptor.jlens === null) throw instrumentError("JLENS_PACK_UNAVAILABLE", "Install the compatible R-lens pack first");
      if (!this.lensServed()) throw liveReadoutUnavailable();
      this.lensLive = { layers: requested === undefined ? null : fittedLiveLayers(requested, descriptor.jlens.layers) };
      return this.lensLiveState();
    }
    if (!body.enabled) {
      this.saeLive = false;
      this.readouts?.release("sae");
    } else {
      if (descriptor.sae === null) throw instrumentError("SAE_PACK_UNAVAILABLE", "Install the compatible SAE pack first");
      if (!this.saeServed()) throw liveReadoutUnavailable();
      this.saeLive = true;
    }
    return this.blocks().find((block) => block.family === family)!.live;
  }

  private sources(args: unknown[]): { sources: InstrumentSourceJSON[] } {
    const family = instrumentFamily(args[0]);
    const descriptor = this.compiler.instrumentDescriptor();
    if (family === "geometry") return { sources: [] };
    if (family === "lens") return { sources: this.lensSources().map(lensSourceRow) };
    if (family === "sae" && descriptor.sae !== null) {
      return {
        sources: [{
          source: descriptor.sae.source,
          name: descriptor.sae.displayName,
          kind: "catalog",
          provider: "catalog",
          active: true,
          layer: descriptor.sae.layer,
          features: descriptor.sae.features,
          ...(descriptor.sae.modelLayers === undefined
            ? {} : { model_layers: descriptor.sae.modelLayers }),
          ...(descriptor.sae.descriptionSource === undefined
            ? {} : { description_source: descriptor.sae.descriptionSource }),
        }],
      };
    }
    return { sources: [] };
  }

  /** Switch the active R-lens pack: its descriptor, the attached `jlens/` probes' directions and
   *  the resident lens change, and the live readout turns back on over every layer the new source
   *  fitted (native `activate_lens_source`), which `live_layers` answers. */
  private async setLensSource(args: unknown[]): Promise<{ source: string; live_layers: number[] }> {
    const source = nonemptyString(args[0], "R-lens source");
    const resolver = this.jlensResolver;
    if (resolver === null) {
      throw instrumentError(
        "JLENS_SOURCE_SWITCH_UNAVAILABLE",
        "The browser model runtime cannot resolve R-lens tokens",
      );
    }
    const previousSource = this.compiler.instrumentDescriptor().jlens?.source ?? null;
    if (previousSource !== source) {
      try {
        await this.compiler.activateJlensSource(source);
        await this.compiler.refreshJlensProbes(resolver);
      } catch (error) {
        if (previousSource !== null) {
          try {
            await this.compiler.activateJlensSource(previousSource);
            await this.compiler.refreshJlensProbes(resolver);
          } catch (rollbackError) {
            throw instrumentError(
              "JLENS_SOURCE_SWITCH_ROLLBACK_FAILED",
              `The R-lens source change failed and the previous source could not be restored: ${
                rollbackError instanceof Error ? rollbackError.message : String(rollbackError)
              }`,
            );
          }
        }
        throw error;
      }
      this.readouts?.release("lens");
      await this.resetUnits();
    }
    if (!this.lensServed()) return { source, live_layers: [] };
    this.lensLive = { layers: null };
    return { source, live_layers: this.lensLiveState().layers ?? [] };
  }

  private lensSources(): ReturnType<BrowserFeasibilityCorePackCompiler["jlensSources"]> {
    const sourceReader = (this.compiler as BrowserFeasibilityCorePackCompiler & {
      jlensSources?: BrowserFeasibilityCorePackCompiler["jlensSources"];
    }).jlensSources;
    if (typeof sourceReader === "function") return sourceReader.call(this.compiler);
    const descriptor = this.compiler.instrumentDescriptor().jlens;
    return descriptor === null
      ? []
      : [{
          source: descriptor.source,
          displayName: descriptor.displayName,
          active: true,
          summary: {
            family: "R" as const,
            kind: descriptor.kind,
            coverage: {
              sites: { out: { layers: descriptor.layers, splitHalf: descriptor.splitHalf } },
              nPrompts: descriptor.nPrompts,
            },
          },
        }];
  }

  private activateInstalledPack(args: unknown[]): InstalledInstrumentPackActivationResult {
    const family = instrumentFamily(args[0]);
    if (family === "geometry") {
      throw instrumentError(
        "INSTRUMENT_ACTIVATION_UNAVAILABLE",
        "Geometry is part of the required core pack and has no optional pack to activate",
      );
    }
    const body = record(args[1], "installed instrument activation");
    const source = nonemptyString(body.source, "installed instrument source");
    const requestedContext = nullableString(
      body.contextBindingSha256,
      "instrument context binding",
    );
    if (
      requestedContext !== null &&
      requestedContext !== this.contextBindingSha256
    ) {
      throw instrumentError(
        "INSTRUMENT_PACK_CONTEXT_MISMATCH",
        this.contextBindingSha256 === null
          ? "The loaded runtime cannot verify this pack's context binding; close and reopen the model"
          : "This model tool was made for a different conversation length; choose a compatible tool in Model settings",
      );
    }
    const descriptor = this.compiler.instrumentDescriptor();
    const installed = family === "lens" ? descriptor.jlens : descriptor.sae;
    if (installed === null) {
      throw instrumentError(
        "INSTRUMENT_PACK_NOT_LOADED",
        `No compatible ${family === "lens" ? "R-lens" : "SAE"} pack is loaded. Download it in Model settings, then close and reopen the model`,
      );
    }
    if (source !== installed.source) {
      throw instrumentError(
        "INSTRUMENT_PACK_SOURCE_MISMATCH",
        `The loaded ${family === "lens" ? "R-lens" : "SAE"} pack is ${installed.source}; close the model before changing model tools`,
      );
    }
    if (family === "sae") {
      if (!("layer" in installed)) {
        throw instrumentError(
          "INSTRUMENT_PACK_BINDING_INVALID",
          "The loaded optional pack does not expose an SAE layer binding",
        );
      }
      const layer = nullableNonnegativeInteger(body.layer, "SAE layer");
      if (layer !== null && layer !== installed.layer) {
        throw instrumentError(
          "INSTRUMENT_PACK_LAYER_MISMATCH",
          `The loaded SAE pack is for layer ${installed.layer}, not layer ${layer}`,
        );
      }
    }
    return {
      state: "active",
      family,
      source: installed.source,
      live: this.blocks().find((block) => block.family === family)!.live,
      contextBindingSha256: this.contextBindingSha256,
      reloadRequired: false,
    };
  }

  private startPreparation(args: unknown[]): never {
    const family = instrumentFamily(args[0]);
    if (family === "geometry") {
      throw instrumentError(
        "INSTRUMENT_PREPARATION_UNAVAILABLE",
        "Geometry has no optional preparation job",
      );
    }
    const body = record(args[1], "instrument preparation");
    const operation = nonemptyString(body.operation, "instrument preparation operation");
    if (family === "lens" && operation === "fit") {
      throw instrumentError(
        "HOSTED_JLENS_FITTING_EXCLUDED",
        "Lens fitting is available in the Python runtime; install a compatible browser pack instead",
      );
    }
    if (family === "sae" && operation === "train") {
      throw instrumentError(
        "HOSTED_SAE_TRAINING_EXCLUDED",
        "SAE training is available in the Python runtime; install a compatible browser pack instead",
      );
    }
    if (operation === "fetch") {
      throw instrumentError(
        "HOSTED_PACK_DOWNLOAD_MANAGED",
        "Browser tool downloads are managed in Model settings. Activate an already loaded compatible pack instead",
      );
    }
    throw instrumentError(
      "INVALID_INSTRUMENT_REQUEST",
      `Operation ${JSON.stringify(operation)} is not valid for the browser ${family} runtime`,
    );
  }

  private preparationStatus(args: unknown[]): PreparationStatusJSON {
    const family = instrumentFamily(args[0]);
    if (family === "geometry") {
      throw instrumentError(
        "INSTRUMENT_PREPARATION_UNAVAILABLE",
        "Geometry has no optional preparation job",
      );
    }
    return this.preparation.get(family) ?? {
      state: "idle",
      operation: null,
      progress: null,
      message: null,
      error: null,
      started_at: null,
      finished_at: null,
      cancellable: false,
    };
  }

  private cancelPreparation(args: unknown[]): PreparationStatusJSON {
    const family = instrumentFamily(args[0]);
    if (family === "geometry") {
      throw instrumentError(
        "INSTRUMENT_PREPARATION_UNAVAILABLE",
        "Geometry has no optional preparation to cancel",
      );
    }
    return this.preparation.get(family) ?? {
      state: "idle",
      operation: null,
      progress: null,
      message: "No preparation is running. Pause an active download from Model settings",
      error: null,
      started_at: null,
      finished_at: null,
      cancellable: false,
    };
  }

  /** A token's readings: what generation captured, else a geometry replay. Lens and SAE
   *  readings are not live on melatonin, so only a reading a node already carries (a session
   *  saved before the engine change) is served for those families. */
  private async tokenReadout(
    args: unknown[],
    lookup: TokenLookup,
    onProgress: (event: RuntimeProgressEvent) => void,
  ): Promise<{ measurements: MeasurementsEnvelopeJSON }> {
    const family = instrumentFamily(args[0]);
    const nodeId = nonemptyString(args[1], "node id");
    const rawIndex = nonnegativeInteger(args[2], "raw token index");
    const options = tokenReadoutOptions(args[3]);
    // Native's orders. Lens: `top_k` in [1, 256], then the lens installed (`LensNotFittedError`,
    // 404), then the layers against the fitted lens. SAE: no layers, then the SAE installed
    // (`SaeNotLoadedError`, 404), then `top_k` in [1, min(width, 256)].
    const descriptor = this.compiler.instrumentDescriptor();
    if (family === "lens") readoutTopK(options.topK, BROWSER_EXACT_READOUT_TOP_K_CAPACITY);
    if (family === "sae" && options.layers !== undefined) replayLayersForFamily(family, options, []);
    if (family === "lens" && descriptor.jlens === null) {
      throw new LensNotFittedError(noLensText("R", this.compiler.sessionModelId(), this.compiler.instrumentRegistry().offersPack("jlens")));
    }
    if (family === "sae" && descriptor.sae === null) throw saeNotLoaded(this.compiler.sessionModelId());
    if (family === "sae") {
      readoutTopK(options.topK, Math.min(descriptor.sae!.features, BROWSER_EXACT_READOUT_TOP_K_CAPACITY));
    }
    const layers = replayLayersForFamily(family, options, descriptor.jlens?.layers ?? []);
    const captured = lookup(nodeId, rawIndex);
    const changesCapture = options.steered === false ||
      options.topK !== undefined ||
      options.raw !== undefined ||
      options.layers !== undefined;
    if (!changesCapture && captured !== null && captured.instruments[family] !== undefined) {
      return { measurements: captured };
    }
    if (family === "lens" && !this.lensServed()) throw liveReadoutUnavailable();
    if (family === "sae" && !this.saeServed()) throw liveReadoutUnavailable();
    if (this.tokenReplay !== null) {
      const replayed = await this.tokenReplay(
        { family, nodeId, rawIndex, options, ...(layers === null ? {} : { layers }) },
        onProgress,
      );
      return { measurements: replayEnvelope(replayed, family) };
    }
    throw instrumentError(
      "TOKEN_REPLAY_UNAVAILABLE",
      changesCapture
        ? "The loaded browser runtime cannot recompute this token with the requested replay settings"
        : `No captured ${family} reading exists for this token, and browser token replay is not available`,
    );
  }

  private async validateLensToken(args: unknown[]): Promise<{ word: string; token_id: number }> {
    const word = nonemptyString(args[0], "R-lens token");
    if (this.jlensResolver !== null) {
      await this.compiler.prepareJlensWords([word], this.jlensResolver);
    }
    return this.compiler.validateLensToken(word);
  }

  private validateSaeFeature(args: unknown[]): ReturnType<BrowserFeasibilityCorePackCompiler["validateSaeFeature"]> {
    return this.compiler.validateSaeFeature(nonnegativeInteger(args[0], "SAE feature"));
  }

  private async saeFeaturesMetadata(args: unknown[]): Promise<{
    features: Record<string, { label: string | null; max_act: number | null }>;
  }> {
    if (!Array.isArray(args[0])) {
      throw instrumentError("INVALID_INSTRUMENT_REQUEST", "SAE feature IDs must be a list");
    }
    const features: Record<string, { label: string | null; max_act: number | null }> = {};
    for (const value of args[0]) {
      const feature = this.compiler.validateSaeFeature(nonnegativeInteger(value, "SAE feature"));
      features[String(feature.id)] = {
        label: feature.label,
        max_act: feature.max_act,
      };
    }
    const binding = this.compiler.instrumentDescriptor().sae?.descriptionSource;
    if (binding) {
      const ids = Object.keys(features).filter(id => !features[id].label?.trim());
      const signal = AbortSignal.timeout(20_000);
      for (let start = 0; start < ids.length; start += 4) {
        const batch = ids.slice(start, start + 4);
        const results = await Promise.allSettled(batch.map(id => loadSaeDescription(binding, Number(id), signal)));
        results.forEach((result, index) => {
          const id = batch[index];
          if (result.status === "fulfilled") features[id].label = result.value.label;
          else delete features[id];
        });
      }
    }
    return { features };
  }
}

function probeRefreshRequest(probe: ProbeInfo): ProbeRequest {
  if (probe.family === "geometry") {
    return { selector: probe.manifold, name: probe.name, top_n: probe.top_n };
  }
  if (probe.family === "lens") {
    return { selector: `${probe.namespace}/${probe.word}`, name: probe.name };
  }
  if (probe.family === "units") return { selector: probe.unit, name: probe.name };
  return { selector: `sae/${probe.feature_id}`, name: probe.name };
}

export interface TokenReadoutOptions {
  topK?: number;
  steered?: boolean;
  raw?: boolean;
  layers?: string;
}

function replayEnvelope(
  value: MeasurementsEnvelopeJSON,
  family: "geometry" | "lens" | "sae",
): MeasurementsEnvelopeJSON {
  const instrument = value.instruments[family];
  if (instrument === undefined) {
    throw instrumentError(
      "TOKEN_REPLAY_UNAVAILABLE",
      `The replay produced no ${family} reading for this token`,
    );
  }
  const cloned = structuredClone(instrument);
  const readingNames = new Set(Object.keys(cloned.readings ?? {}));
  const scores = filterScores(value.scores, readingNames);
  return {
    version: value.version,
    scope: "replay",
    provenance: "replayed",
    instruments: { [family]: cloned },
    ...(Object.keys(scores).length > 0 ? { scores } : {}),
  };
}

function filterScores(
  value: Readonly<Record<string, number>> | undefined,
  names: ReadonlySet<string>,
): Record<string, number> {
  return Object.fromEntries(
    Object.entries(value ?? {}).filter(([name]) => names.has(name)),
  );
}

function parseReplayLayers(value: string | undefined): Set<number> | null {
  if (value === undefined || value.trim().toLowerCase() === "all") return null;
  const parts = value.split(",").map((part) => part.trim());
  if (parts.some((part) => !/^(0|[1-9]\d*)$/u.test(part))) {
    throw instrumentError(
      "INVALID_INSTRUMENT_REQUEST",
      "Token replay layers must be 'all' or a comma-separated list of layer numbers",
    );
  }
  return new Set(parts.map(Number));
}

function replayLayersForFamily(
  family: InstrumentFamily,
  options: TokenReadoutOptions,
  fittedLensLayers: readonly number[],
): number[] | null {
  if (family === "geometry") {
    if (options.topK !== undefined || options.layers !== undefined) {
      throw instrumentError(
        "INVALID_INSTRUMENT_REQUEST",
        "Geometry token replay does not accept topK or layer selection",
      );
    }
    return null;
  }
  if (family === "sae") {
    if (options.layers !== undefined) {
      throw instrumentError(
        "INVALID_INSTRUMENT_REQUEST",
        "SAE token replay reads its installed layer and does not accept a layer selection",
      );
    }
    return null;
  }
  const requested = parseReplayLayers(options.layers);
  const layers = requested === null
    ? [...fittedLensLayers]
    : [...requested].sort((left, right) => left - right);
  const missing = layers.filter((layer) => !fittedLensLayers.includes(layer));
  if (layers.length === 0 || missing.length > 0) {
    throw instrumentError(
      "INVALID_INSTRUMENT_REQUEST",
      missing.length > 0
        ? `R-lens replay layers ${missing.join(", ")} are not fitted in the installed pack`
        : "R-lens replay needs at least one fitted layer",
    );
  }
  return layers;
}

/** Native `RequestError` (400) for a readout width outside `[1, cap]`. */
function readoutTopK(value: number | undefined, cap: number): void {
  if (value === undefined || (value >= 1 && value <= cap)) return;
  throw Object.assign(new Error(`top_k must be in [1, ${cap}]`), {
    name: "RequestError",
    code: "RequestError",
    status: 400,
    recoverable: true,
  });
}

/** A live selection against the fitted R-lens layers (the old browser runtime's refusals). */
function fittedLiveLayers(layers: readonly number[], fitted: readonly number[]): number[] {
  const missing = layers.filter((layer) => !fitted.includes(layer));
  if (missing.length > 0) {
    throw instrumentError(
      "JLENS_PACK_LAYER_MISMATCH",
      `R-lens layers ${missing.join(", ")} are not fitted in the installed pack`,
    );
  }
  return [...layers];
}

function liveLensLayers(value: unknown): number[] | undefined {
  if (value === undefined || value === null) return undefined;
  if (!Array.isArray(value)) {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", "R-lens live layers must be a list");
  }
  const layers = value.map((layer) => nonnegativeInteger(layer, "R-lens live layer"));
  if (layers.length === 0) {
    throw instrumentError(
      "JLENS_PACK_LAYER_MISMATCH",
      "R-lens live readout needs at least one fitted layer",
    );
  }
  return [...new Set(layers)].sort((left, right) => left - right);
}

function tokenReadoutOptions(value: unknown): TokenReadoutOptions {
  if (value === undefined || value === null) return {};
  if (typeof value !== "object" || Array.isArray(value)) {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", "Token replay options must be an object");
  }
  const input = value as Record<string, unknown>;
  for (const key of Object.keys(input)) {
    if (!["topK", "steered", "raw", "layers"].includes(key)) {
      throw instrumentError(
        "INVALID_INSTRUMENT_REQUEST",
        `Unknown token replay option ${JSON.stringify(key)}`,
      );
    }
  }
  if (input.topK !== undefined && !Number.isSafeInteger(input.topK)) {
    throw instrumentError(
      "INVALID_INSTRUMENT_REQUEST",
      "Hosted token replay topK must be an integer",
    );
  }
  if (input.steered !== undefined && typeof input.steered !== "boolean") {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", "Token replay steered must be boolean");
  }
  if (input.raw !== undefined && typeof input.raw !== "boolean") {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", "Token replay raw must be boolean");
  }
  if (input.layers !== undefined && (typeof input.layers !== "string" || input.layers.trim() === "")) {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", "Token replay layers must be a non-empty string");
  }
  return input as TokenReadoutOptions;
}

/** A hosted lens pack's row in 6.0's shape (`lens/sources.py::list_lens_sources`): an R pack
 *  (`jlens`) or the S pack (`slens`), with the sites it holds (`out`, and `mid` for a 6.0 pack)
 *  and `layers`/`split_half` keyed by site. A pack whose manifest does not pass the loader's
 *  checks keeps native's coverage-free row (`sites: []`), with its kind when the manifest still
 *  names one (`LensSourceSummary`). */
function lensSourceRow(
  source: ReturnType<BrowserFeasibilityCorePackCompiler["jlensSources"]>[number],
): InstrumentSourceJSON {
  const summary = source.summary;
  const coverage = summary?.coverage ?? null;
  const sites = coverage === null
    ? []
    : (["out", "mid"] as const).filter((site) => coverage.sites[site] !== undefined);
  const splitHalf = Object.fromEntries(sites.flatMap((site) => {
    const values = coverage!.sites[site]!.splitHalf;
    return values === null || Object.keys(values).length === 0 ? [] : [[site, splitHalfByLayer(values)]];
  }));
  return {
    source: source.source,
    kind: "catalog",
    name: source.displayName,
    ...(summary === null ? {} : { lens: summary.kind }),
    family: summary?.family ?? "R",
    sites: [...sites],
    ...(coverage === null
      ? {}
      : {
          layers: Object.fromEntries(sites.map((site) => [site, [...coverage.sites[site]!.layers]])),
          n_prompts: coverage.nPrompts,
          ...(Object.keys(splitHalf).length === 0 ? {} : { split_half: splitHalf }),
        }),
    active: source.active,
    provider: "catalog",
  };
}

/** `{layer: difference}` in ascending layer order, as native sorts it. */
function splitHalfByLayer(values: Readonly<Record<string, number>>): Record<string, number> {
  return Object.fromEntries(
    Object.entries(values).sort(([left], [right]) => Number(left) - Number(right)),
  );
}

function instrumentFamily(value: unknown): "geometry" | "lens" | "sae" {
  if (value === "units") {
    // In the contract (`InstrumentFamily`); its live state is `setLive`'s once the units service
    // is configured, and it has no sources or preparations here (native: the model's own parts;
    // the browser fetches no unit catalogs).
    throw instrumentError(
      "INSTRUMENT_FAMILY_UNAVAILABLE",
      "units have no source lifecycle or preparations in the browser runtime (neurons and heads are the model's own parts; their statistics ride the neutral cache)",
    );
  }
  if (value !== "geometry" && value !== "lens" && value !== "sae") {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", "Instrument family is invalid");
  }
  return value;
}

function record(value: unknown, label: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", `${label} must be an object`);
  }
  return value as Record<string, unknown>;
}

function nonemptyString(value: unknown, label: string): string {
  if (typeof value !== "string" || value.trim() === "") {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", `${label} must be a non-empty string`);
  }
  return value;
}

function nonnegativeInteger(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) {
    throw instrumentError("INVALID_INSTRUMENT_REQUEST", `${label} must be a non-negative integer`);
  }
  return value as number;
}

function nullableNonnegativeInteger(value: unknown, label: string): number | null {
  if (value === undefined || value === null) return null;
  return nonnegativeInteger(value, label);
}

function nullableString(value: unknown, label: string): string | null {
  if (value === undefined || value === null) return null;
  return nonemptyString(value, label);
}

/** Native `SaeNotLoadedError` (404): no SAE is resident for the session. */
function saeNotLoaded(modelId: string): Error & { code: string; status: number; recoverable: boolean } {
  return Object.assign(
    new Error(`no SAE is installed for ${modelId} (install the model's SAE pack)`),
    { name: "SaeNotLoadedError", code: "SaeNotLoadedError", status: 404, recoverable: true },
  );
}

/** A lens or SAE readout on an engine that holds no resident lens or SAE (a scripted runtime). */
function liveReadoutUnavailable(): Error & { code: string; status: number; recoverable: boolean } {
  return Object.assign(
    new Error("this browser engine does not read lens or SAE readouts live"),
    { code: "LIVE_READOUT_UNAVAILABLE", status: 422, recoverable: true },
  );
}

function instrumentError(code: string, message: string): Error & {
  code: string;
  status: number;
  recoverable: boolean;
} {
  return Object.assign(new Error(message), { code, status: 409, recoverable: true });
}
