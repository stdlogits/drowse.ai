import {
  decodeFp32Safetensors,
  readVerifiedDrowseArchiveFile,
  validateDrowseArchive,
  type Fp32SafetensorsReader,
  type VerifiedDrowseArchive,
} from "../artifacts";
import { domainLabel } from "../artifacts/authoring";
import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";
import type { BrowserModelArtifact, BrowserModelLoadRequest } from "./modelBackend";
import { LEGACY_PRODUCT_SLUGS } from "@stdlogits/drowse/webui/lib/brandMigration";
import {
  BrowserInstrumentRegistry,
  isNeutralStatisticsPath,
  readNeutralStatistics,
  type BrowserNeutralStatistics,
  type BrowserJlensRuntimeResolver,
  type BrowserSaeFeature,
} from "./browserInstrumentPacks";
import type { SerializedMahalanobisWhitener } from "../fitting/workerContracts";
import type {
  CorrelationData,
  GeometryProbeInfo,
  ManifoldFitInfo,
  ManifoldInfo,
  PairwiseCompareResponse,
  ProbeGeometryResponse,
  ProbeInfo,
  ProbeRequest,
  ProfileListResponse,
  SteeringPartJSON,
  VectorInfo,
} from "@stdlogits/drowse/webui/lib/types";
import {
  canonicalConceptName,
  formatLayerClause,
  formatSteering,
  normalizeTrigger,
  parseSteeringExpression,
  RESERVED_NAMESPACES,
  selectTermLayers,
  steeringParts,
  UNIT_NAMESPACES,
  type LayerScope,
  type SteeringAtom,
  type SteeringManifoldEntry,
  type SteeringExpressionTerm,
  type SteeringTrigger,
} from "./steeringExpression";
import {
  resolveUnitAtom,
  unitMean,
  unitTapScale,
  type BrowserUnitProgramSource,
  type UnitTapScale,
} from "./units/unitProgram";
import { slensProbeDigest, unitProbeDigest } from "./units/probeDigest";
import { servedUnit, unitName, type UnitRef } from "./units/unitReader";
import type {
  Control as CoreControl,
  GeometryProbe as CoreGeometryProbe,
  LayerScope as CoreLayerScope,
  Manifold as CoreManifoldObject,
  Program as CoreProgram,
  UnitSpec as CoreUnitSpec,
  Whitener as CoreWhitener,
} from "@stdlogits/drowse/core";
import { loadDrowseCore } from "./drowseCore";
import { MELATONIN_MAX_INTRINSIC_DIM } from "./capabilities";
import { modelPackBindings } from "./packBindings";
import type { ResidualGatePort } from "./melatonin/steering";
import { geometryReadable, type GeometryReadPort } from "./melatonin/geometryReads";

const drowseCore = await loadDrowseCore();

interface CoreManifold {
  key: string;
  selectorKey: string;
  namespace: string;
  name: string;
  featureSpace: string;
  variant: "raw" | "sae";
  variantIdentity: string | null;
  safeVariantIdentity: string | null;
  fitMode: string;
  labels: readonly string[];
  nodeRoles: readonly (string | null)[];
  nodeCoordinates: readonly (readonly number[])[];
  tensorPath: string;
  tensors: Fp32SafetensorsReader;
  mahalanobisShares: ReadonlyMap<number, number>;
  domain: Record<string, unknown>;
  originPerLayer: ReadonlyMap<number, Float32Array>;
  info: ManifoldInfo;
}

interface BrowserAnalyticsProfile {
  info: VectorInfo;
  directions: ReadonlyMap<number, Float32Array>;
}

interface ResolvedManifoldAtom {
  kind: "manifold";
  key: string;
  manifold: CoreManifold;
  labelIndex: number;
  requestedRole: string | null;
  labelAlias: boolean;
}

interface ResolvedInstrumentAtom {
  kind: "instrument";
  key: string;
  family: "sae" | "jlens" | "units" | "slens";
  directions: ReadonlyMap<number, Float32Array>;
  saeFeature: BrowserSaeFeature | null;
  /** A `neuron/…` or `head/…` atom's unit (its push direction, if any, is `directions`). */
  unit?: UnitRef;
}

type ResolvedCoreAtom = ResolvedManifoldAtom | ResolvedInstrumentAtom;

interface ResolvedCoreTerm {
  key: string;
  base: ResolvedCoreAtom;
  projection: {
    operator: "~" | "|";
    onto: ResolvedCoreAtom;
  } | null;
  coefficient: number;
  coefficients: readonly number[];
  ablation: boolean;
  trigger: SteeringTrigger | null;
  manifoldPosition: readonly number[] | string | null;
  /** The `{…}` clause's scope, and the canonical IR key the clause belongs to. */
  layers: LayerScope;
  irKey: string;
  /** The layers the term acts on (`select_term_layers`), `null` for every fitted one. Set once
   *  the expression is folded. */
  actsAt: ReadonlySet<number> | null;
}

/** Where one validated term acts, as `POST .../steering/validate` reports it. */
export interface BrowserSteeringTermLayers {
  key: string;
  fitted: number[];
  share: number[];
  layers: number[];
}

/** A unit gate's reading as the generation binds it on the loaded model: a neuron's tap over its
 *  pole scales, a head's write norm over its scale (which needs the head's write matrix). */
export interface MelatoninUnitGateSpec {
  readonly unit: UnitRef;
  /** `[+, −]` for a neuron, `[scale]` for a head (native `UnitsInstrument._scale`). */
  readonly scale: readonly number[];
}

/** A steering expression as drowse-core composes it for melatonin (native
 *  `SteeringComposer.compose` over the browser's resolved atoms), with what steering validation
 *  answers about it. `program` is null for an empty expression. The program and its residual
 *  gates are drowse-core objects the compiler owns: a caller frees neither. */
export interface BrowserMelatoninSteering {
  readonly program: CoreProgram | null;
  /** The gates on unit taps, by the probe name the program reads. */
  readonly unitGates: ReadonlyMap<string, MelatoninUnitGateSpec>;
  /** The gates on attached residual (geometry) probes, by probe name. */
  readonly residualGates: ReadonlyMap<string, ResidualGatePort>;
  readonly activeRole: string | null;
  readonly steeringExpression: string;
  readonly steeringParts: SteeringPartJSON[];
  readonly steeringTerms: readonly BrowserSteeringTermLayers[];
  readonly steeringDepth: number;
}

/** A gate's reading of an attached lens or SAE probe on the loaded engine, or null where the
 *  engine cannot read it. */
export type BrowserProbeGateSource = (probe: Exclude<ProbeInfo, { family: "geometry" | "units" }>) => ResidualGatePort | null;

/** The steering and probe capacities the hosted API answers with. melatonin has no fixed slot
 *  table; these are the limits the browser has always enforced (the block-sites-v6 standard
 *  profile's), kept so the same requests succeed and fail as before. Curves take up to
 *  `MELATONIN_MAX_INTRINSIC_DIM` authoring coordinates, two embedding coordinates each. */
const BROWSER_STEERING_LIMITS = Object.freeze({
  maxRank: 8,
  maxProbes: 8,
  maxUnitTaps: 64,
  maxIntrinsicDim: MELATONIN_MAX_INTRINSIC_DIM,
  maxEmbedDim: 2 * MELATONIN_MAX_INTRINSIC_DIM,
});

/** One authoring axis of a curved manifold's domain. */
interface CurveAxis {
  periodic: boolean;
  period: number;
  lowerBound: number;
  upperBound: number;
}

/** A curved manifold's fitted RBF embedding at one layer, as the probe geometry evaluates it. */
interface GeometryCurve {
  domainKind: "box" | "custom" | "sphere";
  /** Write rows, `[rank][hidden]`. */
  basis: readonly ArrayLike<number>[];
  /** Read rows, dual to `basis`. */
  read: readonly ArrayLike<number>[];
  neutral: ArrayLike<number>;
  nodeParameters: readonly ArrayLike<number>[];
  rbfWeights: readonly ArrayLike<number>[];
  polynomial: readonly ArrayLike<number>[];
  coordinateOffset: ArrayLike<number>;
  coordinateScale: ArrayLike<number>;
  origin: ArrayLike<number>;
  axes: readonly CurveAxis[];
}

/** The compiler's refusal for a unit or `slens/` atom or gate the loaded engine cannot serve. */
function instrumentAtomUnavailable(namespace: string): Error & {
  code: string;
  status: number;
  recoverable: boolean;
} {
  return Object.assign(
    new Error(`${namespace}/ instrument atoms are not available in the browser runtime`),
    { code: "CORE_PACK_EXPRESSION_UNAVAILABLE", status: 409, recoverable: true },
  );
}

export class BrowserFeasibilityCorePackCompiler {
  private neutralStatisticsRead: Promise<BrowserNeutralStatistics | null> | null;

  private geometryLive = true;
  private melatoninProgram: { key: string; steering: BrowserMelatoninSteering } | null = null;
  private coreWhitenerValue: CoreWhitener | null = null;
  private readonly coreManifoldObjects = new Map<CoreManifold, CoreManifoldObject>();
  private unitSource: BrowserUnitProgramSource | null = null;
  private unitSourceVersion = 0;
  private readonly attachedProbes = new Map<string, ProbeInfo>();
  private probeGates: BrowserProbeGateSource | null = null;
  /** drowse-core's `GeometryProbe` of each attached geometry probe, by name. */
  private readonly coreGeometryProbes = new Map<
    string,
    { manifold: CoreManifold; topN: number; probe: CoreGeometryProbe }
  >();
  /** Each lens atom's read covectors (by their map's identity) raised to steering writes. */
  private readonly raisedReads = new WeakMap<
    ReadonlyMap<number, Float32Array>,
    ReadonlyMap<number, Float32Array>
  >();

  private constructor(
    private readonly modelId: string,
    private readonly hiddenSize: number,
    private readonly layerMap: readonly number[],
    private readonly manifolds: readonly CoreManifold[],
    private readonly whiteners: ReadonlyMap<number, SerializedMahalanobisWhitener>,
    private readonly instruments: BrowserInstrumentRegistry,
    private readonly loadRequest: BrowserModelLoadRequest,
    private readonly coreManifolds: readonly CoreManifold[],
  ) {
    this.neutralStatisticsRead = null;
    const keys = new Set<string>();
    for (const manifold of manifolds) {
      if (keys.has(manifold.selectorKey)) {
        throw coreError(
          "CORE_PACK_IDENTITY_COLLISION",
          `The core pack contains multiple fitted variants named ${manifold.selectorKey}`,
        );
      }
      keys.add(manifold.selectorKey);
    }
  }

  static async load(
    request: BrowserModelLoadRequest,
    options: {
      installedManifoldArchives?: readonly Blob[];
    } = {},
  ): Promise<BrowserFeasibilityCorePackCompiler> {
    const expected = request.requiredCorePack.files;
    const artifacts = request.artifacts.filter((artifact) => artifact.manifest.role === "core_pack");
    if (
      artifacts.length !== expected.length ||
      !expected.every((file) => artifacts.some((artifact) => artifact.manifest.sha256 === file.sha256))
    ) {
      throw coreError(
        "CORE_PACK_ARTIFACT_MISMATCH",
        "The loaded core pack does not match the selected catalog variant",
      );
    }
    const whitenerTensor = artifacts.filter((artifact) =>
      artifact.manifest.path.endsWith("/neutral-whitener.safetensors")
    );
    const whitenerSidecar = artifacts.filter((artifact) =>
      artifact.manifest.path.endsWith("/neutral-whitener.json")
    );
    const manifoldArtifacts = artifacts.filter((artifact) =>
      !whitenerTensor.includes(artifact) && !whitenerSidecar.includes(artifact) &&
      !isNeutralStatisticsPath(artifact.manifest.path)
    );
    if (manifoldArtifacts.length === 0) {
      throw coreError("CORE_PACK_MANIFOLD_INVALID", "The required core pack has no manifold");
    }
    const manifolds: CoreManifold[] = [];
    const requiredManifolds = new Set<string>();
    for (const artifact of manifoldArtifacts) {
      request.signal.throwIfAborted();
      const loaded = await loadCoreManifolds(artifact, request);
      requiredManifolds.add(loaded.key);
      manifolds.push(...loaded.manifolds);
    }
    for (const key of requiredManifolds) {
      if (!manifolds.some((manifold) => manifold.key === key)) {
        throw coreError(
          "CORE_PACK_RUNTIME_MISMATCH",
          `Core manifold manifolds/${key} has no fit for this exact browser runtime`,
        );
      }
    }
    const coreManifolds = [...manifolds];
    for (const archive of options.installedManifoldArchives ?? []) {
      request.signal.throwIfAborted();
      manifolds.push(...await loadInstalledManifolds(archive, request));
    }
    const whiteners = await selectCoreWhiteners(
      whitenerTensor,
      whitenerSidecar,
      request,
    );
    const instruments = await BrowserInstrumentRegistry.load(request);
    return new BrowserFeasibilityCorePackCompiler(
      request.model.id,
      request.variant.runtimeIdentity.model.hiddenSize,
      [...request.variant.runtimeIdentity.model.layerMap],
      manifolds,
      whiteners,
      instruments,
      request,
      coreManifolds,
    );
  }

  async withInstalledManifolds(
    archives: readonly Blob[],
    signal: AbortSignal,
  ): Promise<BrowserFeasibilityCorePackCompiler> {
    signal.throwIfAborted();
    const request = { ...this.loadRequest, signal };
    const manifolds = [...this.coreManifolds];
    for (const archive of archives) {
      signal.throwIfAborted();
      manifolds.push(...await loadInstalledManifolds(archive, request));
    }
    signal.throwIfAborted();
    const next = new BrowserFeasibilityCorePackCompiler(
      this.modelId,
      this.hiddenSize,
      this.layerMap,
      manifolds,
      this.whiteners,
      this.instruments,
      this.loadRequest,
      this.coreManifolds,
    );
    // The loaded model's unit sites outlive a manifold refresh (unit and slens/ probes
    // re-attach to the new compiler through them).
    next.setUnitSource(this.unitSource);
    next.setProbeGates(this.probeGates);
    return next;
  }

  fittingWhiteners(): ReadonlyMap<number, SerializedMahalanobisWhitener> {
    if (this.whiteners.size !== this.layerMap.length) {
      throw coreError(
        "CORE_PACK_WHITENER_UNAVAILABLE",
        "The required core pack has no complete neutral whitener for browser fitting",
      );
    }
    return new Map([...this.whiteners].map(([layer, whitener]) => [
      layer,
      {
        ...whitener,
        mean: whitener.mean.slice(),
        basis: whitener.basis.slice(),
        eigenvalues: whitener.eigenvalues.slice(),
        inverseScales: whitener.inverseScales.slice(),
      },
    ]));
  }

  /** The core pack's neutral whitener at `layer` (eigen form), or null: the metric the units
   *  `find` decomposes in (native `_whitener()`, the same fit). */
  neutralWhitener(layer: number): SerializedMahalanobisWhitener | null {
    return this.whiteners.get(layer) ?? null;
  }

  /** `find`'s selector as native resolves it (`ensure_profile_registered`): one steerable atom's
   *  per-layer direction, an instrument atom's directions (prepared before this call: `jlens/`
   *  words, `neuron/` writes, `slens/` atoms) or a 2-node manifold folded to its direction. */
  selectorDirections(selector: string): ReadonlyMap<number, Float32Array> {
    const notOne = () => coreError(
      "PROFILE_NOT_FOUND",
      `No profile registered for vector '${selector}' (find takes one steerable selector)`,
    );
    const parsed = parseSteeringExpression(selector);
    const term = parsed.terms[0];
    if (
      parsed.terms.length !== 1 || term.ablation || term.trigger !== null || term.layers !== null ||
      term.selector.onto !== null || term.selector.manifoldPosition !== null
    ) throw notOne();
    const atom = this.resolveAtom(term.selector.base);
    if (atom.kind === "instrument") return atom.directions;
    const profile = this.analyticsProfile(atom.manifold, atom.key);
    if (profile === null) {
      throw coreError(
        "PROFILE_NOT_FOUND",
        `'${selector}' is a manifold that does not fold to a single steering direction (not a 2-node affine subspace)`,
      );
    }
    return profile.directions;
  }

  /** The loaded packs (lens layers, S statistics, units), read on first use (B5's members). */
  instrumentRegistry(): BrowserInstrumentRegistry {
    return this.instruments;
  }

  /** The core pack's neutral statistics (unit statistics, `out` and `mid` means), or null. */
  async neutralStatistics(signal: AbortSignal): Promise<BrowserNeutralStatistics | null> {
    this.neutralStatisticsRead ??= readNeutralStatistics(
      this.loadRequest.artifacts.filter((artifact) => artifact.manifest.role === "core_pack"),
      {
        variant: this.loadRequest.variant,
        legacyRuntimeIdentitySha256: this.loadRequest.legacyRuntimeIdentitySha256,
        signal,
      },
    )
      .catch((error) => {
        this.neutralStatisticsRead = null;
        throw error;
      });
    return this.neutralStatisticsRead;
  }

  /** The session model's id (the probe hashes' and refusals' model). */
  sessionModelId(): string {
    return this.modelId;
  }

  /** The model's layer count. */
  layerCount(): number {
    return this.layerMap.length;
  }

  instrumentDescriptor(): ReturnType<BrowserInstrumentRegistry["descriptor"]> {
    return this.instruments.descriptor();
  }

  jlensSources(): ReturnType<BrowserInstrumentRegistry["jlensSources"]> {
    return this.instruments.jlensSources();
  }

  async activateJlensSource(source: string): Promise<void> {
    await this.instruments.activateJlensSource(source);
  }

  async refreshJlensProbes(resolver: BrowserJlensRuntimeResolver): Promise<void> {
    const probes = [...this.attachedProbes.values()].filter(
      (probe): probe is Extract<ProbeInfo, { family: "lens" }> =>
        probe.family === "lens" && probe.namespace === "jlens",
    );
    await this.instruments.prepareJlensWords(probes.map((probe) => probe.word), resolver);
    for (const probe of probes) {
      const token = this.instruments.jlensToken(probe.word);
      this.attachedProbes.set(probe.name, {
        ...probe,
        layers: [...token.directions.keys()].sort((left, right) => left - right),
        token_id: token.tokenId,
      });
    }
    this.syncPinnedJlensWords();
  }

  exactSaeFitting(
    selector: string,
  ): ReturnType<BrowserInstrumentRegistry["exactSaeFitting"]> {
    return this.instruments.exactSaeFitting(selector);
  }

  async prepareJlensWords(
    words: readonly string[],
    resolver: BrowserJlensRuntimeResolver,
  ): Promise<void> {
    await this.instruments.prepareJlensWords(words, resolver);
  }

  async prepareJlensSelectors(
    expression: string,
    resolver: BrowserJlensRuntimeResolver,
  ): Promise<void> {
    if (!expression.trim()) return;
    const words: string[] = [];
    const parsed = parseSteeringExpression(expression, { manifolds: this.steeringManifolds() });
    const addAtom = (atom: SteeringAtom | null): void => {
      if (atom?.namespace === "jlens") words.push(atom.concept);
    };
    for (const term of parsed.terms) {
      addAtom(term.selector.base);
      addAtom(term.selector.onto);
      // A gate reads the attached probe its key names (native resolve_gates), never a word.
      const gate = term.trigger?.gate?.probe;
      if (gate !== undefined) {
        const attached = this.attachedProbes.get(parseGateRef(gate).probe);
        if (attached?.family === "lens" && attached.namespace === "jlens") words.push(attached.word);
      }
    }
    await this.instruments.prepareJlensWords(words, resolver);
  }

  /** Whether drowse-core reads a geometry probe's full reading (`GeometryProbe.read`, the
   *  reading every geometry measurement is): without it geometry measures nothing, and its
   *  probes only gate. */
  geometryMeasurable(): boolean {
    return geometryReadable(drowseCore.GeometryProbe);
  }

  /** Whether each token carries the attached geometry probes' readings (native's geometry live
   *  switch); off where geometry cannot be measured. */
  geometryLiveEnabled(): boolean {
    return this.geometryLive && this.geometryMeasurable();
  }

  setGeometryLive(enabled: boolean): void {
    if (enabled && !this.geometryMeasurable()) {
      throw Object.assign(
        new Error(
          "Geometry readings need drowse-core's GeometryProbe.read, which this build's drowse-core does not have; " +
            "attached geometry probes still gate steering",
        ),
        { code: "GEOMETRY_READINGS_UNAVAILABLE", status: 422, recoverable: true },
      );
    }
    this.geometryLive = enabled;
  }

  /** Whether attached unit probes can be read: a unit source with the core pack's neutral unit
   *  statistics (their reading scales). */
  unitsReadable(): boolean {
    const source = this.unitSource;
    return source !== null && source.scales !== null && source.spec !== null;
  }

  /** Each attached unit probe's unit and the reading scale its value divides by (native
   *  `UnitsInstrument._scale`), by attached name; empty where units cannot be read. */
  unitProbeTaps(): Map<string, { readonly unit: UnitRef; readonly scale: UnitTapScale }> {
    const taps = new Map<string, { unit: UnitRef; scale: UnitTapScale }>();
    const source = this.unitSource;
    if (source === null || source.scales === null || source.spec === null) return taps;
    for (const [name, probe] of this.attachedProbes) {
      if (probe.family !== "units") continue;
      const unit = servedUnit(probe);
      taps.set(name, { unit, scale: unitTapScale(source.scales, source.spec, unit) });
    }
    return taps;
  }

  /** Each attached geometry probe as drowse-core reads it (by attached name), or an empty map
   *  where geometry cannot be measured. */
  geometryReadPorts(): Map<string, GeometryReadPort> {
    const ports = new Map<string, GeometryReadPort>();
    if (!this.geometryMeasurable()) return ports;
    for (const [name, probe] of this.attachedProbes) {
      if (probe.family !== "geometry") continue;
      ports.set(name, this.coreGeometryProbe(name, probe) as unknown as GeometryReadPort);
    }
    return ports;
  }

  /** An attached geometry probe as drowse-core's `GeometryProbe`, built once per name, manifold
   *  and nearest count (the compiler owns it: a caller frees nothing). */
  private coreGeometryProbe(name: string, attached: GeometryProbeInfo): CoreGeometryProbe {
    const manifold = this.manifolds.find((candidate) => candidate.selectorKey === attached.manifold);
    if (manifold === undefined) throw coreError("CORE_PACK_SELECTOR_NOT_FOUND", `${name} reads no installed manifold`);
    const cached = this.coreGeometryProbes.get(name);
    if (cached !== undefined && cached.manifold === manifold && cached.topN === attached.top_n) return cached.probe;
    const probe: CoreGeometryProbe = new drowseCore.GeometryProbe(
      name, this.coreManifoldObject(manifold), this.coreWhitener(), attached.top_n,
    );
    // A replaced probe is not freed: a compiled steering made before the change may still gate on it.
    this.coreGeometryProbes.set(name, { manifold, topN: attached.top_n, probe });
    return probe;
  }

  validateLensToken(word: string): { word: string; token_id: number } {
    const token = this.instruments.jlensToken(word);
    return { word: token.word, token_id: token.tokenId };
  }

  validateSaeFeature(featureId: number): {
    id: number;
    label: string | null;
    layer: number;
    max_act: number | null;
  } {
    const feature = this.instruments.saeFeature(String(featureId));
    return {
      id: featureId,
      label: feature.label,
      layer: feature.layer,
      max_act: feature.maxAct,
    };
  }

  listProbes(): ProbeInfo[] {
    return [...this.attachedProbes.values()].map((probe) => structuredClone(probe));
  }

  probeHashes(): Record<string, string> {
    const hashes: Record<string, string> = {};
    for (const [name, probe] of this.attachedProbes) {
      if (probe.family === "geometry") {
        hashes[name] = this.geometryProbeHash(probe);
      } else if (probe.family === "units") {
        hashes[name] = this.unitProbeHash(probe);
      } else if (probe.family === "lens" && probe.namespace === "slens") {
        const digest = this.slensProbeHash(probe);
        if (digest !== null) hashes[name] = digest;
      } else {
        hashes[name] = this.instruments.probeHash(this.modelId, probe);
      }
    }
    return hashes;
  }

  /** Native `UnitsInstrument.probe_hash` (`units-readout-v2`): the unit and the reading scale
   *  its reading divides by (the scales' detail and the unit's raw values). */
  private unitProbeHash(probe: Extract<ProbeInfo, { family: "units" }>): string {
    const source = this.unitSource;
    const scales = source?.scales ?? null;
    if (source === null || scales === null || source.spec === null) return unitProbeDigest(this.modelId, probe.unit, "", []);
    const raw = servedUnit(probe).kind === "neuron"
      ? [scales.neuron[(probe.layer * 2) * source.spec.dFF + probe.index], scales.neuron[(probe.layer * 2 + 1) * source.spec.dFF + probe.index]]
      : [scales.head[probe.layer * source.spec.nHeads + probe.index]];
    return unitProbeDigest(this.modelId, probe.unit, scales.detail, raw);
  }

  /** Native `LensInstrument.probe_hash` for an `slens/` probe (`slens-footprint-z-v3`): null when
   *  the unit source has not prepared the S identity (a source swapped since the attach). */
  private slensProbeHash(probe: Extract<ProbeInfo, { family: "lens" }>): string | null {
    if (probe.token_id === null) return null;
    const identity = this.unitSource?.slensIdentity(probe.layers) ?? null;
    return identity === null ? null : slensProbeDigest(this.modelId, probe.word, probe.token_id, probe.layers, identity);
  }

  /** Reads off the device what `expression`'s `neuron/` pushes and `slens/` atoms and gates
   *  need before the synchronous compile (the unit source's `prepare`). */
  async prepareUnitSelectors(expression: string): Promise<void> {
    if (this.unitSource === null || !expression.trim()) return;
    await this.unitSource.prepare(parseSteeringExpression(expression, { manifolds: this.steeringManifolds() }));
  }

  /** The same for one probe selector (an `slens/` probe's atom and digest identity). */
  async prepareUnitProbe(selector: string): Promise<void> {
    await this.unitSource?.prepareProbe(selector);
  }

  hasAttachedProbes(): boolean {
    return this.attachedProbes.size > 0;
  }

  attachProbe(request: ProbeRequest): ProbeInfo {
    const selector = request.selector?.trim();
    if (!selector) {
      throw coreError("INVALID_PROBE", "Probe selector must be a non-empty string");
    }
    const name = request.name?.trim() || selector;
    if (name.length > 256) {
      throw coreError("INVALID_PROBE", "Probe name is too long");
    }
    const existing = this.attachedProbes.get(name);
    if (existing) return structuredClone(existing);

    let probe: ProbeInfo;
    if (selector.startsWith("jlens/")) {
      const token = this.instruments.jlensToken(selector.slice("jlens/".length));
      probe = {
        family: "lens",
        namespace: "jlens",
        name,
        layers: [...token.directions.keys()].sort((left, right) => left - right),
        intrinsic_dim: 1,
        feature_space: "readout",
        word: token.word,
        token_id: token.tokenId,
      };
    } else if (selector.startsWith("slens/")) {
      // An S-lens probe reads the residuals each block wrote, post-forward on the host side of
      // the device (B1 §2.1): no GPU measurement slot, gates read its score by name.
      if (this.unitSource === null) throw instrumentAtomUnavailable("slens");
      const word = selector.slice("slens/".length);
      const prepared = this.unitSource.slensAtom(word);
      if (prepared === null) {
        throw coreError("SLENS_ATOM_UNPREPARED", `${selector} was not resolved before attaching`);
      }
      probe = {
        family: "lens",
        namespace: "slens",
        name,
        layers: [...prepared.directions.keys()].sort((left, right) => left - right),
        intrinsic_dim: 1,
        feature_space: "readout",
        word,
        token_id: prepared.tokenId,
      };
    } else if (unitNamespaceOf(selector) !== null) {
      const namespace = unitNamespaceOf(selector)!;
      if (this.unitSource === null) throw instrumentAtomUnavailable(namespace);
      const unit = resolveUnitAtom(this.unitSource, namespace, selector.slice(namespace.length + 1));
      probe = {
        family: "units",
        name,
        unit: unitName(unit),
        kind: unit.kind,
        layer: unit.layer,
        index: unit.index,
        layers: [unit.layer],
        intrinsic_dim: 1,
        feature_space: "unit-readout",
      };
    } else if (selector.startsWith("sae/")) {
      const rawFeature = selector.slice("sae/".length);
      if (!/^(0|[1-9]\d*)$/u.test(rawFeature)) {
        throw coreError("INVALID_SAE_FEATURE", "SAE probe selectors use sae/<feature number>");
      }
      const feature = this.instruments.saeFeature(rawFeature);
      probe = {
        family: "sae",
        name,
        layers: [feature.layer],
        intrinsic_dim: 1,
        feature_space: "sae-readout",
        feature_id: Number(rawFeature),
        label: feature.label,
        max_act: feature.maxAct,
      };
    } else {
      const manifold = this.resolveProbeManifold(selector);
      this.assertGeometryProbeLowerable(manifold);
      probe = this.geometryProbeInfo(manifold, name, request.top_n);
    }
    this.requireProbeCapacity(probe);
    this.attachedProbes.set(name, probe);
    this.syncPinnedJlensWords();
    return structuredClone(probe);
  }

  /** Each family's own capacity (`BROWSER_STEERING_LIMITS`): `maxProbes` for the geometry,
   *  R-lens and SAE probes together, `maxUnitTaps` for unit probes; `slens/` probes read on the
   *  host from the forward's capture and count against neither. */
  private requireProbeCapacity(probe: ProbeInfo): void {
    const attached = [...this.attachedProbes.values()];
    if (probe.family === "units") {
      const capacity = BROWSER_STEERING_LIMITS.maxUnitTaps;
      if (attached.filter((entry) => entry.family === "units").length >= capacity) {
        throw coreError("CORE_PACK_PROBE_LIMIT", `The browser supports at most ${capacity} attached unit probes at once`);
      }
      return;
    }
    if (probe.family === "lens" && probe.namespace === "slens") return;
    const slotted = attached.filter((entry) => entry.family !== "units" && !(entry.family === "lens" && entry.namespace === "slens"));
    if (slotted.length >= BROWSER_STEERING_LIMITS.maxProbes) {
      throw coreError(
        "CORE_PACK_PROBE_LIMIT",
        `The browser supports at most ${BROWSER_STEERING_LIMITS.maxProbes} attached probes at once`,
      );
    }
  }

  detachProbe(name: string): void {
    this.attachedProbes.delete(name);
    this.syncPinnedJlensWords();
  }

  probeGeometry(name: string): ProbeGeometryResponse {
    const probe = this.attachedProbes.get(name);
    if (!probe) throw coreError("PROBE_NOT_FOUND", `Probe ${name} is not attached`);
    if (probe.family !== "geometry") {
      throw coreError("PROBE_GEOMETRY_UNAVAILABLE", "Only geometry probes have a manifold plot");
    }
    const manifold = this.resolveProbeManifold(probe.manifold);
    const layers: ProbeGeometryResponse["layers"] = {};
    const ranks = new Set<number>();
    for (const layer of fittedLayerNumbers(manifold.tensors)) {
      const prefix = `layer_${layer}`;
      const shape = manifold.tensors.description.shapes.get(`${prefix}.basis`);
      const whitener = this.whiteners.get(layer);
      if (!shape || shape.length !== 2 || !whitener) continue;
      const rank = shape[0];
      const basis = manifold.tensors.tensor(`${prefix}.basis`, [rank, this.hiddenSize]).data;
      const gram = restrictedInverseCovariance(basis, rank, whitener);
      const chol = lowerCholesky(gram, rank);
      const curved = manifold.tensors.keys.includes(`${prefix}.node_params`);
      const curve = curved
        ? coreGeometryCurve(
            manifold,
            layer,
            curveDomain(manifold.domain),
            this.hiddenSize,
          )
        : null;
      const nodeCoordinates = curved
        ? flattenRows(
            coreNodeCoordinates(manifold.tensors, manifold.labels.length).map((coordinate) =>
              evaluateCoreCurve(curve!, coordinate)
            ),
            rank,
          )
        : manifold.tensors.tensor(
            `${prefix}.node_coords`,
            [manifold.labels.length, rank],
          ).data;
      const nodeWhite = multiplyRows(nodeCoordinates, manifold.labels.length, rank, chol);
      const neutralWhite = curve === null
        ? new Float32Array(rank)
        : multiplyRows(evaluateCoreCurve(curve, curve.origin), 1, rank, chol);
      ranks.add(rank);
      layers[String(layer)] = {
        layer,
        rank,
        intrinsic_dim: manifoldIntrinsicDimension(manifold),
        is_affine: !curved,
        node_white: rows(nodeWhite, manifold.labels.length, rank).map((row) => [...row]),
        neutral_white: [...neutralWhite],
        pca_rotation: null,
        explained_variance_pcs: null,
        mahalanobis_share: manifold.mahalanobisShares.get(layer)!,
        overlay: null,
      };
    }
    return {
      name,
      manifold: manifold.key,
      intrinsic_dim: manifoldIntrinsicDimension(manifold),
      is_affine: probe.is_affine,
      node_labels: [...manifold.labels],
      rank_uniform: ranks.size <= 1,
      layers,
    };
  }

  listManifolds(): ManifoldInfo[] {
    const groups = new Map<string, CoreManifold[]>();
    for (const manifold of this.manifolds) {
      const variants = groups.get(manifold.key) ?? [];
      variants.push(manifold);
      groups.set(manifold.key, variants);
    }
    return [...groups.values()].map((variants) => {
      const info = mergedManifoldInfo(variants);
      const { nodes: _nodes, fitted: _fitted, ...summary } = info;
      return structuredClone(summary);
    });
  }

  getManifold(namespace: string, name: string): ManifoldInfo {
    const manifold = this.manifolds.find((candidate) =>
      candidate.namespace === namespace && candidate.name === name
    );
    if (!manifold) {
      throw coreError(
        "CORE_PACK_SELECTOR_NOT_FOUND",
        `Installed browser packs do not contain manifold ${namespace}/${name}`,
      );
    }
    return structuredClone(mergedManifoldInfo(this.manifolds.filter((candidate) =>
      candidate.namespace === namespace && candidate.name === name
    )));
  }

  listProfiles(): ProfileListResponse {
    return {
      profiles: [...this.analyticsProfiles().values()]
        .map((profile) => structuredClone(profile.info))
        .sort((left, right) => left.name.localeCompare(right.name)),
    };
  }

  getProfile(name: string): VectorInfo {
    const profile = this.analyticsProfiles().get(name);
    if (!profile) {
      throw coreError("PROFILE_NOT_FOUND", `Browser profile ${name} is not installed`);
    }
    return structuredClone(profile.info);
  }

  profileCorrelation(requested?: readonly string[] | null): CorrelationData {
    const profiles = this.analyticsProfiles();
    const names = requested?.length ? [...requested] : [...profiles.keys()].sort();
    const missing = names.filter((name) => !profiles.has(name));
    if (missing.length > 0) {
      throw coreError("PROFILE_NOT_FOUND", `Browser profiles are not installed: ${missing.join(", ")}`);
    }
    const matrix: CorrelationData["matrix"] = Object.fromEntries(
      names.map((name) => [name, {}]),
    );
    const layersShared: Record<string, number> = {};
    for (let leftIndex = 0; leftIndex < names.length; leftIndex += 1) {
      const leftName = names[leftIndex];
      const left = profiles.get(leftName)!;
      for (let rightIndex = 0; rightIndex < names.length; rightIndex += 1) {
        const rightName = names[rightIndex];
        if (rightIndex < leftIndex) {
          matrix[leftName][rightName] = matrix[rightName][leftName];
          continue;
        }
        if (leftIndex === rightIndex) {
          matrix[leftName][rightName] = 1;
          continue;
        }
        const right = profiles.get(rightName)!;
        const shared = [...left.directions.keys()]
          .filter((layer) => right.directions.has(layer) && this.whiteners.has(layer))
          .sort((a, b) => a - b);
        layersShared[[leftName, rightName].sort().join("__")] = shared.length;
        let numerator = 0;
        let denominator = 0;
        for (const layer of shared) {
          const whitener = this.whiteners.get(layer)!;
          const leftDirection = left.directions.get(layer)!;
          const rightDirection = right.directions.get(layer)!;
          const inverseLeft = applySerializedInverse(whitener, leftDirection);
          const inverseRight = applySerializedInverse(whitener, rightDirection);
          const leftNormSquared = Math.max(0, dot(leftDirection, inverseLeft));
          const rightNormSquared = Math.max(0, dot(rightDirection, inverseRight));
          if (leftNormSquared < 1e-12 || rightNormSquared < 1e-12) continue;
          numerator += dot(leftDirection, inverseRight);
          denominator += Math.sqrt(leftNormSquared * rightNormSquared);
        }
        matrix[leftName][rightName] = denominator < 1e-12
          ? null
          : roundSix(numerator / denominator);
      }
    }
    return { names, matrix, layers_shared: layersShared };
  }

  profilePairwise(a: string, b: string): PairwiseCompareResponse {
    const profiles = this.analyticsProfiles();
    const profileA = profiles.get(a);
    const profileB = profiles.get(b);
    if (!profileA || !profileB) {
      const missing = [!profileA ? a : null, !profileB ? b : null].filter(Boolean);
      throw coreError("PROFILE_NOT_FOUND", `Browser profiles are not installed: ${missing.join(", ")}`);
    }
    const layersA = [...profileA.directions.keys()].sort((left, right) => left - right);
    const layersB = [...profileB.directions.keys()].sort((left, right) => left - right);
    const matrix = layersA.map((layerA) => {
      const whitener = this.whiteners.get(layerA);
      const directionA = profileA.directions.get(layerA)!;
      if (!whitener) return layersB.map(() => null);
      const inverseA = applySerializedInverse(whitener, directionA);
      const normA = Math.max(0, dot(directionA, inverseA));
      if (normA < 1e-12) return layersB.map(() => null);
      return layersB.map((layerB) => {
        const directionB = profileB.directions.get(layerB)!;
        const inverseB = applySerializedInverse(whitener, directionB);
        const normB = Math.max(0, dot(directionB, inverseB));
        const denominator = Math.sqrt(normA * normB);
        return denominator < 1e-12
          ? null
          : roundSix(dot(directionA, inverseB) / denominator);
      });
    });
    return {
      a,
      b,
      metric: "mahalanobis",
      layers_a: layersA,
      layers_b: layersB,
      matrix,
      model: this.modelId,
    };
  }

  private analyticsProfiles(): ReadonlyMap<string, BrowserAnalyticsProfile> {
    const profiles = new Map<string, BrowserAnalyticsProfile>();
    for (const manifold of this.manifolds) {
      const profile = this.analyticsProfile(manifold, manifold.selectorKey);
      if (profile) profiles.set(profile.info.name, profile);
    }
    for (const [name, probe] of this.attachedProbes) {
      if (probe.family !== "geometry" || profiles.has(name)) continue;
      const manifold = this.resolveProbeManifold(probe.manifold);
      const profile = this.analyticsProfile(manifold, name);
      if (profile) profiles.set(name, profile);
    }
    return profiles;
  }

  private geometryProbeHash(
    probe: Extract<ProbeInfo, { family: "geometry" }>,
  ): string {
    const manifold = this.resolveProbeManifold(probe.manifold);
    const layers = fittedLayerNumbers(manifold.tensors);
    const folded = layers.length > 0 && layers.every((layer) => {
      const prefix = `layer_${layer}`;
      const shape = manifold.tensors.description.shapes.get(`${prefix}.basis`);
      return shape?.length === 2 && shape[0] === 1 &&
        !manifold.tensors.keys.includes(`${prefix}.node_params`);
    });
    const hash = sha256.create();
    for (const layer of layers) {
      const prefix = `layer_${layer}`;
      const basisShape = manifold.tensors.description.shapes.get(`${prefix}.basis`)!;
      const rank = basisShape[0];
      if (folded) {
        const share = manifold.mahalanobisShares.get(layer)!;
        const basis = manifold.tensors.tensor(
          `${prefix}.basis`,
          [1, this.hiddenSize],
        ).data;
        updateFp32Hash(hash, Float32Array.from(basis, (value) => value * share));
        continue;
      }
      updateFp32Hash(hash, manifold.tensors.tensor(
        `${prefix}.mean`,
        [this.hiddenSize],
      ).data);
      updateFp32Hash(hash, manifold.tensors.tensor(
        `${prefix}.basis`,
        [rank, this.hiddenSize],
      ).data);
      updateFp32Hash(hash, manifold.tensors.tensor(
        `${prefix}.read`,
        [rank, this.hiddenSize],
      ).data);
      if (manifold.tensors.keys.includes(`${prefix}.node_coords`)) {
        updateFp32Hash(hash, manifold.tensors.tensor(
          `${prefix}.node_coords`,
          [manifold.labels.length, rank],
        ).data);
      }
    }
    return bytesToHex(hash.digest());
  }

  private analyticsProfile(
    manifold: CoreManifold,
    name: string,
  ): BrowserAnalyticsProfile | null {
    const directions = new Map<number, Float32Array>();
    for (const layer of fittedLayerNumbers(manifold.tensors)) {
      const prefix = `layer_${layer}`;
      const shape = manifold.tensors.description.shapes.get(`${prefix}.basis`);
      if (
        !shape || shape.length !== 2 || shape[0] !== 1 ||
        manifold.tensors.keys.includes(`${prefix}.node_params`)
      ) return null;
      const share = manifold.mahalanobisShares.get(layer);
      if (share === undefined || !Number.isFinite(share)) return null;
      const basis = manifold.tensors.tensor(`${prefix}.basis`, [1, this.hiddenSize]).data;
      directions.set(layer, Float32Array.from(basis, (value) => value * share));
    }
    if (directions.size === 0) return null;
    return {
      info: {
        name,
        layers: [...directions.keys()].sort((left, right) => left - right),
        metadata: {
          source: "browser-core-pack",
          manifold: manifold.key,
          selector_key: manifold.selectorKey,
          feature_space: manifold.featureSpace,
          variant: manifold.variant,
          variant_identity: manifold.variantIdentity,
        },
      },
      directions,
    };
  }

  /** The loaded model's unit sites and the core pack's unit statistics (B5): `neuron/`,
   *  `head/` and `slens/` atoms, unit probes and unit gates lower through it; without one they
   *  are refused (`instrumentAtomUnavailable`). Directions it serves are prepared by the caller
   *  (async, on the device) before a compile. */
  setUnitSource(source: BrowserUnitProgramSource | null): void {
    this.unitSource = source;
    this.unitSourceVersion += 1;
    this.melatoninProgram = null;
  }

  /** How a gate reads an attached lens or SAE probe on the loaded engine (its instrument family's
   *  residual reading, `melatonin/instrumentFamilies.ts`); null, or a source answering null for a
   *  probe, leaves gates on that probe refused. A manifold refresh carries it over. */
  setProbeGates(source: BrowserProbeGateSource | null): void {
    this.probeGates = source;
    this.melatoninProgram = null;
  }

  /** `expression` composed by drowse-core for melatonin, with `probeRequests` attached for the
   *  compile (else the session's attached probes). The last result is kept: the same expression,
   *  probes and unit source answer the same objects. */
  compileMelatonin(
    expression: string,
    probeRequests?: readonly ProbeRequest[],
  ): BrowserMelatoninSteering {
    const key = JSON.stringify([expression, probeRequests ?? this.listProbes(), this.unitSourceVersion]);
    if (this.melatoninProgram?.key === key) return this.melatoninProgram.steering;
    let steering: BrowserMelatoninSteering;
    if (probeRequests === undefined) {
      steering = this.composeMelatonin(expression);
    } else {
      const previous = [...this.attachedProbes.entries()];
      this.attachedProbes.clear();
      try {
        for (const request of probeRequests) this.attachProbe(request);
        steering = this.composeMelatonin(expression);
      } finally {
        this.attachedProbes.clear();
        for (const [name, probe] of previous) this.attachedProbes.set(name, probe);
        this.syncPinnedJlensWords();
      }
    }
    this.melatoninProgram = { key, steering };
    return steering;
  }

  /** Native `SteeringComposer.compose`: each IR term, in order, onto drowse-core's `Composer`
   *  (`PlanBuilder`) with the neutral means and whitener: a vector with its atom's profile
   *  (a 2-node manifold folded to `basis · share`, an instrument atom's directions), a projection
   *  with the LEACE-projected profile, an ablation with its target's profile, a unit ablation at
   *  its site and a `%` term with the fitted manifold itself. drowse-core does the rest (gains,
   *  grouping by control, curved-before-affine, the wire). */
  private composeMelatonin(expression: string): BrowserMelatoninSteering {
    const parsed = expression.trim()
      ? parseSteeringExpression(expression, { manifolds: this.steeringManifolds() })
      : null;
    const resolved = this.foldResolvedTerms(
      (parsed?.terms ?? []).map((term) => this.resolveTerm(term)),
    );
    const steeringTerms = this.placeTerms(resolved);
    const metadata = {
      activeRole: this.activeRole(resolved),
      steeringExpression: parsed === null ? "" : formatSteering(parsed.ir),
      steeringParts: parsed === null ? [] : steeringParts(parsed.ir),
      steeringTerms,
      steeringDepth: this.layerMap.length,
    };
    if (parsed === null || parsed.ir.terms.length === 0) {
      return { program: null, unitGates: new Map(), residualGates: new Map(), ...metadata };
    }
    const byKey = new Map(resolved.map((term) => [term.irKey, term]));
    const whitener = this.coreWhitener();
    const means = new Map(this.layerMap.map((layer) => [layer, Float32Array.from(this.whiteners.get(layer)!.mean)]));
    const composer = new drowseCore.Composer(this.layerMap.length, means, whitener);
    let program: CoreProgram;
    try {
      for (const { key, term } of parsed.ir.terms) {
        const control: CoreControl = term.control ?? parsed.ir.control;
        const entry = byKey.get(key);
        if (entry === undefined) throw coreError("CORE_PACK_EXPRESSION_UNAVAILABLE", `${key} did not resolve`);
        switch (term.kind) {
          case "vector":
            composer.addVector(key, this.melatoninProfile(entry.base), term.coeff, {
              control, layers: drowseCore.splitLayerClause(key)[1] as CoreLayerScope,
            });
            break;
          case "projected":
            composer.addVector(key, this.melatoninProjected(entry), term.coeff, { control, layers: term.layers });
            break;
          case "ablation":
            composer.addAblation(key, this.melatoninProfile(entry.base), term.coeff, { control, layers: term.layers });
            break;
          case "unit_ablation": {
            const unit = entry.base.kind === "instrument" ? entry.base.unit : undefined;
            if (unit === undefined) throw coreError("CORE_PACK_EXPRESSION_UNAVAILABLE", `${key} names no unit`);
            composer.addUnit(key, this.melatoninUnitSpec(unit), term.coeff, { control });
            break;
          }
          case "manifold": {
            if (entry.base.kind !== "manifold") {
              throw coreError("CORE_PACK_EXPRESSION_UNAVAILABLE", `${key} names no fitted manifold`);
            }
            composer.addManifold(term.manifold, this.coreManifoldObject(entry.base.manifold), term.position, term.along, {
              onto: term.onto, control, layers: term.layers, term: key,
            });
            break;
          }
        }
      }
      program = composer.finish();
    } catch (error) {
      composer.free();
      // drowse's `OverlappingManifoldError` (steering/hooks.py) keeps the browser's code and status.
      if (error instanceof Error && error.name === "OverlappingManifoldError") {
        throw Object.assign(coreError("CORE_PACK_CURVED_OVERLAP", error.message), {
          status: 422, recoverable: false,
        });
      }
      throw error;
    }
    try {
      const { unitGates, residualGates } = this.melatoninGates(program);
      return { program, unitGates, residualGates, ...metadata };
    } catch (error) {
      program.free();
      throw error;
    }
  }

  /** The program's gates by the probe each reads (native `resolve_gates`): a unit tap for any
   *  unit, attached or not; an attached geometry probe through drowse-core's `GeometryProbe`. A
   *  probe nothing attached never fires; an attached lens or SAE probe through the engine's probe
   *  gates (`setProbeGates`), refused where it has none. */
  private melatoninGates(program: CoreProgram): {
    unitGates: Map<string, MelatoninUnitGateSpec>;
    residualGates: Map<string, ResidualGatePort>;
  } {
    const unitGates = new Map<string, MelatoninUnitGateSpec>();
    const residualGates = new Map<string, ResidualGatePort>();
    for (const read of program.reads()) {
      const name = read.probe;
      const attached = this.attachedProbes.get(name);
      const namespace = unitNamespaceOf(name);
      if (attached?.family === "units" || (attached === undefined && namespace !== null)) {
        const source = this.unitSource;
        if (source === null || source.scales === null || source.spec === null) {
          throw instrumentAtomUnavailable(namespace ?? "neuron");
        }
        const unit = attached?.family === "units"
          ? servedUnit(attached)
          : resolveUnitAtom(source, namespace!, name.slice(namespace!.length + 1));
        const value = unitTapScale(source.scales, source.spec, unit).value;
        unitGates.set(name, { unit, scale: typeof value === "number" ? [value] : [...value] });
        continue;
      }
      if (attached === undefined) continue;
      if (attached.family !== "geometry") {
        const port = this.probeGates?.(attached) ?? null;
        if (port === null) {
          throw Object.assign(
            coreError("STEERING_GATE_UNAVAILABLE", `Gates on ${attached.family} probes are not available on melatonin yet (${name})`),
            { status: 422, recoverable: true },
          );
        }
        residualGates.set(name, port);
        continue;
      }
      const probe = this.coreGeometryProbe(name, attached);
      residualGates.set(name, {
        layers: probe.layers,
        gateValue: (hidden, key) => probe.gateValue(hidden, key),
      });
    }
    return { unitGates, residualGates };
  }

  /** The neutral whitener as drowse-core's (native `resident_whitener`), built once. */
  private coreWhitener(): CoreWhitener {
    if (this.coreWhitenerValue !== null) return this.coreWhitenerValue;
    if (this.whiteners.size !== this.layerMap.length) {
      throw coreError(
        "CORE_PACK_WHITENER_UNAVAILABLE",
        "Steering on melatonin requires the exact neutral whitener",
      );
    }
    const factors = new drowseCore.WhitenerFactors();
    try {
      for (const layer of this.layerMap) {
        const whitener = this.whiteners.get(layer)!;
        factors.addLayer(layer, Float32Array.from(whitener.mean), whitener.basis, whitener.eigenvalues, whitener.ridge);
      }
      this.coreWhitenerValue = factors.finish();
    } finally {
      factors.free();
    }
    return this.coreWhitenerValue;
  }

  /** A fitted manifold as drowse-core holds it (`Manifold.fromParts`), built once. A flat layer's
   *  coordinate normalization is the identity (native `LayerSubspace.affine`). */
  private coreManifoldObject(manifold: CoreManifold): CoreManifoldObject {
    const cached = this.coreManifoldObjects.get(manifold);
    if (cached !== undefined) return cached;
    const tensors = manifold.tensors;
    const shape = (key: string) => tensors.description.shapes.get(key);
    const matrix = (key: string) => {
      const dims = shape(key);
      if (dims === undefined) return null;
      const [count, width] = dims.length === 1 ? [dims[0], 1] : [dims[0], dims[1]];
      return rows(tensors.tensor(key, dims).data, count, width);
    };
    const vector = (key: string) => {
      const dims = shape(key);
      return dims === undefined ? null : tensors.tensor(key, dims).data;
    };
    const layers = new Map(fittedLayerNumbers(tensors).map((layer) => {
      const prefix = `layer_${layer}`;
      const basis = matrix(`${prefix}.basis`)!;
      const read = matrix(`${prefix}.read`);
      if (read === null) throw coreError("CORE_PACK_MANIFOLD_INVALID", `${manifold.key} layer ${layer} has no read rows`);
      const affineMap = matrix(`${prefix}.affine_map`);
      const flatWidth = affineMap?.length ?? basis.length;
      const curved = tensors.keys.includes(`${prefix}.node_params`);
      return [layer, {
        mean: vector(`${prefix}.mean`)!,
        basis,
        read,
        coord_offset: curved ? vector(`${prefix}.coord_offset`)! : new Float32Array(flatWidth),
        coord_scale: curved ? vector(`${prefix}.coord_scale`)! : new Float32Array(flatWidth).fill(1),
        node_params: matrix(`${prefix}.node_params`),
        rbf_weights: matrix(`${prefix}.rbf_weights`),
        poly_coeffs: matrix(`${prefix}.poly_coeffs`),
        sigma_rbf_weights: matrix(`${prefix}.sigma_rbf_weights`),
        sigma_poly_coeffs: matrix(`${prefix}.sigma_poly_coeffs`),
        node_coords: matrix(`${prefix}.node_coords`),
        affine_map: affineMap,
      }];
    }));
    const object = drowseCore.Manifold.fromParts({
      name: manifold.name,
      domain: manifold.domain,
      node_labels: [...manifold.labels],
      node_coords: coreNodeCoordinates(tensors, manifold.labels.length),
      layers,
      feature_space: manifold.featureSpace,
      node_roles: [...manifold.nodeRoles],
      shares: new Map(manifold.mahalanobisShares),
      origins: new Map(manifold.originPerLayer),
    });
    this.coreManifoldObjects.set(manifold, object);
    return object;
  }

  /** An atom's steering profile (native `ensure_profile_registered`): an instrument atom's
   *  directions, or a 2-node manifold folded to `basis · share` (`folded_directions`). */
  private melatoninProfile(atom: ResolvedCoreAtom): Map<number, Float32Array> {
    if (atom.kind === "instrument") {
      if (atom.directions.size === 0) {
        throw coreError("UNIT_DIRECTION_UNPREPARED", `${atom.key}'s write was not read off the model before compiling`);
      }
      return new Map(atom.directions);
    }
    const profile = new Map<number, Float32Array>();
    for (const layer of fittedLayerNumbers(atom.manifold.tensors)) {
      const direction = this.atomProfileDirection(atom, layer);
      if (direction !== null) profile.set(layer, Float32Array.from(direction));
    }
    return profile;
  }

  /** Native `project_profile`: LEACE in the neutral metric at each layer of the base, `|` passing
   *  a layer the onto profile lacks through and `~` dropping it. */
  private melatoninProjected(term: ResolvedCoreTerm): Map<number, Float32Array> {
    const profile = new Map<number, Float32Array>();
    const base = this.melatoninProfile(term.base);
    for (const layer of base.keys()) {
      const whitener = this.whiteners.get(layer);
      if (whitener === undefined) {
        throw coreError("CORE_PACK_WHITENER_UNAVAILABLE", `project_profile needs a whitener covering layer ${layer}`);
      }
      const direction = this.termDirection(term, layer, whitener);
      if (direction !== null) profile.set(layer, Float32Array.from(direction));
    }
    if (profile.size === 0) {
      throw Object.assign(
        coreError("STEERING_COMPOSITION", `project_profile: no layers produced for operator '${term.projection?.operator}'`),
        { status: 422, recoverable: false },
      );
    }
    return profile;
  }

  /** A unit's ablation site (native `UnitsRuntime.site`): one neuron of `mlp.act`, or one head's
   *  `head_dim` coordinates of `attn.z`, blended toward its neutral mean. */
  private melatoninUnitSpec(unit: UnitRef): CoreUnitSpec {
    const source = this.unitSource;
    if (source === null || source.spec === null) throw instrumentAtomUnavailable(unit.kind);
    const mean = unitMean(source, unit);
    const spec = source.spec;
    return unit.kind === "neuron"
      ? { layer: unit.layer, point: "mlp.act", start: unit.index, stop: unit.index + 1, width: spec.dFF, mean: [mean as number] }
      : {
          layer: unit.layer, point: "attn.z", start: unit.index * spec.headDim, stop: (unit.index + 1) * spec.headDim,
          width: spec.nHeads * spec.headDim, mean: mean as Float32Array,
        };
  }

  private activeRole(terms: readonly ResolvedCoreTerm[]): string | null {
    const explicitRoles = new Set<string>();
    for (const term of terms) {
      if (term.base.kind === "manifold" && term.base.requestedRole !== null) {
        explicitRoles.add(term.base.requestedRole);
      }
      if (
        term.projection?.onto.kind === "manifold" &&
        term.projection.onto.requestedRole !== null
      ) {
        explicitRoles.add(term.projection.onto.requestedRole);
      }
    }
    if (explicitRoles.size > 1) {
      throw coreError(
        "CORE_PACK_ROLE_CONFLICT",
        `A browser steering expression cannot compose different role baselines (${[...explicitRoles].join(", ")})`,
      );
    }
    const explicitRole = explicitRoles.values().next().value ?? null;
    if (explicitRole !== null) return explicitRole;

    let inferredRole: string | null = null;
    let inferredCoefficient = -1;
    for (const term of terms) {
      if (term.base.kind !== "manifold" || term.manifoldPosition === null) continue;
      let role: string | null;
      try {
        role = nearestNodeRole(term.base.manifold, term.manifoldPosition);
      } catch {
        continue;
      }
      if (role === null) continue;
      const coefficient = Math.abs(term.coefficient);
      if (inferredRole === null || coefficient > inferredCoefficient) {
        inferredRole = role;
        inferredCoefficient = coefficient;
      }
    }
    return inferredRole;
  }

  private syncPinnedJlensWords(): void {
    this.instruments.setPinnedJlensWords(
      [...this.attachedProbes.values()].flatMap((probe) =>
        probe.family === "lens" && probe.namespace === "jlens" ? [probe.word] : []
      ),
    );
  }

  private resolveProbeManifold(selector: string): CoreManifold {
    let parsed;
    try {
      parsed = parseSteeringExpression(selector);
    } catch {
      throw coreError(
        "CORE_PACK_SELECTOR_NOT_FOUND",
        `Installed browser packs do not contain manifold ${selector}`,
      );
    }
    if (
      parsed.terms.length !== 1 || parsed.terms[0].ablation ||
      parsed.terms[0].selector.projection !== null ||
      parsed.terms[0].selector.manifoldPosition !== null ||
      parsed.terms[0].trigger !== null
    ) {
      throw coreError(
        "CORE_PACK_SELECTOR_NOT_FOUND",
        `Installed browser packs do not contain manifold ${selector}`,
      );
    }
    return this.resolveManifoldAtom(parsed.terms[0].selector.base).manifold;
  }

  private assertGeometryProbeLowerable(manifold: CoreManifold): void {
    const fitted = fittedLayerNumbers(manifold.tensors);
    if (fitted.length === 0) {
      throw coreError("CORE_PACK_GATE_PROBE_UNAVAILABLE", `Probe ${manifold.key} has no fitted layers`);
    }
    for (const layer of fitted) {
      const prefix = `layer_${layer}`;
      if (!this.layerMap.includes(layer)) {
        throw coreError(
          "CORE_PACK_LAYER_MISMATCH",
          `Probe ${manifold.key} layer ${layer} is outside the compiled model layer map`,
        );
      }
      const shape = manifold.tensors.description.shapes.get(`${prefix}.basis`);
      if (
        !shape || shape.length !== 2 || shape[1] !== this.hiddenSize ||
        shape[0] < 1 || shape[0] > BROWSER_STEERING_LIMITS.maxRank
      ) {
        throw coreError(
          "CORE_PACK_GATE_PROBE_UNAVAILABLE",
          `Probe ${manifold.key} layer ${layer} has a basis the browser runtime cannot read`,
        );
      }
      if (!this.whiteners.has(layer)) {
        throw coreError(
          "CORE_PACK_WHITENER_UNAVAILABLE",
          `Probe ${manifold.key} requires a neutral whitener for layer ${layer}`,
        );
      }
    }
  }

  private geometryProbeInfo(
    manifold: CoreManifold,
    name: string,
    requestedTopN: number | undefined,
  ): GeometryProbeInfo {
    const layers = fittedLayerNumbers(manifold.tensors);
    const firstLayer = layers[0];
    const prefix = `layer_${firstLayer}`;
    // Native's attach route: a missing or non-positive count is 3, and a read clamps the count to
    // the candidates (a one-node manifold beside neutral ranks two).
    const topN = requestedTopN === undefined || requestedTopN <= 0 ? 3 : requestedTopN;
    if (!Number.isSafeInteger(topN)) {
      throw coreError("INVALID_PROBE", "Probe nearest-node count is outside its supported range");
    }
    return {
      family: "geometry",
      name,
      manifold: manifold.selectorKey,
      top_n: topN,
      layers,
      node_labels: [...manifold.labels],
      node_count: manifold.labels.length,
      domain: structuredClone(manifold.domain) as GeometryProbeInfo["domain"],
      intrinsic_dim: manifoldIntrinsicDimension(manifold),
      feature_space: "residual",
      is_affine: !manifold.tensors.keys.includes(`${prefix}.node_params`),
      node_coords: coreNodeCoordinates(manifold.tensors, manifold.labels.length),
    };
  }

  private pushFragment(
    term: ResolvedCoreTerm,
    layer: number,
    whitener: SerializedMahalanobisWhitener,
  ): { basis: Float64Array[]; direction: Float64Array } | null {
    if (term.manifoldPosition === null) {
      const direction = this.termDirection(term, layer, whitener);
      return direction === null ? null : { basis: [direction], direction };
    }
    const atom = term.base as ResolvedManifoldAtom;
    const prefix = `layer_${layer}`;
    const shape = atom.manifold.tensors.description.shapes.get(`${prefix}.basis`);
    if (shape === undefined) return null;
    if (
      shape.length !== 2 || shape[0] < 1 || shape[1] !== this.hiddenSize ||
      shape[0] > BROWSER_STEERING_LIMITS.maxRank
    ) {
      throw coreError(
        "CORE_PACK_TENSOR_INVALID",
        `Flat manifold ${atom.manifold.key} layer ${layer} has an incompatible basis`,
      );
    }
    const weights = resolveAffinePositionWeights(atom.manifold, term.manifoldPosition);
    const direction = affineManifoldPositionDirection(
      atom,
      weights,
      layer,
      this.hiddenSize,
    );
    if (direction === null) return null;
    const basis = rows64(
      atom.manifold.tensors.tensor(`${prefix}.basis`, [shape[0], this.hiddenSize]).data,
      shape[0],
      this.hiddenSize,
    );
    return { basis, direction };
  }

  private termDirection(
    term: ResolvedCoreTerm,
    layer: number,
    whitener: SerializedMahalanobisWhitener,
  ): Float64Array | null {
    if (term.projection === null) return this.atomNodeDirection(term.base, layer);
    const base = this.atomProfileDirection(term.base, layer);
    if (base === null) return null;
    const onto = this.atomProfileDirection(term.projection.onto, layer);
    if (onto === null) return term.projection.operator === "|" ? base : null;
    const projected = leaceProject(whitener, base, onto, term.projection.operator);
    return euclideanNorm(projected) < 1e-9 ? null : projected;
  }

  private atomNodeDirection(atom: ResolvedCoreAtom, layer: number): Float64Array | null {
    if (atom.kind === "instrument") {
      const direction = atom.directions.get(layer);
      return direction === undefined ? null : Float64Array.from(direction);
    }
    const values = this.atomLayerValues(atom, layer);
    if (values === null) return null;
    return Float64Array.from(values.basis, (value) => value * values.nodeCoordinate);
  }

  private atomProfileDirection(atom: ResolvedCoreAtom, layer: number): Float64Array | null {
    if (atom.kind === "instrument") {
      const direction = atom.directions.get(layer);
      return direction === undefined ? null : Float64Array.from(direction);
    }
    const values = this.atomLayerValues(atom, layer);
    if (values === null) return null;
    return Float64Array.from(values.basis, (value) => value * values.mahalanobisShare);
  }

  private atomLayerValues(
    atom: ResolvedManifoldAtom,
    layer: number,
  ): { basis: Float32Array; nodeCoordinate: number; mahalanobisShare: number } | null {
    const prefix = `layer_${layer}`;
    if (!atom.manifold.tensors.keys.includes(`${prefix}.basis`)) return null;
    if (atom.manifold.tensors.keys.includes(`${prefix}.node_params`)) {
      throw coreError(
        "CORE_PACK_CURVED_UNAVAILABLE",
        "The browser runtime cannot execute this curved manifold steering",
      );
    }
    const basis = atom.manifold.tensors.tensor(`${prefix}.basis`, [1, this.hiddenSize]).data;
    const coordinates = atom.manifold.tensors.tensor(
      `${prefix}.node_coords`,
      [atom.manifold.labels.length, 1],
    ).data;
    const mahalanobisShare = atom.manifold.mahalanobisShares.get(layer);
    if (mahalanobisShare === undefined) {
      throw coreError(
        "CORE_PACK_METRIC_MISSING",
        `Core manifold layer ${layer} has no Mahalanobis share`,
      );
    }
    return { basis, nodeCoordinate: coordinates[atom.labelIndex], mahalanobisShare };
  }

  steeringDelta(parent: string | null, child: string | null): string {
    const parentTerms = this.alphaMap(parent);
    const childTerms = this.alphaMap(child);
    const keys = new Set([...parentTerms.keys(), ...childTerms.keys()]);
    const deltas = [...keys].map((key) => ({
      key,
      value: (childTerms.get(key) ?? 0) - (parentTerms.get(key) ?? 0),
    })).filter((entry) => Math.abs(entry.value) > 1e-12)
      .sort((left, right) => Math.abs(right.value) - Math.abs(left.value) || left.key.localeCompare(right.key));
    return deltas.map((entry, index) => {
      const value = formatCoefficient(entry.value);
      return `${index > 0 && entry.value >= 0 ? "+" : ""}${value} ${entry.key}`;
    }).join(" ");
  }

  private alphaMap(expression: string | null): Map<string, number> {
    const output = new Map<string, number>();
    if (!expression?.trim()) return output;
    for (const term of parseSteeringExpression(expression, { manifolds: this.steeringManifolds() }).terms) {
      const key = this.steeringDeltaKey(term);
      output.set(key, (output.get(key) ?? 0) + term.coefficients[0]);
    }
    return output;
  }

  private steeringDeltaKey(term: SteeringExpressionTerm): string {
    const base = term.selector.base;
    const onto = term.selector.onto;
    const containsJlens = base.namespace === "jlens" || onto?.namespace === "jlens";
    if (!containsJlens || term.selector.manifoldPosition !== null) {
      return this.resolveTerm(term).key;
    }
    if (term.coefficients.length !== 1 || term.ablation && onto !== null) {
      throw coreError(
        "CORE_PACK_EXPRESSION_UNAVAILABLE",
        "The browser GPU compiler cannot lower this steering expression",
      );
    }
    for (const atom of [base, onto]) {
      if (atom === null) continue;
      if (atom.namespace !== "jlens") {
        this.resolveAtom(atom);
        continue;
      }
      if (atom.variant !== "raw") {
        throw coreError(
          "CORE_PACK_VARIANT_UNAVAILABLE",
          "R-lens atoms do not take manifold variants",
        );
      }
      if (!this.instruments.capabilities().jlens) {
        throw coreError(
          "JLENS_PACK_UNAVAILABLE",
          "Install the compatible R-lens pack to use jlens/<word>",
        );
      }
    }
    const clause = formatLayerClause(term.layers);
    return onto === null
      ? `${term.ablation ? "!" : ""}${formatAtom(base)}${clause}`
      : `${formatAtom(base)}${term.selector.projection}${formatAtom(onto)}${clause}`;
  }

  private resolveTerm(term: SteeringExpressionTerm): ResolvedCoreTerm {
    if (term.ablation && term.selector.projection !== null) {
      throw coreError(
        "CORE_PACK_EXPRESSION_UNAVAILABLE",
        "The browser GPU compiler cannot lower this steering expression",
      );
    }
    const base = term.selector.manifoldPosition === null
      ? this.resolveAtom(term.selector.base)
      : this.resolveManifoldAtom(term.selector.base);
    const projection = term.selector.projection === null
      ? null
      : {
          operator: term.selector.projection,
          onto: this.resolveAtom(term.selector.onto!),
        };
    // A plain term on a manifold's label or 2-node name is a `%` term, so it takes `along,onto`.
    const position = term.selector.manifoldPosition !== null ||
      (projection === null && !term.ablation && base.kind === "manifold");
    if (term.coefficients.length > (position ? 2 : 1)) {
      throw coreError(
        "CORE_PACK_EXPRESSION_UNAVAILABLE",
        "The browser GPU compiler cannot lower this steering expression",
      );
    }
    const layers: LayerScope = term.layers;
    const manifoldPosition = term.selector.manifoldPosition === null &&
        projection === null && !term.ablation && base.kind === "manifold" &&
        base.labelAlias && manifoldLabelNeedsPosition(base.manifold)
      ? base.manifold.labels[base.labelIndex]
      : term.selector.manifoldPosition;
    const baseKey = term.selector.manifoldPosition === null
      ? base.key
      : `${base.key}%${formatManifoldPosition(term.selector.manifoldPosition)}`;
    return {
      key: (projection === null
        ? `${term.ablation ? "!" : ""}${baseKey}`
        : `${formatAtom(term.selector.base)}${projection.operator}${formatAtom(term.selector.onto!)}`) +
        formatLayerClause(layers),
      base,
      projection,
      coefficient: term.coefficients[0],
      coefficients: term.coefficients,
      ablation: term.ablation,
      trigger: normalizeTrigger(term.trigger),
      manifoldPosition,
      layers,
      irKey: term.key,
      actsAt: null,
    };
  }

  /** The installed manifolds as the grammar's bare-atom ladder sees them, one per folder (also
   *  what the loom's `inverted` regen resolves against). */
  steeringManifolds(): SteeringManifoldEntry[] {
    const entries = new Map<string, SteeringManifoldEntry>();
    for (const manifold of this.manifolds) {
      const key = `${manifold.namespace}/${manifold.name}`;
      if (!entries.has(key)) {
        entries.set(key, {
          namespace: manifold.namespace,
          name: manifold.name,
          fitMode: manifold.fitMode,
          labels: manifold.labels,
        });
      }
    }
    return [...entries.values()];
  }

  /** The layers a resolved term can act on: its atom's fitted layers (a `~` projection's where
   *  both operands are fitted and the projection is not zero, as `project_profile` drops a
   *  degenerate `onto`). */
  private termFittedLayers(term: ResolvedCoreTerm): number[] {
    const atomLayers = (atom: ResolvedCoreAtom): number[] => atom.kind === "instrument"
      ? atom.unit !== undefined ? [atom.unit.layer] : [...atom.directions.keys()]
      : fittedLayerNumbers(atom.manifold.tensors);
    const base = atomLayers(term.base);
    if (term.projection?.operator !== "~") return [...base].sort((a, b) => a - b);
    const ontoLayers = atomLayers(term.projection.onto);
    const onto = new Set(ontoLayers);
    const fitted = base.filter((layer) => {
      if (!onto.has(layer)) return false;
      // Without a whitener the term is refused at lowering, so the layer stays listed.
      const whitener = this.whiteners.get(layer);
      return whitener === undefined || this.termDirection(term, layer, whitener) !== null;
    }).sort((a, b) => a - b);
    if (fitted.length === 0) {
      const list = (layers: number[]) => `[${[...layers].sort((a, b) => a - b).join(", ")}]`;
      throw Object.assign(
        coreError(
          "STEERING_COMPOSITION",
          `project_profile: no layers produced for operator '~' (base layers: ${list(base)}, ` +
            `onto layers: ${list(ontoLayers)})`,
        ),
        { status: 422, recoverable: false },
      );
    }
    return fitted;
  }

  /** Select each folded term's layers (`select_term_layers`: 422 on a clause naming an unfitted
   *  layer) and report where each acts, weighed alone as composition weighs it (`term_layers`). */
  private placeTerms(terms: ResolvedCoreTerm[]): BrowserSteeringTermLayers[] {
    return terms.map((term, index) => {
      const fitted = this.termFittedLayers(term);
      let chosen: number[] | null;
      try {
        chosen = selectTermLayers(term.irKey, fitted, term.layers, this.layerMap.length);
      } catch (error) {
        throw Object.assign(
          coreError("STEERING_COMPOSITION", error instanceof Error ? error.message : String(error)),
          { status: 422, recoverable: false },
        );
      }
      terms[index] = { ...term, actsAt: chosen === null ? null : new Set(chosen) };
      const raw = fitted.map((layer) => this.termLayerShare(term, layer));
      const total = raw.reduce((sum, value) => sum + value, 0);
      const share = Number.isFinite(total) && total > 0
        ? raw.map((value) => value / total * fitted.length)
        : fitted.map(() => 1);
      return { key: term.irKey, fitted, share, layers: chosen ?? fitted };
    });
  }

  /** A term's raw weight at `layer`: an ablation's is even, a curved position's its baked
   *  Mahalanobis share, a push's its whitened displacement. */
  private termLayerShare(term: ResolvedCoreTerm, layer: number): number {
    if (term.ablation) return 1;
    if (
      term.manifoldPosition !== null && term.base.kind === "manifold" &&
      isCurvedManifold(term.base.manifold)
    ) {
      return Math.max(0, term.base.manifold.mahalanobisShares.get(layer) ?? 0);
    }
    const whitener = this.whiteners.get(layer);
    if (whitener === undefined) return 0;
    const fragment = this.pushFragment(term, layer, whitener);
    return fragment === null ? 0 : Math.max(0, mahalanobisNorm(whitener, fragment.direction));
  }

  /** Merge the terms that share an IR key, as the grammar's fold (which ran first and checked
   *  their triggers and positions) merges them. A label term and an explicit-position term on one
   *  node keep different keys (`local/demo%alert`, `demo%alert`), so they stay two terms. */
  private foldResolvedTerms(
    terms: readonly ResolvedCoreTerm[],
  ): ResolvedCoreTerm[] {
    const folded = new Map<string, ResolvedCoreTerm>();
    for (const term of terms) {
      const previous = folded.get(term.irKey);
      if (previous === undefined) {
        folded.set(term.irKey, term);
        continue;
      }
      const coefficient = previous.coefficient + term.coefficient;
      const manifold = !term.ablation && term.projection === null &&
        (term.manifoldPosition !== null || term.base.kind === "manifold");
      folded.set(term.irKey, {
        ...previous,
        coefficient,
        coefficients: manifold
          ? [coefficient, (previous.coefficients[1] ?? 0) + (term.coefficients[1] ?? 0)]
          : [coefficient],
      });
    }
    return [...folded.values()];
  }

  private resolveManifoldAtom(atom: SteeringAtom): ResolvedManifoldAtom {
    const matches = this.manifolds.filter((manifold) =>
      manifold.name === atom.concept &&
      (atom.namespace === null || manifold.namespace === atom.namespace)
    );
    const identities = new Set(matches.map((manifold) => manifold.key));
    if (identities.size !== 1) {
      throw coreError(
        identities.size === 0 ? "CORE_PACK_SELECTOR_NOT_FOUND" : "CORE_PACK_SELECTOR_AMBIGUOUS",
        `Core manifold ${atom.namespace ? `${atom.namespace}/` : ""}${atom.concept} is not unique`,
      );
    }
    const selected = this.selectManifoldVariant(matches, atom.variant, true);
    return {
      kind: "manifold",
      key: selected.key,
      manifold: selected.manifold,
      labelIndex: 0,
      requestedRole: selected.requestedRole,
      labelAlias: false,
    };
  }

  /** Native `LensInstrument._raised`: a `jlens/` atom (`W_U[v] J_l`) or an `slens/` atom
   *  (`K_l ẽ_v`) is a read, and its steering profile is the vector it raises to, `Σu`: the write
   *  that moves the reading furthest per unit of Mahalanobis displacement. Folded, it reads with
   *  `u` again, so `!` zeroes exactly the token's reading (LEACE). Probes keep the reads. */
  private raisedLensReads(
    key: string,
    reads: ReadonlyMap<number, Float32Array>,
  ): ReadonlyMap<number, Float32Array> {
    const memo = this.raisedReads.get(reads);
    if (memo !== undefined) return memo;
    const layers = [...reads.keys()].sort((left, right) => left - right);
    if (layers.some((layer) => !this.whiteners.has(layer))) {
      throw coreError(
        "CORE_PACK_WHITENER_UNAVAILABLE",
        `${key} needs a Mahalanobis whitener covering its layers [${layers.join(", ")}]: a lens atom is a read, and steering writes along its whitener-raised vector`,
      );
    }
    const raised = new Map(layers.map((layer) => [
      layer,
      Float32Array.from(raiseLensRead(this.whiteners.get(layer)!, reads.get(layer)!)),
    ]));
    this.raisedReads.set(reads, raised);
    return raised;
  }

  private resolveAtom(atom: SteeringAtom): ResolvedCoreAtom {
    if (atom.namespace === "sae") {
      if (atom.variant !== "raw") {
        throw coreError("CORE_PACK_VARIANT_UNAVAILABLE", "SAE atoms do not take manifold variants");
      }
      const feature = this.instruments.saeFeature(atom.concept);
      return {
        kind: "instrument",
        key: feature.key,
        family: "sae",
        directions: new Map([[feature.layer, feature.direction]]),
        saeFeature: feature,
      };
    }
    if (atom.namespace === "jlens") {
      if (atom.variant !== "raw") {
        throw coreError("CORE_PACK_VARIANT_UNAVAILABLE", "R-lens atoms do not take manifold variants");
      }
      const token = this.instruments.jlensToken(atom.concept);
      return {
        kind: "instrument",
        key: token.key,
        family: "jlens",
        directions: this.raisedLensReads(token.key, token.directions),
        saeFeature: null,
      };
    }
    if (atom.namespace !== null && UNIT_NAMESPACES.has(atom.namespace)) {
      const source = this.unitSource;
      if (source === null) throw instrumentAtomUnavailable(atom.namespace);
      if (atom.variant !== "raw") {
        throw coreError("CORE_PACK_VARIANT_UNAVAILABLE", "Unit atoms do not take manifold variants");
      }
      const unit = resolveUnitAtom(source, atom.namespace, atom.concept);
      const write = unit.kind === "neuron" ? source.neuronWrite(unit.layer, unit.index) : null;
      return {
        kind: "instrument",
        key: unitName(unit),
        family: "units",
        directions: write === null ? new Map() : new Map([[unit.layer, write]]),
        saeFeature: null,
        unit,
      };
    }
    if (atom.namespace === "slens") {
      const source = this.unitSource;
      if (source === null) throw instrumentAtomUnavailable(atom.namespace);
      if (atom.variant !== "raw") {
        throw coreError("CORE_PACK_VARIANT_UNAVAILABLE", "S-lens atoms do not take manifold variants");
      }
      const prepared = source.slensAtom(atom.concept);
      if (prepared === null) {
        throw coreError("SLENS_ATOM_UNPREPARED", `slens/${atom.concept} was not resolved before compiling`);
      }
      return {
        kind: "instrument",
        key: `slens/${atom.concept}`,
        family: "slens",
        directions: this.raisedLensReads(`slens/${atom.concept}`, prepared.directions),
        saeFeature: null,
      };
    }
    if (atom.namespace !== null && RESERVED_NAMESPACES.has(atom.namespace)) {
      throw instrumentAtomUnavailable(atom.namespace);
    }
    if (
      atom.namespace === null && atom.variant === "raw" &&
      !atom.concept.includes(".")
    ) {
      const identities = new Map<string, { variants: CoreManifold[]; labelIndex: number; label: string }>();
      for (const manifold of this.manifolds) {
        const labelIndex = manifold.labels.indexOf(atom.concept);
        if (labelIndex < 0) continue;
        const prior = identities.get(manifold.key);
        if (prior) prior.variants.push(manifold);
        else identities.set(manifold.key, { variants: [manifold], labelIndex, label: atom.concept });
      }
      const labels = [...identities.values()]
        .filter((candidate) => candidate.label === atom.concept);
      if (labels.length > 1) {
        throw coreError(
          "CORE_PACK_SELECTOR_AMBIGUOUS",
          `Core manifold label ${atom.concept} matches multiple installed manifolds`,
        );
      }
      if (labels.length === 1) {
        const match = labels[0];
        const selected = this.selectManifoldVariant(match.variants, atom.variant, true);
        return {
          kind: "manifold",
          key: `${selected.key}%${match.label}`,
          manifold: selected.manifold,
          labelIndex: match.labelIndex,
          requestedRole: selected.requestedRole,
          labelAlias: true,
        };
      }
    }
    const canonicalConcept = canonicalConceptName(atom.concept);
    const nameVariants = this.manifolds.filter((manifold) =>
      manifold.name === canonicalConcept &&
      (atom.namespace === null || manifold.namespace === atom.namespace) &&
      manifold.fitMode === "pca" && manifold.labels.length === 2
    );
    const names = new Map<string, CoreManifold[]>();
    for (const manifold of nameVariants) {
      const variants = names.get(manifold.key) ?? [];
      variants.push(manifold);
      names.set(manifold.key, variants);
    }
    if (names.size > 1) {
      throw coreError(
        "CORE_PACK_SELECTOR_AMBIGUOUS",
        `Core manifold name ${atom.concept} exists in multiple namespaces`,
      );
    }
    if (names.size === 1) {
      const selected = this.selectManifoldVariant([...names.values()][0], atom.variant);
      return {
        kind: "manifold",
        key: `${selected.key}%${selected.manifold.labels[0]}`,
        manifold: selected.manifold,
        labelIndex: 0,
        requestedRole: selected.requestedRole,
        labelAlias: false,
      };
    }
    throw coreError(
      "CORE_PACK_SELECTOR_NOT_FOUND",
      `The required core pack does not contain ${atom.namespace ? `${atom.namespace}/` : ""}${atom.concept}`,
    );
  }

  private selectManifoldVariant(
    candidates: readonly CoreManifold[],
    variant: string,
    allowNodeRoleInference = false,
  ): { manifold: CoreManifold; key: string; requestedRole: string | null } {
    let matches: CoreManifold[];
    let requestedRole: string | null = null;
    if (variant === "raw") {
      matches = candidates.filter((candidate) => candidate.variant === "raw");
      if (
        !allowNodeRoleInference && matches.length === 1 &&
        matches[0].nodeRoles.some((role) => role !== null)
      ) {
        throw coreError(
          "CORE_PACK_ROLE_VARIANT_REQUIRED",
          `Manifold ${matches[0].key} was fitted with a role baseline; select it with :role-<name>`,
        );
      }
    } else if (variant === "role" || variant.startsWith("role-")) {
      const requested = variant === "role" ? null : variant.slice("role-".length);
      matches = candidates.filter((candidate) => {
        if (candidate.variant !== "raw" || candidate.nodeRoles.length === 0) return false;
        const role = candidate.nodeRoles[0];
        return role !== null && candidate.nodeRoles.every((value) => value === role) &&
          (requested === null || role === requested);
      });
      if (matches.length === 1) requestedRole = matches[0].nodeRoles[0];
    } else if (variant === "sae" || variant.startsWith("sae-")) {
      const release = variant === "sae" ? null : variant.slice("sae-".length);
      matches = candidates.filter((candidate) => candidate.variant === "sae" &&
        (release === null || candidate.variantIdentity === release || candidate.safeVariantIdentity === release));
    } else {
      throw coreError(
        "CORE_PACK_VARIANT_UNAVAILABLE",
        `The browser runtime does not support manifold variant ${variant}`,
      );
    }
    if (matches.length !== 1) {
      throw coreError(
        matches.length === 0 ? "CORE_PACK_VARIANT_UNAVAILABLE" : "CORE_PACK_SELECTOR_AMBIGUOUS",
        matches.length === 0
          ? `The required core pack has no ${variant} fit for ${candidates[0]?.key ?? "this manifold"}`
          : `Manifold variant ${variant} is not unique for ${candidates[0]?.key ?? "this manifold"}`,
      );
    }
    const manifold = matches[0];
    const key = requestedRole !== null
      ? `${manifold.key}:role-${requestedRole}`
      : manifold.selectorKey;
    return { manifold, key, requestedRole };
  }
}

async function loadCoreManifolds(
  artifact: BrowserModelArtifact,
  request: BrowserModelLoadRequest,
): Promise<{ key: string; manifolds: CoreManifold[] }> {
  if (
    !artifact.manifest.path.endsWith(".drowse") &&
    !LEGACY_PRODUCT_SLUGS.some((slug) => artifact.manifest.path.endsWith(`.${slug}`)) &&
    !artifact.manifest.path.endsWith(".saklaspack")
  ) {
    throw coreError(
      "CORE_PACK_FORMAT_UNSUPPORTED",
      `Core artifact ${artifact.manifest.path} is not a supported manifold envelope`,
    );
  }
  const verified = await validateDrowseArchive(artifact.file, { signal: request.signal });
  const fitted = matchingFittedArtifacts(verified, request);
  return {
    key: verified.primaryIdentity.join("/"),
    manifolds: await Promise.all(fitted.map((candidate) =>
      loadVerifiedManifold(verified, request, candidate)
    )),
  };
}

async function loadInstalledManifolds(
  archive: Blob,
  request: BrowserModelLoadRequest,
): Promise<CoreManifold[]> {
  const verified = await validateDrowseArchive(archive, { signal: request.signal });
  const matches = matchingFittedArtifacts(verified, request, true);
  // A fit from before typed frames is a miss (native's stale fit), not a broken install.
  const loaded = await Promise.all(matches.map((candidate) =>
    loadVerifiedManifold(verified, request, candidate).catch((error: unknown) => {
      if ((error as { code?: unknown } | null)?.code === "CORE_PACK_FIT_STALE") return null;
      throw error;
    })
  ));
  return loaded.filter((manifold): manifold is CoreManifold => manifold !== null);
}

async function loadVerifiedManifold(
  verified: VerifiedDrowseArchive,
  request: BrowserModelLoadRequest,
  fitted: VerifiedDrowseArchive["fittedArtifacts"][number],
): Promise<CoreManifold> {
  const tensorBytes = await readVerifiedDrowseArchiveFile(
    verified,
    fitted.tensorPath,
    request.signal,
  );
  const sidecarBytes = await readVerifiedDrowseArchiveFile(
    verified,
    fitted.sidecarPath,
    request.signal,
  );
  // Shares are Mahalanobis (the sidecar no longer says so: drowse 6.1 dropped `share_metric`).
  const sidecar = JSON.parse(new TextDecoder().decode(sidecarBytes)) as Record<string, unknown>;
  const rawShares = sidecar.mahalanobis_share_per_layer;
  if (typeof rawShares !== "object" || rawShares === null || Array.isArray(rawShares)) {
    throw coreError("CORE_PACK_METRIC_INVALID", "Core manifold shares are invalid");
  }
  const mahalanobisShares = new Map<number, number>();
  for (const [rawLayer, rawShare] of Object.entries(rawShares)) {
    const layer = Number(rawLayer);
    if (
      !Number.isSafeInteger(layer) || layer < 0 ||
      typeof rawShare !== "number" || !Number.isFinite(rawShare) || rawShare <= 0
    ) {
      throw coreError("CORE_PACK_METRIC_INVALID", "Core manifold shares are invalid");
    }
    mahalanobisShares.set(layer, rawShare);
  }
  if (!isRecord(sidecar.domain) || !isRecord(sidecar.origin_per_layer)) {
    throw coreError("CORE_PACK_MANIFOLD_INVALID", "Core manifold geometry is invalid");
  }
  const originPerLayer = new Map<number, Float32Array>();
  for (const [rawLayer, rawOrigin] of Object.entries(sidecar.origin_per_layer)) {
    const layer = Number(rawLayer);
    if (
      !Number.isSafeInteger(layer) || layer < 0 || !Array.isArray(rawOrigin) ||
      rawOrigin.length === 0 || rawOrigin.length > BROWSER_STEERING_LIMITS.maxIntrinsicDim ||
      rawOrigin.some((value) => typeof value !== "number" || !Number.isFinite(value))
    ) {
      throw coreError(
        "CORE_PACK_CURVED_DIMENSION_UNAVAILABLE",
        `Browser curves support between one and ${BROWSER_STEERING_LIMITS.maxIntrinsicDim} authoring coordinates`,
      );
    }
    originPerLayer.set(layer, Float32Array.from(rawOrigin as number[]));
  }
  const nodes = verified.manifold.nodes;
  if (!Array.isArray(nodes)) {
    throw coreError("CORE_PACK_MANIFOLD_INVALID", "Core manifold nodes are unavailable");
  }
  const labels = nodes.map((node) => {
    if (typeof node !== "object" || node === null || typeof (node as { label?: unknown }).label !== "string") {
      throw coreError("CORE_PACK_MANIFOLD_INVALID", "Core manifold node labels are invalid");
    }
    return (node as { label: string }).label;
  });
  const [namespace, name] = verified.primaryIdentity;
  const tensors = decodeFp32Safetensors(tensorBytes, fitted.tensorPath);
  // Typed frames (fit policy 2): every layer's write rows carry their dual read rows.
  for (const layer of fittedLayerNumbers(tensors)) {
    const basisShape = tensors.description.shapes.get(`layer_${layer}.basis`);
    const readShape = tensors.description.shapes.get(`layer_${layer}.read`);
    if (readShape === undefined || readShape.join() !== basisShape?.join()) {
      throw coreError(
        "CORE_PACK_FIT_STALE",
        `Manifold ${namespace}/${name} layer ${layer} has no read rows beside its basis (fitted before typed frames); refit it`,
      );
    }
  }
  const nodeStatements = await readCoreNodeStatements(verified, request.signal, labels.length);
  const nodeCoordinates = coreNodeCoordinates(tensors, labels.length);
  const fitMode = String(verified.manifold.fit_mode);
  const resolvedFitMode = fitMode === "auto"
    ? originPerLayer.size > 0 ? "spectral" : "pca"
    : fitMode;
  const domain = sidecar.domain;
  const intrinsicDimension = domainIntrinsicDimension(domain, `${namespace}/${name}`);
  const description = typeof verified.manifold.description === "string"
    ? verified.manifold.description
    : "";
  const source = typeof verified.manifold.source === "string" ? verified.manifold.source : "local";
  const tags = Array.isArray(verified.manifold.tags) &&
      verified.manifold.tags.every((value) => typeof value === "string")
    ? [...verified.manifold.tags] as string[]
    : [];
  const templateReference = verified.manifold.template_ref === null ||
      typeof verified.manifold.template_ref === "string"
    ? verified.manifold.template_ref as string | null
    : null;
  const nodeRoles = nodes.map((node) =>
    typeof node === "object" && node !== null &&
        ((node as { role?: unknown }).role === null || typeof (node as { role?: unknown }).role === "string")
      ? (node as { role: string | null }).role
      : null
  );
  const nodeKinds = nodes.map((node) =>
    typeof node === "object" && node !== null &&
        ((node as { kind?: unknown }).kind === null || typeof (node as { kind?: unknown }).kind === "string")
      ? (node as { kind: string | null }).kind
      : null
  );
  const info: ManifoldInfo = {
    namespace,
    name,
    description,
    source,
    tags,
    template_ref: templateReference,
    fit_mode: fitMode,
    is_discover: fitMode === "pca" || fitMode === "spectral" || fitMode === "auto",
    domain: structuredClone(domain) as ManifoldInfo["domain"],
    domain_label: domainLabel(domain),
    intrinsic_dim: intrinsicDimension,
    min_nodes: intrinsicDimension > 0 ? 2 * intrinsicDimension + 1 : null,
    node_count: labels.length,
    node_labels: [...labels],
    node_coords: nodeCoordinates,
    node_roles: nodeRoles,
    node_kinds: nodeKinds,
    hyperparams: isRecord(verified.manifold.hyperparams)
      ? structuredClone(verified.manifold.hyperparams) as Record<string, number | string>
      : {},
    fitted_models: [request.variant.runtimeIdentity.model.sourceModel],
    tensor_variants: {
      [request.variant.runtimeIdentity.model.sourceModel]: [
        fitted.variant === "raw" ? "raw" : `sae-${fitted.variantIdentity}`,
      ],
    },
    fitted_for_session: true,
    stale: false,
    resolved_fit_mode: resolvedFitMode,
    nodes: labels.map((label, index) => ({
      label,
      coords: nodeCoordinates[index] ? [...nodeCoordinates[index]] : null,
      statements: nodeStatements[index],
      role: nodeRoles[index],
    })),
    fitted: [{
      stem: fitted.tensorPath.split("/").at(-1)!.replace(/\.safetensors$/u, ""),
      method: typeof sidecar.method === "string" ? sidecar.method : fitMode,
      feature_space: typeof sidecar.feature_space === "string" ? sidecar.feature_space : "raw",
      node_count: labels.length,
      nodes_sha256: typeof sidecar.nodes_sha256 === "string" ? sidecar.nodes_sha256 : null,
      fit_mode: fitMode,
      hyperparams: structuredClone(sidecar.hyperparams) as Record<string, number | string>,
      diagnostics: structuredClone(sidecar.diagnostics) as ManifoldFitInfo["diagnostics"],
    }],
  };
  const safeVariantIdentity = fitted.variantIdentity === null
    ? null
    : encodeVariantIdentity(fitted.variantIdentity);
  const uniformRole = nodeRoles.length > 0 && nodeRoles[0] !== null &&
      nodeRoles.every((role) => role === nodeRoles[0])
    ? nodeRoles[0]
    : null;
  return {
    key: `${namespace}/${name}`,
    selectorKey: fitted.variant === "raw"
      ? uniformRole === null
        ? `${namespace}/${name}`
        : `${namespace}/${name}:role-${uniformRole}`
      : `${namespace}/${name}:sae-${safeVariantIdentity}`,
    namespace,
    name,
    featureSpace: String(sidecar.feature_space),
    variant: fitted.variant as "raw" | "sae",
    variantIdentity: fitted.variantIdentity,
    safeVariantIdentity,
    fitMode,
    labels,
    nodeRoles,
    nodeCoordinates,
    tensorPath: fitted.tensorPath,
    tensors,
    mahalanobisShares,
    domain,
    originPerLayer,
    info,
  };
}

async function readCoreNodeStatements(
  verified: VerifiedDrowseArchive,
  signal: AbortSignal,
  nodeCount: number,
): Promise<string[][]> {
  const prefix = `${verified.manifest.primary}/nodes/`;
  const paths = Object.keys(verified.files)
    .filter((path) => path.startsWith(prefix) && path.endsWith(".json"))
    .sort();
  if (paths.length !== nodeCount) {
    throw coreError(
      "CORE_PACK_MANIFOLD_INVALID",
      `Core manifold ${verified.manifest.primary} has an incomplete node corpus`,
    );
  }
  return Promise.all(paths.map(async (path) => {
    const bytes = await readVerifiedDrowseArchiveFile(verified, path, signal);
    const value: unknown = JSON.parse(new TextDecoder().decode(bytes));
    if (!Array.isArray(value) || !value.every((item) => typeof item === "string")) {
      throw coreError("CORE_PACK_MANIFOLD_INVALID", `Core manifold node file ${path} is invalid`);
    }
    return value as string[];
  }));
}

function coreNodeCoordinates(
  tensors: Fp32SafetensorsReader,
  nodeCount: number,
): number[][] {
  const shape = tensors.description.shapes.get("node_coords");
  if (!shape || shape.length !== 2 || shape[0] !== nodeCount || shape[1] < 1) {
    throw coreError("CORE_PACK_MANIFOLD_INVALID", "Core manifold node coordinates are invalid");
  }
  return rows(
    tensors.tensor("node_coords", [nodeCount, shape[1]]).data,
    nodeCount,
    shape[1],
  ).map((row) => [...row]);
}

function nearestNodeRole(
  manifold: CoreManifold,
  position: readonly number[] | string,
): string | null {
  if (typeof position === "string") {
    const index = manifold.labels.indexOf(position);
    if (index < 0) {
      throw coreError(
        "CORE_PACK_MANIFOLD_POSITION_INVALID",
        `Manifold ${manifold.key} has no node labeled ${position}`,
      );
    }
    return manifold.nodeRoles[index] ?? null;
  }
  const dimensions = domainIntrinsicDimension(manifold.domain, manifold.key);
  if (
    position.length !== dimensions ||
    position.some((coordinate) => !Number.isFinite(coordinate))
  ) {
    throw coreError(
      "CORE_PACK_MANIFOLD_POSITION_INVALID",
      `Manifold ${manifold.key} expects ${dimensions} authoring coordinates`,
    );
  }
  const embeddedPosition = embedCoreDomainPoint(
    manifold.domain,
    clampCoreDomainPoint(manifold.domain, position, manifold.key),
    manifold.key,
  );
  let nearestIndex = -1;
  let nearestDistance = Number.POSITIVE_INFINITY;
  manifold.nodeCoordinates.forEach((coordinates, index) => {
    const embeddedNode = embedCoreDomainPoint(
      manifold.domain,
      clampCoreDomainPoint(manifold.domain, coordinates, manifold.key),
      manifold.key,
    );
    let squaredDistance = 0;
    for (let dimension = 0; dimension < embeddedPosition.length; dimension += 1) {
      squaredDistance += (embeddedPosition[dimension] - embeddedNode[dimension]) ** 2;
    }
    if (squaredDistance < nearestDistance) {
      nearestDistance = squaredDistance;
      nearestIndex = index;
    }
  });
  if (nearestIndex < 0) {
    throw coreError(
      "CORE_PACK_MANIFOLD_POSITION_INVALID",
      `Manifold ${manifold.key} has no authored nodes`,
    );
  }
  return manifold.nodeRoles[nearestIndex] ?? null;
}

function clampCoreDomainPoint(
  domain: Record<string, unknown>,
  coordinates: readonly number[],
  key: string,
): number[] {
  if (domain.type === "custom") return [...coordinates];
  if (domain.type === "box" && Array.isArray(domain.axes)) {
    const axes = domain.axes;
    return coordinates.map((coordinate, index) => {
      const axis = axes[index];
      if (
        !isRecord(axis) || typeof axis.periodic !== "boolean" ||
        typeof axis.period !== "number" || !Number.isFinite(axis.period) || axis.period <= 0 ||
        typeof axis.lo !== "number" || !Number.isFinite(axis.lo) ||
        typeof axis.hi !== "number" || !Number.isFinite(axis.hi) || axis.lo >= axis.hi
      ) {
        throw coreError("CORE_PACK_MANIFOLD_INVALID", `Manifold ${key} has an invalid box axis`);
      }
      if (axis.periodic) return positiveRemainder(coordinate, axis.period);
      return Math.min(axis.hi, Math.max(axis.lo, coordinate));
    });
  }
  if (domain.type === "sphere" && Number.isSafeInteger(domain.dim) && (domain.dim as number) > 0) {
    return coordinates.map((coordinate, index) =>
      index === coordinates.length - 1
        ? positiveRemainder(coordinate, 2 * Math.PI)
        : Math.min(Math.PI, Math.max(0, coordinate))
    );
  }
  throw coreError("CORE_PACK_MANIFOLD_INVALID", `Manifold ${key} has an invalid domain`);
}

function embedCoreDomainPoint(
  domain: Record<string, unknown>,
  coordinates: readonly number[],
  key: string,
): number[] {
  if (domain.type === "custom") return [...coordinates];
  if (domain.type === "box" && Array.isArray(domain.axes)) {
    const embedded: number[] = [];
    domain.axes.forEach((axis, index) => {
      if (!isRecord(axis) || typeof axis.periodic !== "boolean") {
        throw coreError("CORE_PACK_MANIFOLD_INVALID", `Manifold ${key} has an invalid box axis`);
      }
      if (axis.periodic) {
        if (typeof axis.period !== "number" || !Number.isFinite(axis.period) || axis.period <= 0) {
          throw coreError("CORE_PACK_MANIFOLD_INVALID", `Manifold ${key} has an invalid box period`);
        }
        const angle = 2 * Math.PI * coordinates[index] / axis.period;
        embedded.push(Math.cos(angle), Math.sin(angle));
      } else {
        embedded.push(coordinates[index]);
      }
    });
    return embedded;
  }
  if (domain.type === "sphere" && Number.isSafeInteger(domain.dim) && (domain.dim as number) > 0) {
    const embedded = new Array<number>((domain.dim as number) + 1);
    let running = 1;
    for (let dimension = 0; dimension < (domain.dim as number); dimension += 1) {
      embedded[dimension] = running * Math.cos(coordinates[dimension]);
      running *= Math.sin(coordinates[dimension]);
    }
    embedded[domain.dim as number] = running;
    return embedded;
  }
  throw coreError("CORE_PACK_MANIFOLD_INVALID", `Manifold ${key} has an invalid domain`);
}

function positiveRemainder(value: number, modulus: number): number {
  return ((value % modulus) + modulus) % modulus;
}

function domainIntrinsicDimension(domain: Record<string, unknown>, key: string): number {
  if (domain.type === "box" && Array.isArray(domain.axes)) return domain.axes.length;
  if (domain.type === "sphere" && Number.isSafeInteger(domain.dim)) return domain.dim as number;
  if (domain.type === "custom" && Number.isSafeInteger(domain.embed_dim)) {
    return domain.embed_dim as number;
  }
  throw coreError("CORE_PACK_MANIFOLD_INVALID", `Manifold ${key} has an invalid domain`);
}

function mergedManifoldInfo(variants: readonly CoreManifold[]): ManifoldInfo {
  if (variants.length === 0) {
    throw coreError("CORE_PACK_SELECTOR_NOT_FOUND", "The browser manifold is not installed");
  }
  const info = structuredClone(variants[0].info);
  const fittedModels = new Set<string>();
  const fitted = new Map<string, NonNullable<ManifoldInfo["fitted"]>[number]>();
  const tensorVariants = new Map<string, Set<string>>();
  for (const variant of variants) {
    for (const model of variant.info.fitted_models) fittedModels.add(model);
    for (const entry of variant.info.fitted ?? []) fitted.set(entry.stem, structuredClone(entry));
    for (const [model, names] of Object.entries(variant.info.tensor_variants)) {
      const merged = tensorVariants.get(model) ?? new Set<string>();
      for (const name of names) merged.add(name);
      tensorVariants.set(model, merged);
    }
  }
  info.fitted_models = [...fittedModels].sort();
  info.fitted = [...fitted.values()];
  info.tensor_variants = Object.fromEntries(
    [...tensorVariants].map(([model, names]) => [model, [...names].sort()]),
  );
  return info;
}

export async function loadCoreWhiteners(
  tensorArtifact: BrowserModelArtifact,
  sidecarArtifact: BrowserModelArtifact,
  request: BrowserModelLoadRequest,
): Promise<ReadonlyMap<number, SerializedMahalanobisWhitener>> {
  request.signal.throwIfAborted();
  const sidecar = JSON.parse(await sidecarArtifact.file.text()) as unknown;
  if (!isRecord(sidecar)) {
    throw coreError("CORE_PACK_WHITENER_INVALID", "The neutral whitener sidecar is invalid");
  }
  const expectedKeys = [
    "format_version",
    "runtime_identity_sha256",
    "context_binding_sha256",
    "hidden_size",
    "layer_map",
    "tensors_sha256",
    "ridge_per_layer",
  ].sort();
  const keys = Object.keys(sidecar).sort();
  const context = request.variant.contextProfiles?.find(
    (profile) => profile.contextTokens === request.contextTokens,
  );
  const compatibleBindings = modelPackBindings(request, request.contextTokens);
  if (
    keys.length !== expectedKeys.length ||
    keys.some((key, index) => key !== expectedKeys[index]) ||
    sidecar.format_version !== 1 ||
    !context || !compatibleBindings.some((binding) =>
      sidecar.runtime_identity_sha256 === binding.runtimeIdentitySha256 &&
      sidecar.context_binding_sha256 === binding.contextBindingSha256
    ) ||
    sidecar.hidden_size !== request.variant.runtimeIdentity.model.hiddenSize ||
    !sameLayerMap(sidecar.layer_map, request.variant.runtimeIdentity.model.layerMap) ||
    sidecar.tensors_sha256 !== tensorArtifact.manifest.sha256 ||
    !isRecord(sidecar.ridge_per_layer)
  ) {
    throw coreError(
      "CORE_PACK_WHITENER_INVALID",
      "The neutral whitener is not bound to the selected browser runtime and context",
    );
  }
  const tensors = decodeFp32Safetensors(
    new Uint8Array(await tensorArtifact.file.arrayBuffer()),
    tensorArtifact.manifest.path,
  );
  const hiddenSize = request.variant.runtimeIdentity.model.hiddenSize;
  const layerMap = request.variant.runtimeIdentity.model.layerMap;
  const expectedTensorKeys: string[] = [];
  const result = new Map<number, SerializedMahalanobisWhitener>();
  for (const layer of layerMap) {
    const prefix = `layer_${layer}`;
    expectedTensorKeys.push(
      `${prefix}.mean`,
      `${prefix}.basis`,
      `${prefix}.eigenvalues`,
      `${prefix}.inverse_scales`,
    );
    const basisShape = tensors.description.shapes.get(`${prefix}.basis`);
    const ridge = sidecar.ridge_per_layer[String(layer)];
    if (
      !basisShape || basisShape.length !== 2 || basisShape[1] !== hiddenSize ||
      typeof ridge !== "number" || !Number.isFinite(ridge) || ridge <= 0
    ) {
      throw coreError("CORE_PACK_WHITENER_INVALID", `Neutral whitener layer ${layer} is invalid`);
    }
    const rank = basisShape[0];
    const mean = tensors.tensor(`${prefix}.mean`, [hiddenSize]).data;
    const basis = tensors.tensor(`${prefix}.basis`, [rank, hiddenSize]).data;
    const eigenvalues = tensors.tensor(`${prefix}.eigenvalues`, [rank]).data;
    const inverseScales = tensors.tensor(`${prefix}.inverse_scales`, [rank]).data;
    if (
      eigenvalues.some((value) => value <= 0) ||
      inverseScales.some((value) => value <= 0)
    ) {
      throw coreError("CORE_PACK_WHITENER_INVALID", `Neutral whitener layer ${layer} is invalid`);
    }
    result.set(layer, {
      columns: hiddenSize,
      rank,
      ridge,
      mean: Float64Array.from(mean),
      basis: Float64Array.from(basis),
      eigenvalues: Float64Array.from(eigenvalues),
      inverseScales: Float64Array.from(inverseScales),
    });
  }
  expectedTensorKeys.sort();
  if (
    tensors.keys.length !== expectedTensorKeys.length ||
    tensors.keys.some((key, index) => key !== expectedTensorKeys[index]) ||
    Object.keys(sidecar.ridge_per_layer).length !== layerMap.length
  ) {
    throw coreError(
      "CORE_PACK_WHITENER_INVALID",
      "The neutral whitener tensor closure does not exactly match the layer map",
    );
  }
  return result;
}

async function selectCoreWhiteners(
  tensorArtifacts: readonly BrowserModelArtifact[],
  sidecarArtifacts: readonly BrowserModelArtifact[],
  request: BrowserModelLoadRequest,
): Promise<ReadonlyMap<number, SerializedMahalanobisWhitener>> {
  if (tensorArtifacts.length === 0 && sidecarArtifacts.length === 0) {
    return new Map<number, SerializedMahalanobisWhitener>();
  }
  const tensors = keyedWhitenerArtifacts(tensorArtifacts, "tensor");
  const sidecars = keyedWhitenerArtifacts(sidecarArtifacts, "sidecar");
  if (
    tensors.size !== sidecars.size ||
    [...tensors.keys()].some((key) => !sidecars.has(key))
  ) {
    throw coreError(
      "CORE_PACK_WHITENER_INVALID",
      "Every context-specific neutral whitener must contain one tensor and one sidecar",
    );
  }
  const profile = request.variant.contextProfiles?.find(
    (candidate) => candidate.contextTokens === request.contextTokens,
  );
  if (!profile) {
    throw coreError(
      "CORE_PACK_WHITENER_INVALID",
      "The selected context is not present in the model's runtime identity",
    );
  }
  const allowedBindings = (request.variant.contextProfiles ?? []).flatMap((candidate) =>
    modelPackBindings(request, candidate.contextTokens)
  );
  const selectedBindings = modelPackBindings(request, request.contextTokens);
  const seenBindings = new Set<string>();
  let selected: { tensor: BrowserModelArtifact; sidecar: BrowserModelArtifact } | null = null;
  for (const [key, tensor] of tensors) {
    request.signal.throwIfAborted();
    const sidecar = sidecars.get(key)!;
    let metadata: unknown;
    try {
      metadata = JSON.parse(await sidecar.file.text());
    } catch {
      throw coreError("CORE_PACK_WHITENER_INVALID", "A neutral whitener sidecar is not valid JSON");
    }
    if (
      !isRecord(metadata) || metadata.format_version !== 1 ||
      typeof metadata.context_binding_sha256 !== "string" ||
      !allowedBindings.some((binding) =>
        metadata.runtime_identity_sha256 === binding.runtimeIdentitySha256 &&
        metadata.context_binding_sha256 === binding.contextBindingSha256
      ) ||
      metadata.tensors_sha256 !== tensor.manifest.sha256 ||
      seenBindings.has(metadata.context_binding_sha256)
    ) {
      throw coreError(
        "CORE_PACK_WHITENER_INVALID",
        "A context-specific neutral whitener is not bound to this model runtime",
      );
    }
    seenBindings.add(metadata.context_binding_sha256);
    if (selectedBindings.some((binding) =>
      metadata.runtime_identity_sha256 === binding.runtimeIdentitySha256 &&
      metadata.context_binding_sha256 === binding.contextBindingSha256
    )) {
      selected = { tensor, sidecar };
    }
  }
  if (selected === null) {
    throw coreError(
      "CORE_PACK_WHITENER_INVALID",
      `The required core pack has no neutral whitener for the ${request.contextTokens}-token context`,
    );
  }
  return loadCoreWhiteners(selected.tensor, selected.sidecar, request);
}

function keyedWhitenerArtifacts(
  artifacts: readonly BrowserModelArtifact[],
  label: string,
): ReadonlyMap<string, BrowserModelArtifact> {
  const result = new Map<string, BrowserModelArtifact>();
  for (const artifact of artifacts) {
    const path = artifact.manifest.path;
    const separator = path.lastIndexOf("/");
    const key = separator < 0 ? "" : path.slice(0, separator);
    if (result.has(key)) {
      throw coreError(
        "CORE_PACK_WHITENER_INVALID",
        `The required core pack repeats a neutral whitener ${label} directory`,
      );
    }
    result.set(key, artifact);
  }
  return result;
}

function sameLayerMap(value: unknown, expected: readonly number[]): boolean {
  return Array.isArray(value) && value.length === expected.length &&
    value.every((layer, index) => layer === expected[index]);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function matchingFittedArtifacts(
  verified: VerifiedDrowseArchive,
  request: BrowserModelLoadRequest,
  requireContextBinding = false,
): readonly VerifiedDrowseArchive["fittedArtifacts"][number][] {
  const compatibleBindings = modelPackBindings(request, request.contextTokens);
  return verified.fittedArtifacts.filter((artifact) =>
    (artifact.variant === "raw" && artifact.variantIdentity === null ||
      artifact.variant === "sae" && artifact.variantIdentity !== null) &&
    artifact.modelId === request.variant.runtimeIdentity.model.sourceModel &&
    compatibleBindings.some((binding) =>
      artifact.modelFingerprint === binding.runtimeIdentitySha256 &&
      (!requireContextBinding && artifact.contextBindingSha256 === null ||
        artifact.contextBindingSha256 === binding.contextBindingSha256)
    )
  );
}

function fittedLayerNumbers(tensors: Fp32SafetensorsReader): number[] {
  const layers = new Set<number>();
  for (const key of tensors.keys) {
    const match = /^layer_(0|[1-9]\d*)\.basis$/u.exec(key);
    if (match) layers.add(Number(match[1]));
  }
  return [...layers].sort((left, right) => left - right);
}

function updateFp32Hash(
  hash: ReturnType<typeof sha256.create>,
  values: Float32Array,
): void {
  hash.update(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
}

function isCurvedManifold(manifold: CoreManifold): boolean {
  return fittedLayerNumbers(manifold.tensors).some((layer) =>
    manifold.tensors.keys.includes(`layer_${layer}.node_params`)
  );
}

/** The unit namespace a selector or gate key names (`attn/L3a165` is `attn`), else null. */
function unitNamespaceOf(selector: string): string | null {
  const namespace = selector.slice(0, Math.max(selector.indexOf("/"), 0));
  return UNIT_NAMESPACES.has(namespace) ? namespace : null;
}

function manifoldLabelNeedsPosition(manifold: CoreManifold): boolean {
  if (isCurvedManifold(manifold)) return true;
  return fittedLayerNumbers(manifold.tensors).some((layer) => {
    const shape = manifold.tensors.description.shapes.get(`layer_${layer}.basis`);
    return shape !== undefined && shape[0] !== 1;
  });
}

function centeredCoordinateRank(
  nodes: readonly ArrayLike<number>[],
  columns: number,
): number {
  const means = Float64Array.from({ length: columns }, (_, column) =>
    nodes.reduce((sum, node) => sum + node[column], 0) / nodes.length
  );
  const centeredColumns = Array.from({ length: columns }, (_, column) =>
    Float64Array.from(nodes, (node) => node[column] - means[column])
  );
  const maxNorm = centeredColumns.reduce(
    (maximum, column) => Math.max(maximum, euclideanNorm(column)),
    0,
  );
  if (maxNorm === 0) return 0;
  const tolerance = Math.max(nodes.length, columns) * 2 ** -23 * maxNorm;
  const orthonormal: Float64Array[] = [];
  for (const column of centeredColumns) {
    const residual = column.slice();
    for (let pass = 0; pass < 2; pass += 1) {
      for (const basis of orthonormal) {
        const projection = dot(residual, basis);
        for (let row = 0; row < residual.length; row += 1) {
          residual[row] -= projection * basis[row];
        }
      }
    }
    const norm = euclideanNorm(residual);
    if (norm <= tolerance) continue;
    orthonormal.push(Float64Array.from(residual, (value) => value / norm));
  }
  return orthonormal.length;
}

function resolveAffinePositionWeights(
  manifold: CoreManifold,
  position: readonly number[] | string,
): Float64Array {
  const nodeCount = manifold.labels.length;
  if (typeof position === "string") {
    const labelIndex = manifold.labels.indexOf(position);
    if (labelIndex < 0) {
      throw coreError(
        "CORE_PACK_SELECTOR_NOT_FOUND",
        `Core manifold ${manifold.key} has no node ${position}`,
      );
    }
    return Float64Array.from({ length: nodeCount }, (_, index) =>
      index === labelIndex ? 1 : 0
    );
  }

  const intrinsicDim = manifoldIntrinsicDimension(manifold);
  if (
    position.length !== intrinsicDim ||
    position.some((coordinate) => !Number.isFinite(coordinate))
  ) {
    throw coreError(
      "CORE_PACK_AFFINE_POSITION_INVALID",
      `Flat steering on ${manifold.key} requires ${intrinsicDim} target coordinate${intrinsicDim === 1 ? "" : "s"}`,
    );
  }
  const nodes = coreNodeCoordinates(manifold.tensors, nodeCount);
  if (nodes.some((node) => node.length !== intrinsicDim) || nodeCount < intrinsicDim + 1) {
    throw coreError(
      "CORE_PACK_AFFINE_POSITION_INVALID",
      `Manifold ${manifold.key} cannot interpolate a free coordinate; steer by node label instead`,
    );
  }

  const lower = Float64Array.from({ length: intrinsicDim }, (_, axis) =>
    Math.min(...nodes.map((node) => node[axis]))
  );
  const scale = Float64Array.from({ length: intrinsicDim }, (_, axis) =>
    Math.max(Math.max(...nodes.map((node) => node[axis])) - lower[axis], 1e-9)
  );
  const normalizedNodes = nodes.map((node) =>
    Float64Array.from(node, (coordinate, axis) => (coordinate - lower[axis]) / scale[axis])
  );
  const normalizedQuery = Float64Array.from(
    position,
    (coordinate, axis) => (coordinate - lower[axis]) / scale[axis],
  );
  if (centeredCoordinateRank(normalizedNodes, intrinsicDim) !== intrinsicDim) {
    throw coreError(
      "CORE_PACK_AFFINE_POSITION_INVALID",
      `Manifold ${manifold.key} cannot interpolate a free coordinate; steer by node label instead`,
    );
  }
  const size = nodeCount + intrinsicDim + 1;
  const matrix = new Float64Array(size * size);
  const right = new Float64Array(size);
  for (let row = 0; row < nodeCount; row += 1) {
    for (let column = 0; column < nodeCount; column += 1) {
      matrix[row * size + column] = rowDistance(
        normalizedNodes[row],
        normalizedNodes[column],
      ) ** 3;
    }
    matrix[row * size + nodeCount] = 1;
    matrix[nodeCount * size + row] = 1;
    for (let axis = 0; axis < intrinsicDim; axis += 1) {
      const value = normalizedNodes[row][axis];
      matrix[row * size + nodeCount + 1 + axis] = value;
      matrix[(nodeCount + 1 + axis) * size + row] = value;
    }
    right[row] = rowDistance(normalizedQuery, normalizedNodes[row]) ** 3;
  }
  right[nodeCount] = 1;
  for (let axis = 0; axis < intrinsicDim; axis += 1) {
    right[nodeCount + 1 + axis] = normalizedQuery[axis];
  }

  const solved = solveDenseSystem(matrix, right, size);
  let residual = 0;
  let scaleReference = 1;
  for (let row = 0; row < size; row += 1) {
    let actual = 0;
    for (let column = 0; column < size; column += 1) {
      actual += matrix[row * size + column] * solved[column];
    }
    residual = Math.max(residual, Math.abs(actual - right[row]));
    scaleReference = Math.max(scaleReference, Math.abs(actual), Math.abs(right[row]));
  }
  const weights = solved.slice(0, nodeCount);
  const weightSum = weights.reduce((sum, value) => sum + value, 0);
  if (
    weights.some((value) => !Number.isFinite(value)) ||
    residual > 1e-7 * scaleReference ||
    Math.abs(weightSum - 1) > 1e-6
  ) {
    throw coreError(
      "CORE_PACK_AFFINE_POSITION_INVALID",
      `Manifold ${manifold.key} cannot interpolate this free coordinate; steer by node label instead`,
    );
  }
  return weights;
}

function affineManifoldPositionDirection(
  atom: ResolvedManifoldAtom,
  weights: Float64Array,
  layer: number,
  hiddenSize: number,
): Float64Array | null {
  const manifold = atom.manifold;
  const prefix = `layer_${layer}`;
  const basisShape = manifold.tensors.description.shapes.get(`${prefix}.basis`);
  if (basisShape === undefined) return null;
  const nodeShape = manifold.tensors.description.shapes.get(`${prefix}.node_coords`);
  const nodeCount = manifold.labels.length;
  if (
    basisShape.length !== 2 || basisShape[1] !== hiddenSize || basisShape[0] < 1 ||
    !nodeShape || nodeShape.length !== 2 ||
    nodeShape[0] !== nodeCount || nodeShape[1] !== basisShape[0] ||
    weights.length !== nodeCount
  ) {
    throw coreError(
      "CORE_PACK_TENSOR_INVALID",
      `Flat manifold ${manifold.key} layer ${layer} has incompatible fitted tensors`,
    );
  }
  const rank = basisShape[0];
  const basis = manifold.tensors.tensor(`${prefix}.basis`, [rank, hiddenSize]).data;
  const nodeCoordinates = manifold.tensors.tensor(
    `${prefix}.node_coords`,
    [nodeCount, rank],
  ).data;
  const target = new Float64Array(rank);
  for (let node = 0; node < nodeCount; node += 1) {
    for (let axis = 0; axis < rank; axis += 1) {
      target[axis] += weights[node] * nodeCoordinates[node * rank + axis];
    }
  }
  const direction = new Float64Array(hiddenSize);
  for (let axis = 0; axis < rank; axis += 1) {
    for (let column = 0; column < hiddenSize; column += 1) {
      direction[column] += target[axis] * basis[axis * hiddenSize + column];
    }
  }
  return direction;
}

function encodeVariantIdentity(value: string): string {
  const alphabet = "abcdefghijklmnopqrstuvwxyz234567";
  let accumulator = 0;
  let bits = 0;
  let output = "";
  for (const byte of new TextEncoder().encode(value)) {
    accumulator = (accumulator << 8) | byte;
    bits += 8;
    while (bits >= 5) {
      bits -= 5;
      output += alphabet[(accumulator >>> bits) & 31];
      accumulator &= (1 << bits) - 1;
    }
  }
  if (bits > 0) output += alphabet[(accumulator << (5 - bits)) & 31];
  return `_z${output}`;
}

type GateChannel =
  | { readonly kind: "axis"; readonly index: number }
  | { readonly kind: "fraction" | "membership" }
  | { readonly kind: "distance" | "assignment"; readonly label: string };

/** Native `parse_gate_ref`: a verbatim gate scalar key into the probe it names and its channel
 *  (`name[i]`, `name:fraction`, `name:membership`, `name@label`, `name~label`, else axis 0). */
export function parseGateRef(key: string): { probe: string; channel: GateChannel } {
  if (key.endsWith("]")) {
    const open = key.lastIndexOf("[");
    const index = key.slice(open + 1, -1);
    if (open > 0 && /^\d+$/u.test(index)) return { probe: key.slice(0, open), channel: { kind: "axis", index: Number(index) } };
  }
  if (key.endsWith(":fraction")) return { probe: key.slice(0, -":fraction".length), channel: { kind: "fraction" } };
  if (key.endsWith(":membership")) return { probe: key.slice(0, -":membership".length), channel: { kind: "membership" } };
  for (const [separator, kind] of [["@", "distance"], ["~", "assignment"]] as const) {
    const at = key.indexOf(separator);
    if (at > 0 && at < key.length - 1) return { probe: key.slice(0, at), channel: { kind, label: key.slice(at + 1) } };
  }
  return { probe: key, channel: { kind: "axis", index: 0 } };
}

function curveDomain(
  domain: Record<string, unknown>,
): {
  kind: "box" | "custom" | "sphere";
  axes: readonly CurveAxis[];
  embedDim: number;
} {
  if (domain.type === "box" && Array.isArray(domain.axes)) {
    if (domain.axes.length === 0 || domain.axes.length > BROWSER_STEERING_LIMITS.maxIntrinsicDim) {
      throw coreError(
        "CORE_PACK_CURVED_DIMENSION_UNAVAILABLE",
        `Browser curves support between one and ${BROWSER_STEERING_LIMITS.maxIntrinsicDim} authoring coordinates`,
      );
    }
    const axes = domain.axes.map((value): CurveAxis => {
      if (
        !isRecord(value) || typeof value.periodic !== "boolean" ||
        typeof value.period !== "number" || !Number.isFinite(value.period) || value.period <= 0 ||
        typeof value.lo !== "number" || !Number.isFinite(value.lo) ||
        typeof value.hi !== "number" || !Number.isFinite(value.hi) || value.lo >= value.hi
      ) {
        throw coreError("CORE_PACK_CURVED_TOPOLOGY_INVALID", "The manifold has an invalid box axis");
      }
      return {
        periodic: value.periodic,
        period: value.period,
        lowerBound: value.periodic ? 0 : value.lo,
        upperBound: value.periodic ? value.period : value.hi,
      };
    });
    const embedDim = axes.reduce((sum, axis) => sum + (axis.periodic ? 2 : 1), 0);
    if (embedDim > BROWSER_STEERING_LIMITS.maxEmbedDim) {
      throw coreError(
        "CORE_PACK_CURVED_DIMENSION_UNAVAILABLE",
        `Browser curve embeddings support at most ${BROWSER_STEERING_LIMITS.maxEmbedDim} coordinates`,
      );
    }
    return { kind: "box", axes, embedDim };
  }
  if (
    domain.type === "sphere" && Number.isSafeInteger(domain.dim) &&
    (domain.dim as number) >= 1 &&
    (domain.dim as number) <= BROWSER_STEERING_LIMITS.maxIntrinsicDim &&
    (domain.dim as number) + 1 <= BROWSER_STEERING_LIMITS.maxEmbedDim
  ) {
    const dim = domain.dim as number;
    const axes = Array.from({ length: dim }, (_, axis): CurveAxis => ({
      periodic: axis === dim - 1,
      period: 2 * Math.PI,
      lowerBound: 0,
      upperBound: axis === dim - 1 ? 2 * Math.PI : Math.PI,
    }));
    return { kind: "sphere", axes, embedDim: dim + 1 };
  }
  if (
    domain.type === "custom" && Number.isSafeInteger(domain.embed_dim) &&
    (domain.embed_dim as number) > 0 &&
    (domain.embed_dim as number) <= Math.min(
      BROWSER_STEERING_LIMITS.maxIntrinsicDim,
      Math.floor(BROWSER_STEERING_LIMITS.maxEmbedDim / 2),
    )
  ) {
    const embedDim = domain.embed_dim as number;
    if (domain.bounds !== null && domain.bounds !== undefined && !Array.isArray(domain.bounds)) {
      throw coreError("CORE_PACK_CURVED_TOPOLOGY_INVALID", "The custom domain bounds are invalid");
    }
    const rawBounds = domain.bounds as unknown[] | null | undefined;
    if (rawBounds && rawBounds.length !== embedDim) {
      throw coreError("CORE_PACK_CURVED_TOPOLOGY_INVALID", "The custom domain bounds are invalid");
    }
    const axes = Array.from({ length: embedDim }, (_, axis): CurveAxis => {
      const bound = rawBounds?.[axis];
      if (bound === undefined || bound === null) {
        return {
          periodic: false,
          period: 1,
          lowerBound: Number.NEGATIVE_INFINITY,
          upperBound: Number.POSITIVE_INFINITY,
        };
      }
      if (
        !Array.isArray(bound) || bound.length !== 2 ||
        bound.some((value) => typeof value !== "number" || !Number.isFinite(value)) ||
        (bound[0] as number) > (bound[1] as number)
      ) {
        throw coreError("CORE_PACK_CURVED_TOPOLOGY_INVALID", "The custom domain bounds are invalid");
      }
      return {
        periodic: false,
        period: 1,
        lowerBound: bound[0] as number,
        upperBound: bound[1] as number,
      };
    });
    return { kind: "custom", axes, embedDim };
  }
  throw coreError(
    "CORE_PACK_CURVED_TOPOLOGY_UNAVAILABLE",
    "The manifold domain exceeds the browser curve profile",
  );
}

function coreGeometryCurve(
  manifold: CoreManifold,
  layer: number,
  domain: {
    kind: "box" | "custom" | "sphere";
    axes: readonly CurveAxis[];
    embedDim: number;
  },
  hiddenSize: number,
): GeometryCurve {
  const prefix = `layer_${layer}`;
  const basisShape = manifold.tensors.description.shapes.get(`${prefix}.basis`);
  const nodeShape = manifold.tensors.description.shapes.get(`${prefix}.node_params`);
  if (!basisShape || !nodeShape || nodeShape[1] !== domain.embedDim) {
    throw coreError(
      "CORE_PACK_CURVED_SHAPE_INVALID",
      "The fitted RBF embedding does not match the manifold domain",
    );
  }
  const rank = basisShape[0];
  const nodeCount = nodeShape[0];
  const origin = manifold.originPerLayer.get(layer);
  if (origin === undefined || origin.length !== domain.axes.length) {
    throw coreError(
      "CORE_PACK_CURVED_SHAPE_INVALID",
      `Core manifold layer ${layer} has an incompatible origin`,
    );
  }
  return {
    domainKind: domain.kind,
    basis: rows(
      manifold.tensors.tensor(`${prefix}.basis`, [rank, hiddenSize]).data,
      rank,
      hiddenSize,
    ),
    read: rows(
      manifold.tensors.tensor(`${prefix}.read`, [rank, hiddenSize]).data,
      rank,
      hiddenSize,
    ),
    neutral: manifold.tensors.tensor(`${prefix}.mean`, [hiddenSize]).data,
    nodeParameters: rows(
      manifold.tensors.tensor(
        `${prefix}.node_params`,
        [nodeCount, domain.embedDim],
      ).data,
      nodeCount,
      domain.embedDim,
    ),
    rbfWeights: rows(
      manifold.tensors.tensor(`${prefix}.rbf_weights`, [nodeCount, rank]).data,
      nodeCount,
      rank,
    ),
    polynomial: rows(
      manifold.tensors.tensor(
        `${prefix}.poly_coeffs`,
        [domain.embedDim + 1, rank],
      ).data,
      domain.embedDim + 1,
      rank,
    ),
    coordinateOffset: manifold.tensors.tensor(
      `${prefix}.coord_offset`,
      [domain.embedDim],
    ).data,
    coordinateScale: manifold.tensors.tensor(
      `${prefix}.coord_scale`,
      [domain.embedDim],
    ).data,
    origin,
    axes: domain.axes,
  };
}

function evaluateCoreCurve(
  curve: GeometryCurve,
  position: ArrayLike<number>,
): Float32Array {
  const embedded = embedCoreCurvePoint(curve, position);
  const normalized = Float64Array.from(embedded, (value, index) =>
    (value - curve.coordinateOffset[index]) / curve.coordinateScale[index]
  );
  const rank = curve.basis.length;
  const output = new Float32Array(rank);
  for (let axis = 0; axis < rank; axis += 1) {
    let value = curve.polynomial[0][axis];
    for (let embed = 0; embed < normalized.length; embed += 1) {
      value += normalized[embed] * curve.polynomial[embed + 1][axis];
    }
    for (let node = 0; node < curve.nodeParameters.length; node += 1) {
      let squared = 0;
      for (let embed = 0; embed < normalized.length; embed += 1) {
        squared += (normalized[embed] - curve.nodeParameters[node][embed]) ** 2;
      }
      value += Math.sqrt(squared) ** 3 * curve.rbfWeights[node][axis];
    }
    output[axis] = value;
  }
  return output;
}

function embedCoreCurvePoint(
  curve: GeometryCurve,
  position: ArrayLike<number>,
): Float64Array {
  if (curve.domainKind === "sphere") {
    const output = new Float64Array(curve.axes.length + 1);
    let running = 1;
    curve.axes.forEach((_axis, index) => {
      output[index] = running * Math.cos(position[index]);
      running *= Math.sin(position[index]);
    });
    output[curve.axes.length] = running;
    return output;
  }
  const output: number[] = [];
  curve.axes.forEach((axis, index) => {
    if (axis.periodic) {
      const angle = 2 * Math.PI * position[index] / axis.period;
      output.push(Math.cos(angle), Math.sin(angle));
    } else {
      output.push(position[index]);
    }
  });
  return Float64Array.from(output);
}

function rows(
  values: Float32Array,
  count: number,
  width: number,
): Float32Array[] {
  return Array.from({ length: count }, (_, index) =>
    values.slice(index * width, (index + 1) * width)
  );
}

function rows64(
  values: ArrayLike<number>,
  count: number,
  width: number,
): Float64Array[] {
  return Array.from({ length: count }, (_, index) =>
    Float64Array.from({ length: width }, (_, column) => values[index * width + column])
  );
}

function flattenRows(values: readonly ArrayLike<number>[], width: number): Float32Array {
  const output = new Float32Array(values.length * width);
  values.forEach((row, index) => {
    if (row.length !== width) throw new TypeError("Matrix rows have inconsistent widths");
    output.set(row, index * width);
  });
  return output;
}

function manifoldIntrinsicDimension(manifold: CoreManifold): number {
  return domainIntrinsicDimension(manifold.domain, manifold.key);
}

function restrictedInverseCovariance(
  basis: Float32Array,
  rank: number,
  whitener: SerializedMahalanobisWhitener,
): Float64Array {
  const gram = new Float64Array(rank * rank);
  const inverseRows = Array.from({ length: rank }, (_, row) =>
    applySerializedInverse(
      whitener,
      basis.subarray(row * whitener.columns, (row + 1) * whitener.columns),
    )
  );
  for (let left = 0; left < rank; left += 1) {
    const leftRow = basis.subarray(
      left * whitener.columns,
      (left + 1) * whitener.columns,
    );
    for (let right = 0; right < rank; right += 1) {
      gram[left * rank + right] = dot(leftRow, inverseRows[right]);
    }
  }
  return gram;
}

function lowerCholesky(matrix: Float64Array, size: number): Float64Array {
  const output = new Float64Array(size * size);
  for (let row = 0; row < size; row += 1) {
    for (let column = 0; column <= row; column += 1) {
      let value = matrix[row * size + column];
      for (let index = 0; index < column; index += 1) {
        value -= output[row * size + index] * output[column * size + index];
      }
      if (row === column) {
        if (!(value > 1e-12)) {
          throw coreError("CORE_PACK_METRIC_INVALID", "Probe subspace metric is not positive definite");
        }
        output[row * size + column] = Math.sqrt(value);
      } else {
        output[row * size + column] = value / output[column * size + column];
      }
    }
  }
  return output;
}

function solveDenseSystem(
  matrix: ArrayLike<number>,
  right: ArrayLike<number>,
  size: number,
): Float64Array {
  const rows = Array.from({ length: size }, (_, row) => [
    ...Array.from({ length: size }, (_, column) => matrix[row * size + column]),
    right[row],
  ]);
  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) pivot = row;
    }
    [rows[column], rows[pivot]] = [rows[pivot], rows[column]];
    const divisor = rows[column][column];
    if (Math.abs(divisor) <= 1e-15) continue;
    for (let value = column; value <= size; value += 1) rows[column][value] /= divisor;
    for (let row = 0; row < size; row += 1) {
      if (row === column) continue;
      const factor = rows[row][column];
      for (let value = column; value <= size; value += 1) {
        rows[row][value] -= factor * rows[column][value];
      }
    }
  }
  return Float64Array.from(rows, (row) => row[size]);
}

function rowDistance(left: ArrayLike<number>, right: ArrayLike<number>): number {
  let squared = 0;
  for (let index = 0; index < left.length; index += 1) {
    squared += (left[index] - right[index]) ** 2;
  }
  return Math.sqrt(squared);
}

function multiplyRows(
  values: Float32Array,
  rowCount: number,
  width: number,
  matrix: Float64Array,
): Float32Array {
  const output = new Float32Array(rowCount * width);
  for (let row = 0; row < rowCount; row += 1) {
    for (let column = 0; column < width; column += 1) {
      let value = 0;
      for (let index = 0; index < width; index += 1) {
        value += values[row * width + index] * matrix[index * width + column];
      }
      output[row * width + column] = value;
    }
  }
  return output;
}

// The compiler's read-side algebra on the neutral whitener's factors: `Σ⁻¹ u` (native
// `LayerWhitener.apply_inv`), the Mahalanobis norm, and LEACE projection. drowse-core's `Whitener`
// holds the same; these retire when the compiler lowers steering through drowse-core.
function applySerializedInverse(
  whitener: SerializedMahalanobisWhitener,
  values: ArrayLike<number>,
  rows = 1,
): Float64Array {
  if (values.length !== rows * whitener.columns) {
    throw new TypeError("Mahalanobis input does not match the whitener dimensions");
  }
  const output = Float64Array.from(values, (value) => value / whitener.ridge);
  for (let row = 0; row < rows; row += 1) {
    for (let component = 0; component < whitener.rank; component += 1) {
      let coordinate = 0;
      for (let column = 0; column < whitener.columns; column += 1) {
        coordinate += values[row * whitener.columns + column] *
          whitener.basis[component * whitener.columns + column];
      }
      const correction = coordinate * (
        1 / (whitener.eigenvalues[component] + whitener.ridge) - 1 / whitener.ridge
      );
      for (let column = 0; column < whitener.columns; column += 1) {
        output[row * whitener.columns + column] += correction *
          whitener.basis[component * whitener.columns + column];
      }
    }
  }
  return output;
}

function mahalanobisDot(
  whitener: SerializedMahalanobisWhitener,
  left: ArrayLike<number>,
  right: ArrayLike<number>,
): number {
  const inverseRight = applySerializedInverse(whitener, right);
  let result = 0;
  for (let index = 0; index < whitener.columns; index += 1) {
    result += left[index] * inverseRight[index];
  }
  return result;
}

function mahalanobisNorm(
  whitener: SerializedMahalanobisWhitener,
  value: ArrayLike<number>,
): number {
  return Math.sqrt(Math.max(mahalanobisDot(whitener, value, value), 0));
}

function leaceProject(
  whitener: SerializedMahalanobisWhitener,
  base: ArrayLike<number>,
  onto: ArrayLike<number>,
  operator: "~" | "|",
): Float64Array {
  const denominator = mahalanobisDot(whitener, onto, onto);
  if (denominator < 1e-12) {
    return operator === "|"
      ? Float64Array.from(base)
      : new Float64Array(whitener.columns);
  }
  const coefficient = mahalanobisDot(whitener, base, onto) / denominator;
  return Float64Array.from(base, (value, index) => {
    const projected = coefficient * onto[index];
    return operator === "~" ? projected : value - projected;
  });
}

/** `Σ u` for the neutral whitener's regularized covariance `Σ = λI + V diag(e) Vᵀ` (native
 *  `LayerWhitener.apply`, the inverse of `applySerializedInverse`): the index-raising map from a
 *  read covector to the write vector that moves its reading furthest per unit of Mahalanobis
 *  displacement. */
export function raiseLensRead(
  whitener: SerializedMahalanobisWhitener,
  read: ArrayLike<number>,
): Float64Array {
  if (read.length !== whitener.columns) {
    throw new TypeError("Lens read does not match the whitener dimensions");
  }
  const output = Float64Array.from(read, (value) => value * whitener.ridge);
  for (let component = 0; component < whitener.rank; component += 1) {
    const offset = component * whitener.columns;
    let coordinate = 0;
    for (let column = 0; column < whitener.columns; column += 1) {
      coordinate += read[column] * whitener.basis[offset + column];
    }
    const scaled = coordinate * whitener.eigenvalues[component];
    for (let column = 0; column < whitener.columns; column += 1) {
      output[column] += scaled * whitener.basis[offset + column];
    }
  }
  return output;
}

function dot(left: ArrayLike<number>, right: ArrayLike<number>): number {
  let value = 0;
  for (let index = 0; index < left.length; index += 1) value += left[index] * right[index];
  return value;
}

function roundSix(value: number): number {
  return Math.round(value * 1_000_000) / 1_000_000;
}

function euclideanNorm(values: ArrayLike<number>): number {
  let squared = 0;
  for (let index = 0; index < values.length; index += 1) squared += values[index] ** 2;
  return Math.sqrt(squared);
}

function formatCoefficient(value: number): string {
  return Object.is(value, -0) ? "0" : String(value);
}

function formatManifoldPosition(position: readonly number[] | string): string {
  return typeof position === "string"
    ? position
    : position.map((coordinate) => formatCoefficient(coordinate)).join(",");
}

function formatAtom(atom: SteeringAtom): string {
  const qualified = atom.namespace === null ? atom.concept : `${atom.namespace}/${atom.concept}`;
  return atom.variant === "raw" ? qualified : `${qualified}:${atom.variant}`;
}

function coreError(code: string, message: string): Error & {
  code: string;
  status: number;
  recoverable: boolean;
} {
  return Object.assign(new Error(message), { code, status: 409, recoverable: true });
}
