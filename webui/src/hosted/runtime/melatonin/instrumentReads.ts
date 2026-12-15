// What a generation on melatonin measures: the attached probes' readings and the live readouts,
// per token and for the reply's aggregate, as drowse's measurement envelope
// (`readout/measurements.py`, `build_measurements`).
//
// Every instrument reads the residual stream after each forward's writes (`blocks.L.resid_post`,
// the steered residual native measures) at the forward's last position: the forward whose logits
// sampled a token is the one that measures it ("generated token k was produced by forward k",
// drowse's `read_plane.py`), the prompt's last forward measuring the first token. The reads are
// host `read` actions appended to the steering program's wire (or a program of reads alone when
// nothing steers), so they change neither the program's action ids nor its prefill identity.
//
// Each family is a `FamilyReads` (geometry in `geometryReads.ts`, the lens, SAE, `slens/` and
// unit families beside it): the layers it reads, the extra actions it needs, and per forward what
// rides the token (a family whose live readout is on) and what the reply's aggregate is offered.
// A family whose readings ride the aggregate only can defer them: the aggregate then reads them
// once from the selected forward's rows instead of every forward reading them. This orchestrator
// builds the envelopes (`buildMeasurements`, native's rules: scores are each reading's rounded
// axis 0, the lens binding names the families that produced data) and picks the aggregate's
// forward: the last content token's, else the first token's (native `aggregate_index`).

import type {
  LensReadoutBlockJSON,
  MeasurementsEnvelopeJSON,
  ProbeReadingJSON,
  SaeFeatureJSON,
  ScalarReadingJSON,
} from "@stdlogits/drowse/webui/lib/types";
import type { AggregateSource } from "../generationPlan";
import { MEASUREMENTS_VERSION, roundReading } from "../measurementRows";
import { lastContentIndex } from "./promptIds";
import type { ExtraReadAction, TensorReadPort } from "./steering";

/** One host action appended to a hook program's wire (melatonin wire format 1). */
export type WireAction = ExtraReadAction;

/** The tag a host `resid_post` read lands under. */
export function residTag(layer: number): string {
  return `instr.resid_post.${layer}`;
}

/** The host read of `blocks.{layer}.resid_post` at the forward's last position, after its writes. */
export function residReadAction(layer: number): WireAction {
  return {
    op: "read",
    site: `blocks.${layer}.resid_post`,
    tag: residTag(layer),
    positions: { kind: "last" },
    phase: { kind: "any" },
  };
}

/** What one forward read back: each read layer's last-position residual, and the raw readbacks. */
export class ForwardRows {
  private constructor(
    private readonly rows: ReadonlyMap<number, Float32Array>,
    readonly raw: Readonly<Record<string, TensorReadPort>>,
  ) {}

  /** The rows of `layers`, held as views of the readbacks: melatonin hands every forward fresh
   *  arrays (its wasm copies each read out of the staging buffer), so no later forward reuses
   *  them. */
  static from(reads: Readonly<Record<string, TensorReadPort>>, layers: Iterable<number>): ForwardRows {
    const rows = new Map<number, Float32Array>();
    for (const layer of layers) {
      const read = reads[residTag(layer)];
      if (read === undefined) {
        throw Object.assign(new Error(`melatonin returned no readback for ${residTag(layer)}`), {
          code: "MEASUREMENT_READBACK_MISSING",
          status: 500,
          recoverable: false,
        });
      }
      rows.set(layer, lastRow(read));
    }
    return new ForwardRows(rows, reads);
  }

  get layers(): number[] {
    return [...this.rows.keys()];
  }

  has(layer: number): boolean {
    return this.rows.has(layer);
  }

  /** The residual at `layer` (`[hidden]`). */
  row(layer: number): Float32Array {
    const row = this.rows.get(layer);
    if (row === undefined) {
      throw Object.assign(new Error(`this forward did not read layer ${layer}`), {
        code: "MEASUREMENT_READBACK_MISSING",
        status: 500,
        recoverable: false,
      });
    }
    return row;
  }

  /** `{layer: row}` over `layers` (drowse-core's `LayerVectors`). */
  vectors(layers: ArrayLike<number>): Record<number, Float32Array> {
    const out: Record<number, Float32Array> = {};
    for (const layer of Array.from(layers)) out[layer] = this.row(layer);
    return out;
  }

  /** The same rows without the raw readbacks (what a deferred aggregate read keeps). */
  detach(): ForwardRows {
    return new ForwardRows(this.rows, {});
  }
}

/** A readback's last row (the reads take the last position; a `[1, d]` read is its row). */
export function lastRow(read: TensorReadPort): Float32Array {
  const width = read.shape.length === 0 ? read.data.length : read.shape[read.shape.length - 1];
  if (width <= 0 || read.data.length < width) return read.data;
  return read.data.subarray(read.data.length - width);
}

/** What one family measured, in the envelope's own shapes (readings already rounded as native
 *  serializes them; probe readings carry exact values). */
export interface MeasurementParts {
  geometry?: Record<string, ProbeReadingJSON>;
  /** `jlens/` (unit `mean_token_probability`) and `slens/` (`mean_footprint_z`) readings. */
  lensReadings?: Record<string, ScalarReadingJSON>;
  lensReadout?: LensReadoutBlockJSON;
  saeReadings?: Record<string, ScalarReadingJSON>;
  saeFeatures?: SaeFeatureJSON[];
  units?: Record<string, ScalarReadingJSON>;
}

/** One forward's measurement by a family. */
export interface FamilyForward {
  /** What rides the token's envelope (the family's live readout and readings). */
  token?: MeasurementParts;
  /** What the aggregate is offered beyond `token` (readings of a family whose live readout is off,
   *  read anyway this forward). */
  offer?: MeasurementParts;
  /** The aggregate reads this family again from this forward's rows (`FamilyReads.aggregate`). */
  deferred?: boolean;
}

/** One instrument family's reads for one generation. */
export interface FamilyReads {
  /** The `resid_post` layers the family reads every forward. */
  readonly layers: readonly number[];
  /** Further host actions it needs (a unit tap), tagged under its own names. */
  readonly actions?: readonly WireAction[];
  /** Measure the forward that sampled a token. `display` is false for a token whose measurement
   *  nobody keeps (a fork's preserved prefix, a token replay's other tokens): a family keeps its
   *  running state (a curved probe's warm foot) and skips the rest. */
  forward(rows: ForwardRows, display: boolean): Promise<FamilyForward> | FamilyForward;
  /** The aggregate's deferred readings from the selected forward's rows. */
  aggregate?(rows: ForwardRows): Promise<MeasurementParts> | MeasurementParts;
}

/** The sources and the recipe each envelope's bindings name. */
export interface MeasurementBindings {
  steering: string | null;
  /** The lens families' sources (`R`: the R-lens pack, `S`: the S-lens pack). */
  lensSources?: { R?: string | null; S?: string | null };
  sae?: { source: string | null; layer: number | null };
}

/** Native `build_measurements`: one envelope from what the families measured, undefined when
 *  nothing did. `scores` holds each reading's rounded axis 0 (a geometry reading's first
 *  coordinate, a scalar reading's value). */
export function buildMeasurements(
  parts: MeasurementParts,
  bindings: MeasurementBindings,
  scope: MeasurementsEnvelopeJSON["scope"] = "token",
  provenance: MeasurementsEnvelopeJSON["provenance"] = "captured",
): MeasurementsEnvelopeJSON | undefined {
  const instruments: MeasurementsEnvelopeJSON["instruments"] = {};
  const scores: Record<string, number> = {};
  if (parts.geometry !== undefined && Object.keys(parts.geometry).length > 0) {
    for (const [name, reading] of Object.entries(parts.geometry)) scores[name] = roundReading(reading.coords[0] ?? 0);
    instruments.geometry = { readings: parts.geometry };
  }
  const lensReadings = nonEmpty(parts.lensReadings);
  if (lensReadings !== undefined || parts.lensReadout !== undefined) {
    const families = new Set<"R" | "S">();
    for (const [name, reading] of Object.entries(lensReadings ?? {})) {
      scores[name] = reading.value;
      families.add(reading.unit === "mean_footprint_z" ? "S" : "R");
    }
    if (parts.lensReadout !== undefined) families.add("R");
    const known = bindings.lensSources ?? {};
    instruments.lens = {
      binding: {
        sources: Object.fromEntries([...families].sort().map((family) => [family, known[family] ?? null])),
        steering: bindings.steering,
      },
      ...(lensReadings === undefined ? {} : { readings: lensReadings }),
      ...(parts.lensReadout === undefined ? {} : { readout: parts.lensReadout }),
    };
  }
  const saeReadings = nonEmpty(parts.saeReadings);
  if (saeReadings !== undefined || parts.saeFeatures !== undefined) {
    for (const [name, reading] of Object.entries(saeReadings ?? {})) scores[name] = reading.value;
    instruments.sae = {
      binding: {
        source: bindings.sae?.source ?? null,
        steering: bindings.steering,
        layer: bindings.sae?.layer ?? null,
      },
      ...(saeReadings === undefined ? {} : { readings: saeReadings }),
      ...(parts.saeFeatures === undefined ? {} : { readout: { features: parts.saeFeatures } }),
    };
  }
  const units = nonEmpty(parts.units);
  if (units !== undefined) {
    for (const [name, reading] of Object.entries(units)) scores[name] = reading.value;
    instruments.units = { binding: { source: null, steering: bindings.steering }, readings: units };
  }
  if (Object.keys(instruments).length === 0) return undefined;
  return {
    version: MEASUREMENTS_VERSION,
    scope,
    provenance,
    instruments,
    ...(Object.keys(scores).length > 0 ? { scores } : {}),
  };
}

/** `left` with `right`'s parts added (a later family's readings of the same kind join it). */
export function mergeParts(left: MeasurementParts, right: MeasurementParts | undefined): MeasurementParts {
  if (right === undefined) return left;
  return {
    ...left,
    ...(right.geometry === undefined ? {} : { geometry: { ...left.geometry, ...right.geometry } }),
    ...(right.lensReadings === undefined ? {} : { lensReadings: { ...left.lensReadings, ...right.lensReadings } }),
    ...(right.lensReadout === undefined ? {} : { lensReadout: right.lensReadout }),
    ...(right.saeReadings === undefined ? {} : { saeReadings: { ...left.saeReadings, ...right.saeReadings } }),
    ...(right.saeFeatures === undefined ? {} : { saeFeatures: right.saeFeatures }),
    ...(right.units === undefined ? {} : { units: { ...left.units, ...right.units } }),
  };
}

/** The aggregate keeps attached probes' readings only (native's aggregate has no readouts). */
function readingsOnly(parts: MeasurementParts): MeasurementParts {
  const { lensReadout: _readout, saeFeatures: _features, ...readings } = parts;
  return readings;
}

/** What one generation measures (`streamMelatoninGeneration`'s `measurements`). */
export interface GenerationMeasurementsPort {
  /** The host actions every forward runs (appended to the steering program's). */
  readonly actions: readonly WireAction[];
  /** The forward `reads` sampled `tokenId`, the reply's token at `rawIndex`: its envelope and its
   *  aggregate offer. */
  token(
    reads: Readonly<Record<string, TensorReadPort>>,
    rawIndex: number,
    tokenId: number,
  ): Promise<{ measurements?: MeasurementsEnvelopeJSON; aggregateSource?: AggregateSource }>;
  /** An emitted piece of text with what its forward offered. */
  observe(source: AggregateSource | undefined, thinking: boolean): void;
  /** The reply's `scope: "aggregate"` envelope (undefined when nothing was measured, the plan
   *  asked for no aggregate, or a stop sequence ended the reply before any response text). */
  finish(end: { stopSequence: boolean }): Promise<MeasurementsEnvelopeJSON | undefined>;
}

export interface GenerationMeasurementsOptions {
  bindings: MeasurementBindings;
  /** Native `return_probe_readings` (default on): off, the reply has no aggregate. */
  returnAggregate: boolean;
  /** The ids native's `last_content_index` walks back past: every special and added token. */
  contentSkipIds: Iterable<number>;
  /** A token id's text (the whitespace a template appends after a closing id is trimmed). */
  decode(id: number): string;
  /** A fork's preserved prefix: tokens before it are not measured. */
  startRawIndex?: number;
  /** A token replay's token: the only one measured. */
  targetRawIndex?: number;
}

/** The families' reads for one generation, as `streamMelatoninGeneration` drives them. */
export class GenerationMeasurements implements GenerationMeasurementsPort {
  readonly actions: readonly WireAction[];
  private readonly layers: number[];
  private readonly deferred = new WeakMap<AggregateSource, { rows: ForwardRows; families: FamilyReads[] }>();
  private readonly skip: ReadonlySet<number>;
  /** Every generated token, by raw index (native's `generated_ids`). */
  private readonly generated: number[] = [];
  /** What each measured forward offered the aggregate, by the raw index of the token it sampled. */
  private readonly offers = new Map<number, AggregateSource>();
  /** The last piece of response text's offer (native `_last_response_emit_index`). */
  private lastResponse: AggregateSource | undefined;

  constructor(
    private readonly families: readonly FamilyReads[],
    private readonly options: GenerationMeasurementsOptions,
  ) {
    this.layers = [...new Set(families.flatMap((family) => [...family.layers]))].sort((a, b) => a - b);
    const extra = families.flatMap((family) => [...(family.actions ?? [])]);
    this.actions = [...this.layers.map(residReadAction), ...dedupeByTag(extra)];
    this.skip = new Set(options.contentSkipIds);
  }

  /** Whether any family reads anything (otherwise a generation runs without it). */
  get active(): boolean {
    return this.actions.length > 0;
  }

  async token(
    reads: Readonly<Record<string, TensorReadPort>>,
    rawIndex: number,
    tokenId: number,
  ): Promise<{ measurements?: MeasurementsEnvelopeJSON; aggregateSource?: AggregateSource }> {
    this.generated[rawIndex] = tokenId;
    if (this.families.length === 0) return {};
    const display = rawIndex >= (this.options.startRawIndex ?? 0) &&
      (this.options.targetRawIndex === undefined || rawIndex === this.options.targetRawIndex);
    const rows = ForwardRows.from(reads, this.layers);
    let token: MeasurementParts = {};
    let offer: MeasurementParts = {};
    const deferred: FamilyReads[] = [];
    for (const family of this.families) {
      const measured = await family.forward(rows, display);
      if (!display) continue;
      token = mergeParts(token, measured.token);
      offer = mergeParts(offer, measured.offer);
      if (measured.deferred === true) deferred.push(family);
    }
    if (!display) return {};
    const { bindings } = this.options;
    const measurements = buildMeasurements(token, bindings);
    if (!this.options.returnAggregate) return measurements === undefined ? {} : { measurements };
    const offered = buildMeasurements(mergeParts(readingsOnly(token), readingsOnly(offer)), bindings);
    const aggregateSource: AggregateSource = { envelope: offered };
    if (deferred.length > 0) this.deferred.set(aggregateSource, { rows: rows.detach(), families: deferred });
    this.offers.set(rawIndex, aggregateSource);
    return { ...(measurements === undefined ? {} : { measurements }), aggregateSource };
  }

  observe(source: AggregateSource | undefined, thinking: boolean): void {
    if (source !== undefined && !thinking) this.lastResponse = source;
  }

  /** Native `ReadPlane.aggregate_index`: a reply a stop sequence ended reads its last piece of
   *  response text's forward (none without one); any other reads its last content token
   *  (`last_content_index` over every generated id). A token measured without display (a fork's
   *  preserved prefix, a token replay's other tokens) offers nothing, so the selection falls back
   *  to the nearest measured token before it, else the first. */
  private selected(end: { stopSequence: boolean }): AggregateSource | undefined {
    if (end.stopSequence) return this.lastResponse;
    if (this.generated.length === 0) return undefined;
    const index = lastContentIndex(this.generated, this.skip, (id) => this.options.decode(id));
    const exact = this.offers.get(index);
    if (exact !== undefined) return exact;
    const before = [...this.offers.keys()].filter((raw) => raw < index);
    return this.offers.get(before.length > 0 ? Math.max(...before) : Math.min(...this.offers.keys()));
  }

  async finish(end: { stopSequence: boolean }): Promise<MeasurementsEnvelopeJSON | undefined> {
    if (!this.options.returnAggregate) return undefined;
    const selected = this.selected(end);
    if (selected === undefined) return undefined;
    let parts: MeasurementParts = partsOf(selected.envelope);
    const pending = this.deferred.get(selected);
    if (pending !== undefined) {
      for (const family of pending.families) parts = mergeParts(parts, await family.aggregate?.(pending.rows));
    }
    const envelope = buildMeasurements(readingsOnly(parts), this.options.bindings, "aggregate");
    return envelope;
  }
}

/** An offered envelope's readings back as parts (the bindings are rebuilt from the options). */
function partsOf(envelope: MeasurementsEnvelopeJSON | undefined): MeasurementParts {
  const instruments = envelope?.instruments;
  if (instruments === undefined) return {};
  return {
    ...(instruments.geometry === undefined ? {} : { geometry: instruments.geometry.readings }),
    ...(instruments.lens?.readings === undefined ? {} : { lensReadings: instruments.lens.readings }),
    ...(instruments.sae?.readings === undefined ? {} : { saeReadings: instruments.sae.readings }),
    ...(instruments.units === undefined ? {} : { units: instruments.units.readings }),
  };
}

function nonEmpty<T>(record: Record<string, T> | undefined): Record<string, T> | undefined {
  return record === undefined || Object.keys(record).length === 0 ? undefined : record;
}

function dedupeByTag(actions: readonly WireAction[]): WireAction[] {
  const seen = new Set<unknown>();
  return actions.filter((action) => {
    const tag = action.tag;
    if (seen.has(tag)) return false;
    seen.add(tag);
    return true;
  });
}
