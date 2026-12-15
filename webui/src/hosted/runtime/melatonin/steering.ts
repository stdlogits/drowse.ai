// A drowse-core steering program prepared on one melatonin model: the TypeScript port of drowse's
// reference host loop (`drowse/generation/melatonin.py`, `MelatoninSteering`).
//
// The program is emitted once as melatonin hook-program wire v1 (`Program.toMelatoninWire`) and
// prepared once. Before each forward `begin` evaluates the program's controls (`Program.frame`)
// from the prefill flag, whether the forward ends the prompt and its row count, the thinking
// phase, the decode step and the last forward's gate scores, and sets melatonin's per-action mask
// (`MelatoninWire.mask`). The forward that ends the prompt produces generated token 0 from its
// last row, so a generated-scope control fires on that row alone (fire code 2, which the mask
// turns into its writes' last-row forms): `@first:N` steers exactly N tokens. After it, `score`
// turns the forward's readbacks into the gate scores of the next forward: a unit tap through
// drowse-core's `UnitGate`, a residual read through the probe's host reading (a geometry probe's
// `GeometryProbe.gateValue`, a lens probe's scorer). No gate fires in the prefill, its last row
// included (it has no last forward), and a decode step's gates read the previous forward's last
// row: the one-forward lag drowse's torch loop has.

import type {
  ActivityPlan,
  GateSource,
  LayerVectors,
  MelatoninSites,
  ReadOp,
  SparseDown,
  WireRead,
} from "@stdlogits/drowse/core";

/** The slice of a drowse-core `Program` a generation drives. */
export interface SteeringProgramPort {
  readonly isEmpty: boolean;
  /** `controls[0]` is the always-on control (a replay segments on the rest). */
  readonly controls: readonly import("@stdlogits/drowse/core").Control[];
  /** Where each control fires on one forward: `0` off, `1` every row, `2` the last row alone. */
  frame(
    prefill: boolean,
    thinking: boolean,
    genStep: number,
    scores?: Map<string, number> | null,
    endsPrompt?: boolean,
    rows?: number,
  ): Uint8Array;
  gateSources(): GateSource[];
  reads(): ReadOp[];
  melatoninDownNeeded(): Record<number, number[]>;
  toMelatoninWire(sites: MelatoninSites, sparseDown?: SparseDown | null): SteeringWirePort;
  /** The program's writes and gate reads after drowse-core's replay reducers (a node replay's
   *  unit activity). */
  toActivityWire(plan: ActivityPlan, sites: MelatoninSites, sparseDown?: SparseDown | null): SteeringWirePort & { readonly stateSlot: string };
  /** One foot length per curved write's state (a program with state never reuses a prefix). */
  readonly stateLens?: ArrayLike<number>;
  /** The program as byte-stable JSON: the prefill identity a reused prefix is keyed on. */
  toJson?(): string;
}

/** The slice of a `MelatoninWire` a generation drives. */
export interface SteeringWirePort {
  readonly json: string;
  readonly buffers: Float32Array[];
  mask(frame: Uint8Array): Uint8Array;
  reads(): WireRead[];
  free(): void;
}

/** A unit probe's gate reading (drowse-core's `UnitGate`). */
export interface UnitGatePort {
  value(act: ArrayLike<number>, proj?: ArrayLike<number> | null): number;
}

/** A residual probe's gate reading: a geometry probe (drowse-core's `GeometryProbe`), or a lens
 *  probe scored over its resident matrices. */
export interface ResidualGatePort {
  /** The layers the probe reads `resid_post` at. */
  readonly layers: ArrayLike<number>;
  gateValue(hidden: LayerVectors, key: string): number | undefined | Promise<number | undefined>;
}

/** What the program's gates read: each unit probe's reading and each residual probe's, by the
 *  probe name the program reads (`Program.reads()[i].probe`). A gate on a probe neither covers
 *  stays shut, as a gate naming no attached probe does in drowse. */
export interface SteeringGateBindings {
  readonly units?: ReadonlyMap<string, UnitGatePort>;
  readonly residual?: ReadonlyMap<string, ResidualGatePort>;
}

export interface TensorReadPort {
  data: Float32Array;
  shape: number[];
}

export interface PreparedHooksPort {
  setActive(mask: ArrayLike<boolean | number>): void;
  free(): void;
}

/** The slice of a `MelatoninModel` a steering program is prepared on. */
export interface SteeringModelPort {
  readonly info: { num_layers: number; hidden_size: number };
  sites(): { name: string; layer: number | null; unit_width: number | null }[];
  neuronWeights(layer: number, neuronIds: number[]): Promise<{ dModel: number; down: Float32Array }>;
  prepareHooksFromWire(json: string, buffers?: ArrayLike<Float32Array>): PreparedHooksPort;
}

/** One layer's sites for `toMelatoninWire`, from melatonin's `sites()`: a head's width in `attn.z`
 *  (0 without heads to tap) and whether a norm follows `attn.proj` or `mlp.proj`. */
export function melatoninSites(
  model: SteeringModelPort,
  residualProbes: ReadonlyMap<string, ResidualGatePort> = new Map(),
): MelatoninSites {
  const layers = model.info.num_layers;
  const headDim = new Array<number>(layers).fill(0);
  const names = new Set<string>();
  for (const site of model.sites()) {
    names.add(site.name);
    if (site.layer !== null && site.name === `blocks.${site.layer}.attn.z`) {
      headDim[site.layer] = site.unit_width ?? 0;
    }
  }
  return {
    dModel: model.info.hidden_size,
    layers: headDim.map((width, layer) => ({
      headDim: width,
      attnProj: names.has(`blocks.${layer}.attn.proj`),
      mlpProj: names.has(`blocks.${layer}.mlp.proj`),
    })),
    residualProbes: Object.fromEntries(
      [...residualProbes].map(([name, probe]) => [name, Array.from(probe.layers)]),
    ),
  };
}

/** A read-only melatonin wire action a forward runs beside the program's (`op` `read` or
 *  `read_units`, wire v1 field names). */
export interface ExtraReadAction {
  readonly op: "read" | "read_units";
  readonly site: string;
  readonly tag: string;
  readonly positions: { readonly kind: string; readonly [key: string]: unknown };
  readonly phase?: { readonly kind: string; readonly [key: string]: unknown };
  readonly before_writes?: boolean;
  readonly indices?: readonly number[];
  readonly unit_width?: number;
}

/** What a forward is, as `PreparedSteering.begin` evaluates the program's controls for it: a
 *  prefill (`endsPrompt` when its last row is the prompt's last position, generated position 0)
 *  or the decode step producing token `genStep`, of `rows` rows, in a thinking section or not. */
export interface SteeringForward {
  readonly prefill: boolean;
  readonly endsPrompt?: boolean;
  readonly rows: number;
  readonly thinking: boolean;
  readonly genStep: number;
}

/** What one forward ran under, for a parity check or a trace: `frame` holds each control's fire
 *  code (`0` off, `1` every row, `2` the last row alone). */
export interface SteeringForwardRecord {
  prefill: boolean;
  endsPrompt: boolean;
  rows: number;
  thinking: boolean;
  genStep: number;
  frame: number[];
  scores: Record<string, number> | null;
}

export class PreparedSteering {
  readonly hooks: PreparedHooksPort;
  private readonly wire: SteeringWirePort | null;
  private readonly wireReads: WireRead[];
  private readonly probeNames: string[];
  private readonly sources: GateSource[];
  private scores: Map<string, number> | null = null;
  /** The mask of a forward outside the steering positions: every read (and reducer) on, every
   *  write off. */
  private readonly silentMask: Uint8Array;
  /** Each forward's frame and scores since the last `reset`, when recording. */
  readonly records: SteeringForwardRecord[] | null;

  private constructor(
    private readonly program: SteeringProgramPort | null,
    wire: SteeringWirePort | null,
    hooks: PreparedHooksPort,
    private readonly bindings: SteeringGateBindings,
    private readonly extraActions: number,
    record: boolean,
  ) {
    this.wire = wire;
    this.hooks = hooks;
    // Every read on, and whatever else the wire keeps on with no control firing (an activity
    // wire's reducers); every write off. With no program there is no wire: the appended reads
    // alone, always on.
    const quiet = wire === null || program === null ? new Uint8Array(0) : wire.mask(new Uint8Array(program.controls.length));
    this.silentMask = wire === null ? new Uint8Array(0) : readMask(wire.json).map((on, index) => on | quiet[index]);
    this.wireReads = wire?.reads() ?? [];
    this.probeNames = program?.reads().map((read) => read.probe) ?? [];
    this.sources = program?.gateSources() ?? [];
    this.records = record ? [] : null;
  }

  /**
   * Emit and prepare `program` on `model`. `extraReads` are reads every forward runs, appended
   * after the program's actions so its action ids and mask are unchanged: a site name reads it at
   * every position under its own name (a parity check's `resid_post`s), a wire action as given
   * (a replay's anatomy and pattern taps, an instrument's last-position reads). With no program
   * the prepared hooks are those reads alone.
   */
  static async prepare(
    model: SteeringModelPort,
    program: SteeringProgramPort | null,
    bindings: SteeringGateBindings = {},
    options: {
      extraReads?: readonly (string | ExtraReadAction)[];
      record?: boolean;
      /** Emit the wire in place of `toMelatoninWire` (a replay's activity wire, whose reducers
       *  run before the program's writes). */
      wire?: (program: SteeringProgramPort, sites: MelatoninSites, down: SparseDown) => SteeringWirePort;
    } = {},
  ): Promise<PreparedSteering> {
    const appended = (options.extraReads ?? []).map((site) => (typeof site === "string" ? {
      op: "read",
      site,
      tag: site,
      positions: { kind: "all" },
    } : site));
    if (program === null) {
      const hooks = model.prepareHooksFromWire(JSON.stringify({ format: 1, actions: appended }), []);
      return new PreparedSteering(null, null, hooks, bindings, appended.length, options.record === true);
    }
    const down: Record<number, Record<number, Float32Array>> = {};
    for (const [layerKey, neurons] of Object.entries(program.melatoninDownNeeded())) {
      const layer = Number(layerKey);
      const weights = await model.neuronWeights(layer, [...neurons]);
      const width = weights.dModel;
      down[layer] = Object.fromEntries(neurons.map((neuron, index) => [
        neuron,
        weights.down.slice(index * width, (index + 1) * width),
      ]));
    }
    const sites = melatoninSites(model, bindings.residual ?? new Map());
    const wire = options.wire ? options.wire(program, sites, down) : program.toMelatoninWire(sites, down);
    try {
      let json = wire.json;
      if (appended.length > 0) {
        const body = JSON.parse(json) as { actions: unknown[] };
        body.actions.push(...appended);
        json = JSON.stringify(body);
      }
      const hooks = model.prepareHooksFromWire(json, wire.buffers);
      return new PreparedSteering(program, wire, hooks, bindings, appended.length, options.record === true);
    } catch (error) {
      wire.free();
      throw error;
    }
  }

  /** Start a generation: no scores (the session's reset zeroes the wire's state slots). */
  reset(): void {
    this.scores = null;
    this.records?.splice(0);
  }

  /** Set the mask one forward runs under. Outside the steering positions (`inSpan` false) no
   *  control fires (an all-zero frame) but every read still runs: the gates and taps are
   *  measurements, never gated (browser position targeting). */
  begin(forward: SteeringForward, inSpan = true): Uint8Array {
    const { prefill, thinking, genStep, rows } = forward;
    const endsPrompt = forward.endsPrompt ?? false;
    const live = this.program?.frame(prefill, thinking, genStep, this.scores, endsPrompt, rows) ?? new Uint8Array(0);
    const frame = inSpan ? live : new Uint8Array(live.length);
    const mask = this.wire === null ? new Uint8Array(0) : inSpan ? this.wire.mask(frame) : this.silentMask;
    if (this.extraActions === 0) {
      this.hooks.setActive(mask);
    } else {
      const full = new Uint8Array(mask.length + this.extraActions);
      full.set(mask);
      full.fill(1, mask.length);
      this.hooks.setActive(full);
    }
    this.records?.push({
      prefill,
      endsPrompt,
      rows,
      thinking,
      genStep,
      frame: Array.from(frame),
      scores: this.scores === null ? null : Object.fromEntries(this.scores),
    });
    return frame;
  }

  /** Set the mask of a forward whose controls fire as `frame` (a replay segment's, from
   *  `Program.frame`); an all-zero frame is a forward outside the steering positions, whose reads
   *  still run. */
  applyFrame(frame: Uint8Array): void {
    const silent = frame.every((value) => value === 0);
    const mask = silent || this.wire === null ? this.silentMask : this.wire.mask(frame);
    const full = new Uint8Array(mask.length + this.extraActions);
    full.set(mask);
    full.fill(1, mask.length);
    this.hooks.setActive(full);
  }

  /** Score the gates of the next forward from this forward's readbacks (a key whose probe is
   *  unbound, or whose reading lacks it, stays absent: its gate stays shut). */
  async score(reads: Readonly<Record<string, TensorReadPort>>): Promise<Map<string, number>> {
    const out = new Map<string, number>();
    const unitValues = new Map<number, number>();
    for (const source of this.sources) {
      const read = this.wireReads[source.read];
      const probe = this.probeNames[source.read];
      if (read.kind === "unit") {
        const gate = this.bindings.units?.get(probe);
        if (gate === undefined) continue;
        let value = unitValues.get(source.read);
        if (value === undefined) {
          const act = requireRead(reads, read.tag);
          const proj = read.proj_tag === null ? null : requireRead(reads, read.proj_tag);
          value = gate.value(lastRow(act), proj === null ? null : lastRow(proj));
          unitValues.set(source.read, value);
        }
        out.set(source.key, value);
      } else if (read.kind === "residual") {
        const reader = this.bindings.residual?.get(probe);
        if (reader === undefined) continue;
        const hidden: Record<number, Float32Array> = {};
        for (const [layer, tag] of read.layers) hidden[layer] = lastRow(requireRead(reads, tag));
        const value = await reader.gateValue(hidden, source.key);
        if (value !== undefined && value !== null) out.set(source.key, value);
      }
    }
    this.scores = out;
    return out;
  }

  get gateKeys(): readonly string[] {
    return this.sources.map((source) => source.key);
  }

  get hasGates(): boolean {
    return this.sources.length > 0;
  }

  free(): void {
    this.hooks.free();
    this.wire?.free();
  }
}

/** `1` for each wire action that reads (`read`, `read_units`, `cache`), `0` for each write. */
export function readMask(json: string): Uint8Array {
  const actions = (JSON.parse(json) as { actions: { op: string }[] }).actions;
  return Uint8Array.from(actions, (action) => (READ_OPS.has(action.op) ? 1 : 0));
}

const READ_OPS = new Set(["read", "read_units", "cache"]);

function requireRead(reads: Readonly<Record<string, TensorReadPort>>, tag: string): TensorReadPort {
  const read = reads[tag];
  if (read === undefined) {
    throw Object.assign(new Error(`melatonin returned no readback for ${tag}`), {
      code: "STEERING_READBACK_MISSING",
      status: 500,
      recoverable: false,
    });
  }
  return read;
}

/** A readback's last row (the wire reads gate taps at the last position). */
function lastRow(read: TensorReadPort): Float32Array {
  const width = read.shape.length === 0 ? read.data.length : read.shape[read.shape.length - 1];
  if (width <= 0 || read.data.length < width) return read.data;
  return read.data.subarray(read.data.length - width);
}
