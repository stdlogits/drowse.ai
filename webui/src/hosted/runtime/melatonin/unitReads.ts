// The units family's reads on melatonin: each attached unit probe's reading (native
// `UnitsInstrument.readings`), its tap read back at the forward's last position.
//
// drowse-core taps only the units a gate reads, so every attached probe's unit gets its own host
// `read_units` action, shaped as drowse-core's gate tap (`melatonin/mod.rs` `reads`): the unit's
// `mlp.act` coordinate or its head's `attn.z` slice, before the forward's writes there (a unit tap
// reads the unit unablated, drowse decision 12), and for a head behind a normed mixer output its
// layer's `attn.proj` row. The raw firing (a neuron's activation, a head's write norm) is
// drowse-core's `UnitGate` reading at scale 1, the same gram and mixer-norm logic a gate scores
// through (`MelatoninRuntime.unitGates`); the value divides it by the unit's reading scale in fp32,
// as native's tap does on the device (`UnitTap.values_at`).
//
// With units live, every token carries the readings; off, the reply's aggregate is offered them
// from every forward (the read is a few values, and the readback is the forward's own).

import type { MelatoninSites } from "@stdlogits/drowse/core";
import type { ScalarReadingJSON } from "@stdlogits/drowse/webui/lib/types";
import { roundReading } from "../measurementRows";
import type { UnitTapScale } from "../units/unitProgram";
import { unitName, type UnitRef } from "../units/unitReader";
import { lastRow, type FamilyForward, type FamilyReads, type ForwardRows, type WireAction } from "./instrumentReads";
import type { TensorReadPort, UnitGatePort } from "./steering";

/** Native `UNIT_ACTIVATION_OVER_SCALE`. */
export const UNIT_ACTIVATION_OVER_SCALE = "activation_over_scale";

/** An attached unit probe: its unit and the reading scale it divides by. */
export interface UnitProbeTap {
  readonly unit: UnitRef;
  readonly scale: UnitTapScale;
}

/** The tag a unit's host tap lands under (one per unit, whichever probes name it). */
export function unitTapTag(unit: UnitRef): string {
  return `instr.unit.${unitName(unit)}`;
}

/** The tag of a layer's `attn.proj` row (a head's mixer-norm read). */
export function unitProjTag(layer: number): string {
  return `instr.unit.attn_proj.${layer}`;
}

/** The host actions that tap `units` at the forward's last position (drowse-core's gate tap). */
export function unitTapActions(units: readonly UnitRef[], sites: MelatoninSites): WireAction[] {
  const actions: WireAction[] = [];
  const projections = new Set<number>();
  const tapped = new Set<string>();
  for (const unit of units) {
    const tag = unitTapTag(unit);
    if (tapped.has(tag)) continue;
    tapped.add(tag);
    const layer = sites.layers[unit.layer];
    if (layer === undefined) {
      throw Object.assign(new Error(`${unitName(unit)}: the model has no layer ${unit.layer}`), {
        code: "UnitIndexError", status: 400, recoverable: true,
      });
    }
    if (unit.kind === "head" && !(layer.headDim > 0)) {
      throw Object.assign(new Error(`${unitName(unit)}: the model describes no heads at layer ${unit.layer}`), {
        code: "UnitsUnavailableError", status: 422, recoverable: true,
      });
    }
    actions.push({
      op: "read_units",
      site: `blocks.${unit.layer}.${unit.kind === "neuron" ? "mlp.act" : "attn.z"}`,
      tag,
      indices: [unit.index],
      unit_width: unit.kind === "neuron" ? 1 : layer.headDim,
      positions: { kind: "last" },
      before_writes: true,
    });
    if (unit.kind === "head" && layer.attnProj === true && !projections.has(unit.layer)) {
      projections.add(unit.layer);
      actions.push({
        op: "read",
        site: `blocks.${unit.layer}.attn.proj`,
        tag: unitProjTag(unit.layer),
        positions: { kind: "last" },
      });
    }
  }
  return actions;
}

/** One forward's tap over its scale (native `UnitTap.values_at`): a neuron's activation over its
 *  pole's scale picked by sign, a head's write norm over its own, in fp32 as native divides on
 *  the device (so a gate at a boundary opens as native's does). */
export function tapValue(scale: UnitTapScale, raw: number): number {
  const value = scale.value;
  const by = Array.isArray(value) ? (raw >= 0 ? value[0] : value[1]) : value as number;
  return Math.fround(Math.fround(raw) / Math.fround(by));
}

/** Native `UnitsInstrument.readings` for one probe: the value and its layer, the raw firing under
 *  the unit kind's meta key (`activation` for a neuron, `write_norm` for a head), the scale's
 *  source. */
export function unitReading(tap: UnitProbeTap, raw: number, nLayers: number): ScalarReadingJSON {
  const value = roundReading(tapValue(tap.scale, raw));
  return {
    value,
    unit: UNIT_ACTIVATION_OVER_SCALE,
    per_layer: { [String(tap.unit.layer)]: value },
    depth: { center: [roundReading(tap.unit.layer / Math.max(nLayers - 1, 1))], spread: [0], basis: "single_layer" },
    meta: {
      unit: unitName(tap.unit),
      [tap.unit.kind === "neuron" ? "activation" : "write_norm"]: Math.round(Math.fround(raw) * 1e6) / 1e6,
      scale: tap.scale.source,
    },
  };
}

export interface UnitReadsOptions {
  /** Per-token readings (the family's live switch). */
  live: boolean;
  /** The model's layer count (the depth's denominator). */
  nLayers: number;
  /** The model's sites (`melatoninSites`): each layer's head width and mixer norm. */
  sites: MelatoninSites;
}

/** The units family over `probes` (by attached name), or null when none is attached. `raw` holds
 *  each probe's unit's scale-1 gate (by `unitName`), the reading of its raw firing. */
export function unitReads(
  probes: ReadonlyMap<string, UnitProbeTap>,
  raw: ReadonlyMap<string, UnitGatePort>,
  options: UnitReadsOptions,
): FamilyReads | null {
  if (probes.size === 0) return null;
  const actions = unitTapActions([...probes.values()].map((probe) => probe.unit), options.sites);
  const readAll = (reads: Readonly<Record<string, TensorReadPort>>): Record<string, ScalarReadingJSON> => {
    const firing = new Map<string, number>();
    const readings: Record<string, ScalarReadingJSON> = {};
    for (const [name, probe] of probes) {
      const key = unitName(probe.unit);
      let value = firing.get(key);
      if (value === undefined) {
        const gate = raw.get(key);
        if (gate === undefined) throw readbackMissing(`${key}'s raw reading`);
        const act = requireRead(reads, unitTapTag(probe.unit));
        const proj = probe.unit.kind === "head" && options.sites.layers[probe.unit.layer]?.attnProj === true
          ? lastRow(requireRead(reads, unitProjTag(probe.unit.layer)))
          : null;
        value = gate.value(lastRow(act), proj);
        firing.set(key, value);
      }
      readings[name] = unitReading(probe, value, options.nLayers);
    }
    return readings;
  };
  return {
    layers: [],
    actions,
    forward(rows: ForwardRows, display: boolean): FamilyForward {
      if (!display) return {};
      const units = readAll(rows.raw);
      return options.live ? { token: { units } } : { offer: { units } };
    },
  };
}

/** The scale-1 gate specs whose readings are `probes`' raw firing, by unit name (the shape
 *  `MelatoninRuntime.unitGates` takes). */
export function rawUnitGateSpecs(
  probes: ReadonlyMap<string, UnitProbeTap>,
): Map<string, { readonly unit: UnitRef; readonly scale: readonly number[] }> {
  const specs = new Map<string, { unit: UnitRef; scale: number[] }>();
  for (const { unit } of probes.values()) {
    specs.set(unitName(unit), { unit, scale: unit.kind === "neuron" ? [1, 1] : [1] });
  }
  return specs;
}

function requireRead(reads: Readonly<Record<string, TensorReadPort>>, tag: string): TensorReadPort {
  const read = reads[tag];
  if (read === undefined) throw readbackMissing(tag);
  return read;
}

function readbackMissing(what: string): Error {
  return Object.assign(new Error(`melatonin returned no readback for ${what}`), {
    code: "MEASUREMENT_READBACK_MISSING",
    status: 500,
    recoverable: false,
  });
}
