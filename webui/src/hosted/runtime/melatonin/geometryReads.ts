// The geometry family's reads on melatonin: each attached geometry probe's full reading
// (drowse's `ProbeReading`) through drowse-core's `GeometryProbe.read`, the host reading native's
// Monitor makes of one state.
//
// With geometry live, every forward reads every probe and its reading rides the token; a curved
// probe's foot solve starts from the previous forward's feet (native's sequential live scoring,
// `enable_curved_warm`), cold at the generation's first forward. With geometry off, the reply's
// aggregate reads the probes once, cold, from its selected forward's rows (native's
// aggregate-only capture, `_geometry_aggregate`).
//
// `GeometryProbe.read` is newer than the drowse-core this build pins; without it geometry
// measures nothing and the session reports the family off (`geometryReadable`).

import type { ProbeReadingJSON } from "@stdlogits/drowse/webui/lib/types";
import type { FamilyForward, FamilyReads, ForwardRows, MeasurementParts } from "./instrumentReads";

/** drowse-core's `GeometryReadOptions`. */
export interface GeometryReadOptions {
  foot?: boolean;
  distances?: boolean;
  traces?: boolean;
  subspace?: boolean;
  nLayers?: number | null;
}

/** drowse-core's `GeometryReading` (the Python binding's keys). */
export interface GeometryReading {
  empty: boolean;
  fraction: number;
  coords: number[] | null;
  residual: number;
  membership: number;
  nearest: [string, number][];
  assignment: [string, number][];
  fraction_per_layer: Record<number, number>;
  coords_per_layer: Record<number, number[]>;
  residual_per_layer: Record<number, number>;
  subspace_coords_per_layer?: Record<number, number[]>;
  depth_com: number[];
  depth_spread: number[];
  feet: number[][];
}

/** An attached geometry probe as drowse-core holds it. */
export interface GeometryReadPort {
  readonly layers: ArrayLike<number>;
  read(
    hidden: Record<number, ArrayLike<number>>,
    options?: GeometryReadOptions | null,
    warm?: ArrayLike<number>[] | null,
  ): GeometryReading;
}

/** Whether a drowse-core `GeometryProbe` class can read (the binding shipped). */
export function geometryReadable(probeClass: { prototype: object } | undefined): boolean {
  return typeof (probeClass?.prototype as { read?: unknown } | undefined)?.read === "function";
}

export interface GeometryReadsOptions {
  /** Per-token readings (the family's live switch). */
  live: boolean;
  /** Native `persist_subspace_coords`: each layer's whitened query rides the reading. */
  subspace: boolean;
  /** The model's layer count (the depth statistics' denominator). */
  nLayers: number;
}

/** The geometry family over `probes` (by attached name), or null when there are none. */
export function geometryReads(
  probes: ReadonlyMap<string, GeometryReadPort>,
  options: GeometryReadsOptions,
): FamilyReads | null {
  if (probes.size === 0) return null;
  const layers = [...new Set([...probes.values()].flatMap((probe) => Array.from(probe.layers)))]
    .sort((a, b) => a - b);
  const feet = new Map<string, number[][]>();
  const readAll = (rows: ForwardRows, warm: boolean): MeasurementParts => {
    const readings: Record<string, ProbeReadingJSON> = {};
    for (const [name, probe] of probes) {
      const reading = probe.read(
        rows.vectors(probe.layers),
        { traces: true, subspace: options.subspace, nLayers: options.nLayers },
        warm ? feet.get(name) ?? null : null,
      );
      if (warm) feet.set(name, reading.feet);
      if (!reading.empty) readings[name] = probeReadingJson(reading, options.subspace);
    }
    return { geometry: readings };
  };
  return {
    layers,
    forward(rows: ForwardRows, display: boolean): FamilyForward {
      if (!options.live) return display ? { deferred: true } : {};
      // Every forward reads, kept or not: the next one's foot starts from this one's.
      const parts = readAll(rows, true);
      return display ? { token: parts } : {};
    },
    aggregate(rows: ForwardRows): MeasurementParts {
      return readAll(rows, false);
    },
  };
}

/** A drowse-core reading as the envelope carries it (native `ProbeReading.to_dict`). */
export function probeReadingJson(reading: GeometryReading, subspace: boolean): ProbeReadingJSON {
  return {
    fraction: reading.fraction,
    nearest: reading.nearest.map(([label, distance]) => [label, distance]),
    coords: [...(reading.coords ?? [])],
    residual: reading.residual,
    fraction_per_layer: layerKeyed(reading.fraction_per_layer),
    coords_per_layer: layerKeyed(reading.coords_per_layer, (coords) => [...coords]),
    residual_per_layer: layerKeyed(reading.residual_per_layer),
    assignment: reading.assignment.map(([label, probability]) => [label, probability]),
    membership: reading.membership,
    depth_com: [...reading.depth_com],
    depth_spread: [...reading.depth_spread],
    // Native serializes the inspector's trail always, empty unless it was asked for.
    subspace_coords_per_layer: subspace && reading.subspace_coords_per_layer !== undefined
      ? layerKeyed(reading.subspace_coords_per_layer, (coords) => [...coords])
      : {},
  };
}

function layerKeyed<T, U = T>(
  map: Record<number, T> | Map<number, T>,
  convert: (value: T) => U = (value) => value as unknown as U,
): Record<string, U> {
  const entries = map instanceof Map ? [...map.entries()] : Object.entries(map);
  return Object.fromEntries(
    entries
      .map(([layer, value]) => [Number(layer), value] as const)
      .sort((left, right) => left[0] - right[0])
      .map(([layer, value]) => [String(layer), convert(value as T)]),
  );
}
