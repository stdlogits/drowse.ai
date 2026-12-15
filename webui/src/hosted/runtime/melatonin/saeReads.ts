// The SAE family's reads on melatonin: the live feature readout (native SAE live: the top-k raw
// activations at the SAE's hook layer, `torch.topk` over every feature) through the resident
// encoder (`createSae`, `residentReadouts.ts`), and the attached `sae/<id>` probes' readings
// (`sae/instrument.py` `score_probes_from_activations`: `raw / max_act` when the feature has a
// positive `max_act`, else `raw`), which need one feature's encoder column each and so run on the
// host, exact in f64.
//
// With the SAE not live the probes' readings ride the aggregate alone, read once from its
// selected forward's row.

import type { ProbeInfo, SaeFeatureJSON, ScalarReadingJSON } from "@stdlogits/drowse/webui/lib/types";
import type { BrowserSaeFeature } from "../browserInstrumentPacks";
import { roundReading } from "../measurementRows";
import type { FamilyForward, FamilyReads, ForwardRows, MeasurementParts } from "./instrumentReads";
import type { InstrumentFamilyFactory, ProbeGateFactory } from "./instrumentFamilies";
import { layerDepth, readoutWidth } from "./rlensReads";
import type { ResidualGatePort } from "./steering";

export const UNIT_ACTIVATION_OVER_MAX = "activation_over_max";
export const UNIT_RAW_ACTIVATION = "raw_activation";

type SaeProbe = Extract<ProbeInfo, { family: "sae" }>;

/** One feature's encoder, as a probe reads it. */
export type SaeProbeFeature = Pick<
  BrowserSaeFeature,
  "layer" | "maxAct" | "activation" | "threshold" | "encoderDirection" | "encoderInputBias" | "featureBias"
>;

/** A feature's raw activation of `row`: `pre = e · (h − b_in) + b_enc`, then ReLU or JumpReLU
 *  (`pre > θ ? pre : 0`). */
export function saeRawActivation(feature: SaeProbeFeature, row: ArrayLike<number>): number {
  const direction = feature.encoderDirection;
  const bias = feature.encoderInputBias;
  let pre = feature.featureBias;
  for (let index = 0; index < direction.length; index += 1) pre += direction[index] * (row[index] - bias[index]);
  return feature.activation === "jump_relu" ? (pre > feature.threshold ? pre : 0) : Math.max(pre, 0);
}

/** A probe's value: `raw / max_act` with a positive `max_act`, else `raw` (the gate's scalar). */
export function saeProbeValue(feature: SaeProbeFeature, row: ArrayLike<number>): { value: number; unit: string } {
  const raw = saeRawActivation(feature, row);
  const maxAct = feature.maxAct;
  return maxAct !== null && maxAct > 0
    ? { value: raw / maxAct, unit: UNIT_ACTIVATION_OVER_MAX }
    : { value: raw, unit: UNIT_RAW_ACTIVATION };
}

/** A probe's reading (native `ScalarReading` at one layer, rounded as the wire rounds it). */
export function saeReading(value: number, unit: string, layer: number, nLayers: number): ScalarReadingJSON {
  const rounded = roundReading(value);
  return {
    value: rounded,
    unit,
    per_layer: { [String(layer)]: rounded },
    depth: { center: [roundReading(layerDepth(layer, nLayers))], spread: [0], basis: "single_layer" },
  };
}

/** The SAE family: the live feature readout while the SAE is live (or a token readout replays
 *  it), and the attached `sae/` probes' readings. */
export const saeFamily: InstrumentFamilyFactory = ({ compiler, instruments, plan, readouts }) => {
  if (plan.readoutFamily !== undefined && plan.readoutFamily !== "sae") return null;
  const encoder = readouts?.saeEncoder() ?? null;
  if (encoder === null) return null;
  const registry = compiler.instrumentRegistry();
  const probes = compiler.listProbes()
    .filter((probe): probe is SaeProbe => probe.family === "sae")
    .map((probe) => ({ name: probe.name, feature: registry.saeFeature(String(probe.feature_id)) }));
  const live = plan.readoutFamily === "sae" || instruments?.saeLiveEnabled() === true;
  if (!live && probes.length === 0) return null;
  const layer = encoder.layer;
  const nLayers = compiler.layerCount();
  const width = Math.min(readoutWidth(plan), encoder.featureCount);
  const metadata = live ? registry.saeFeatureMetadata() : {};
  const readingsOf = (rows: ForwardRows): Record<string, ScalarReadingJSON> => {
    const row = rows.row(layer);
    const out: Record<string, ScalarReadingJSON> = {};
    for (const { name, feature } of probes) {
      const { value, unit } = saeProbeValue(feature, row);
      out[name] = saeReading(value, unit, layer, nLayers);
    }
    return out;
  };
  return {
    layers: [layer],
    async forward(rows: ForwardRows, display: boolean): Promise<FamilyForward> {
      if (!display) return {};
      if (!live) return { deferred: true };
      const top = await encoder.encodeTopK(rows.row(layer), width);
      const features: SaeFeatureJSON[] = [];
      for (let i = 0; i < top.topK; i += 1) {
        const id = top.ids[i];
        const meta = metadata[String(id)];
        features.push({ id, activation: top.acts[i], label: meta?.label ?? null, max_act: meta?.maxAct ?? null });
      }
      const token: MeasurementParts = { saeFeatures: features };
      if (probes.length > 0) token.saeReadings = readingsOf(rows);
      return { token };
    },
    aggregate(rows: ForwardRows): MeasurementParts {
      return { saeReadings: readingsOf(rows) };
    },
  } satisfies FamilyReads;
};

/** A gate on an attached `sae/` probe: its exact value under the keys `name` and `name[0]`. */
export const saeGate: ProbeGateFactory = (probe, context) => {
  if (probe.family !== "sae") return null;
  const feature = context.compiler().instrumentRegistry().saeFeature(String(probe.feature_id));
  const port: ResidualGatePort = {
    layers: [feature.layer],
    gateValue(hidden, key) {
      if (key !== probe.name && key !== `${probe.name}[0]`) return undefined;
      const row = hidden instanceof Map ? hidden.get(feature.layer) : (hidden as Record<number, ArrayLike<number>>)[feature.layer];
      if (row === undefined) return undefined;
      return saeProbeValue(feature, row).value;
    },
  };
  return port;
};
