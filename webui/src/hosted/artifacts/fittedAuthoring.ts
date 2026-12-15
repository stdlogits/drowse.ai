import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";
import type { GeometryResult } from "../fitting/workerContracts";
import type { BrowserMergedDiscoverManifold } from "./authoring";
import type { ManifoldDomain } from "@stdlogits/drowse/webui/lib/types";
import { requireBrowserDomain } from "@stdlogits/drowse/webui/lib/manifolds/surfaceGeometry";
import type { DrowseArchiveManifest } from "./types";
import { buildDrowseArchive, jsonBytes } from "./builder";
import { encodeFp32Safetensors, type Fp32TensorInput } from "./safetensors";
import {
  discoverManifoldNodesSha256,
  drowseTensorFilename,
  templateClosureSha256,
} from "./drowseArchive";

const SHA256 = /^[a-f0-9]{64}$/;

export interface BrowserFitIdentity {
  runtimeIdentitySha256: string;
  contextBindingSha256: string;
  modelSourceFingerprint: string | null;
  captureSha256: string;
  captureVersion: number;
  captureRenderSha256?: string | null;
  baselinePromptsSha256?: string | null;
  fitPolicyVersion: number;
}

export interface BrowserFittedSourceClosure {
  source: DrowseArchiveManifest["source"];
  tags: readonly string[];
  template: {
    reference: string;
    payload: Readonly<Record<string, unknown>>;
  } | null;
}

export interface BrowserSaeFitIdentity {
  release: string;
  revision: string;
  fingerprint: string;
  idsByLayer: ReadonlyMap<number, string>;
  fullCoverage: boolean;
}

export interface BrowserAuthoredFittableManifold {
  namespace: string;
  name: string;
  description: string;
  fitMode: "authored";
  domain: ManifoldDomain;
  nodes: ReadonlyArray<{
    label: string;
    coords: readonly number[];
    statements: readonly string[];
    role: string | null;
    kind: string | null;
  }>;
}

export type BrowserFittableManifold =
  | BrowserMergedDiscoverManifold
  | BrowserAuthoredFittableManifold;

export interface BrowserFittedPackInput {
  manifold: BrowserFittableManifold;
  closure: BrowserFittedSourceClosure;
  modelId: string;
  producerVersion: string;
  drowseVersion?: string;
  identity: BrowserFitIdentity;
  /** drowse-core's fitted manifold and provenance, as the fitting worker returns them. */
  geometry: GeometryResult;
  sae?: BrowserSaeFitIdentity | null;
}

/**
 * The drowse archive of one browser fit, written from drowse-core's manifold and provenance as
 * drowse's `save_manifold` and `_fit_geometry` write a Python fit: every layer stores its mean
 * and typed frame; a flat layer its anchored node coordinates (and the DLS affine map), a curved
 * or authored one its RBF surface, normalization and σ-field. The sidecar records the core's
 * provenance under Python's names.
 */
export async function browserFittedPack(input: BrowserFittedPackInput): Promise<Blob> {
  const { manifold, identity, geometry } = input;
  validateFit(input);
  const authored = manifold.fitMode === "authored";
  const closure = prepareClosure(input.closure, !authored);
  const primary = `manifolds/${manifold.namespace}/${manifold.name}`;
  const nodeBytes = manifold.nodes.map((node) => jsonBytes(node.statements));
  const roles = manifold.nodes.map((node) => node.role);
  const kinds = manifold.nodes.map((node) => node.kind);
  const nodeLabels = manifold.nodes.map((node) => node.label);
  const nodeCount = nodeLabels.length;
  const layers = [...geometry.layers].sort((left, right) => left.layer - right.layer);
  const fittedLayers = layers.map((fit) => fit.layer);
  const provenance = fitProvenance(input.modelId, fittedLayers, input.sae);
  const core = geometry.provenance;
  const tensors: Record<string, Fp32TensorInput> = {
    node_coords: { shape: [nodeCount, geometry.coordDim], data: geometry.nodeCoords },
  };
  const shares: Record<string, number> = {};
  const origins: Record<string, number[]> = {};
  for (const fit of layers) {
    const prefix = `layer_${fit.layer}`;
    tensors[`${prefix}.mean`] = { shape: [fit.dim], data: fit.mean };
    tensors[`${prefix}.basis`] = { shape: [fit.rank, fit.dim], data: fit.basis };
    tensors[`${prefix}.read`] = { shape: [fit.rank, fit.dim], data: fit.read };
    if (fit.node_params === null) {
      // A flat layer: no surface, and its coordinate normalization is the identity, which a
      // reader rebuilds from the frame; the absence of node_params marks it.
      if (fit.node_coords !== null) {
        tensors[`${prefix}.node_coords`] = { shape: [nodeCount, fit.rank], data: fit.node_coords };
      }
      if (fit.affine_map !== null) {
        tensors[`${prefix}.affine_map`] = {
          shape: [geometry.coordDim, fit.rank],
          data: fit.affine_map,
        };
      }
    } else {
      const inputs = fit.node_params.length / nodeCount;
      tensors[`${prefix}.node_params`] = { shape: [nodeCount, inputs], data: fit.node_params };
      tensors[`${prefix}.rbf_weights`] = { shape: [nodeCount, fit.rank], data: fit.rbf_weights! };
      tensors[`${prefix}.poly_coeffs`] = { shape: [inputs + 1, fit.rank], data: fit.poly_coeffs! };
      tensors[`${prefix}.coord_offset`] = { shape: [inputs], data: fit.coord_offset };
      tensors[`${prefix}.coord_scale`] = { shape: [inputs], data: fit.coord_scale };
      if (fit.sigma_rbf_weights !== null && fit.sigma_poly_coeffs !== null) {
        tensors[`${prefix}.sigma_rbf_weights`] = {
          shape: [nodeCount, 1],
          data: fit.sigma_rbf_weights,
        };
        tensors[`${prefix}.sigma_poly_coeffs`] = {
          shape: [inputs + 1, 1],
          data: fit.sigma_poly_coeffs,
        };
      }
    }
    shares[String(fit.layer)] = fit.share;
    if (fit.origin !== null) origins[String(fit.layer)] = [...fit.origin];
  }
  const tensorName = provenance.tensorName;
  const sidecarName = tensorName.replace(/\.safetensors$/, ".json");
  const tensorBytes = encodeFp32Safetensors(tensors, { path: `${primary}/${tensorName}` });
  const monopolar = core.effective_fit_mode === "monopolar";
  const isAuto = manifold.fitMode === "auto";
  const sae = provenance.sae !== null;
  const hyperparams: Record<string, unknown> = authored ? {} : { ...manifold.hyperparams };
  if (!authored && !monopolar && !isAuto && core.diagnostics?.kind === "spectral") {
    // What the fit ran with: spectral's resolved neighbourhood, as drowse records it.
    hyperparams.k_nn = core.diagnostics.k_nn;
    hyperparams.bandwidth = core.diagnostics.bandwidth;
  }
  const sidecar = {
    format_version: 10,
    name: manifold.name,
    method: authored
      ? sae ? "manifold_sae" : "manifold_pca"
      : monopolar
        ? sae ? "manifold_monopolar_sae" : "manifold_monopolar"
        : sae ? "manifold_discover_sae" : `manifold_discover_${manifold.fitMode}`,
    drowse_version: input.drowseVersion ?? input.producerVersion,
    fit_mode: manifold.fitMode,
    hyperparams,
    diagnostics: authored || monopolar ? {} : sidecarDiagnostics(core.diagnostics),
    node_count: nodeCount,
    node_labels: nodeLabels,
    node_roles: roles,
    node_kinds: kinds,
    domain: geometry.domain,
    node_spread_per_layer: core.node_spread,
    fitted_layers: fittedLayers,
    mahalanobis_share_per_layer: shares,
    origin_per_layer: origins,
    feature_space: provenance.featureSpace,
    nodes_sha256: authored
      ? authoredNodesSha256(manifold, nodeBytes)
      : discoverManifoldNodesSha256({
          labels: nodeLabels,
          nodeBytes,
          fitMode: manifold.fitMode,
          hyperparams: manifold.hyperparams,
          roles,
          kinds,
          templateSha256: closure.templateSha256,
        }),
    sae_release: provenance.sae?.release ?? null,
    sae_revision: provenance.sae?.revision ?? null,
    sae_fingerprint: provenance.sae?.fingerprint ?? null,
    sae_ids_by_layer: provenance.saeIds,
    sae_full_coverage: provenance.sae?.fullCoverage ?? false,
    model_fingerprint: identity.runtimeIdentitySha256,
    context_binding_sha256: identity.contextBindingSha256,
    model_source_fingerprint: identity.modelSourceFingerprint,
    capture_sha256: identity.captureSha256,
    capture_version: identity.captureVersion,
    capture_render_sha256: identity.captureRenderSha256 ?? null,
    baseline_prompts_sha256: identity.baselinePromptsSha256 ?? null,
    fit_policy_version: identity.fitPolicyVersion,
    rbf_smoothing_per_layer: core.rbf_smoothing,
    sigma_field_per_layer: core.sigma_field,
    resolved_fit_mode: isAuto ? core.effective_fit_mode : null,
    topology_winner: isAuto ? core.topology_winner : null,
    topology_candidates: isAuto
      ? (core.topology_candidates ?? []).map((candidate) => ({
          name: candidate.name,
          fit_mode: candidate.fit_mode,
          intrinsic_dim: candidate.intrinsic_dimensions,
          score: candidate.score,
          viable: candidate.viable,
          reason: candidate.reason,
        }))
      : [],
    components: null,
    bake_policy: null,
    source_model_id: null,
    source_model_fingerprint: null,
    transfer_quality_estimate: null,
  };
  const manifoldPayload = authored
    ? {
        format_version: 10,
        name: manifold.name,
        description: manifold.description,
        fit_mode: "authored",
        domain: manifold.domain,
        nodes: manifold.nodes.map((node) => ({
          label: node.label,
          coords: [...node.coords],
          role: node.role,
          kind: node.kind,
        })),
        source: closure.source.uri,
        tags: closure.tags,
        template_ref: null,
      }
    : {
        format_version: 10,
        name: manifold.name,
        description: manifold.description,
        fit_mode: manifold.fitMode,
        hyperparams: manifold.hyperparams,
        nodes: manifold.nodes.map((node) => ({ label: node.label, role: node.role, kind: node.kind })),
        source: closure.source.uri,
        tags: closure.tags,
        template_ref: closure.templateReference,
      };
  // Python reads an authored manifest's domain and coordinates as it finds them, and native's
  // nodes_sha256 hashes them as read (`canonical_json(self.domain)`); JSON.stringify spells 12.0
  // as 12, which Python reads back as an int, so the manifest is written with Python's float
  // spelling, the spelling authoredNodesSha256 hashes.
  const manifestBytes = authored
    ? new TextEncoder().encode(`${pythonCanonicalJson({
      ...manifoldPayload,
      domain: pythonFloatDomain(manifold.domain),
      nodes: manifold.nodes.map((node) => ({
        label: node.label,
        coords: node.coords.map((value) => new ForcedPythonFloat(value)),
        role: node.role,
        kind: node.kind,
      })),
    })}\n`)
    : jsonBytes(manifoldPayload);
  const files: Record<string, Uint8Array> = {
    [`${primary}/manifold.json`]: manifestBytes,
    [`${primary}/${tensorName}`]: tensorBytes,
    [`${primary}/${sidecarName}`]: jsonBytes(sidecar),
  };
  manifold.nodes.forEach((node, index) => {
    files[`${primary}/nodes/${String(index).padStart(2, "0")}_${node.label}.json`] = nodeBytes[index];
  });
  if (closure.templatePath !== null && closure.templateBytes !== null) {
    files[`${closure.templatePath}/template.json`] = closure.templateBytes;
  }
  return buildDrowseArchive({
    primary,
    template: closure.templatePath,
    producerVersion: input.producerVersion,
    source: closure.source,
    files,
  });
}

/** drowse's `_diagnostics_to_dict`: the core's diagnostics under the sidecar's names. */
function sidecarDiagnostics(
  diagnostics: GeometryResult["provenance"]["diagnostics"],
): Record<string, unknown> {
  if (diagnostics === null) return {};
  if (diagnostics.kind === "pca") {
    return {
      per_component_variance: [...diagnostics.per_component_variance],
      cumulative_variance: [...diagnostics.cumulative_variance],
      picked_k: diagnostics.picked_k,
      threshold: diagnostics.threshold,
    };
  }
  return {
    eigenvalues: [...diagnostics.eigenvalues],
    picked_k: diagnostics.picked_k,
    // `gap_index` aliases `picked_k`; a disconnected graph raises, so one component.
    gap_index: diagnostics.picked_k,
    gap_magnitude: diagnostics.gap_magnitude,
    bandwidth: diagnostics.bandwidth,
    k_nn: diagnostics.k_nn,
    component_count: 1,
    heuristic_k: diagnostics.heuristic_k,
    pinned: diagnostics.pinned,
    ...(diagnostics.min_dim === null ? {} : { min_dim: diagnostics.min_dim }),
  };
}

function validateFit(input: BrowserFittedPackInput): void {
  const { manifold, geometry } = input;
  if (!input.modelId || !input.producerVersion) {
    throw new TypeError("Browser fitted publication requires model and producer identities");
  }
  validateIdentity(input.identity, manifold.fitMode);
  const nodeCount = manifold.nodes.length;
  if (
    geometry.nodeLabels.length !== nodeCount ||
    geometry.nodeLabels.some((label, index) => label !== manifold.nodes[index].label) ||
    geometry.nodeCoords.length !== nodeCount * geometry.coordDim ||
    !geometry.nodeCoords.every(Number.isFinite) || geometry.layers.length === 0
  ) {
    throw new TypeError("Browser fitted publication has incomplete fitted geometry");
  }
  if (manifold.fitMode === "authored") {
    const dimensions = domainDimensions(manifold.domain);
    if (manifold.nodes.some((node) =>
      node.coords.length !== dimensions || node.coords.some((value) => !Number.isFinite(value))
    )) {
      throw new TypeError("Browser authored fitted publication has invalid node geometry");
    }
  }
  const raw = input.sae == null;
  for (const fit of geometry.layers) {
    const arrays = [fit.mean, fit.basis, fit.read, fit.coord_offset, fit.coord_scale,
      fit.node_params, fit.rbf_weights, fit.poly_coeffs, fit.sigma_rbf_weights,
      fit.sigma_poly_coeffs, fit.node_coords, fit.affine_map, fit.origin];
    const curved = fit.node_params !== null;
    if (
      !Number.isSafeInteger(fit.layer) || fit.layer < 0 || fit.rank <= 0 || fit.dim < fit.rank ||
      !Number.isFinite(fit.share) || fit.share <= 0 ||
      arrays.some((values) => values !== null && !values.every(Number.isFinite)) ||
      // A curved raw fit carries its σ-field and its neutral origin; a feature-space fit
      // models no raw tube.
      (curved && (fit.origin === null || raw !== (fit.sigma_rbf_weights !== null)))
    ) {
      throw new TypeError(`Browser fitted publication has invalid layer ${fit.layer}`);
    }
  }
}

interface PreparedBrowserFittedSourceClosure {
  source: DrowseArchiveManifest["source"];
  tags: string[];
  templateReference: string | null;
  templatePath: string | null;
  templateBytes: Uint8Array | null;
  templateSha256: string | null;
}

function prepareClosure(
  closure: BrowserFittedSourceClosure,
  allowTemplate: boolean,
): PreparedBrowserFittedSourceClosure {
  const source = closure?.source;
  if (
    !source || typeof source !== "object" || Array.isArray(source) ||
    Object.keys(source).sort().join(",") !== "repository,revision,uri" ||
    typeof source.uri !== "string" || source.uri.length === 0
  ) {
    throw new TypeError("Browser fitted publication source provenance is invalid");
  }
  const hasHfIdentity = typeof source.repository === "string" &&
    typeof source.revision === "string";
  if (
    hasHfIdentity
      ? source.uri !== `hf://${source.repository}@${source.revision}`
      : source.repository !== null || source.revision !== null || source.uri.startsWith("hf://")
  ) {
    throw new TypeError("Browser fitted publication source provenance is inconsistent");
  }
  if (!Array.isArray(closure.tags) || closure.tags.some((tag) => typeof tag !== "string")) {
    throw new TypeError("Browser fitted publication tags are invalid");
  }
  if (closure.template === null) {
    return {
      source: { ...source },
      tags: [...closure.tags],
      templateReference: null,
      templatePath: null,
      templateBytes: null,
      templateSha256: null,
    };
  }
  if (!allowTemplate) {
    throw new TypeError("Browser authored fitted publication cannot carry a template closure");
  }
  const match = /^([a-z][a-z0-9._-]{0,63})\/([a-z][a-z0-9._-]{0,63})$/.exec(
    closure.template.reference,
  );
  if (match === null || !closure.template.payload ||
      typeof closure.template.payload !== "object" || Array.isArray(closure.template.payload)) {
    throw new TypeError("Browser fitted publication template closure is invalid");
  }
  const templateBytes = jsonBytes(closure.template.payload);
  return {
    source: { ...source },
    tags: [...closure.tags],
    templateReference: closure.template.reference,
    templatePath: `templates/${closure.template.reference}`,
    templateBytes,
    templateSha256: templateClosureSha256(closure.template.payload),
  };
}

function validateIdentity(identity: BrowserFitIdentity, kind: string): void {
  for (const [label, value] of [
    ["runtime identity", identity.runtimeIdentitySha256],
    ["context binding", identity.contextBindingSha256],
    ["capture identity", identity.captureSha256],
  ] as const) {
    if (!SHA256.test(value)) throw new TypeError(`Browser ${kind} fit ${label} is invalid`);
  }
  for (const [label, value] of [
    ["model source fingerprint", identity.modelSourceFingerprint],
    ["capture render digest", identity.captureRenderSha256],
    ["baseline prompt digest", identity.baselinePromptsSha256],
  ] as const) {
    if (value !== null && value !== undefined && !SHA256.test(value)) {
      throw new TypeError(`Browser ${kind} fit ${label} is invalid`);
    }
  }
  for (const [label, value] of [
    ["capture version", identity.captureVersion],
    ["fit policy version", identity.fitPolicyVersion],
  ] as const) {
    if (!Number.isSafeInteger(value) || value < 0) {
      throw new TypeError(`Browser ${kind} fit ${label} is invalid`);
    }
  }
}

function fitProvenance(
  modelId: string,
  fittedLayers: readonly number[],
  sae: BrowserSaeFitIdentity | null | undefined,
): {
  tensorName: string;
  featureSpace: string;
  sae: BrowserSaeFitIdentity | null;
  saeIds: Record<string, string>;
} {
  const rawTensorName = drowseTensorFilename(modelId);
  if (sae == null) {
    return { tensorName: rawTensorName, featureSpace: "raw", sae: null, saeIds: {} };
  }
  if (
    !sae.release || !sae.revision || !sae.fingerprint ||
    typeof sae.fullCoverage !== "boolean" || !SHA256.test(sae.fingerprint)
  ) {
    throw new TypeError("Browser SAE fit provenance is invalid");
  }
  const saeIds: Record<string, string> = {};
  for (const layer of fittedLayers) {
    const id = sae.idsByLayer.get(layer);
    if (!id) throw new TypeError(`Browser SAE fit has no provenance ID for layer ${layer}`);
    saeIds[String(layer)] = id;
  }
  if ([...sae.idsByLayer.keys()].some((layer) => !fittedLayers.includes(layer))) {
    throw new TypeError("Browser SAE fit provenance contains an unfitted layer");
  }
  const variant = encodeReleaseId(sae.release);
  return {
    tensorName: rawTensorName.replace(/\.safetensors$/, `_sae-${variant}.safetensors`),
    featureSpace: `sae-${sae.release}`,
    sae,
    saeIds,
  };
}

function encodeReleaseId(value: string): string {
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

function domainDimensions(domain: ManifoldDomain): number {
  requireBrowserDomain(domain);
  if (domain.type === "box") return domain.axes.length;
  if (domain.type === "sphere") return domain.dim;
  const dimensions = domain.embed_dim;
  if (!Number.isSafeInteger(dimensions) || (dimensions as number) <= 0) {
    throw new TypeError("Browser authored custom domain has an invalid embed_dim");
  }
  return dimensions as number;
}

function authoredNodesSha256(
  manifold: BrowserAuthoredFittableManifold,
  nodeBytes: readonly Uint8Array[],
): string {
  const roles = manifold.nodes.map((node) => node.role);
  const kinds = manifold.nodes.map((node) => node.kind);
  const labels = manifold.nodes.map((node) => node.label);
  const coords = manifold.nodes.map((node) =>
    node.coords.map((value) => new ForcedPythonFloat(value))
  );
  return hashParts([
    pythonCanonicalJsonBytes(labels),
    ...nodeBytes,
    pythonCanonicalJsonBytes(pythonFloatDomain(manifold.domain)),
    pythonCanonicalJsonBytes(coords),
    pythonCanonicalJsonBytes(roles),
    pythonCanonicalJsonBytes(kinds),
  ]);
}

class ForcedPythonFloat {
  constructor(readonly value: number) {}
}

function pythonFloatDomain(value: ManifoldDomain): unknown {
  if (value.type === "box") {
    return {
      ...value,
      axes: value.axes.map((axis) => ({
        ...axis,
        hi: new ForcedPythonFloat(axis.hi),
        lo: new ForcedPythonFloat(axis.lo),
        period: new ForcedPythonFloat(axis.period),
      })),
    };
  }
  if (value.type === "custom" && Array.isArray(value.bounds)) {
    return {
      ...value,
      bounds: value.bounds.map((row) => Array.isArray(row)
        ? row.map((coordinate) => new ForcedPythonFloat(coordinate as number))
        : row),
    };
  }
  return value;
}

function hashParts(parts: readonly Uint8Array[]): string {
  const hasher = sha256.create();
  for (const part of parts) hasher.update(part);
  return bytesToHex(hasher.digest());
}

function pythonCanonicalJsonBytes(value: unknown): Uint8Array {
  return new TextEncoder().encode(pythonCanonicalJson(value));
}

function pythonCanonicalJson(value: unknown): string {
  if (value instanceof ForcedPythonFloat) return pythonFloatRepr(value.value);
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "string") return pythonJsonString(value);
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new TypeError("canonical JSON requires finite numbers");
    return Number.isInteger(value) ? String(value) : pythonFloatRepr(value);
  }
  if (Array.isArray(value)) return `[${value.map(pythonCanonicalJson).join(",")}]`;
  if (value && typeof value === "object") {
    const record = value as Record<string, unknown>;
    return `{${Object.keys(record).sort().map((key) =>
      `${pythonJsonString(key)}:${pythonCanonicalJson(record[key])}`
    ).join(",")}}`;
  }
  throw new TypeError("canonical JSON contains an unsupported value");
}

function pythonJsonString(value: string): string {
  let output = '"';
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code === 0x22) output += '\\"';
    else if (code === 0x5c) output += "\\\\";
    else if (code === 0x08) output += "\\b";
    else if (code === 0x0c) output += "\\f";
    else if (code === 0x0a) output += "\\n";
    else if (code === 0x0d) output += "\\r";
    else if (code === 0x09) output += "\\t";
    else if (code < 0x20 || code > 0x7e) output += `\\u${code.toString(16).padStart(4, "0")}`;
    else output += value[index];
  }
  return `${output}"`;
}

function pythonFloatRepr(value: number): string {
  if (!Number.isFinite(value)) throw new TypeError("Python float repr requires a finite value");
  if (value === 0) return Object.is(value, -0) ? "-0.0" : "0.0";
  const sign = value < 0 ? "-" : "";
  const raw = Math.abs(value).toString().toLowerCase();
  let digits: string;
  let exponent: number;
  if (raw.includes("e")) {
    const [mantissa, rawExponent] = raw.split("e");
    digits = mantissa.replace(".", "");
    exponent = Number(rawExponent);
  } else if (raw.includes(".")) {
    const [integer, fraction] = raw.split(".");
    if (integer !== "0") {
      digits = integer + fraction;
      exponent = integer.length - 1;
    } else {
      const leading = /^0*/.exec(fraction)![0].length;
      digits = fraction.slice(leading);
      exponent = -(leading + 1);
    }
  } else {
    digits = raw;
    exponent = raw.length - 1;
  }
  digits = digits.replace(/^0+/, "").replace(/0+$/, "") || "0";
  if (exponent >= -4 && exponent < 16) {
    const point = exponent + 1;
    if (point <= 0) return `${sign}0.${"0".repeat(-point)}${digits}`;
    if (point >= digits.length) return `${sign}${digits}${"0".repeat(point - digits.length)}.0`;
    return `${sign}${digits.slice(0, point)}.${digits.slice(point)}`;
  }
  const mantissa = digits.length === 1 ? digits : `${digits[0]}.${digits.slice(1)}`;
  return `${sign}${mantissa}e${exponent >= 0 ? "+" : "-"}${Math.abs(exponent).toString().padStart(2, "0")}`;
}
