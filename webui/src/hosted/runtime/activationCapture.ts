import type {
  ActivationCaptureSink,
  BrowserActivationCaptureSource,
} from "../fitting/coordinator";
import type { ActivationSpoolDescriptor } from "../fitting/activationSpool";
import type {
  CaptureRow as DrowseCaptureRow,
  PreparedCaptureRow as DrowsePreparedCaptureRow,
  ResidualCapture as DrowseResidualCapture,
} from "./generationPlan";
import type { ElicitationPrompt } from "@stdlogits/drowse/core";
import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";
import { loadDrowseCore } from "./drowseCore";

const DEFAULT_CAPTURE_BATCH_ROWS = 16;

export interface CaptureRuntimePort {
  prepareCaptureRows(rows: DrowseCaptureRow[]): Promise<DrowsePreparedCaptureRow[]>;
  capturePreparedRow(row: DrowsePreparedCaptureRow): Promise<DrowseResidualCapture>;
}

export interface ActivationCapturePlan {
  descriptor: ActivationSpoolDescriptor;
  rows: DrowseCaptureRow[];
  preparedRows?: DrowsePreparedCaptureRow[];
  layerMap: number[];
  batchRows?: number;
}

export class ActivationCaptureSource implements BrowserActivationCaptureSource {
  private readonly plan: ActivationCapturePlan;
  private readonly captureSlots = new Map<number, number>();

  constructor(
    private readonly runtime: CaptureRuntimePort,
    plan: ActivationCapturePlan,
  ) {
    this.plan = validatePlan(plan);
    for (let slot = 0; slot < this.plan.layerMap.length; slot += 1) {
      this.captureSlots.set(this.plan.layerMap[slot], slot);
    }
  }

  async capture(
    sink: ActivationCaptureSink,
    signal: AbortSignal,
    onProgress: (completedRows: number, totalRows: number) => void,
  ): Promise<void> {
    signal.throwIfAborted();
    const prepared = this.plan.preparedRows ??
      await this.runtime.prepareCaptureRows(this.plan.rows);
    if (prepared.length !== this.plan.rows.length) {
      throw new Error("The Drowse capture renderer returned the wrong row count");
    }
    const batchRows = this.plan.batchRows ?? DEFAULT_CAPTURE_BATCH_ROWS;
    for (let start = 0; start < prepared.length; start += batchRows) {
      signal.throwIfAborted();
      const end = Math.min(start + batchRows, prepared.length);
      const buffers = new Map(
        this.plan.descriptor.layers.map((layer) => [
          layer.layer,
          new Float32Array((end - start) * layer.width),
        ]),
      );
      for (let row = start; row < end; row += 1) {
        signal.throwIfAborted();
        const capture = await this.runtime.capturePreparedRow(prepared[row]);
        this.validateCapture(capture);
        for (const layer of this.plan.descriptor.layers) {
          const slot = this.captureSlots.get(layer.layer)!;
          const source = slot * layer.width;
          buffers.get(layer.layer)!.set(
            capture.values.subarray(source, source + layer.width),
            (row - start) * layer.width,
          );
        }
        onProgress(row + 1, prepared.length);
      }
      for (const layer of this.plan.descriptor.layers) {
        signal.throwIfAborted();
        await sink.appendRows(layer.layer, start, buffers.get(layer.layer)!);
      }
    }
  }

  private validateCapture(capture: DrowseResidualCapture): void {
    const width = this.plan.descriptor.layers[0].width;
    if (
      capture.layerCount !== this.plan.layerMap.length ||
      capture.positionCount !== 1 || capture.hiddenSize !== width ||
      capture.values.length !== capture.layerCount * width
    ) {
      throw new Error("The Drowse runtime returned an incompatible activation row");
    }
  }
}

function validatePlan(plan: ActivationCapturePlan): ActivationCapturePlan {
  const rows = plan.descriptor.layers[0]?.rows;
  const width = plan.descriptor.layers[0]?.width;
  if (
    rows === undefined || width === undefined || plan.rows.length !== rows ||
    plan.descriptor.layers.some((layer) => layer.rows !== rows || layer.width !== width) ||
    (plan.preparedRows !== undefined && (
      plan.preparedRows.length !== rows ||
      plan.preparedRows.some((row) =>
        !Array.isArray(row.inputIds) || row.inputIds.length === 0 ||
        !Number.isSafeInteger(row.position) || row.position < 0 ||
        row.position >= row.inputIds.length
      )
    ))
  ) {
    throw new TypeError("The Drowse capture plan does not match its activation descriptor");
  }
  if (
    plan.layerMap.length === 0 ||
    new Set(plan.layerMap).size !== plan.layerMap.length ||
    plan.layerMap.some((layer) => !Number.isSafeInteger(layer) || layer < 0) ||
    plan.descriptor.layers.some((layer) => !plan.layerMap.includes(layer.layer))
  ) {
    throw new TypeError("The Drowse capture plan has an invalid runtime layer map");
  }
  const batchRows = plan.batchRows ?? DEFAULT_CAPTURE_BATCH_ROWS;
  if (!Number.isSafeInteger(batchRows) || batchRows <= 0 || batchRows > 256) {
    throw new TypeError("The Drowse capture batch size must be between 1 and 256 rows");
  }
  return {
    ...plan,
    descriptor: {
      ...plan.descriptor,
      layers: plan.descriptor.layers.map((layer) => ({ ...layer })),
    },
    rows: plan.rows.map((row) => ({
      system: row.system,
      messages: row.messages.map((message) => ({ ...message })),
    })),
    preparedRows: plan.preparedRows?.map((row) => ({
      inputIds: [...row.inputIds],
      position: row.position,
    })),
    layerMap: [...plan.layerMap],
  };
}

/** A fit's capture identity, drowse-core's (`crates/drowse-core/src/capture.rs`), which native
 *  drowse computes through `drowse._core` from the same inputs, so a fit either runtime records is
 *  current in the other when both record the same `model_fingerprint`:
 *
 *  - `captureRenderSha256`, the rows: the node partition, then each row's token ids and the
 *    position its state pools at (the last content token), nodes in the fit's order and each
 *    node's rows in corpus order, as native's `prepare_capture_rows` lays them out;
 *  - `captureSha256`, that render bound to the model fingerprint the sidecar records (the model
 *    identity here; native's loaded-weights fingerprint there) and nothing else, so it also keys
 *    the activation spool;
 *  - `baselinePromptsSha256`, the prompts the node responses answer (Python's sorted-key JSON).
 *
 *  The context binding is not part of it: a sidecar records it beside, as
 *  `context_binding_sha256`. */
export interface FitCaptureIdentity {
  captureVersion: number;
  captureRenderSha256: string;
  captureSha256: string;
  baselinePromptsSha256: string;
}

/** What a capture identity binds besides the rows: the fingerprint the fit's sidecar records as
 *  `model_fingerprint`, and the elicitation prompts (the shared baseline set's strings, or a
 *  template's contexts as `{role, content}` turns, as native's `context.messages()`). */
export interface FitCaptureBinding {
  modelFingerprint: string;
  prompts: readonly ElicitationPrompt[];
}

/** A fit's rows rendered once: the prepared rows, their node partition and their identity. */
export interface PreparedActivationCapture {
  preparedRows: DrowsePreparedCaptureRow[];
  groupOffsets: Uint32Array;
  identity: FitCaptureIdentity;
}

/** The capture version the browser wrote before the identity moved into drowse-core: its own
 *  digests (JSON of the render, then of that digest with the context binding and the model
 *  identity), which no other runtime computed. Nothing writes it; `recordedCaptureMatches` still
 *  verifies it, as native still verifies the version 3 it wrote. */
const LEGACY_CAPTURE_VERSION = 3;

/** Render a fit's rows and compute their capture identity. `groupOffsets` partitions the rows into
 *  nodes (`[0, …, rows.length]`, strictly increasing). */
export async function prepareActivationCaptureRows(
  runtime: CaptureRuntimePort,
  rows: DrowseCaptureRow[],
  groupOffsets: Uint32Array,
  binding: FitCaptureBinding,
  signal?: AbortSignal,
): Promise<PreparedActivationCapture> {
  signal?.throwIfAborted();
  const core = await loadDrowseCore();
  const preparedRows = await runtime.prepareCaptureRows(rows);
  signal?.throwIfAborted();
  if (
    preparedRows.length !== rows.length || groupOffsets.length < 2 ||
    groupOffsets[0] !== 0 || groupOffsets[groupOffsets.length - 1] !== rows.length ||
    [...groupOffsets].some((offset, index) =>
      index > 0 && offset <= groupOffsets[index - 1]
    )
  ) {
    throw new TypeError("The Drowse capture render does not match its node partition");
  }
  const copied = preparedRows.map((row) => ({ inputIds: [...row.inputIds], position: row.position }));
  const nodeSizes = [...groupOffsets.subarray(1)].map((end, node) => end - groupOffsets[node]);
  const captureRenderSha256 = core.captureRenderSha256(nodeSizes, copied);
  return {
    preparedRows: copied,
    groupOffsets: groupOffsets.slice(),
    identity: {
      captureVersion: core.captureVersion(),
      captureRenderSha256,
      captureSha256: core.captureSha256(captureRenderSha256, binding.modelFingerprint),
      baselinePromptsSha256: core.baselinePromptsSha256([...binding.prompts]),
    },
  };
}

/** The capture a fitted sidecar records, as far as `recordedCaptureMatches` reads it. */
export interface RecordedCapture {
  capture_version?: unknown;
  capture_sha256?: unknown;
  model_fingerprint?: unknown;
  context_binding_sha256?: unknown;
}

/** Whether a fitted sidecar's recorded capture is `capture`'s, as native drowse's
 *  `CaptureIdentity.matches` decides: a current sidecar by its capture digest, bound to the
 *  fingerprint it records; a version-3 one, the browser's form before the identity moved into
 *  drowse-core, by that form recomputed from the same rows with the model and context binding it
 *  records; any other version is stale. The caller has already matched the recorded model and
 *  context binding to the loaded variant's. */
export async function recordedCaptureMatches(
  recorded: RecordedCapture,
  capture: PreparedActivationCapture,
): Promise<boolean> {
  const fingerprint = recorded.model_fingerprint;
  if (typeof fingerprint !== "string" || fingerprint.length === 0) return false;
  if (recorded.capture_version === capture.identity.captureVersion) {
    const core = await loadDrowseCore();
    return recorded.capture_sha256 ===
      core.captureSha256(capture.identity.captureRenderSha256, fingerprint);
  }
  if (recorded.capture_version === LEGACY_CAPTURE_VERSION) {
    return recorded.capture_sha256 === jsonSha256({
      captureRenderSha256: jsonSha256({
        schemaVersion: 1,
        groupOffsets: [...capture.groupOffsets],
        rows: capture.preparedRows.map((row) => ({ inputIds: row.inputIds, position: row.position })),
      }),
      captureVersion: LEGACY_CAPTURE_VERSION,
      contextBindingSha256: recorded.context_binding_sha256,
      runtimeIdentitySha256: fingerprint,
    });
  }
  return false;
}

function jsonSha256(value: unknown): string {
  return bytesToHex(sha256(new TextEncoder().encode(JSON.stringify(value))));
}
