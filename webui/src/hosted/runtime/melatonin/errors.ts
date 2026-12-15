// How drowse-core's and melatonin's failures reach the worker: as the `{code, status, recoverable}`
// errors every browser runtime throws.
//
// drowse-core's wasm throws an `Error` carrying `kind` (its `ErrorKind`), and the status is the one
// native drowse's error class answers (`drowse/errors.py`): a malformed request or expression 400,
// a well-formed steering that cannot compose or execute 422, an unknown label 404. melatonin throws
// `MelatoninGpuError` for a lost device or exhausted memory (`code` DEVICE_LOST / OUT_OF_MEMORY);
// an older or wrapped error is still told apart by its text.

import { MelatoninGpuError } from "@stdlogits/melatonin";

export interface RuntimeFailure extends Error {
  code: string;
  status: number;
  recoverable: boolean;
  cause?: unknown;
}

/** Native drowse's status for each drowse-core error kind. */
export const CORE_ERROR_STATUS: Readonly<Record<string, number>> = {
  steering_expr: 400,
  layer_selector: 400,
  request: 400,
  unit_ref: 400,
  selector: 400,
  ambiguous_selector: 400,
  merge: 400,
  manifold_spec: 400,
  poisedness: 400,
  whitener: 400,
  profile: 400,
  unsupported_probe_channel: 400,
  alignment: 422,
  steering_composition: 422,
  manifold_arity: 422,
  overlapping_manifold: 422,
  unexecutable: 422,
  unknown_manifold_label: 404,
  value: 500,
  host: 500,
  runtime: 500,
};

/** The error code a core kind travels under (its JS class name, `UnexecutableProgramError` …,
 *  upper-snaked: `UNEXECUTABLE_PROGRAM`). */
function coreErrorCode(error: Error & { kind: string }): string {
  const name = error.name && error.name !== "Error" ? error.name : error.kind;
  return name
    .replace(/Error$/u, "")
    .replace(/([a-z0-9])([A-Z])/gu, "$1_$2")
    .replace(/[^A-Za-z0-9]+/gu, "_")
    .toUpperCase() || "CORE_ERROR";
}

export function isCoreError(error: unknown): error is Error & { kind: string } {
  return error instanceof Error && typeof (error as { kind?: unknown }).kind === "string";
}

/** A drowse-core error as the worker reports it; anything else unchanged. */
export function coreFailure(error: unknown): unknown {
  if (!isCoreError(error) || isRuntimeFailure(error)) return error;
  const status = CORE_ERROR_STATUS[error.kind] ?? 500;
  return Object.assign(error, {
    code: coreErrorCode(error),
    status,
    recoverable: status < 500,
  });
}

function isRuntimeFailure(error: unknown): error is RuntimeFailure {
  return error instanceof Error &&
    typeof (error as { code?: unknown }).code === "string" &&
    typeof (error as { status?: unknown }).status === "number";
}

const DEVICE_LOST = /device (?:was |is |has been )?lost|devicelost|lost the device|gpu device .*(?:destroyed|lost)/iu;
const OUT_OF_MEMORY = /out of memory|outofmemory|oom\b|failed to allocate|allocation failed|exceeds? .*(?:limit|max)/iu;

/**
 * A melatonin (or WebGPU) failure as the worker reports it: a lost device is
 * `WEBGPU_DEVICE_LOST` and an exhausted one `WEBGPU_OUT_OF_MEMORY` (both end the session); a core
 * error keeps its own mapping; an error that already carries a code passes through; anything else
 * is `fallback` (500).
 */
export function melatoninFailure(error: unknown, fallback: string): unknown {
  if (isCoreError(error)) return coreFailure(error);
  if (isRuntimeFailure(error)) return error;
  if (error instanceof DOMException && error.name === "AbortError") return error;
  const message = error instanceof Error ? error.message : String(error);
  const failure = (code: string, status: number, recoverable: boolean): RuntimeFailure =>
    Object.assign(new Error(message), { code, status, recoverable, cause: error });
  if (MelatoninGpuError.isDeviceLost(error)) return failure("WEBGPU_DEVICE_LOST", 503, false);
  if (MelatoninGpuError.isOutOfMemory(error)) return failure("WEBGPU_OUT_OF_MEMORY", 507, false);
  if (DEVICE_LOST.test(message)) return failure("WEBGPU_DEVICE_LOST", 503, false);
  if (OUT_OF_MEMORY.test(message)) return failure("WEBGPU_OUT_OF_MEMORY", 507, false);
  return failure(fallback, 500, false);
}

/** Whether a failure ends the GPU session (the worker reports it through `onDeviceLost`). */
export function endsDevice(error: unknown): error is RuntimeFailure {
  return isRuntimeFailure(error) &&
    (error.code === "WEBGPU_DEVICE_LOST" || error.code === "WEBGPU_OUT_OF_MEMORY");
}
