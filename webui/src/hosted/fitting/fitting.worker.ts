import {
  ActivationSpoolError,
  withBrowserActivationSpool,
  type ActivationSpoolIdentity,
  type ActivationSpoolReader,
} from "./activationSpool";
import {
  FITTING_WORKER_MAX_MATRIX_ELEMENTS,
  FITTING_WORKER_PROTOCOL_VERSION,
  type FittingMatrixSource,
  type FittingWorkerJob,
  type FittingWorkerRequest,
  type FittingWorkerResponse,
  type FittingWorkerResult,
} from "./workerContracts";
import { loadDrowseCore, type DrowseCore } from "../runtime/drowseCore";
import { GeometryInputError, runGeometryJob, type GeometryRowSource } from "./geometry";

interface WorkerScope {
  location: Location;
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: FittingWorkerResponse, transfer?: Transferable[]): void;
}

// drowse-core's fit surface (`@stdlogits/drowse/core`): its row pooling and its geometry stage.
type FittingWasmBindings = DrowseCore;

interface ResolvedMatrix {
  values: Float64Array;
  rows: number;
  columns: number;
}

const scope = globalThis as unknown as WorkerScope;
let bindingsPromise: Promise<FittingWasmBindings> | null = null;

scope.addEventListener("message", (event) => {
  if (!isRequest(event.data)) return;
  void handle(event.data);
});

async function handle(request: FittingWorkerRequest): Promise<void> {
  try {
    progress(request.requestId, "loading");
    const bindings = await loadBindings();
    if (jobUsesSpool(request.job)) progress(request.requestId, "reading");
    const result = await execute(bindings, request.job, () => {
      progress(request.requestId, "computing");
    });
    respond({
      protocolVersion: FITTING_WORKER_PROTOCOL_VERSION,
      requestId: request.requestId,
      kind: "result",
      result,
    });
  } catch (error) {
    const failure = fittingFailure(error);
    respond({
      protocolVersion: FITTING_WORKER_PROTOCOL_VERSION,
      requestId: request.requestId,
      kind: "error",
      error: failure,
    });
  }
}

async function execute(
  bindings: FittingWasmBindings,
  job: FittingWorkerJob,
  onCompute: () => void,
): Promise<FittingWorkerResult> {
  switch (job.operation) {
    case "group_means": {
      const source = await resolveMatrix(job.source);
      onCompute();
      const values = bindings.groupRowMeans(
        source.values,
        source.rows,
        source.columns,
        job.offsets,
      );
      return {
        operation: "group_means",
        rows: job.offsets.length - 1,
        columns: source.columns,
        values,
      };
    }
    case "geometry":
      return runGeometryJob(bindings, job, job.sigma === null ? null : spoolRows(job.sigma.identity), onCompute)
        .catch((error: unknown) => {
          if (error instanceof GeometryInputError) {
            throw new FittingExecutionError("FITTING_INVALID_REQUEST", error.message, false);
          }
          throw error;
        });
  }
}

async function resolveMatrix(source: FittingMatrixSource): Promise<ResolvedMatrix> {
  if (source.kind === "inline") {
    validateMatrix(source.values, source.rows, source.columns);
    return source;
  }
  return readActivationLayer(source.identity, source.layer);
}

/** The retained capture's rows, read from the spool in its own chunks. */
function spoolRows(identity: ActivationSpoolIdentity): GeometryRowSource {
  return {
    stream: (layers, sink) => withBrowserActivationSpool(async (spool) => {
      const reader = await spool.openCommitted(identity);
      for (const layer of layers) {
        await streamActivationLayer(reader, identity, layer, (values, startRow, rows) => {
          sink(layer, values, startRow, rows);
        });
      }
    }),
  };
}

async function readActivationLayer(
  identity: ActivationSpoolIdentity,
  layer: number,
): Promise<ResolvedMatrix> {
  return withBrowserActivationSpool(async (spool) => {
    const reader = await spool.openCommitted(identity);
    const spec = layerSpec(reader, identity, layer);
    const values = new Float64Array(checkedElements(spec.rows, spec.width));
    await streamActivationLayer(reader, identity, layer, (chunk, startRow) => {
      values.set(chunk, startRow * spec.width);
    });
    return { values, rows: spec.rows, columns: spec.width };
  });
}

type SpoolReader = ActivationSpoolReader;

function layerSpec(reader: SpoolReader, identity: ActivationSpoolIdentity, layer: number) {
  const spec = reader.layers.find((candidate) => candidate.layer === layer);
  if (!spec) throw new FittingExecutionError(
    "FITTING_LAYER_NOT_FOUND",
    `Activation capture ${identity.captureSha256} has no layer ${layer}`,
    false,
  );
  return spec;
}

/** Every row of one captured layer, in order, as the spool's contiguous chunks. */
async function streamActivationLayer(
  reader: SpoolReader,
  identity: ActivationSpoolIdentity,
  layer: number,
  sink: (values: Float32Array, startRow: number, rows: number) => void,
): Promise<void> {
  const spec = layerSpec(reader, identity, layer);
  let nextRow = 0;
  for await (const chunk of reader.readChunks(layer)) {
    if (chunk.startRow !== nextRow || chunk.width !== spec.width) {
      throw new FittingExecutionError(
        "FITTING_SPOOL_DISCONTIGUOUS",
        `Activation layer ${layer} is not a contiguous row matrix`,
        false,
      );
    }
    sink(chunk.values, chunk.startRow, chunk.rows);
    nextRow += chunk.rows;
  }
  if (nextRow !== spec.rows) {
    throw new FittingExecutionError(
      "FITTING_SPOOL_INCOMPLETE",
      `Activation layer ${layer} contains ${nextRow} of ${spec.rows} rows`,
      false,
    );
  }
}

function loadBindings(): Promise<FittingWasmBindings> {
  bindingsPromise ??= loadDrowseCore().catch((error) => {
    bindingsPromise = null;
    throw new FittingExecutionError(
      "WASM_FITTING_MODULE_UNAVAILABLE",
      `Unable to load the Drowse fitting module: ${message(error)}`,
      true,
    );
  });
  return bindingsPromise;
}

function isRequest(value: unknown): value is FittingWorkerRequest {
  if (!isRecord(value)) return false;
  if (value.protocolVersion !== FITTING_WORKER_PROTOCOL_VERSION || value.kind !== "run") {
    return false;
  }
  return typeof value.requestId === "string" && value.requestId.length > 0 &&
    isRecord(value.job) && typeof value.job.operation === "string" &&
    OPERATIONS.has(value.job.operation);
}

const OPERATIONS = new Set(["group_means", "geometry"]);

function jobUsesSpool(job: FittingWorkerJob): boolean {
  return job.operation === "geometry"
    ? job.sigma !== null
    : job.source.kind === "activation_spool";
}

function validateMatrix(values: Float64Array, rows: number, columns: number): void {
  if (!(values instanceof Float64Array)) {
    throw new FittingExecutionError(
      "FITTING_INVALID_MATRIX",
      "Fitting matrix values must be a Float64Array",
      false,
    );
  }
  const elements = checkedElements(rows, columns);
  if (values.length !== elements) {
    throw new FittingExecutionError(
      "FITTING_INVALID_MATRIX",
      `Fitting matrix has ${values.length} values, expected ${elements}`,
      false,
    );
  }
}

function checkedElements(rows: number, columns: number): number {
  if (!Number.isSafeInteger(rows) || rows <= 0 || !Number.isSafeInteger(columns) || columns <= 0) {
    throw new FittingExecutionError(
      "FITTING_INVALID_MATRIX",
      "Fitting matrix dimensions must be positive safe integers",
      false,
    );
  }
  const elements = rows * columns;
  if (!Number.isSafeInteger(elements) || elements > FITTING_WORKER_MAX_MATRIX_ELEMENTS) {
    throw new FittingExecutionError(
      "FITTING_MATRIX_TOO_LARGE",
      `Fitting matrix exceeds the ${FITTING_WORKER_MAX_MATRIX_ELEMENTS}-element safety ceiling`,
      false,
    );
  }
  return elements;
}

function progress(requestId: string, stage: "loading" | "reading" | "computing"): void {
  respond({
    protocolVersion: FITTING_WORKER_PROTOCOL_VERSION,
    requestId,
    kind: "progress",
    stage,
  });
}

function respond(response: FittingWorkerResponse): void {
  scope.postMessage(response, response.kind === "result" ? transferableBuffers(response.result) : []);
}

function transferableBuffers(value: unknown): Transferable[] {
  const buffers = new Set<ArrayBuffer>();
  collectBuffers(value, buffers);
  return [...buffers];
}

function collectBuffers(value: unknown, buffers: Set<ArrayBuffer>): void {
  if (ArrayBuffer.isView(value)) {
    if (value.buffer instanceof ArrayBuffer) buffers.add(value.buffer);
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) collectBuffers(item, buffers);
    return;
  }
  if (isRecord(value)) {
    for (const item of Object.values(value)) collectBuffers(item, buffers);
  }
}

class FittingExecutionError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly recoverable: boolean,
  ) {
    super(message);
  }
}

function fittingFailure(error: unknown): {
  code: string;
  message: string;
  recoverable: boolean;
} {
  if (error instanceof FittingExecutionError) {
    return { code: error.code, message: error.message, recoverable: error.recoverable };
  }
  if (error instanceof ActivationSpoolError) {
    return { code: `ACTIVATION_${error.code}`, message: error.message, recoverable: false };
  }
  // drowse-core's errors carry the class Python raises (`value`, `poisedness`, `whitener`, …).
  const kind = error instanceof Error ? (error as { kind?: unknown }).kind : undefined;
  if (typeof kind === "string" && /^[a-z_]+$/u.test(kind)) {
    return { code: `DROWSE_CORE_${kind.toUpperCase()}`, message: message(error), recoverable: false };
  }
  return {
    code: "FITTING_KERNEL_FAILED",
    message: message(error),
    recoverable: false,
  };
}

function message(error: unknown): string {
  if (error instanceof Error) return error.message;
  return typeof error === "string" ? error : "The browser fitting kernel failed";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
