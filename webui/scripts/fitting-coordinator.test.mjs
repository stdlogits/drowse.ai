// The browser's share of a fit: capture into the spool, pool each node's centroid, and hand
// drowse-core's geometry stage one job, keeping the capture exactly as long as the σ-field needs it.
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const server = await createServer({
  root,
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true, watch: null },
});

const tests = [];
const test = (name, run) => tests.push({ name, run });

const ROWS = [
  [0, new Float32Array([1, 10, 3, 14, 8, 20, 12, 24])],
  [1, new Float32Array([2, 4, 4, 8, 10, 20, 14, 28])],
];

try {
  const { BrowserFittingCoordinator } = await server.ssrLoadModule(
    "/src/hosted/fitting/coordinator.ts",
  );

  test("captures, commits, pools, and removes activation rows in order", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator);
    const events = [];
    const result = await harness.coordinator.captureNodeCentroids(
      plan(),
      captureSource(ROWS),
      { onProgress: (event) => events.push(event) },
    );
    assert.deepEqual([...result.layers.get(0).values], [2, 12, 10, 22]);
    assert.deepEqual([...result.layers.get(1).values], [3, 6, 12, 24]);
    assert.equal(result.captureRetained, false);
    assert.deepEqual(harness.lifecycle, [
      "begin", "append:0:0", "append:1:0", "checkpoint:0", "seal:0",
      "checkpoint:1", "seal:1", "commit", "run:0", "run:1", "remove",
    ]);
    assert.equal(events.some((event) => event.stage === "capturing"), true);
    assert.equal(events.filter((event) => event.stage === "pooling").at(-1).completed, 2);
  });

  test("hands the core one geometry job and keeps the capture for the σ-field", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator);
    const events = [];
    const whitener = identityWhitener(2, 0.5);
    const request = geometryRequest();
    const result = await harness.coordinator.fitGeometry(
      { ...geometryPlan(), whiteners: new Map([[0, whitener], [1, identityWhitener(2)]]), request },
      captureSource(ROWS),
      { onProgress: (event) => events.push(event) },
    );
    assert.deepEqual(harness.lifecycle.slice(-4), ["run:0", "run:1", "geometry", "remove"]);
    const [{ job, views }] = harness.geometryRuns;
    assert.deepEqual(job.request, request);
    assert.notEqual(job.request, request);
    assert.equal(job.nodeCount, 2);
    assert.deepEqual(job.layers.map((entry) => entry.layer), [0, 1]);
    assert.deepEqual([...job.layers[0].centroids], [2, 12, 10, 22]);
    assert.deepEqual([...job.layers[0].whitener.mean], [0.5, 0]);
    assert.notEqual(job.layers[0].whitener.mean, whitener.mean);
    assert.deepEqual(job.sigma.identity, identity());
    assert.deepEqual([...job.sigma.offsets], [0, 2, 4]);
    assert.ok(views.includes(job.layers[0].centroids));
    assert.ok(views.includes(job.layers[0].whitener.mean));
    assert.ok(views.includes(job.sigma.offsets));
    assert.equal(views.includes(whitener.mean), false);
    assert.equal(result.captureRetained, false);
    assert.equal(result.geometry.name, "ring");
    assert.deepEqual(result.identity, identity());
    assert.deepEqual(events.filter((event) => event.stage === "fitting").map((event) => event.completed), [0, 1]);
  });

  test("a fit without a σ-field releases the capture before the geometry job", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator);
    await harness.coordinator.fitGeometry(
      { ...geometryPlan(), fitSigma: false },
      captureSource(ROWS),
    );
    assert.deepEqual(harness.lifecycle.slice(-4), ["run:0", "run:1", "remove", "geometry"]);
    assert.equal(harness.geometryRuns[0].job.sigma, null);
  });

  test("an explicitly retained capture outlives the fit", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator);
    const result = await harness.coordinator.fitGeometry(
      { ...geometryPlan(), retainCapture: true },
      captureSource(ROWS),
    );
    assert.equal(result.captureRetained, true);
    assert.equal(harness.lifecycle.includes("remove"), false);
  });

  test("maps each layer's centroids into the fit's feature space and checks the map", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator);
    const seen = [];
    await harness.coordinator.fitGeometry({
      ...geometryPlan(),
      fitSigma: false,
      transformCentroids(layer, centroids) {
        seen.push(layer);
        return { ...centroids, values: centroids.values.map((value) => value / 2) };
      },
    }, captureSource(ROWS));
    assert.deepEqual(seen, [0, 1]);
    assert.deepEqual([...harness.geometryRuns[0].job.layers[1].centroids], [1.5, 3, 6, 12]);

    const invalid = coordinatorHarness(BrowserFittingCoordinator);
    await assert.rejects(invalid.coordinator.fitGeometry({
      ...geometryPlan(),
      transformCentroids: (_layer, centroids) => ({ ...centroids, values: centroids.values.slice(1) }),
    }, captureSource(ROWS)), /centroid transform returned invalid layer 0/);
    assert.equal(invalid.lifecycle.at(-1), "remove");
    assert.equal(invalid.geometryRuns.length, 0);
  });

  test("rolls back incomplete or cancelled captures before fitting", async () => {
    const incomplete = coordinatorHarness(BrowserFittingCoordinator);
    await assert.rejects(
      incomplete.coordinator.captureNodeCentroids(plan(), captureSource([
        [0, new Float32Array([1, 2])],
      ])),
      /wrote 1 of 4 rows/,
    );
    assert.equal(incomplete.lifecycle.at(-1), "rollback");
    assert.equal(incomplete.lifecycle.some((entry) => entry.startsWith("run:")), false);

    const cancelled = coordinatorHarness(BrowserFittingCoordinator);
    const controller = new AbortController();
    await assert.rejects(
      cancelled.coordinator.captureNodeCentroids(plan(), {
        async capture(sink) {
          await sink.appendRows(0, 0, new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]));
          controller.abort();
        },
      }, { signal: controller.signal }),
      (error) => error.name === "AbortError",
    );
    assert.equal(cancelled.lifecycle.at(-1), "rollback");
  });

  test("removes committed captures when pooling fails and retains only by request", async () => {
    const failed = coordinatorHarness(BrowserFittingCoordinator, { failLayer: 1 });
    await assert.rejects(
      failed.coordinator.captureNodeCentroids(plan(), captureSource(ROWS)),
      /pool failed/,
    );
    assert.deepEqual(failed.lifecycle.slice(-2), ["run:1", "remove"]);

    const retained = coordinatorHarness(BrowserFittingCoordinator);
    const result = await retained.coordinator.captureNodeCentroids(
      { ...plan(), retainCapture: true },
      captureSource(ROWS),
    );
    assert.equal(result.captureRetained, true);
    assert.equal(retained.lifecycle.includes("remove"), false);
  });

  test("a failed geometry job removes the transient capture once", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator, { failGeometry: true });
    await assert.rejects(
      harness.coordinator.fitGeometry(geometryPlan(), captureSource(ROWS)),
      /geometry failed/,
    );
    assert.equal(harness.lifecycle.at(-1), "remove");
    assert.equal(harness.lifecycle.filter((event) => event === "remove").length, 1);

    const retained = coordinatorHarness(BrowserFittingCoordinator, { failGeometry: true });
    await assert.rejects(
      retained.coordinator.fitGeometry({ ...geometryPlan(), retainCapture: true }, captureSource(ROWS)),
      /geometry failed/,
    );
    assert.equal(retained.lifecycle.includes("remove"), false);
  });

  test("cancellation during the geometry job removes the transient capture", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator);
    const controller = new AbortController();
    await assert.rejects(harness.coordinator.fitGeometry(geometryPlan(), captureSource(ROWS), {
      signal: controller.signal,
      onProgress(event) {
        if (event.stage === "fitting" && event.completed === 1) controller.abort();
      },
    }), { name: "AbortError" });
    assert.equal(harness.lifecycle.at(-1), "remove");
  });

  test("rejects a geometry result that is not this request's", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator, { geometryName: "other" });
    await assert.rejects(
      harness.coordinator.fitGeometry(geometryPlan(), captureSource(ROWS)),
      /invalid geometry result/,
    );
    assert.equal(harness.lifecycle.at(-1), "remove");
  });

  test("rejects invalid plans before opening storage", async () => {
    const harness = coordinatorHarness(BrowserFittingCoordinator);
    await assert.rejects(
      harness.coordinator.captureNodeCentroids(
        { ...plan(), groupOffsets: new Uint32Array([0, 3]) },
        captureSource([]),
      ),
      /row count does not match/,
    );
    await assert.rejects(
      harness.coordinator.fitGeometry(
        { ...geometryPlan(), whiteners: new Map([[0, identityWhitener(2)]]) },
        captureSource([]),
      ),
      /missing a whitener for layer 1/,
    );
    await assert.rejects(
      harness.coordinator.fitGeometry(
        { ...geometryPlan(), whiteners: new Map([[0, identityWhitener(3)], [1, identityWhitener(2)]]) },
        captureSource([]),
      ),
      /whitener for layer 0 is invalid/,
    );
    await assert.rejects(
      harness.coordinator.fitGeometry(
        { ...geometryPlan(), request: { ...geometryRequest(), node_labels: ["a"] } },
        captureSource([]),
      ),
      /one node label per capture group/,
    );
    assert.deepEqual(harness.lifecycle, []);
  });

  let passed = 0;
  for (const { name, run } of tests) {
    await run();
    passed += 1;
    process.stdout.write(`ok ${passed} - ${name}\n`);
  }
  process.stdout.write(`1..${passed}\n`);
} finally {
  await server.close();
}

function identity() {
  return {
    runtimeIdentitySha256: "1".repeat(64),
    contextBindingSha256: "2".repeat(64),
    captureSha256: "3".repeat(64),
  };
}

function plan() {
  return {
    descriptor: {
      ...identity(),
      layers: [
        { layer: 0, rows: 4, width: 2, expectedBytes: 32 },
        { layer: 1, rows: 4, width: 2, expectedBytes: 32 },
      ],
    },
    groupOffsets: new Uint32Array([0, 2, 4]),
  };
}

function geometryRequest() {
  return { name: "ring", mode: "pca", node_labels: ["a", "b"], max_dim: 1 };
}

function geometryPlan() {
  return {
    ...plan(),
    request: geometryRequest(),
    whiteners: new Map([[0, identityWhitener(2)], [1, identityWhitener(2)]]),
    fitSigma: true,
  };
}

function captureSource(rows) {
  return {
    async capture(sink, _signal, onProgress) {
      let complete = 0;
      const total = rows.reduce((sum, [, values]) => sum + values.length / 2, 0);
      for (const [layer, values] of rows) {
        await sink.appendRows(layer, 0, values);
        complete += values.length / 2;
        onProgress(complete, total);
      }
    },
  };
}

function identityWhitener(columns, firstMean = 0) {
  const mean = new Float64Array(columns);
  mean[0] = firstMean;
  return {
    columns,
    rank: 0,
    ridge: 1,
    mean,
    basis: new Float64Array(),
    eigenvalues: new Float64Array(),
    inverseScales: new Float64Array(),
  };
}

function coordinatorHarness(BrowserFittingCoordinator, options = {}) {
  const lifecycle = [];
  const geometryRuns = [];
  const matrices = new Map();
  const widths = new Map();
  const spool = {
    async begin(descriptor) {
      lifecycle.push("begin");
      const progress = descriptor.layers.map((layer) => ({
        ...layer,
        writtenRows: 0,
        writtenBytes: 0,
        checkpointRows: 0,
        checkpointBytes: 0,
        sealed: false,
      }));
      for (const layer of descriptor.layers) {
        matrices.set(layer.layer, []);
        widths.set(layer.layer, layer.width);
      }
      return {
        get progress() { return progress.map((entry) => ({ ...entry })); },
        async appendRows(layer, startRow, values) {
          lifecycle.push(`append:${layer}:${startRow}`);
          const entry = progress.find((item) => item.layer === layer);
          matrices.get(layer).push(...values);
          entry.writtenRows += values.length / entry.width;
          entry.writtenBytes += values.byteLength;
        },
        async checkpoint(layer) {
          lifecycle.push(`checkpoint:${layer}`);
          const entry = progress.find((item) => item.layer === layer);
          entry.checkpointRows = entry.writtenRows;
          entry.checkpointBytes = entry.writtenBytes;
        },
        async sealLayer(layer) {
          lifecycle.push(`seal:${layer}`);
          progress.find((item) => item.layer === layer).sealed = true;
        },
        async commit() { lifecycle.push("commit"); },
        async rollback() { lifecycle.push("rollback"); },
      };
    },
    async removeCommitted() { lifecycle.push("remove"); return true; },
  };
  const worker = {
    async run(job, runOptions) {
      if (job.operation === "geometry") {
        lifecycle.push("geometry");
        geometryRuns.push({ job, views: [...(runOptions?.transferOwnership ?? [])] });
        runOptions?.onProgress?.("computing");
        if (options.failGeometry) throw new Error("geometry failed");
        return {
          operation: "geometry",
          name: options.geometryName ?? job.request.name,
          featureSpace: "raw",
          nodeLabels: [...job.request.node_labels],
          domain: { type: "custom", embed_dim: 1, bounds: null },
          coordDim: 1,
          nodeCoords: new Float32Array(job.nodeCount),
          layers: [],
          provenance: { effective_fit_mode: "pca" },
        };
      }
      lifecycle.push(`run:${job.source.layer}`);
      runOptions?.onProgress?.("reading");
      if (options.failLayer === job.source.layer) throw new Error("pool failed");
      const values = matrices.get(job.source.layer);
      const width = widths.get(job.source.layer);
      const pooled = [];
      for (let group = 0; group < job.offsets.length - 1; group += 1) {
        const start = job.offsets[group];
        const end = job.offsets[group + 1];
        for (let column = 0; column < width; column += 1) {
          let sum = 0;
          for (let row = start; row < end; row += 1) sum += values[row * width + column];
          pooled.push(sum / (end - start));
        }
      }
      return {
        operation: "group_means",
        rows: job.offsets.length - 1,
        columns: width,
        values: new Float64Array(pooled),
      };
    },
  };
  return {
    coordinator: new BrowserFittingCoordinator(spool, worker),
    worker,
    lifecycle,
    geometryRuns,
  };
}
