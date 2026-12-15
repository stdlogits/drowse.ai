import { expect, test } from "@playwright/test";
import { resolve } from "node:path";

const devUrl = "http://127.0.0.1:4176";
const fittingClientUrl = `/@fs/${resolve("src/hosted/fitting/fittingWorkerClient.ts")}`;
const activationSpoolUrl = `/@fs/${resolve("src/hosted/fitting/activationSpool.ts")}`;

test("runs the pinned Rust kernel in a stateless browser worker", async ({ page }) => {
  await page.goto(devUrl);
  const result = await page.evaluate(async (clientUrl) => {
    const { BrowserFittingWorkerClient } = await import(clientUrl);
    const stages: string[] = [];
    const client = new BrowserFittingWorkerClient();
    const output = await client.run({
      operation: "center",
      source: {
        kind: "inline",
        values: new Float64Array([1, 2, 3, 4]),
        rows: 2,
        columns: 2,
      },
    }, { onProgress: (stage: string) => stages.push(stage) });
    if (output.operation !== "center") throw new Error("unexpected fitting result");
    return {
      stages,
      rows: output.rows,
      columns: output.columns,
      mean: [...output.mean],
      centered: [...output.centered],
    };
  }, fittingClientUrl);

  expect(result).toEqual({
    stages: ["loading", "computing"],
    rows: 2,
    columns: 2,
    mean: [2, 3],
    centered: [-1, -1, 1, 1],
  });
});

test("reads a committed activation layer inside the fitting worker", async ({ page }) => {
  await page.goto(devUrl);
  const result = await page.evaluate(async ({ spoolUrl, clientUrl }) => {
    const [{ BrowserActivationSpool }, { BrowserFittingWorkerClient }] = await Promise.all([
      import(spoolUrl),
      import(clientUrl),
    ]);
    const spool = new BrowserActivationSpool();
    await spool.clear();
    const identity = {
      runtimeIdentitySha256: "1".repeat(64),
      contextBindingSha256: "2".repeat(64),
      captureSha256: "3".repeat(64),
    };
    const writer = await spool.begin({
      ...identity,
      layers: [{ layer: 0, rows: 4, width: 2, expectedBytes: 32 }],
    });
    await writer.appendRows(0, 0, new Float32Array([1, 2, 2, 4, 3, 6, 4, 8]));
    await writer.checkpoint(0);
    await writer.sealLayer(0);
    await writer.commit();

    const stages: string[] = [];
    try {
      const output = await new BrowserFittingWorkerClient().run({
        operation: "pca",
        source: { kind: "activation_spool", identity, layer: 0 },
        maxComponents: 2,
        varianceThreshold: 0.99,
      }, { onProgress: (stage: string) => stages.push(stage) });
      if (output.operation !== "pca") throw new Error("unexpected fitting result");
      return {
        stages,
        rows: output.rows,
        columns: output.columns,
        components: output.components,
        mean: [...output.mean],
        scoreCount: output.scores.length,
      };
    } finally {
      await spool.clear();
    }
  }, { spoolUrl: activationSpoolUrl, clientUrl: fittingClientUrl });

  expect(result).toEqual({
    stages: ["loading", "reading", "computing"],
    rows: 4,
    columns: 2,
    components: 1,
    mean: [2.5, 5],
    scoreCount: 4,
  });
});

test("pools contiguous activation rows into exact node centroids", async ({ page }) => {
  await page.goto(devUrl);
  const result = await page.evaluate(async ({ spoolUrl, clientUrl }) => {
    const [{ BrowserActivationSpool }, { BrowserFittingWorkerClient }] = await Promise.all([
      import(spoolUrl),
      import(clientUrl),
    ]);
    const spool = new BrowserActivationSpool();
    await spool.clear();
    const identity = {
      runtimeIdentitySha256: "4".repeat(64),
      contextBindingSha256: "5".repeat(64),
      captureSha256: "6".repeat(64),
    };
    const writer = await spool.begin({
      ...identity,
      layers: [{ layer: 2, rows: 5, width: 2, expectedBytes: 40 }],
    });
    await writer.appendRows(2, 0, new Float32Array([
      1, 10,
      3, 14,
      6, 20,
      9, 23,
      12, 26,
    ]));
    await writer.checkpoint(2);
    await writer.sealLayer(2);
    await writer.commit();
    try {
      const output = await new BrowserFittingWorkerClient().run({
        operation: "group_means",
        source: { kind: "activation_spool", identity, layer: 2 },
        offsets: new Uint32Array([0, 2, 5]),
      });
      if (output.operation !== "group_means") throw new Error("unexpected fitting result");
      return { rows: output.rows, columns: output.columns, values: [...output.values] };
    } finally {
      await spool.clear();
    }
  }, { spoolUrl: activationSpoolUrl, clientUrl: fittingClientUrl });

  expect(result).toEqual({ rows: 2, columns: 2, values: [2, 12, 9, 23] });
});

test("fits a curved geometry with its σ-field streamed from a committed capture", async ({ page }) => {
  await page.goto(devUrl);
  const result = await page.evaluate(async ({ spoolUrl, clientUrl }) => {
    const [{ BrowserActivationSpool }, { BrowserFittingWorkerClient }] = await Promise.all([
      import(spoolUrl),
      import(clientUrl),
    ]);
    const spool = new BrowserActivationSpool();
    await spool.clear();
    const identity = {
      runtimeIdentitySha256: "7".repeat(64),
      contextBindingSha256: "8".repeat(64),
      captureSha256: "9".repeat(64),
    };
    // Eight nodes on an arc, three jittered rows each.
    const nodes = 8;
    const perNode = 3;
    const width = 4;
    const centroids = Array.from({ length: nodes }, (_, node) => {
      const angle = (Math.PI * node) / (nodes - 1);
      return [3 * Math.cos(angle), 3 * Math.sin(angle), 0.2 * Math.cos(2 * angle), 0];
    });
    const rows = new Float32Array(centroids.flatMap((centroid, node) =>
      Array.from({ length: perNode }, (_, row) =>
        centroid.map((value, column) => value + 0.05 * Math.sin(1 + node * 3 + row * 7 + column * 11))).flat()));
    const writer = await spool.begin({
      ...identity,
      layers: [{ layer: 3, rows: nodes * perNode, width, expectedBytes: rows.byteLength }],
    });
    await writer.appendRows(3, 0, rows);
    await writer.checkpoint(3);
    await writer.sealLayer(3);
    await writer.commit();
    const stages: string[] = [];
    try {
      const output = await new BrowserFittingWorkerClient().run({
        operation: "geometry",
        request: {
          name: "arc",
          mode: "spectral",
          node_labels: centroids.map((_, node) => `n${node}`),
          max_dim: 1,
          max_subspace_dim: 2,
          smoothing: "auto",
        },
        nodeCount: nodes,
        layers: [{
          layer: 3,
          whitener: {
            columns: width, rank: 0, ridge: 1, mean: new Float64Array(width),
            basis: new Float64Array(), eigenvalues: new Float64Array(), inverseScales: new Float64Array(),
          },
          centroids: Float64Array.from(centroids.flat()),
        }],
        sigma: {
          identity,
          offsets: Uint32Array.from({ length: nodes + 1 }, (_, node) => node * perNode),
        },
      }, { onProgress: (stage: string) => stages.push(stage) });
      if (output.operation !== "geometry") throw new Error("unexpected fitting result");
      const [layer] = output.layers;
      return {
        stages,
        name: output.name,
        mode: output.provenance.effective_fit_mode,
        layer: layer.layer,
        rank: layer.rank,
        nodeParams: layer.node_params?.length,
        sigmaWeights: layer.sigma_rbf_weights?.length,
        origin: layer.origin?.length,
        share: layer.share,
        smoothed: Object.keys(output.provenance.rbf_smoothing),
        sigma: output.provenance.sigma_field["3"],
      };
    } finally {
      await spool.clear();
    }
  }, { spoolUrl: activationSpoolUrl, clientUrl: fittingClientUrl });

  expect(result.stages).toEqual(["loading", "reading", "computing"]);
  expect(result).toMatchObject({
    name: "arc",
    mode: "spectral",
    layer: 3,
    rank: 2,
    nodeParams: 8,
    sigmaWeights: 8,
    origin: 1,
    smoothed: ["3"],
  });
  expect(result.share).toBeGreaterThan(0);
  expect(result.sigma.sigma_min).toBeGreaterThan(0);
  expect(result.sigma.sigma_max).toBeGreaterThanOrEqual(result.sigma.sigma_min);
});

test("serializes an auto fit's unviable topology candidates", async ({ page }) => {
  await page.goto(devUrl);
  const result = await page.evaluate(async (clientUrl) => {
    const { BrowserFittingWorkerClient } = await import(clientUrl);
    const output = await new BrowserFittingWorkerClient().run({
      operation: "geometry",
      request: { name: "trio", mode: "auto", node_labels: ["a", "b", "c"], max_dim: 2, score_dim: 2 },
      nodeCount: 3,
      layers: [{
        layer: 0,
        whitener: {
          columns: 2, rank: 0, ridge: 1, mean: new Float64Array(2),
          basis: new Float64Array(), eigenvalues: new Float64Array(), inverseScales: new Float64Array(),
        },
        centroids: new Float64Array([-1, 0, 0, 1, 1, 0]),
      }],
      sigma: null,
    });
    if (output.operation !== "geometry") throw new Error("unexpected fitting result");
    return {
      winner: output.provenance.topology_winner,
      mode: output.provenance.effective_fit_mode,
      candidates: output.provenance.topology_candidates,
    };
  }, fittingClientUrl);

  expect(result.winner).toBe("flat-pca");
  expect(result.mode).toBe("pca");
  expect(result.candidates[1]).toEqual({
    name: "spectral",
    fit_mode: "spectral",
    intrinsic_dimensions: 1,
    score: null,
    viable: false,
    reason: "spectral embedding needs >= 4 centroids to form a k-NN graph, got 3",
  });
});

test("reports drowse-core's error class and rejects mis-shaped geometry", async ({ page }) => {
  await page.goto(devUrl);
  const failures = await page.evaluate(async (clientUrl) => {
    const { BrowserFittingWorkerClient } = await import(clientUrl);
    const client = new BrowserFittingWorkerClient();
    const whitener = {
      columns: 2, rank: 0, ridge: 1, mean: new Float64Array([1, 1]),
      basis: new Float64Array(), eigenvalues: new Float64Array(), inverseScales: new Float64Array(),
    };
    const failure = async (centroids: Float64Array) => {
      try {
        await client.run({
          operation: "geometry",
          request: { name: "pole", mode: "pca", node_labels: ["pole"], max_dim: 1 },
          nodeCount: 1,
          layers: [{ layer: 0, whitener, centroids }],
          sigma: null,
        });
        return null;
      } catch (error) {
        return {
          code: (error as { code?: string }).code,
          message: error instanceof Error ? error.message : String(error),
        };
      }
    };
    // A one-node concept at the neutral mean has no direction to fold.
    return [await failure(new Float64Array([1, 1])), await failure(new Float64Array([1, 1, 1]))];
  }, fittingClientUrl);

  expect(failures[0]?.code).toBe("DROWSE_CORE_VALUE");
  expect(failures[0]?.message).toContain("only zero vectors");
  expect(failures[1]?.code).toBe("FITTING_INVALID_REQUEST");
  expect(failures[1]?.message).toContain("do not match 1 × 2");
});

test("rejects malformed fitting matrices without crashing the page", async ({ page }) => {
  await page.goto(devUrl);
  const failure = await page.evaluate(async (clientUrl) => {
    const { BrowserFittingWorkerClient } = await import(clientUrl);
    try {
      await new BrowserFittingWorkerClient().run({
        operation: "center",
        source: {
          kind: "inline",
          values: new Float64Array([1, 2, 3]),
          rows: 2,
          columns: 2,
        },
      });
      return null;
    } catch (error) {
      return {
        code: (error as { code?: string }).code,
        message: error instanceof Error ? error.message : String(error),
      };
    }
  }, fittingClientUrl);

  expect(failure?.code).toBe("FITTING_INVALID_MATRIX");
  expect(failure?.message).toContain("expected 4");
});

// The specs above import the worker from Vite's dev server, which once hid a hosted build that
// dropped the fitting worker while its runtime worker still named it (a 404 in production). This
// one runs the built output on the preview server: the worker the built runtime worker names must
// start, load drowse-core's built wasm (served as application/wasm), and fit.
test("the built runtime worker names a fitting worker that starts and fits", async ({ page }) => {
  await page.goto("/");
  const result = await page.evaluate(async () => {
    const { assets } = await (await fetch("/runtime-assets.json")).json() as { assets: string[] };
    const runtimeWorker = assets.find((path) => /^\/assets\/browser\.worker-[\w-]+\.js$/u.test(path));
    if (!runtimeWorker) throw new Error("the offline closure lists no runtime worker");
    const source = await (await fetch(runtimeWorker)).text();
    const named = [...new Set(source.match(/fitting\.worker-[\w-]+\.js/gu) ?? [])];
    if (named.length !== 1) throw new Error(`the runtime worker names ${named.length} fitting workers`);
    const url = `/assets/${named[0]}`;
    const worker = new Worker(url, { type: "module" });
    const stages: string[] = [];
    try {
      const response = await new Promise<Record<string, unknown>>((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("the built fitting worker did not answer")), 30_000);
        worker.onerror = (event) => {
          clearTimeout(timer);
          reject(new Error(event.message || "the built fitting worker failed to start"));
        };
        worker.onmessage = ({ data }) => {
          if (data.kind === "progress") {
            stages.push(data.stage);
            return;
          }
          clearTimeout(timer);
          resolve(data);
        };
        worker.postMessage({
          protocolVersion: 1,
          requestId: "built-fitting-worker",
          kind: "run",
          job: {
            operation: "geometry",
            request: { name: "trio", mode: "pca", node_labels: ["a", "b", "c"], max_dim: 1 },
            nodeCount: 3,
            layers: [{
              layer: 0,
              whitener: {
                columns: 2, rank: 0, ridge: 1, mean: new Float64Array(2),
                basis: new Float64Array(), eigenvalues: new Float64Array(), inverseScales: new Float64Array(),
              },
              centroids: new Float64Array([-1, 0, 0, 0.1, 1, 0]),
            }],
            sigma: null,
          },
        });
      });
      const output = response.result as { operation?: string; layers?: { rank: number }[] } | undefined;
      return {
        url,
        stages,
        kind: response.kind,
        error: response.error ?? null,
        operation: output?.operation,
        rank: output?.layers?.[0]?.rank,
      };
    } finally {
      worker.terminate();
    }
  });

  expect(result.url).toMatch(/^\/assets\/fitting\.worker-[\w-]+\.js$/u);
  expect(result.error).toBeNull();
  expect(result).toMatchObject({ kind: "result", operation: "geometry", rank: 1 });
  expect(result.stages).toEqual(["loading", "computing"]);
});
