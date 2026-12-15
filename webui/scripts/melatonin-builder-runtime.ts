// The worker side of the melatonin pack builders: the lock model loaded through `MelatoninRuntime`
// as the app loads it, its files read over HTTP Range from the builder's server
// (`serveBuilderModelFile` in melatonin-builder.mjs), which verified them against the lock.

import { HttpRangeWeightSource } from "@stdlogits/melatonin";
import { MelatoninRuntime } from "../src/hosted/runtime/melatonin/melatoninRuntime";

/** The model a builder runs (`prepareBuilderModel(...).model`). */
export interface BuilderModel {
  modelId: string;
  modelType: "chat" | "base";
  weightFormat: "safetensors-f16" | "mlc-q4f32_1";
  prefillChunkSize: number;
  hiddenSize: number;
  layerMap: number[];
}

/** Load `model` with a session of `contextTokens`, and check its shape against the lock: every
 *  layer captured, in order (`capturePreparedPositions` reads every layer). */
export async function loadBuilderRuntime(model: BuilderModel, contextTokens: number): Promise<MelatoninRuntime> {
  const runtime = await MelatoninRuntime.load(
    new HttpRangeWeightSource(new URL("/model", self.location.origin).href),
    {
      baseModel: model.modelType === "base",
      maxSequence: contextTokens,
      prefillChunkSize: model.prefillChunkSize,
    },
  );
  if (
    runtime.info.hidden_size !== model.hiddenSize || runtime.layerCount !== model.layerMap.length ||
    model.layerMap.some((layer, index) => layer !== index)
  ) {
    runtime.free();
    throw new Error(
      `${model.modelId} loaded with hidden size ${runtime.info.hidden_size} and ${runtime.layerCount} layers, ` +
      `not the lock's ${model.hiddenSize} and ${model.layerMap.length}`,
    );
  }
  return runtime;
}
