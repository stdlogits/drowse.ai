// What a runtime-lock model runs with: its thinking-token profile, weight format and prefill
// chunk. The release tools and builders read these from the lock, never from an artifact.

export function thinkingProfile(value) {
  if (value === null) return null;
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error("thinkingProfile must be null or an object");
  }
  const keys = Object.keys(value).sort();
  const expected = ["end", "endTokenIds", "start", "startTokenIds", "startsInThinking"];
  if (keys.join("\0") !== expected.join("\0")) {
    throw new Error("thinkingProfile has unexpected fields");
  }
  const start = delimiter(value.start, "thinkingProfile.start");
  const end = delimiter(value.end, "thinkingProfile.end");
  if (start === end) throw new Error("thinkingProfile delimiters must differ");
  if (typeof value.startsInThinking !== "boolean") {
    throw new Error("thinkingProfile.startsInThinking must be a boolean");
  }
  const startTokenIds = tokenIds(value.startTokenIds, "thinkingProfile.startTokenIds");
  const endTokenIds = tokenIds(value.endTokenIds, "thinkingProfile.endTokenIds");
  if (
    startTokenIds.length === endTokenIds.length &&
    startTokenIds.every((tokenId, index) => tokenId === endTokenIds[index])
  ) {
    throw new Error("thinkingProfile token sequences must differ");
  }
  return {
    start,
    end,
    startsInThinking: value.startsInThinking,
    startTokenIds,
    endTokenIds,
  };
}

export function sameThinkingProfile(left, right) {
  return JSON.stringify(thinkingProfile(left)) === JSON.stringify(thinkingProfile(right));
}

/** The execution profile of a lock model (lock schema 3). */
export function lockedModelExecutionProfiles(lock) {
  const weightFormat = lock?.weightFormat;
  if (weightFormat !== "safetensors-f16" && weightFormat !== "mlc-q4f32_1") {
    throw new Error("hosted weight format is not allow-listed");
  }
  const prefillChunkSize = lock?.prefillChunkSize;
  if (
    !Number.isSafeInteger(prefillChunkSize) || prefillChunkSize < 1 ||
    prefillChunkSize > Math.min(...(lock?.contextProfiles ?? [0]))
  ) {
    throw new Error("hosted model prefill chunk does not fit the runtime lock's contexts");
  }
  return {
    thinkingProfile: thinkingProfile(lock?.thinkingProfile),
    weightFormat,
    // melatonin reads f16 weights through f32 kernels, so no variant needs shader-f16.
    requiredFeatures: [],
    prefillChunkSize,
  };
}

function delimiter(value, label) {
  if (typeof value !== "string" || value.length === 0 || value.length > 256 || value.includes("\0")) {
    throw new Error(`${label} must be 1-256 characters without NULs`);
  }
  return value;
}

function tokenIds(value, label) {
  if (
    !Array.isArray(value) || value.length === 0 || value.length > 32 ||
    value.some((tokenId) => !Number.isSafeInteger(tokenId) || tokenId < 0)
  ) {
    throw new Error(`${label} must contain 1-32 non-negative token IDs`);
  }
  return [...value];
}
