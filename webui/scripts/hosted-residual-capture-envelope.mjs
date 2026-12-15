// The residual capture's envelope (capture-hosted-residuals.mjs, capture schema 6): what the
// browser worker returned, checked against what the builder asked for.

import { createHash } from "node:crypto";

export const CAPTURE_SCHEMA_VERSION = 6;

export function validNamedRoleCheck(value) {
  return value && typeof value === "object" && value.row &&
    typeof value.row.system === "string" && Array.isArray(value.row.messages) &&
    value.row.messages.length > 0 && value.row.messages.every((message) =>
      message && ["system", "user", "assistant"].includes(message.role) &&
      typeof message.content === "string" &&
      (message.roleName === undefined || typeof message.roleName === "string")
    ) && Array.isArray(value.expectedInputIds) && value.expectedInputIds.length > 0 &&
    value.expectedInputIds.every((tokenId) => Number.isSafeInteger(tokenId) && tokenId >= 0) &&
    Number.isSafeInteger(value.expectedPosition) && value.expectedPosition >= 0 &&
    value.expectedPosition < value.expectedInputIds.length;
}

/** What the worker returned against what was asked: the residual body and its digest, the
 *  shape, the identity, the greedy run and the named-role render. */
export function captureEnvelopeFailures({
  result,
  residualBytes,
  lock,
  input,
  expectedModelIdentitySha256,
}) {
  const failures = [];
  if (residualBytes === undefined) failures.push("unsteered capture body is missing");
  else {
    const expectedBytes = input.positions.length * lock.layerMap.length * lock.hiddenSize * 4;
    if (residualBytes.length !== result.bytes || residualBytes.length !== expectedBytes) {
      failures.push(
        `unsteered byte count is ${residualBytes.length}, envelope declares ${String(result.bytes)} (expected ${expectedBytes})`,
      );
    }
    const digest = sha256(residualBytes);
    if (digest !== result.residualSha256) {
      failures.push(
        `unsteered SHA-256 is ${digest}, envelope declares ${String(result.residualSha256)}`,
      );
    }
  }
  if (result.layerCount !== lock.layerMap.length) {
    failures.push(
      `layer count is ${String(result.layerCount)}, expected ${lock.layerMap.length}`,
    );
  }
  if (result.hiddenSize !== lock.hiddenSize) {
    failures.push(`hidden size is ${String(result.hiddenSize)}, expected ${lock.hiddenSize}`);
  }
  if (result.positionCount !== input.positions.length) {
    failures.push(
      `position count is ${String(result.positionCount)}, expected ${input.positions.length}`,
    );
  }
  if (result.modelIdentitySha256 !== expectedModelIdentitySha256) {
    failures.push(
      `model identity is ${String(result.modelIdentitySha256)}, expected ${expectedModelIdentitySha256}`,
    );
  }
  if (result.greedyPrompt !== input.greedyPrompt) {
    failures.push("greedy prompt differs from the requested prompt");
  }
  if (!validTokenIds(result.greedyInputIds, false)) {
    failures.push("greedy input token IDs are invalid or empty");
  }
  if (!validTokenIds(result.greedyTokenIds, true)) {
    failures.push("greedy output token IDs are invalid");
  } else if (result.greedyTokenIds.length > input.greedyMaxTokens) {
    failures.push(
      `greedy output has ${result.greedyTokenIds.length} tokens, maximum is ${input.greedyMaxTokens}`,
    );
  }
  if (input.namedRoleCheck !== undefined) {
    if (!sameNumbers(
      result.namedRolePrepared?.inputIds,
      input.namedRoleCheck.expectedInputIds,
    )) {
      failures.push(
        `named-role token IDs differ (observed ${summarizeTokenIds(result.namedRolePrepared?.inputIds)}, expected ${summarizeTokenIds(input.namedRoleCheck.expectedInputIds)})`,
      );
    }
    if (result.namedRolePrepared?.position !== input.namedRoleCheck.expectedPosition) {
      failures.push(
        `named-role position is ${String(result.namedRolePrepared?.position)}, expected ${input.namedRoleCheck.expectedPosition}`,
      );
    }
  }
  return failures;
}

function summarizeTokenIds(value) {
  if (!Array.isArray(value)) return String(value);
  const shown = value.slice(0, 32).join(",");
  return value.length > 32 ? `[${shown},…] (${value.length} total)` : `[${shown}]`;
}

function sameNumbers(actual, expected) {
  return Array.isArray(actual) && actual.length === expected.length &&
    actual.every((value, index) => value === expected[index]);
}

function validTokenIds(value, allowEmpty) {
  return Array.isArray(value) && (allowEmpty || value.length > 0) &&
    value.every((tokenId) => Number.isSafeInteger(tokenId) && tokenId >= 0);
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}
