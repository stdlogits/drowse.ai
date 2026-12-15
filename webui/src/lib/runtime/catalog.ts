import type {
  CatalogDocument,
  CatalogFile,
  CatalogInstrumentPack,
  CatalogModel,
  EngineIdentity,
  ModelContextProfile,
  ModelIdentity,
  ModelLicense,
  ModelThinkingProfile,
  RuntimeIdentity,
  ModelVariant,
  WeightFormat,
} from "@stdlogits/drowse/webui/lib/runtime/contracts";
import { modelFileProblems } from "@stdlogits/drowse/webui/lib/runtime/modelFiles";
import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";

const SHA256 = /^[a-f0-9]{64}$/;
const MAX_CATALOG_ID_LENGTH = 200;
const COMMIT = /^[a-f0-9]{40}$/;
const MAX_NOTICE_LENGTH = 500;
const WEIGHT_FORMATS: readonly WeightFormat[] = ["safetensors-f16", "mlc-q4f32_1"];
const WIRE_FORMAT = "melatonin-hook-program-v1";
const MODEL_FILE_ROLES: readonly CatalogFile["role"][] = [
  "configuration",
  "weight_manifest",
  "weight",
  "tokenizer",
  "tokenizer_config",
  "chat_template",
  "generation_config",
];
/** The files `weightsSha256` covers. */
const WEIGHT_ROLES: ReadonlySet<CatalogFile["role"]> = new Set([
  "configuration",
  "weight_manifest",
  "weight",
]);
export const CATALOG_WEBGPU_LIMIT_NAMES = [
  "maxBufferSize",
  "maxStorageBufferBindingSize",
  "maxComputeWorkgroupStorageSize",
  "maxComputeWorkgroupSizeX",
  "maxComputeWorkgroupSizeY",
  "maxComputeWorkgroupSizeZ",
  "maxComputeWorkgroupsPerDimension",
  "maxComputeInvocationsPerWorkgroup",
  "maxStorageBuffersPerShaderStage",
  "maxBindingsPerBindGroup",
] as const;
const CATALOG_WEBGPU_LIMIT_SET = new Set<string>(CATALOG_WEBGPU_LIMIT_NAMES);

/** A runtime-lock model as the catalog is checked against it: its published identity and what
 *  the lock records beside it. Pending models (no converted revision yet) are not offered, so
 *  they are not here. */
export interface CatalogRuntimeLockModel {
  modelType: "chat" | "base";
  model: ModelIdentity;
  thinkingProfile: ModelThinkingProfile | null;
  convertedRepository: string;
  convertedRevision: string;
  contextProfiles: readonly number[];
  /** The most rows one melatonin forward carries. */
  prefillChunkSize: number;
}

/** What a catalog is checked against: the engine this deploy ships and its published models. */
export interface CatalogRuntimeLock {
  engine: EngineIdentity;
  models: readonly CatalogRuntimeLockModel[];
}

/** The runtime lock's prefill chunk for a catalog variant (the load request's
 *  `prefillChunkSize`), or null when no locked model carries its identity. */
export function lockedPrefillChunkSize(
  lock: CatalogRuntimeLock,
  variant: Pick<ModelVariant, "modelIdentitySha256">,
): number | null {
  return lock.models.find((candidate) =>
    modelIdentitySha256(candidate.model) === variant.modelIdentitySha256
  )?.prefillChunkSize ?? null;
}

export class CatalogValidationError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = "CatalogValidationError";
    this.code = code;
  }
}

/** The catalog a deploy ships (`browser-runtime/catalog.json`), checked against its runtime lock:
 *  every variant is a published lock model with the lock's identity, thinking profile, contexts
 *  and converted revision, and runs on the lock's engine. build-hosted-catalog.mjs writes it and
 *  check-runtime-lock.mjs runs this over the committed file, so a deploy never ships a catalog
 *  its lock does not describe. */
export function parseCatalog(value: unknown, lock: CatalogRuntimeLock): CatalogDocument {
  const document = validateCatalogDocument(value, lock.engine);
  validateRuntimeLockBindings(document, lock.models);
  return document;
}

function validateRuntimeLockBindings(
  document: CatalogDocument,
  locks: readonly CatalogRuntimeLockModel[],
): void {
  for (const model of document.models) {
    for (const variant of model.variants) {
      const lock = locks.find((candidate) =>
        sameModelIdentity(candidate.model, variant.runtimeIdentity.model) &&
        candidate.modelType === (model.modelType ?? "chat") &&
        sameThinkingProfile(candidate.thinkingProfile, variant.thinkingProfile) &&
        sameNumberSet(
          candidate.contextProfiles,
          variant.contextProfiles.map((profile) => profile.contextTokens),
        )
      );
      if (!lock) {
        throw new CatalogValidationError(
          "CATALOG_MODEL_UNLOCKED",
          `Catalog variant ${variant.id} is not a published model of the runtime lock`,
        );
      }
      if (model.sourceUrl !== `https://huggingface.co/${lock.model.sourceModel}`) {
        throw new CatalogValidationError(
          "CATALOG_SOURCE_PROVENANCE_MISMATCH",
          `Catalog model ${model.id} does not match its locked source repository`,
        );
      }
      // The model files come from the locked converted revision. A required core pack's files
      // are published beside them (the same repository and revision); optional instrument packs
      // live in their own repositories. The license text is the converted repository's too.
      const lockedFiles = [
        ...variant.files,
        ...variant.packs.filter((pack) => pack.required).flatMap((pack) => pack.files),
      ];
      const prefix =
        `https://huggingface.co/${lock.convertedRepository}/resolve/${lock.convertedRevision}/`;
      if (lockedFiles.some((file) =>
        file.revision !== lock.convertedRevision || !file.url.startsWith(prefix)
      )) {
        throw new CatalogValidationError(
          "CATALOG_CONVERTED_PROVENANCE_MISMATCH",
          `Catalog variant ${variant.id} does not match its locked converted repository revision`,
        );
      }
      if (
        !model.license.url.startsWith(
          `https://huggingface.co/${lock.convertedRepository}/blob/${lock.convertedRevision}/`,
        )
      ) {
        throw new CatalogValidationError(
          "CATALOG_CONVERTED_PROVENANCE_MISMATCH",
          `Catalog model ${model.id}'s license is not its converted repository's at the locked revision`,
        );
      }
    }
  }
}

function sameModelIdentity(left: ModelIdentity, right: ModelIdentity): boolean {
  return left.sourceModel === right.sourceModel &&
    left.sourceRevision === right.sourceRevision &&
    left.weightFormat === right.weightFormat &&
    left.weightsSha256 === right.weightsSha256 &&
    left.tokenizerSha256 === right.tokenizerSha256 &&
    left.tokenizerConfigSha256 === right.tokenizerConfigSha256 &&
    left.chatTemplateSha256 === right.chatTemplateSha256 &&
    left.wireFormat === right.wireFormat &&
    left.hiddenSize === right.hiddenSize &&
    sameNumberSequence(left.layerMap, right.layerMap);
}

function sameNumberSet(left: readonly number[], right: readonly number[]): boolean {
  return left.length === right.length &&
    new Set(left).size === left.length &&
    new Set(right).size === right.length &&
    left.every((value) => right.includes(value));
}

/** The catalog document's own rules, apart from the runtime lock (`parseCatalog` adds those):
 *  its shape, every digest it states, each variant's file layout and pack closure. Each variant
 *  names its model identity; its runtime identity is that identity on `engine`, the deploy's. */
function validateCatalogDocument(value: unknown, engine: EngineIdentity): CatalogDocument {
  const root = record(value, "catalog");
  exactKeys(root, ["models"], "catalog");
  const models = array(root.models, "catalog.models").map(
    (model, index) => validateModel(model, index, engine),
  );
  const ids = new Map<string, string>();
  const claimId = (id: string, kind: string): void => {
    const previous = ids.get(id);
    if (previous) throw invalid(`${kind} id ${id} collides with ${previous}`);
    ids.set(id, kind);
  };
  for (const model of models) {
    claimId(model.id, "model");
    for (const variant of model.variants) {
      claimId(variant.id, "variant");
      for (const pack of variant.packs) {
        claimId(pack.id, "pack");
      }
    }
  }
  return { models };
}

function validateModelIdentity(value: unknown, path: string): ModelIdentity {
  const identity = record(value, path);
  exactKeys(
    identity,
    [
      "sourceModel",
      "sourceRevision",
      "weightFormat",
      "weightsSha256",
      "tokenizerSha256",
      "tokenizerConfigSha256",
      "chatTemplateSha256",
      "wireFormat",
      "hiddenSize",
      "layerMap",
    ],
    path,
  );
  text(identity.sourceModel, `${path}.sourceModel`);
  text(identity.sourceRevision, `${path}.sourceRevision`);
  if (!COMMIT.test(identity.sourceRevision as string)) {
    throw invalid(`${path}.sourceRevision must be a commit hash`);
  }
  if (!WEIGHT_FORMATS.includes(identity.weightFormat as WeightFormat)) {
    throw invalid(`${path}.weightFormat is not supported`);
  }
  for (const key of ["weightsSha256", "tokenizerSha256", "tokenizerConfigSha256"]) {
    sha(identity[key], `${path}.${key}`);
  }
  if (identity.chatTemplateSha256 !== null) sha(identity.chatTemplateSha256, `${path}.chatTemplateSha256`);
  if (identity.wireFormat !== WIRE_FORMAT) throw invalid(`${path}.wireFormat must be ${WIRE_FORMAT}`);
  positiveInteger(identity.hiddenSize, `${path}.hiddenSize`);
  const layerMap = array(identity.layerMap, `${path}.layerMap`).map(
    (entry, i) => integer(entry, `${path}.layerMap[${i}]`),
  );
  if (!layerMap.length || layerMap.some((layer) => layer < 0)) {
    throw invalid(`${path}.layerMap must contain non-negative layers`);
  }
  if (layerMap.some((layer, index) => index > 0 && layer <= layerMap[index - 1])) {
    throw invalid(`${path}.layerMap must be strictly increasing`);
  }
  return {
    sourceModel: identity.sourceModel as string,
    sourceRevision: identity.sourceRevision as string,
    weightFormat: identity.weightFormat as WeightFormat,
    weightsSha256: identity.weightsSha256 as string,
    tokenizerSha256: identity.tokenizerSha256 as string,
    tokenizerConfigSha256: identity.tokenizerConfigSha256 as string,
    chatTemplateSha256: identity.chatTemplateSha256 as string | null,
    wireFormat: WIRE_FORMAT,
    hiddenSize: identity.hiddenSize as number,
    layerMap,
  };
}

function validateModel(value: unknown, index: number, engine: EngineIdentity): CatalogModel {
  const path = `catalog.models[${index}]`;
  const item = record(value, path);
  exactKeys(
    item,
    ["id", "displayName", "description", "sourceUrl", "license", "languages", "variants",
      ...("modelType" in item ? ["modelType"] : [])],
    path,
  );
  identifier(item.id, `${path}.id`);
  if ("modelType" in item && item.modelType !== "chat" && item.modelType !== "base") {
    throw invalid(`${path}.modelType must be chat or base`);
  }
  text(item.displayName, `${path}.displayName`);
  text(item.description, `${path}.description`, true);
  httpsUrl(item.sourceUrl, `${path}.sourceUrl`);
  const license = validateLicense(item.license, `${path}.license`);
  const languages = array(item.languages, `${path}.languages`).map((entry, i) =>
    text(entry, `${path}.languages[${i}]`),
  );
  const variants = array(item.variants, `${path}.variants`).map(
    (variant, variantIndex) => validateVariant(variant, variantIndex, engine),
  );
  if (!variants.length) throw invalid(`${path}.variants must not be empty`);
  return {
    id: item.id as string,
    ...("modelType" in item ? { modelType: item.modelType as "chat" | "base" } : {}),
    displayName: item.displayName as string,
    description: item.description as string,
    sourceUrl: item.sourceUrl as string,
    license,
    languages,
    variants,
  };
}

function validateLicense(value: unknown, path: string): ModelLicense {
  const item = record(value, path);
  exactKeys(item, ["name", "url", "notice"], path);
  const name = identifier(item.name, `${path}.name`);
  if (name !== name.trim()) throw invalid(`${path}.name must not have leading or trailing whitespace`);
  httpsUrl(item.url, `${path}.url`);
  if (new URL(item.url as string).hostname !== "huggingface.co") {
    throw invalid(`${path}.url must be a Hugging Face URL`);
  }
  if (
    item.notice !== null && (
      typeof item.notice !== "string" || !item.notice || item.notice !== item.notice.trim() ||
      item.notice.length > MAX_NOTICE_LENGTH || /\p{Cc}/u.test(item.notice)
    )
  ) {
    throw invalid(`${path}.notice must be null or one line of at most ${MAX_NOTICE_LENGTH} characters`);
  }
  return { name, url: item.url as string, notice: item.notice as string | null };
}

function validateVariant(value: unknown, index: number, engine: EngineIdentity): ModelVariant {
  const path = `variant[${index}]`;
  const item = record(value, path);
  exactKeys(
    item,
    [
      "id",
      "tier",
      "thinkingProfile",
      "contextProfiles",
      "downloadBytes",
      "requiredCorePackBytes",
      "requirements",
      "modelIdentity",
      "modelIdentitySha256",
      "files",
      "packs",
    ],
    path,
  );
  identifier(item.id, `${path}.id`);
  if (item.tier !== "fastest" && item.tier !== "balanced" && item.tier !== "quality") {
    throw invalid(`${path}.tier is invalid`);
  }
  const thinkingProfile = validateThinkingProfile(item.thinkingProfile, `${path}.thinkingProfile`);
  positiveInteger(item.downloadBytes, `${path}.downloadBytes`);
  positiveInteger(item.requiredCorePackBytes, `${path}.requiredCorePackBytes`);
  sha(item.modelIdentitySha256, `${path}.modelIdentitySha256`);
  const runtimeIdentity: RuntimeIdentity = {
    model: validateModelIdentity(item.modelIdentity, `${path}.modelIdentity`),
    engine: { ...engine },
  };
  if (modelIdentitySha256(runtimeIdentity.model) !== item.modelIdentitySha256) {
    throw invalid(`${path}.modelIdentitySha256 does not match modelIdentity`);
  }
  const requirements = record(item.requirements, `${path}.requirements`);
  exactKeys(requirements, ["features", "limits"], `${path}.requirements`);
  const features = array(requirements.features, `${path}.requirements.features`).map(
    (entry, i) => text(entry, `${path}.requirements.features[${i}]`),
  );
  const limitsValue = record(requirements.limits, `${path}.requirements.limits`);
  const limits: Record<string, number> = {};
  for (const [name, minimum] of Object.entries(limitsValue)) {
    if (!CATALOG_WEBGPU_LIMIT_SET.has(name)) {
      throw invalid(`${path}.requirements.limits.${name} is not a supported WebGPU limit`);
    }
    limits[name] = positiveInteger(minimum, `${path}.requirements.limits.${name}`, true);
  }
  const files = array(item.files, `${path}.files`).map(validateFile);
  const packs = array(item.packs, `${path}.packs`).map(validatePack);
  const contextProfiles = array(
    item.contextProfiles,
    `${path}.contextProfiles`,
  ).map(validateContextProfile);
  if (!contextProfiles.length) throw invalid(`${path}.contextProfiles must not be empty`);
  for (const profile of contextProfiles) {
    if (
      profile.bindingSha256 !==
        contextBindingSha256(item.modelIdentitySha256 as string, profile.contextTokens)
    ) {
      throw invalid(`${path} context ${profile.contextTokens} binding digest is invalid`);
    }
  }
  unique(
    contextProfiles.map((profile) => profile.contextTokens),
    `${path}.contextProfiles contains duplicate context sizes`,
  );
  unique(files.map((file) => file.path), `${path}.files contains duplicate paths`);
  unique(packs.map((pack) => pack.id), `${path}.packs contains duplicate ids`);
  if (!files.length) throw invalid(`${path}.files must not be empty`);
  if (files.some((file) => file.role === "core_pack" || file.role === "instrument")) {
    throw invalid(`${path}.files may contain only base runtime artifacts`);
  }
  if (sumBytes(files, `${path}.files`) !== item.downloadBytes) {
    throw invalid(`${path}.downloadBytes does not equal its exact file total`);
  }
  const problems = modelFileProblems(runtimeIdentity.model.weightFormat, files);
  if (problems.length) {
    throw invalid(`${path}.files do not match the ${runtimeIdentity.model.weightFormat} layout: ${problems.join("; ")}`);
  }
  const fileOf = (role: CatalogFile["role"]): CatalogFile | undefined =>
    files.find((file) => file.role === role);
  if (fileOf("tokenizer")!.sha256 !== runtimeIdentity.model.tokenizerSha256) {
    throw invalid(`${path} tokenizer digest does not match modelIdentity`);
  }
  if (fileOf("tokenizer_config")!.sha256 !== runtimeIdentity.model.tokenizerConfigSha256) {
    throw invalid(`${path} tokenizer_config digest does not match modelIdentity`);
  }
  if ((fileOf("chat_template")?.sha256 ?? null) !== runtimeIdentity.model.chatTemplateSha256) {
    throw invalid(`${path} chat_template digest does not match modelIdentity`);
  }
  if (weightsSha256(files) !== runtimeIdentity.model.weightsSha256) {
    throw invalid(`${path} weight files do not match modelIdentity.weightsSha256`);
  }
  const requiredCorePacks = packs.filter(
    (pack) => pack.kind === "core" && pack.required,
  );
  if (requiredCorePacks.length !== 1) {
    throw invalid(`${path} must contain exactly one required core pack`);
  }
  if (packs.some((pack) => (pack.kind === "core") !== pack.required)) {
    throw invalid(`${path} core packs must be required and optional instruments must not be`);
  }
  if (requiredCorePacks[0].bytes !== item.requiredCorePackBytes) {
    throw invalid(`${path}.requiredCorePackBytes does not match its core pack`);
  }
  const contextBindings = new Set(
    contextProfiles.map((profile) => profile.bindingSha256),
  );
  for (const pack of packs) {
    if (pack.modelIdentitySha256 !== item.modelIdentitySha256) {
      throw invalid(`${path} pack ${pack.id} has a different model identity`);
    }
    if (
      pack.required &&
      [...contextBindings].some(
        (binding) => !pack.compatibleContextBindingSha256.includes(binding),
      )
    ) {
      throw invalid(`${path} required core pack does not cover every context profile`);
    }
    if (
      !pack.compatibleContextBindingSha256.length ||
      pack.compatibleContextBindingSha256.some((binding) => !contextBindings.has(binding))
    ) {
      throw invalid(`${path} pack ${pack.id} has an unknown or empty context binding`);
    }
  }
  for (const profile of contextProfiles) {
    // One SAE, one S lens and one units pack per context; R packs may be several (the active
    // one is chosen in the Lens room). A units pack reads through the R and S lenses it binds.
    const compatible = (kind: CatalogInstrumentPack["kind"]) => packs.filter((pack) =>
      pack.kind === kind && pack.compatibleContextBindingSha256.includes(profile.bindingSha256)
    );
    for (const kind of ["sae", "slens", "units"] as const) {
      if (compatible(kind).length > 1) {
        throw invalid(
          `${path} context ${profile.contextTokens} has multiple compatible ${kind} packs: ${
            compatible(kind).map((pack) => pack.id).join(", ")
          }`,
        );
      }
    }
    if (
      compatible("units").length === 1 &&
      (compatible("slens").length !== 1 || compatible("jlens").length === 0)
    ) {
      throw invalid(`${path} context ${profile.contextTokens} has a units pack without its R and S lens packs`);
    }
  }
  return {
    id: item.id as string,
    tier: item.tier,
    thinkingProfile,
    contextProfiles,
    downloadBytes: item.downloadBytes as number,
    requiredCorePackBytes: item.requiredCorePackBytes as number,
    requirements: { features, limits },
    runtimeIdentity,
    runtimeIdentitySha256: runtimeIdentitySha256(runtimeIdentity),
    modelIdentitySha256: item.modelIdentitySha256 as string,
    files,
    packs,
  };
}

function validateThinkingProfile(value: unknown, path: string): ModelThinkingProfile | null {
  if (value === null) return null;
  const item = record(value, path);
  exactKeys(
    item,
    ["start", "end", "startsInThinking", "startTokenIds", "endTokenIds"],
    path,
  );
  const start = boundedDelimiter(item.start, `${path}.start`);
  const end = boundedDelimiter(item.end, `${path}.end`);
  if (start === end) throw invalid(`${path} delimiters must differ`);
  if (typeof item.startsInThinking !== "boolean") {
    throw invalid(`${path}.startsInThinking must be a boolean`);
  }
  const startTokenIds = thinkingTokenIds(item.startTokenIds, `${path}.startTokenIds`);
  const endTokenIds = thinkingTokenIds(item.endTokenIds, `${path}.endTokenIds`);
  if (
    startTokenIds.length === endTokenIds.length &&
    startTokenIds.every((tokenId, index) => tokenId === endTokenIds[index])
  ) {
    throw invalid(`${path} token sequences must differ`);
  }
  return {
    start,
    end,
    startsInThinking: item.startsInThinking,
    startTokenIds,
    endTokenIds,
  };
}

function boundedDelimiter(value: unknown, path: string): string {
  if (
    typeof value !== "string" || value.length === 0 || value.length > 256 ||
    value.includes("\0")
  ) {
    throw invalid(`${path} must be 1-256 characters without NULs`);
  }
  return value;
}

function thinkingTokenIds(value: unknown, path: string): number[] {
  const values = array(value, path);
  if (
    values.length === 0 || values.length > 32 ||
    values.some((tokenId) => !Number.isSafeInteger(tokenId) || (tokenId as number) < 0)
  ) {
    throw invalid(`${path} must contain 1-32 non-negative token IDs`);
  }
  return values as number[];
}

function sameThinkingProfile(
  left: ModelThinkingProfile | null,
  right: ModelThinkingProfile | null,
): boolean {
  if (left === null || right === null) return left === right;
  return left.start === right.start && left.end === right.end &&
    left.startsInThinking === right.startsInThinking &&
    sameNumberSequence(left.startTokenIds, right.startTokenIds) &&
    sameNumberSequence(left.endTokenIds, right.endTokenIds);
}

function sameNumberSequence(left: readonly number[], right: readonly number[]): boolean {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

function validateContextProfile(value: unknown, index: number): ModelContextProfile {
  const path = `contextProfile[${index}]`;
  const item = record(value, path);
  exactKeys(
    item,
    [
      "contextTokens",
      "bindingSha256",
      "minimumCalibrationScore",
      "minimumDeviceMemoryGiB",
      "expectedPrefillTokensPerSecond",
      "expectedDecodeTokensPerSecond",
      "measuredDevices",
    ],
    path,
  );
  positiveInteger(item.contextTokens, `${path}.contextTokens`);
  sha(item.bindingSha256, `${path}.bindingSha256`);
  nullableNumber(item.minimumCalibrationScore, `${path}.minimumCalibrationScore`);
  nullableNumber(item.minimumDeviceMemoryGiB, `${path}.minimumDeviceMemoryGiB`);
  nullableRange(item.expectedPrefillTokensPerSecond, `${path}.expectedPrefillTokensPerSecond`);
  nullableRange(item.expectedDecodeTokensPerSecond, `${path}.expectedDecodeTokensPerSecond`);
  positiveInteger(item.measuredDevices, `${path}.measuredDevices`, true);
  for (const field of ["minimumCalibrationScore", "minimumDeviceMemoryGiB"] as const) {
    const number = item[field];
    if (typeof number === "number" && number < 0) {
      throw invalid(`${path}.${field} must be non-negative`);
    }
  }
  return item as unknown as ModelContextProfile;
}

function validateFile(value: unknown, index: number): CatalogFile {
  const path = `file[${index}]`;
  const item = record(value, path);
  exactKeys(item, ["path", "role", "url", "revision", "bytes", "sha256"], path);
  text(item.path, `${path}.path`);
  const filePath = item.path as string;
  const parts = filePath.split("/");
  if (
    filePath.startsWith("/") ||
    filePath.includes("\\") ||
    filePath.includes("\0") ||
    /^[A-Za-z]:/.test(filePath) ||
    parts.some((part) => !part || part === "." || part === "..")
  ) {
    throw invalid(`${path}.path is unsafe`);
  }
  if (![...MODEL_FILE_ROLES, "core_pack", "instrument"].includes(item.role as CatalogFile["role"])) {
    throw invalid(`${path}.role is invalid`);
  }
  httpsUrl(item.url, `${path}.url`);
  text(item.revision, `${path}.revision`);
  if (!COMMIT.test(item.revision as string)) throw invalid(`${path}.revision must be a commit hash`);
  const url = new URL(item.url as string);
  const urlParts = url.pathname.split("/").filter(Boolean);
  if (
    url.hostname !== "huggingface.co" || url.username || url.password ||
    url.port || url.hash || urlParts.length < 5 ||
    !urlParts[0] || !urlParts[1].startsWith("drowse-web-") ||
    urlParts[2] !== "resolve" || urlParts[3] !== item.revision
  ) {
    throw invalid(`${path}.url must be an immutable Drowse Hugging Face URL`);
  }
  positiveInteger(item.bytes, `${path}.bytes`);
  sha(item.sha256, `${path}.sha256`);
  return item as unknown as CatalogFile;
}

function validatePack(value: unknown, index: number): CatalogInstrumentPack {
  const path = `pack[${index}]`;
  const item = record(value, path);
  exactKeys(
    item,
    [
      "id",
      "kind",
      "displayName",
      "license",
      "sourceRepository",
      "sourceRevision",
      "bytes",
      "required",
      "modelIdentitySha256",
      "compatibleContextBindingSha256",
      "files",
    ],
    path,
  );
  identifier(item.id, `${path}.id`);
  if (!["core", "jlens", "slens", "units", "sae"].includes(item.kind as string)) {
    throw invalid(`${path}.kind is invalid`);
  }
  text(item.displayName, `${path}.displayName`);
  text(item.license, `${path}.license`);
  const sourceRepository = hfRepository(
    item.sourceRepository,
    `${path}.sourceRepository`,
  );
  text(item.sourceRevision, `${path}.sourceRevision`);
  if (!COMMIT.test(item.sourceRevision as string)) {
    throw invalid(`${path}.sourceRevision must be a commit hash`);
  }
  positiveInteger(item.bytes, `${path}.bytes`);
  if (typeof item.required !== "boolean") throw invalid(`${path}.required must be boolean`);
  sha(item.modelIdentitySha256, `${path}.modelIdentitySha256`);
  const compatibleContextBindingSha256 = array(
    item.compatibleContextBindingSha256,
    `${path}.compatibleContextBindingSha256`,
  ).map((entry, i) => {
    sha(entry, `${path}.compatibleContextBindingSha256[${i}]`);
    return entry as string;
  });
  const files = array(item.files, `${path}.files`).map(validateFile);
  if (!files.length) throw invalid(`${path}.files must not be empty`);
  unique(files.map((file) => file.path), `${path}.files contains duplicate paths`);
  if (sumBytes(files, `${path}.files`) !== item.bytes) {
    throw invalid(`${path}.bytes does not equal its exact file total`);
  }
  const expectedRole = item.kind === "core" ? "core_pack" : "instrument";
  if (files.some((file) => file.role !== expectedRole)) {
    throw invalid(`${path}.files have roles incompatible with ${item.kind}`);
  }
  const expectedPrefix =
    `https://huggingface.co/${sourceRepository}/resolve/${item.sourceRevision}/`;
  if (files.some((file) =>
    file.revision !== item.sourceRevision || !file.url.startsWith(expectedPrefix)
  )) {
    throw invalid(
      `${path}.files do not match the pack's immutable source repository and revision`,
    );
  }
  unique(
    compatibleContextBindingSha256,
    `${path}.compatibleContextBindingSha256 contains duplicates`,
  );
  return {
    ...(item as unknown as CatalogInstrumentPack),
    sourceRepository,
    compatibleContextBindingSha256,
    files,
  };
}

function hfRepository(value: unknown, path: string): string {
  const repository = text(value, path);
  const parts = repository.split("/");
  if (
    parts.length !== 2 || parts.some((part) =>
      !/^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?$/.test(part)
    ) || repository.length > MAX_CATALOG_ID_LENGTH
  ) {
    throw invalid(`${path} must be a Hugging Face owner/repository name`);
  }
  if (!parts[1].startsWith("drowse-web-")) {
    throw invalid(`${path} must identify a Drowse web repository`);
  }
  return repository;
}

function record(value: unknown, path: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw invalid(`${path} must be an object`);
  }
  return value as Record<string, unknown>;
}

function exactKeys(
  value: Record<string, unknown>,
  expected: string[],
  path: string,
): void {
  const actual = Object.keys(value).sort();
  const wanted = [...expected].sort();
  if (actual.length !== wanted.length || actual.some((key, index) => key !== wanted[index])) {
    throw invalid(`${path} has unknown or missing fields`);
  }
}

function unique<T>(values: T[], message: string): void {
  if (new Set(values).size !== values.length) throw invalid(message);
}

function sumBytes(files: CatalogFile[], path: string): number {
  let total = 0;
  for (const file of files) {
    total += file.bytes;
    if (!Number.isSafeInteger(total)) throw invalid(`${path} byte total is unsafe`);
  }
  return total;
}

function array(value: unknown, path: string): unknown[] {
  if (!Array.isArray(value)) throw invalid(`${path} must be an array`);
  return value;
}

function text(value: unknown, path: string, allowEmpty = false): string {
  if (typeof value !== "string" || (!allowEmpty && value.length === 0)) {
    throw invalid(`${path} must be ${allowEmpty ? "a string" : "a non-empty string"}`);
  }
  return value;
}

function identifier(value: unknown, path: string): string {
  const result = text(value, path);
  if (result.length > MAX_CATALOG_ID_LENGTH || /\p{Cc}/u.test(result)) {
    throw invalid(
      `${path} must be at most ${MAX_CATALOG_ID_LENGTH} characters without control characters`,
    );
  }
  return result;
}

function integer(value: unknown, path: string): number {
  if (!Number.isSafeInteger(value)) throw invalid(`${path} must be an integer`);
  return value as number;
}

function positiveInteger(value: unknown, path: string, allowZero = false): number {
  const result = integer(value, path);
  if (result < (allowZero ? 0 : 1)) throw invalid(`${path} must be positive`);
  return result;
}

function nullableNumber(value: unknown, path: string): void {
  if (value !== null && (typeof value !== "number" || !Number.isFinite(value))) {
    throw invalid(`${path} must be a finite number or null`);
  }
}

function nullableRange(value: unknown, path: string): void {
  if (value === null) return;
  const entries = array(value, path);
  if (
    entries.length !== 2 ||
    entries.some(
      (entry) => typeof entry !== "number" || !Number.isFinite(entry) || entry < 0,
    ) ||
    (entries[0] as number) > (entries[1] as number)
  ) {
    throw invalid(`${path} must be an ordered two-number range or null`);
  }
}

function httpsUrl(value: unknown, path: string): void {
  text(value, path);
  let url: URL;
  try {
    url = new URL(value as string);
  } catch {
    throw invalid(`${path} must be a valid URL`);
  }
  if (url.protocol !== "https:") throw invalid(`${path} must use HTTPS`);
}

function sha(value: unknown, path: string): void {
  if (typeof value !== "string" || !SHA256.test(value)) {
    throw invalid(`${path} must be a lowercase SHA-256 digest`);
  }
}

function digestCanonical(value: unknown): string {
  const bytes = new TextEncoder().encode(canonicalJson(value));
  return bytesToHex(sha256(bytes));
}

/** The digest of a whole runtime identity (model and engine): what device load records bind. */
export function runtimeIdentitySha256(identity: RuntimeIdentity): string {
  return digestCanonical(identity);
}

/** The digest packs, context profiles, fitted artifacts and saved sessions bind. */
export function modelIdentitySha256(model: ModelIdentity): string {
  return digestCanonical(model);
}

/** `weightsSha256` of a variant's files: the canonical digest of the `{path, sha256}` list,
 *  sorted by path, of its `configuration`, `weight_manifest` and `weight` files. */
export function weightsSha256(files: readonly Pick<CatalogFile, "path" | "role" | "sha256">[]): string {
  return digestCanonical(
    files
      .filter((file) => WEIGHT_ROLES.has(file.role))
      .map((file) => ({ path: file.path, sha256: file.sha256 }))
      .sort((left, right) => (left.path < right.path ? -1 : left.path > right.path ? 1 : 0)),
  );
}

/** A variant's model identity bound to a context size (`ModelContextProfile.bindingSha256`). */
export function contextBindingSha256(
  modelIdentitySha256: string,
  contextTokens: number,
): string {
  return digestCanonical({ contextTokens, modelIdentitySha256 });
}

function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  const entries = Object.entries(value as Record<string, unknown>)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([key, entry]) => `${JSON.stringify(key)}:${canonicalJson(entry)}`);
  return `{${entries.join(",")}}`;
}

function invalid(message: string): CatalogValidationError {
  return new CatalogValidationError("CATALOG_SCHEMA_INVALID", message);
}
