// The steering grammar is drowse-core's: the Rust crate in drowse that holds the expression
// language (lexer, parser, fold into the IR, `format_expr`, `term_parts`), layer selectors and
// unit references, built to wasm and taken as `@stdlogits/drowse/core`. This module loads it once,
// at import, so every context that imports the grammar (the page, the workers, the script tests)
// finds it ready, and adapts it to the browser runtime: the compiler's view of an expression as
// terms, the error codes the runtime reports, and the few refusals the route words itself.

import initCore, * as core from "@stdlogits/drowse/core";
import type { Control, LayerScope, Steering, Term } from "@stdlogits/drowse/core";
import type { SteeringPartJSON } from "@stdlogits/drowse/webui/lib/types";

/** The two Node builtins the SSR branch reads the wasm with (the browser build has no Node types). */
interface NodeProcess {
  getBuiltinModule(id: "node:module"): { createRequire(from: string): { resolve(id: string): string } };
  getBuiltinModule(id: "node:fs"): { readFileSync(path: string): Uint8Array<ArrayBuffer> };
}

if (import.meta.env.SSR) {
  // Node (Vite's SSR runner, which the script tests use) cannot fetch a file: hand it the bytes.
  const node = (globalThis as unknown as { process: NodeProcess }).process;
  const entry = node.getBuiltinModule("node:module").createRequire(import.meta.url).resolve("@stdlogits/drowse/core");
  core.initSync({ module: node.getBuiltinModule("node:fs").readFileSync(entry.replace(/[^/\\]+$/u, "drowse_core_wasm_bg.wasm")) });
} else {
  // The page and the workers fetch the module's own wasm, which the build emits beside it.
  await initCore();
}

const constants = core.constants();
/** Namespaces that name instruments rather than fitted manifolds (`naming.RESERVED_NAMESPACES`). */
export const RESERVED_NAMESPACES: ReadonlySet<string> = new Set(constants.RESERVED_NAMESPACES);
/** The reserved namespaces whose names are model units (`naming.UNIT_NAMESPACES`). */
export const UNIT_NAMESPACES: ReadonlySet<string> = new Set(constants.UNIT_NAMESPACES);

export type { LayerScope };
export type SteeringIr = Steering;
export type LayerSelector = readonly number[] | "all" | "workspace" | "sample" | null;
export type SteeringProjectionOperator = "~" | "|";
export type SteeringComparisonOperator = ">" | ">=" | "<" | "<=";
export type SteeringPhase =
  | { kind: "both" } | { kind: "after_thinking" } | { kind: "prompt_only" } | { kind: "thinking_only" }
  | { kind: "generated_only" } | { kind: "first"; tokens: number } | { kind: "after"; tokens: number };
export interface SteeringProbeGate { probe: string; operator: SteeringComparisonOperator; threshold: number }
/** A term's window and optional probe gate; `null` is `@both` without a gate. */
export interface SteeringTrigger { phase: SteeringPhase; gate: SteeringProbeGate | null }
/** An atom of a folded key: the name canonical as the IR keys it (`L8n344`, `calm.anxious`). */
export interface SteeringAtom { namespace: string | null; concept: string; variant: string }
export interface SteeringSelector {
  base: SteeringAtom;
  projection: SteeringProjectionOperator | null;
  onto: SteeringAtom | null;
  manifoldPosition: readonly number[] | string | null;
}
/** One entry of the folded IR (`Steering.alphas`, in order), as the compiler lowers it. */
export interface SteeringExpressionTerm {
  /** The IR's registry key. */
  key: string;
  /** `[coeff]`, or a `%` term's `[along, onto]`. */
  coefficients: readonly number[];
  selector: SteeringSelector;
  trigger: SteeringTrigger | null;
  ablation: boolean;
  layers: LayerScope;
}
export interface SteeringExpression { readonly terms: readonly SteeringExpressionTerm[]; readonly ir: Steering }
/** An installed manifold, as the bare-atom ladder sees it. */
export interface SteeringManifoldEntry { namespace: string; name: string; fitMode: string; labels: readonly string[] }
export interface SteeringResolution {
  manifolds?: readonly SteeringManifoldEntry[];
  /** Session-local profiles whose exact key wins over the manifold tiers. */
  profileNames?: Iterable<string>;
  /** The expression-level namespace scope (`parse_expr(namespace=)`). */
  namespace?: string | null;
}

/** The core's refusals are `Error`s named after drowse's Python class (`SteeringExprError`,
 *  `AmbiguousSelectorError`, `LayerSelectorError`, `UnitRefError`, ...) with a `kind`, and a
 *  syntax error's message ends with its code-point `(col N)`, as Python's does. The runtime reports
 *  errors by `code`, so each takes its class name as its code; an ambiguous selector reads as
 *  drowse's route answers it (`AmbiguousSelectorError.user_message` adds the tip). */
function grammar<T>(run: () => T): T {
  try {
    return run();
  } catch (error) {
    if (error instanceof Error && "kind" in error) {
      Object.assign(error, { code: error.name });
      if (error.name === "AmbiguousSelectorError" && !error.message.includes("namespace/name")) {
        error.message = `${error.message} (disambiguate with namespace/name)`;
      }
    }
    throw error;
  }
}

/** Whether `error` is the core's refusal of class `name`. */
export function isGrammarError(error: unknown, name: string): error is Error & { code: string } {
  return error instanceof Error && "kind" in error && error.name === name;
}

/** `parse_expr`: the steering IR, bare atoms resolved against `resolution`. */
export function parseSteering(text: string, resolution: SteeringResolution | null = null): Steering {
  // The core reads a resolution's fields only when present, so an absent one is left out.
  return grammar(() => core.parseExpr(text, resolution && {
    ...(resolution.manifolds && { manifolds: resolution.manifolds.map((entry) => ({ ...entry, labels: [...entry.labels] })) }),
    ...(resolution.profileNames && { profileNames: [...resolution.profileNames] }),
    namespace: resolution.namespace ?? null,
  }));
}

/** The folded IR as the compiler's terms, keeping the IR beside them. */
export function parseSteeringExpression(text: string, resolution: SteeringResolution | null = null): SteeringExpression {
  const ir = parseSteering(text, resolution);
  return { ir, terms: ir.terms.map(({ key, term }) => termOf(key, term, ir.control)) };
}

/** The syntax check alone (`referenced_selectors` parses the whole expression and folds
 *  nothing), for a caller with no registry to resolve bare atoms against. */
export function checkSteeringSyntax(text: string): void {
  if (!pythonStrip(text)) parseSteering(text);
  grammar(() => core.referencedSelectors(text));
}

function termOf(key: string, term: Term, fallback: Control): SteeringExpressionTerm {
  const trigger = triggerOf(term.control ?? fallback);
  const plain = (base: SteeringAtom): SteeringSelector => ({ base, projection: null, onto: null, manifoldPosition: null });
  switch (term.kind) {
    case "vector": {
      const [bare, layers] = core.splitLayerClause(key);
      return { key, coefficients: [term.coeff], selector: plain(atomOf(bare)), trigger, ablation: false, layers };
    }
    case "ablation":
      return { key, coefficients: [term.coeff], selector: plain(atomOf(term.target)), trigger, ablation: true, layers: term.layers };
    case "unit_ablation":
      return { key, coefficients: [term.coeff], selector: plain(atomOf(term.unit)), trigger, ablation: true, layers: null };
    case "projected":
      return {
        key, coefficients: [term.coeff], trigger, ablation: false, layers: term.layers,
        selector: { base: atomOf(term.base), projection: term.operator, onto: atomOf(term.onto), manifoldPosition: null },
      };
    case "manifold":
      return {
        key, coefficients: [term.along, term.onto], trigger, ablation: false, layers: term.layers,
        selector: { base: atomOf(term.manifold), projection: null, onto: null, manifoldPosition: term.position },
      };
  }
}

function atomOf(reference: string): SteeringAtom {
  const slash = reference.indexOf("/");
  const namespace = slash < 0 ? null : reference.slice(0, slash);
  const name = slash < 0 ? reference : reference.slice(slash + 1);
  const colon = namespace !== null && RESERVED_NAMESPACES.has(namespace) ? -1 : name.lastIndexOf(":");
  return colon < 0
    ? { namespace, concept: name, variant: "raw" }
    : { namespace, concept: name.slice(0, colon), variant: name.slice(colon + 1) };
}

/** `Control`'s windows by `prompt, generated, thinking, response`. */
const WINDOWS: Readonly<Record<string, SteeringPhase>> = {
  "1111": { kind: "both" }, "0111": { kind: "generated_only" }, "1011": { kind: "prompt_only" },
  "0101": { kind: "after_thinking" }, "0110": { kind: "thinking_only" },
};

function triggerOf(control: Control): SteeringTrigger | null {
  const window = [control.prompt, control.generated, control.thinking, control.response].map(Number).join("");
  const phase: SteeringPhase | undefined = control.first_n != null
    ? { kind: "first", tokens: control.first_n }
    : control.after_n != null ? { kind: "after", tokens: control.after_n } : WINDOWS[window];
  if (phase === undefined) throw new Error(`the steering grammar produced an unknown window ${window}`);
  const gate = control.gate ? { probe: control.gate.probe, operator: control.gate.op, threshold: control.gate.threshold } : null;
  return normalizeTrigger({ phase, gate });
}

/** `Trigger.BOTH` is `null`. */
export function normalizeTrigger(trigger: SteeringTrigger | null): SteeringTrigger | null {
  return trigger === null || (trigger.phase.kind === "both" && trigger.gate === null) ? null : trigger;
}

/** `format_expr`: the canonical text. */
export function formatSteering(ir: Steering): string {
  return grammar(() => core.formatExpr(ir));
}

/** `term_parts` on the wire, as `POST .../steering/validate` answers. */
export function steeringParts(ir: Steering): SteeringPartJSON[] {
  return grammar(() => core.termParts(ir)) as SteeringPartJSON[];
}

/** The loom's `inverted` regen (`Recipe.invert_steering`): `parse_expr` against the installed
 *  manifolds, every coefficient negated (a `%` term's `along`, a zero staying `+0`), written back. */
export function invertSteeringExpression(text: string, resolution: Pick<SteeringResolution, "manifolds"> = {}): string {
  if (!pythonStrip(text)) return "";
  const ir = parseSteering(text, { manifolds: resolution.manifolds ?? [] });
  return formatSteering({
    ...ir,
    terms: ir.terms.map(({ key, term }) => ({
      key,
      term: term.kind === "manifold" ? { ...term, along: -term.along || 0 } : { ...term, coeff: -term.coeff },
    })),
  });
}

/** `naming.canonical_concept_name`. */
export function canonicalConceptName(concept: string): string {
  return grammar(() => core.canonicalConceptName(concept));
}

/** `naming.parse_unit_ref`: `{namespace, layer, index, name, qualified}` of any unit kind. */
export function parseUnitRef(namespace: string, name: string): core.UnitRef {
  return grammar(() => core.parseUnitRef(namespace, name));
}

/** `model/layers.py::parse_layer_selector`: indices in written order, a lower-cased mode, or null. */
export function parseLayerSelector(text: string, allowSample: true): number[] | "all" | "workspace" | "sample" | null;
export function parseLayerSelector(text: string, allowSample?: false): number[] | "all" | "workspace" | null;
export function parseLayerSelector(text: string, allowSample = false): number[] | "all" | "workspace" | "sample" | null {
  return grammar(() => core.parseLayerSelector(text, allowSample));
}

/** `resolve_layer_selector`: `selector` against the `available` layers. */
export function resolveLayerSelector(selector: LayerSelector, available: readonly number[], nLayers: number, allowSample = true): number[] {
  return grammar(() => core.resolveLayerSelector(selector, [...available], nLayers, allowSample));
}

/** `resolve_model_layers`: a request against every layer of the model, sorted and distinct. */
export function resolveModelLayers(selector: LayerSelector, nLayers: number): number[] {
  return grammar(() => core.resolveModelLayers(selector, nLayers));
}

/** The canonical `{…}` clause of a scope; `""` for every fitted layer. */
export function formatLayerClause(layers: LayerScope): string {
  return grammar(() => core.formatLayerClause(layers));
}

/** A term that cannot be composed as written (Python `SteeringCompositionError`, 422). */
export class SteeringCompositionError extends Error {
  readonly code: string = "SteeringCompositionError";
  readonly status = 422;

  constructor(message: string) {
    super(message);
    this.name = "SteeringCompositionError";
  }
}

/** The layers a term acts on (`composer.select_term_layers`), `null` for every fitted one. An
 *  index scope must lie inside `fitted`; `workspace` intersects the band with it. */
export function selectTermLayers(term: string, fitted: Iterable<number>, scope: LayerScope, nLayers: number): number[] | null {
  if (scope === null) return null;
  const have = [...new Set(fitted)].sort((a, b) => a - b);
  const text = (layers: number[]) => layers.length > 0 ? core.formatLayerIndices(layers) : "none";
  if (scope === "workspace") {
    const band = core.workspaceLayerIndices(Array.from({ length: nLayers }, (_, index) => index), nLayers);
    const chosen = band.filter((layer) => have.includes(layer));
    if (chosen.length > 0) return chosen;
    throw new SteeringCompositionError(
      `steering term '${term}' selects the workspace band (layers ${text(band)}) but is fitted at layers ${text(have)}`,
    );
  }
  const missing = [...new Set(scope)].filter((layer) => !have.includes(layer)).sort((a, b) => a - b);
  if (missing.length === 0) return [...scope];
  throw new SteeringCompositionError(
    `steering term '${term}' selects layer(s) ${text(missing)} it is not fitted at; fitted layers: ${text(have)}`,
  );
}

/** `str.isspace`: Unicode White_Space without U+FEFF, plus the information separators and NEL. */
const PYTHON_SPACE = /^[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+|[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+$/gu;

/** Python's `str.strip()` (no argument), as the validate route strips an expression. */
export function pythonStrip(text: string): string {
  return text.replace(PYTHON_SPACE, "");
}
