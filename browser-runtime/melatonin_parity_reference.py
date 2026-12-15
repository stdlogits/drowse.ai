#!/usr/bin/env python3
"""Native drowse references for the melatonin browser parity check (webui/scripts/melatonin-model-check.mjs).

Models are runtime-lock ids, read from the HF cache at their locked revisions. A safetensors-f16
model is converted from its lock source by ``convert_f16_artifacts`` into ``model-ID`` (the artifact
the catalog will publish), which native drowse (torch CPU fp32) and the browser both load, so both
run the same weights; ``model-ID-source`` links the unmodified source snapshot beside the same
references, for the browser to load as HF ships it (melatonin 0.4.2 skips HF's mask buffers and
non-float tensors itself). An mlc-q4f32_1 model is the published repository at its converted
revision, run natively through ``mlc_q4_torch``'s fp32 oracle.

Each case runs native drowse on a fixed prompt under its steering expression, 32 greedy tokens, and
records the expression, the PlanBuilder calls the steering scope made (the browser rebuilds the
drowse-core Program from them in wasm), the program native ran as drowse-core's Program JSON (the
browser runs exactly that program, and checks its own rebuild against it), the unit gates'
constructor arguments, the tokens, and each forward's fed ids, gen_step, frame, gate scores and
last-position logits. The neutral activations the whitener is fitted from go beside them, so wasm
refits the same whitener.

Usage: melatonin_parity_reference.py OUT_DIR [MODEL_ID ...]   (default: gpt2-base pythia-70m-base)
Then:  node webui/scripts/melatonin-model-check.mjs --parity pythia-70m-base=OUT_DIR/model-pythia-70m-base \
           --parity pythia-70m-base=OUT_DIR/model-pythia-70m-base-source ...
"""

from __future__ import annotations

import json
import os
import pathlib
import argparse
import sys
import time
import zlib

ARGS = argparse.ArgumentParser(description="Native references for melatonin-model-check --parity.")
ARGS.add_argument("out", type=pathlib.Path)
ARGS.add_argument("models", nargs="*", default=["gpt2-base", "pythia-70m-base"])
ARGS.add_argument(
    "--program-cases", type=pathlib.Path, default=None,
    help="a JSON file whose `cases` carry `expr` and `program_json` (melatonin_app_compile_reference's "
    "output): run those programs as given, instead of the built-in cases, with thinking off",
)
ARGS.add_argument("--prompt", default=None)
ARGS.add_argument("--max-tokens", type=int, default=None)
ARGS = ARGS.parse_args()
OUT = ARGS.out.resolve()
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "browser-runtime"))
os.environ.setdefault("DROWSE_HOME", str(OUT / "drowse-home"))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from drowse.generation.sampling import SamplingConfig  # noqa: E402
from drowse.session.session import DrowseSession  # noqa: E402
from drowse import _core  # noqa: E402
from drowse.steering import composer as composer_module  # noqa: E402
from drowse.steering.hooks import SteeringPlan  # noqa: E402

LOCK = json.loads((ROOT / "browser-runtime" / "runtime-lock.json").read_text(encoding="utf-8"))


def lock_model(model_id: str) -> dict:
    for model in LOCK["models"]:
        if model["id"] == model_id:
            return model
    raise SystemExit(f"unknown runtime-lock model {model_id}")


def cached_snapshot(repository: str, revision: str | None) -> pathlib.Path:
    """The HF cache's snapshot of ``repository`` at ``revision`` (the only one when None)."""
    snapshots = pathlib.Path(os.path.expanduser("~/.cache/huggingface/hub")) / f"models--{repository.replace('/', '--')}" / "snapshots"
    if revision is not None:
        path = snapshots / revision
        if not path.is_dir():
            raise SystemExit(f"{repository}@{revision} is not in the HF cache")
        return path
    found = sorted(snapshots.glob("*"))
    if len(found) != 1:
        raise SystemExit(f"{repository}: expected one cached snapshot, found {len(found)}")
    return found[0]


def is_chat(model_id: str) -> bool:
    """Chat models render the prompt as a user turn (the lock's base models run raw text)."""
    return lock_model(model_id).get("modelType") != "base"
PROMPT = "Hello there, how are you doing today?"
CASES = [
    ("off", ""),
    ("vector", "4 a"),
    ("ablation", "!a + 0.5 !b"),
    ("units", "!neuron/L1n3 + !head/L2h0"),
    ("windows", "4 a@after:4 + 0.5 !b@first:3 + 2 c@prompt"),
    ("gated", "4 a@when:neuron/L1n3>=0.05 + 0.5 !b@when:head/L1h1>0.5 + 2 c@after:4"),
    # Units ablated under gates on their own taps: a tap reads the unit before the forward's
    # writes (drowse decision 12), so the gate sees the unablated activation.
    ("self-gated", "!neuron/L1n3@when:neuron/L1n3>=0.05 + !head/L2h0@when:head/L2h0>0.5 + 4 a@after:2"),
    # Head gates only: a head ablated under another head's gate, and a push under a third. On a
    # Gemma 3 block the head's write reaches the residual through the post-attention norm, so the
    # gate's gram carries that norm's gain (native head_write_matrix; melatonin's normWeights).
    ("head-gated", "!head/L2h0@when:head/L1h1>0.5 + 2 c@when:head/L2h1<=1"),
]
#: Curved `%` writes on an authored three-node open curve (drowse's tests/melatonin fixture: a
#: periodic loop sits near its cut locus on a small model and is ill-conditioned in both
#: executors). The write rides the wire as drowse-core's curved.wgsl `custom_wgsl` action.
CURVED_CASES = [
    ("curved", "0.5 local/temp%hot"),
    ("curved-gated", "0.5 local/temp%hot@when:neuron/L1n3>=0.1 + 0.3 a@response"),
]


def f32(values) -> list[float]:
    array = values.detach().float().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values, np.float32)
    return [float(v) for v in array.reshape(-1)]


def trigger_json(trigger) -> dict:
    prompt, generated, thinking, response, first_n, after_n, gate = trigger.wire()
    return {
        "prompt": prompt, "generated": generated, "thinking": thinking, "response": response,
        "first_n": first_n, "after_n": after_n,
        "gate": None if gate is None else {"probe": gate[0], "op": gate[1], "threshold": gate[2]},
    }


def scope_json(layers):
    scope = composer_module._scope_wire(layers)
    return None if scope is None else (scope if isinstance(scope, str) else list(scope))


CALLS: list[dict] = []


def record_builder() -> None:
    """Wrap PlanBuilder so each scope's calls land in CALLS (cleared per case)."""
    builder = composer_module.PlanBuilder
    init, vector, ablation, unit = (
        builder.__init__, builder.add_vector, builder.add_ablation, builder.add_unit_ablation,
    )

    def _init(self, *, n_layers, means=None, whitener=None):
        CALLS.append({
            "op": "init", "n_layers": int(n_layers),
            "means": {str(k): f32(v) for k, v in (means or {}).items()},
            "whitener": None if whitener is None else sorted(int(x) for x in whitener.layers),
        })
        init(self, n_layers=n_layers, means=means, whitener=whitener)

    def _vector(self, name, directions, alpha, *, trigger=None, layers=None, **kw):
        from drowse.steering.triggers import Trigger
        trigger = trigger or Trigger.BOTH
        CALLS.append({
            "op": "vector", "name": name, "alpha": float(alpha),
            "directions": {str(k): f32(v) for k, v in directions.items()},
            "control": trigger_json(trigger), "layers": scope_json(layers),
        })
        vector(self, name, directions, alpha, trigger=trigger, layers=layers, **kw)

    def _ablation(self, name, directions, coeff, *, trigger=None, layers=None, **kw):
        from drowse.steering.triggers import Trigger
        trigger = trigger or Trigger.BOTH
        CALLS.append({
            "op": "ablation", "name": name, "coeff": float(coeff),
            "directions": {str(k): f32(v) for k, v in directions.items()},
            "control": trigger_json(trigger), "layers": scope_json(layers),
        })
        ablation(self, name, directions, coeff, trigger=trigger, layers=layers, **kw)

    def _unit(self, name, site, coeff, *, trigger=None):
        from drowse.steering.triggers import Trigger
        trigger = trigger or Trigger.BOTH
        CALLS.append({
            "op": "unit", "name": name, "coeff": float(coeff),
            "unit": {
                "layer": int(site.layer), "point": composer_module._site_point(site),
                "start": int(site.start), "stop": int(site.stop), "width": int(site.width),
                "mean": f32(site.mean), "expert": site.kind == "expert",
            },
            "control": trigger_json(trigger),
        })
        unit(self, name, site, coeff, trigger=trigger)

    def _manifold(self, name, manifold, position, along, onto=0.0, *, trigger=None, layers=None, term=None):
        from drowse.geometry.coreconv import subspace_to_core
        from drowse.steering.triggers import Trigger
        trigger = trigger or Trigger.BOTH
        rows = lambda value: None if value is None else np.asarray(value, np.float32).tolist()  # noqa: E731
        CALLS.append({
            "op": "manifold", "name": name, "term": term,
            "position": position if isinstance(position, str) else [float(c) for c in position],
            "along": float(along), "onto": float(onto),
            "control": trigger_json(trigger), "layers": scope_json(layers),
            # `Manifold.fromParts` as drowse-core-wasm takes it (coreconv.manifold_to_core's fields).
            "manifold": {
                "name": manifold.name, "domain": manifold.domain.to_spec(),
                "node_labels": list(manifold.node_labels), "node_coords": rows(manifold.node_coords.float()),
                "layers": {
                    str(int(layer)): {key: rows(value) for key, value in subspace_to_core(sub).items()}
                    for layer, sub in manifold.layers.items()
                },
                "feature_space": manifold.feature_space,
                "node_roles": list(manifold.node_roles), "node_kinds": list(manifold.node_kinds),
                "shares": {str(int(k)): float(v) for k, v in manifold.mahalanobis_share.items()},
                "origins": {str(int(k)): f32(v) for k, v in manifold.origin.items()},
            },
        })
        add_manifold(self, name, manifold, position, along, onto, trigger=trigger, layers=layers, term=term)

    add_manifold = builder.add_manifold
    builder.add_manifold = _manifold
    for attr in ("add_push", "add_ablate"):
        def refuse(self, *args, __attr=attr, **kwargs):
            raise RuntimeError(f"parity_ref does not record PlanBuilder.{__attr}")
        setattr(builder, attr, refuse)
    builder.__init__, builder.add_vector, builder.add_ablation, builder.add_unit_ablation = (
        _init, _vector, _ablation, _unit,
    )


def unit_gate_args(session, program) -> dict:
    """`drowse.generation.melatonin.unit_gates`, as constructor arguments."""
    from drowse.model.units import head_write_matrix
    from drowse.naming import parse_unit_ref
    from drowse.units.instrument import UnitsInstrument

    if not any(probe.partition("/")[0] in ("neuron", "attn", "head", "expert") for probe, _ in program.reads()):
        return {}
    runtime = session.units.runtime
    stats = runtime.stats()
    scales = runtime.scales(stats=stats)
    out = {}
    for probe, _channels in program.reads():
        namespace, _, text = probe.partition("/")
        if namespace not in ("neuron", "attn", "head", "expert"):
            continue
        ref = runtime.check(parse_unit_ref(namespace, text))
        values = [float(v) for v in UnitsInstrument._scale(scales, ref).float().reshape(-1).tolist()]
        if namespace != "head":
            out[probe] = {"kind": namespace, "scale": values, "gram": None, "norm": None}
            continue
        lay = runtime.site(ref, stats=stats).anatomy
        with torch.no_grad():
            m = head_write_matrix(lay, ref.index).double().cpu()
            gram = (m.T @ m).numpy()
        norm = lay.mixer_out_norm
        out[probe] = {
            "kind": "head", "scale": values, "gram": [float(v) for v in gram.reshape(-1)],
            "norm": None if norm is None else [float(lay.mixer.out.out_features), float(norm.eps)],
        }
    return out


def register_vectors(session, *names: str) -> None:
    """A fixed random unit direction per layer under each name, seeded by the name (drowse's
    ``tests.support.sessions.register_vectors``)."""
    from drowse.geometry.profile import Profile

    hidden = int(session.model_info["hidden_dim"])
    for name in names:
        generator = torch.Generator().manual_seed(zlib.crc32(name.encode("utf-8")))
        tensors = {}
        for layer in range(len(session.layers)):
            direction = torch.randn(hidden, generator=generator)
            tensors[layer] = direction / direction.norm()
        session.registry.put_profile(name, Profile(tensors))


def mlc_session(name: str) -> tuple[pathlib.Path, DrowseSession]:
    """The MLC repository linked into OUT (melatonin's copy) and native drowse over the
    mlc_q4_torch oracle built from it."""
    import mlc_q4_torch
    from transformers import AutoTokenizer

    entry = lock_model(name)
    snapshot = cached_snapshot(entry["convertedRepository"], entry["convertedRevision"])
    target = OUT / f"model-{name}"
    target.mkdir(parents=True, exist_ok=True)
    for path in snapshot.iterdir():
        if not (target / path.name).exists():
            (target / path.name).symlink_to(path.resolve())
    model = mlc_q4_torch.build_transformers_model(snapshot).float().eval()
    # On CPU fp32 an MlcLinear is `F.linear` in fp32; an nn.Linear over the same parameters is
    # the same arithmetic and gives drowse's unit surfaces (head writes, MLP rows) their module.
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, mlc_q4_torch.MlcLinear) and child.output_dtype is None:
                linear = torch.nn.Linear(child.weight.shape[1], child.weight.shape[0], bias=child.bias is not None)
                linear.weight, linear.bias = child.weight, child.bias
                setattr(parent, child_name, linear)
    # The neutral cache and source registry key on the model's id; a built model has none.
    model.config._name_or_path = entry["convertedRepository"]
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    return target, DrowseSession(model, tokenizer, probes=[])


#: Capture rows as fitting hands them over: (history, response, assistant role label or None).
CAPTURE_ROWS = [
    ("What is the weather like?", "It is scorching hot outside.", None),
    ("Tell me something.", "  The weather is mild, with a light breeze.  ", None),
    ([{"role": "user", "content": "Hi!"}, {"role": "assistant", "content": "Hello."},
      {"role": "user", "content": "How cold is it?"}], "It is freezing outside.", None),
    ("Who are you?", "I am the narrator of this story.", "narrator"),
]


def capture_reference(session, model_dir: pathlib.Path) -> list[dict]:
    """Native capture of CAPTURE_ROWS: the rendered ids, the pooled position, and every layer's
    pooled residual (written beside the reference as `capture-{i}.bin`, `[layers, d]`)."""
    from drowse.fit.capture import _LENGTH_DIRECTIVE, _capture_all_hidden_states, _prepare_capture_batch

    rows = []
    model_type = session.model.config.model_type
    for index, (prompt, response, role) in enumerate(CAPTURE_ROWS):
        try:
            [(ids, position)] = _prepare_capture_batch(
                session.tokenizer, [prompt], [response], roles=[role], model_type=model_type,
            )
        except Exception as error:  # a role the family's registry lacks is reported, not fatal
            print(f"capture {index}: SKIPPED {type(error).__name__}: {error}", flush=True)
            continue
        with torch.no_grad():
            pooled = _capture_all_hidden_states(session.model, session._layers, ids, pool_index=int(position))
        values = np.stack([pooled[layer].float().cpu().numpy() for layer in range(len(session._layers))])
        values.astype(np.float32).tofile(model_dir / f"capture-{index}.bin")
        history = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else [dict(turn) for turn in prompt]
        )
        rows.append({
            "index": index, "ids": [int(t) for t in ids[0].tolist()], "position": int(position),
            "row": {
                "system": _LENGTH_DIRECTIVE,
                "messages": [*history, {"role": "assistant", "content": response, **({"roleName": role} if role else {})}],
            },
        })
    return rows


def fit_curve(session) -> None:
    """Fit `local/temp`: an authored open curve, cold → mild → hot on t ∈ [0, 2]."""
    from drowse.base.paths import manifold_dir
    from drowse.fit.capture import _load_baseline_prompts
    from drowse.store.manifold_authoring import create_manifold_folder

    if not manifold_dir("local", "temp").exists():
        prompts = len(_load_baseline_prompts())
        domain = {"type": "box", "axes": [{"name": "t", "periodic": False, "period": 1.0, "lo": 0.0, "hi": 2.0}]}
        nodes = [
            {"label": label, "coords": [float(i)], "statements": [text] * prompts}
            for i, (label, text) in enumerate([
                ("cold", "It is freezing outside."),
                ("mild", "The weather is mild."),
                ("hot", "It is scorching hot outside."),
            ])
        ]
        create_manifold_folder("local", "temp", "", domain, nodes)
    session.fit(manifold_dir("local", "temp"))


def f16_artifact(name: str) -> pathlib.Path:
    """``model-ID``: the lock source converted as the catalog's f16 artifact (convert_f16_artifacts,
    tokenizer files from the converted repository's cached snapshot, checked against the lock), and
    ``model-ID-source``: the unmodified source snapshot, linked."""
    import convert_f16_artifacts

    model = lock_model(name)
    source = cached_snapshot(model["sourceRepository"], model["sourceRevision"])
    target = OUT / f"model-{name}"
    if not (target / "model.safetensors").exists():
        tokenizer = cached_snapshot(model["convertedRepository"], model["convertedRevision"])
        convert_f16_artifacts.convert(LOCK, name, source, tokenizer, target)
    linked = OUT / f"model-{name}-source"
    linked.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and not (linked / path.name).exists():
            (linked / path.name).symlink_to(path.resolve())
    # A source cached without tokenizer files (pythia-70m-deduped, unsloth's gemma) takes the
    # artifact's, which are the lock's.
    for file in ("tokenizer.json", "tokenizer_config.json"):
        if not (linked / file).exists():
            (linked / file).symlink_to((target / file).resolve())
    return target


def run_case(
    session, expr: str, model_dir: pathlib.Path, case_id: str, max_tokens: int, chat: bool,
    *, program_json: str | None = None, prompt: str = PROMPT, thinking: bool | None = None,
) -> dict:
    model = session.model
    manager = session._steering
    ids: list[list[int]] = []
    logits: list[np.ndarray] = []
    frames: list[list[bool]] = []
    scores: list[dict | None] = []
    gen_steps: list[int] = []

    def top_pre(_mod, args, kwargs):
        x = kwargs.get("input_ids", args[0] if args else None)
        ids.append([int(t) for t in x[0].tolist()])

    def top_post(_mod, _args, _kwargs, out):
        logits.append(out.logits[0, -1].detach().float().numpy().copy())

    handles = [
        model.register_forward_pre_hook(top_pre, with_kwargs=True),
        model.register_forward_hook(top_post, with_kwargs=True),
    ]
    CALLS.clear()
    begin = manager.begin_forward

    def recording_begin(**kwargs):
        begin(**kwargs)
        s = kwargs.get("scores")
        scores.append(None if s is None else {k: float(v) for k, v in dict(s).items()})
        frames.append([bool(v) for v in manager.frame])
        gen_steps.append(int(kwargs.get("gen_step", 0)))

    manager.begin_forward = recording_begin
    program = None
    gates = {}
    try:
        sampling = SamplingConfig(temperature=0, max_tokens=max_tokens)
        kwargs = {"raw": not chat, "stateless": True, "sampling": sampling}
        if chat and thinking is not None:
            kwargs["thinking"] = thinking
        composer = session._steering_composer
        if program_json is not None:
            # A given program runs as given: the scope's own composition is replaced by it.
            given = SteeringPlan(_core.Program.from_json(program_json))
            composer.plan_for = lambda _flat: given
        if expr:
            with session.steering("1 a" if program_json is not None else expr):
                program = manager.plan.program
                result = session.generate(prompt, **kwargs)
                gates = unit_gate_args(session, program)
        else:
            result = session.generate(prompt, **kwargs)
    finally:
        del manager.begin_forward
        session._steering_composer.__dict__.pop("plan_for", None)
        for handle in handles:
            handle.remove()
    tokens = [int(t) for t in result.first.tokens]
    np.stack(logits).astype(np.float32).tofile(model_dir / f"logits-{case_id}.bin")
    return {
        "id": case_id, "expr": expr, "calls": list(CALLS), "unit_gates": gates,
        "tokens": tokens, "text": result.first.text, "ids": ids,
        "frames": frames if expr else [], "scores": scores if expr else [],
        "gen_steps": gen_steps if expr else [],
        "program_json": None if program is None else program.to_json(),
        "controls": None if program is None else len(program.controls),
        "forwards": len(logits),
    }


def main() -> None:
    record_builder()
    names = ARGS.models
    given = None if ARGS.program_cases is None else json.loads(ARGS.program_cases.read_text(encoding="utf-8"))
    prompt = ARGS.prompt or PROMPT
    for name in names:
        started = time.time()
        mlc = lock_model(name)["weightFormat"] == "mlc-q4f32_1"
        if mlc:
            model_dir, session = mlc_session(name)
        else:
            model_dir = f16_artifact(name)
            session = DrowseSession.from_pretrained(str(model_dir), device="cpu", dtype=torch.float32, probes=[])
        register_vectors(session, "a", "b", "c", "d")
        session._neutral.ensure()
        from drowse.fit.neutral import load_or_compute_neutral_cache
        cache = load_or_compute_neutral_cache(
            session._model, session._tokenizer, session._layers, model_id=session._neutral._model_id,
        )
        neutral = {}
        for layer, acts in cache.activations.items():
            path = model_dir / f"neutral-{int(layer)}.bin"
            acts.float().cpu().numpy().astype(np.float32).tofile(path)
            neutral[str(int(layer))] = {"rows": int(acts.shape[0]), "dim": int(acts.shape[1])}
        cases = []
        curved: list[tuple[str, str]] = []
        if not mlc:
            fit_curve(session)
            curved = CURVED_CASES
        runs = [(case_id, expr, None) for case_id, expr in CASES + curved]
        if given is not None:
            # Probe-gated programs need a probe this harness does not attach; they are left out.
            runs = [("off", "", None)] + [
                (f"given-{index}", case["expr"], case["program_json"])
                for index, case in enumerate(given["cases"])
                if not json.loads(case["program_json"])["gate_keys"]
            ]
        for case_id, expr, program_json in runs:
            try:
                cases.append(run_case(
                    session, expr, model_dir, case_id, ARGS.max_tokens or 32, is_chat(name),
                    program_json=program_json, prompt=prompt,
                    thinking=None if given is None else False,
                ))
                print(f"{name} {case_id}: {cases[-1]['text']!r}", flush=True)
            except Exception as error:  # a case the model cannot run is reported, not fatal
                print(f"{name} {case_id}: SKIPPED {type(error).__name__}: {error}", flush=True)
        capture = capture_reference(session, model_dir) if given is None else []
        reference = {
            "model": name, "prompt": prompt, "vocab": int(session.model.config.vocab_size),
            "neutral": neutral, "cases": cases, "capture": capture,
            "chat": is_chat(name), "thinking": None if given is None else False,
            "prompt_ids": cases[0]["ids"][0] if cases else session.tokenizer.encode(prompt),
        }
        (model_dir / "reference.json").write_text(json.dumps(reference))
        # The unmodified source loads beside the same references.
        linked = OUT / f"model-{name}-source"
        if linked.exists():
            for path in model_dir.iterdir():
                if (path.suffix == ".bin" or path.name == "reference.json") and not (linked / path.name).exists():
                    (linked / path.name).symlink_to(path)
        session.close()
        print(f"{name}: {len(cases)} cases in {time.time() - started:.1f}s", flush=True)


main()
