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
refits the same whitener. On a chat model, native restricted-choice scores (`score_choices`) under
the off, vector and vector-prompt cases' steering join the reference.

With ``--units``, on a model with unit sites (gemma3, qwen3): native ``tap_token`` at the end of the
off, vector and units cases' replies under their steering at rest, with the attention rows, the
final token's logit cotangent and every layer's neuron and head attributions through it
(``units-{taps,patterns,contrib}-ID.bin``); native unit activity over each reply under fixed
reading scales (``units-activity-*``); then the weight and vocabulary reads on fixed units and
rows (``units-static-*.bin``), described by ``units.json``.

Usage: melatonin_parity_reference.py OUT_DIR [MODEL_ID ...] [--units]   (default: gpt2-base pythia-70m-base)
Then:  node webui/scripts/melatonin-model-check.mjs --parity pythia-70m-base=OUT_DIR/model-pythia-70m-base \
           --parity pythia-70m-base=OUT_DIR/model-pythia-70m-base-source --units ID=OUT_DIR/model-ID ...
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
ARGS.add_argument(
    "--units", action="store_true",
    help="also write the block-sites references (units.json and its .bin files) on a model with unit sites",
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
    # The browser runs `vector`'s program under position spans covering the prompt only, which
    # fires exactly where `@prompt` does (native has no position spans).
    ("vector-prompt", "4 a@prompt"),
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


#: The block-sites references (`--units`): the replays whose anatomy taps, attention rows and
#: unit contributions the browser's block-sites surface reproduces, and its static reads.
UNIT_CASES = ("off", "vector", "units")


def units_reference(session, model_dir: pathlib.Path, cases: list[dict]) -> dict | None:
    """Native `tap_token` at the last position of each case's prompt and greedy reply (bar its
    last token) under the case's steering, with eager attention for the patterns; the logit
    cotangent of the reply's last token; each layer's neuron and head contributions through it
    and the head write norms. Then the static reads on fixed units, rows and ids. Written beside
    the reference as `units-*.bin`, described by `units.json`."""
    from contextlib import nullcontext

    from drowse.loom.node_replay import (
        eager_attention, head_contributions, head_write_norms, neuron_contributions, tap_token,
        unembed_cotangent,
    )
    from drowse.model.anatomy import layer_anatomy
    from drowse.model.blocks import model_spec
    from drowse.model.units import head_write_matrix

    model = session.model
    if model.config.model_type not in ("gemma3_text", "qwen3"):
        return None
    spec = model_spec(model)
    n = spec.n_layers
    by_id = {case["id"]: case for case in cases}
    out: dict = {"cases": []}

    def save(name: str, tensors) -> None:
        np.concatenate([np.asarray(t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else t, np.float32).reshape(-1) for t in tensors]).astype(np.float32).tofile(model_dir / f"units-{name}.bin")

    scales = activity_scales(spec)
    save("activity-scales", [
        t for layer in range(n) for t in (*scales.layer(layer).neuron, scales.layer(layer).head)
    ])
    for case_id in UNIT_CASES:
        case = by_id.get(case_id)
        if case is None:
            continue
        ids = list(case["ids"][0]) + list(case["tokens"][:-1])
        position = len(ids) - 1
        target = int(case["tokens"][-1])
        scope = session.steering(case["expr"]) if case["expr"] else nullcontext()
        with scope, eager_attention(spec, True), torch.no_grad():
            taps = tap_token(
                model, spec, torch.tensor([ids]), position, patterns=True,
                steering=session._steering if case["expr"] else None,
            )
            g = unembed_cotangent(spec, taps.out[-1], target)
            neurons = [neuron_contributions(b, g, taps.acts[l], taps.mlp_out[l]) for l, b in enumerate(spec.blocks)]
            heads = [head_contributions(b, g, taps.z[l], taps.attn_out[l]) for l, b in enumerate(spec.blocks)]
            norms = [head_write_norms(b, taps.z[l], taps.attn_out[l]) for l, b in enumerate(spec.blocks)]
        # anatomyTapLayout: block_in | mid | out_pre | out | attn_o | mlp_o | act | z per layer.
        save(f"taps-{case_id}", [
            t for l in range(n) for t in (
                taps.block_in[l], taps.mid[l], taps.out_pre[l], taps.out[l], taps.attn_out[l],
                taps.mlp_out[l], taps.acts[l], taps.z[l],
            )
        ])
        save(f"patterns-{case_id}", taps.patterns)
        save(f"contrib-{case_id}", [g, *neurons, *heads, *norms])
        activity = activity_reference(session, spec, case, scales, model_dir)
        out["cases"].append({"id": case_id, "ids": ids, "position": position, "target": target, "activity": activity})

    # Static reads on fixed units and rows, over the unsteered taps.
    with torch.no_grad():
        block = spec.blocks[1]
        mlp = block.module.mlp
        attn = block.module.self_attn
        mo = block.mlp_out_norm.gain(device=torch.device("cpu")) if block.mlp_out_norm is not None else 1.0
        mi = block.mlp_in_norm.gain(device=torch.device("cpu"))
        ai = block.attn_in_norm.gain(device=torch.device("cpu"))
        neuron, head = 3, 0
        hd = block.attn.head_dim
        group = head // (block.attn.n_heads // attn.config.num_key_value_heads)
        unit = lambda v: v / v.norm().clamp_min(1e-12)  # noqa: E731
        neuron_write = mo * mlp.down_proj.weight[:, neuron].float() * block.scale()
        neuron_read = [unit(mi * mlp.gate_proj.weight[neuron].float()), unit(mi * mlp.up_proj.weight[neuron].float())]
        head_write = head_write_matrix(layer_anatomy(block.module, block.layer, block.d_model), head).float()
        head_read = [
            ai * attn.q_proj.weight[head * hd:(head + 1) * hd].float(),
            ai * attn.k_proj.weight[group * hd:(group + 1) * hd].float(),
            ai * attn.v_proj.weight[group * hd:(group + 1) * hd].float(),
        ]
        save("static-units", [neuron_write, *neuron_read, head_write, *head_read])
        off = np.fromfile(model_dir / "units-taps-off.bin", np.float32)
        d = spec.d_model
        stride = 6 * d + spec.d_ff + block.attn.n_heads * hd
        rows = torch.tensor(np.stack([off[l * stride + 3 * d:l * stride + 4 * d] for l in (0, n // 2, n - 1)]))
        normed = spec.final_norm.apply(rows).float()
        unembed = spec.unembed.detach().float()
        logits = normed @ unembed.T
        top = torch.topk(logits, 8, dim=-1)
        lse = torch.logsumexp(logits, dim=-1)
        generator = torch.Generator().manual_seed(7)
        factor = torch.randn(d, 4, generator=generator)
        vocab_ids = torch.arange(0, 1000)
        rows_times = (spec.final_norm.gain(device=torch.device("cpu")) * unembed[vocab_ids]) @ factor
        g = torch.tensor(np.fromfile(model_dir / "units-contrib-off.bin", np.float32)[:d])
        layers = [0, n - 1]
        write_scores = []
        read_scores = []
        for layer in layers:
            b = spec.blocks[layer]
            gain = b.mlp_out_norm.gain(device=torch.device("cpu")) if b.mlp_out_norm is not None else 1.0
            write_scores.append((g * gain) @ b.module.mlp.down_proj.weight.float() * b.scale())
            gin = b.mlp_in_norm.gain(device=torch.device("cpu"))
            for w in (b.module.mlp.gate_proj.weight.float(), b.module.mlp.up_proj.weight.float()):
                rows_ = gin * w
                read_scores.append((rows_ / rows_.norm(dim=1, keepdim=True).clamp_min(1e-12)) @ g)
        save("static-vocab", [rows, top.values, top.indices.float(), lse, factor, rows_times])
        save("static-scores", [*write_scores, *read_scores])
    out["static"] = {
        "layer": 1, "neuron": neuron, "head": head, "readout_layers": [0, n // 2, n - 1], "top_k": 8,
        "factor_ids": 1000, "factor_width": 4, "score_layers": layers,
    }
    (model_dir / "units.json").write_text(json.dumps(out))
    return out


#: The units the activity references trace, and the reply row whose population they return.
ACTIVITY_TRACES = ("neuron/L1n3", "head/L1h1", "neuron/L2n5")
ACTIVITY_POPULATION_ROW = 4


def activity_scales(spec):
    """Reading scales for the activity references, fixed and positive (`[2, dFF]` poles and `[H]`
    heads per layer): activity divides by them, and the browser uploads the same table."""
    from drowse.units.stats import LayerScales, UnitScales

    layers = {}
    for layer, block in enumerate(spec.blocks):
        f = spec.d_ff
        h = block.attn.n_heads
        poles = torch.arange(2 * f, dtype=torch.float32).reshape(2, f)
        neuron = 0.5 + torch.sin(poles * 0.37 + layer).abs()
        head = 2.0 + torch.cos(torch.arange(h, dtype=torch.float32) * 0.61 + layer).abs() * 4.0
        layers[layer] = LayerScales(neuron_top=neuron, head_top=head, neuron=neuron, head=head)
    return UnitScales(source="neutral", detail="parity", layers=layers)


def activity_reference(session, spec, case: dict, scales, model_dir: pathlib.Path) -> dict:
    """Native unit activity (`NodeReplayer._activity`) over the case's reply as a generated node:
    its prompt render, then its tokens, replayed under the case's steering with fixed reading
    scales; the top 32 of each kind, three traces and one row's population (its float16 payload
    decoded, `units-activity-pop-ID.bin`)."""
    from contextlib import nullcontext

    from drowse.loom.node_replay import decode_population
    from drowse.loom.replay import ReplayForward

    replayer = session._node_replay
    prompt = list(case["ids"][0])
    tokens = [int(t) for t in case["tokens"]]
    forward = ReplayForward(
        ids=torch.tensor([prompt + tokens[:-1]]), prompt_length=len(prompt),
        raw_ids=tuple(tokens), raw_index=len(tokens) - 1,
    )
    refs = [replayer._units.parse(unit) for unit in ACTIVITY_TRACES]
    scope = session.steering(case["expr"]) if case["expr"] else nullcontext()
    with scope, torch.no_grad():
        result = replayer._activity(
            spec, scales, forward, replayer._segments(forward), top=32, refs=refs,
            population=ACTIVITY_POPULATION_ROW, pop_layers=list(range(len(spec.blocks))),
        )
    population = result["population"]
    np.concatenate([
        np.concatenate([decode_population(layer["neurons"]).numpy(), decode_population(layer["heads"]).numpy()])
        for layer in population["layers"]
    ]).astype(np.float32).tofile(model_dir / f"units-activity-pop-{case['id']}.bin")
    return {
        "prompt_length": len(prompt),
        "raw_ids": tokens,
        "spans": [list(span) for span in forward.spans()],
        "top": [{"unit": p["unit"], "peak": p["peak"], "raw_index": p["raw_index"]} for p in result["top"]],
        "traces": {name: list(values) for name, values in result["traces"].items()},
        "population_row": ACTIVITY_POPULATION_ROW,
    }


#: Restricted-choice scoring (`session.score_choices`): one user turn, an assistant prefix and its
#: candidates, under the generation cases' steering (the browser runs each case's program).
CHOICE_PREFIX = "I am feeling"
CHOICES = [" great", " fine", " a bit tired", " wonderful today, thanks"]
CHOICE_CASES = ("off", "vector", "vector-prompt")


def choice_reference(session, cases: list[dict], prompt: str) -> list[dict]:
    """Native choice scoring of CHOICES after CHOICE_PREFIX on a chat model, per steering case:
    the scored sequences and cuts (`choice_sequences`) and each candidate's scores."""
    from drowse.generation.scoring import choice_sequences

    messages = [{"role": "user", "content": prompt}]
    seqs, cuts = choice_sequences(
        session.tokenizer, messages, CHOICES, assistant_prefix=CHOICE_PREFIX, system_prompt=None,
        scene=session.scene_grammar,
    )
    out = []
    by_id = {case["id"]: case for case in cases}
    for case_id in CHOICE_CASES:
        case = by_id.get(case_id)
        if case is None:
            continue
        scores = session.score_choices(
            messages, CHOICES, assistant_prefix=CHOICE_PREFIX, steering=case["expr"] or None,
        )
        out.append({
            "id": case_id,
            "seqs": seqs,
            "cuts": cuts,
            "choices": [
                {"n_tokens": c.n_tokens, "sum_logprob": c.sum_logprob, "mean_logprob": c.mean_logprob}
                for c in scores.choices
            ],
        })
    return out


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
        if ARGS.units and given is None:
            units = units_reference(session, model_dir, cases)
            print(f"{name} units: {'written' if units else 'no unit sites'}", flush=True)
        choices = choice_reference(session, cases, prompt) if is_chat(name) and given is None else []
        reference = {
            "model": name, "prompt": prompt, "vocab": int(session.model.config.vocab_size),
            "neutral": neutral, "cases": cases, "capture": capture,
            "choice_prefix": CHOICE_PREFIX, "choice_values": CHOICES, "choices": choices,
            "chat": is_chat(name), "thinking": None if given is None else False,
            "prompt_ids": cases[0]["ids"][0] if cases else session.tokenizer.encode(prompt),
        }
        (model_dir / "reference.json").write_text(json.dumps(reference))
        # The unmodified source loads beside the same references.
        linked = OUT / f"model-{name}-source"
        if linked.exists():
            for path in model_dir.iterdir():
                if (path.suffix == ".bin" or path.name in ("reference.json", "units.json")) and not (linked / path.name).exists():
                    (linked / path.name).symlink_to(path)
        session.close()
        print(f"{name}: {len(cases)} cases in {time.time() - started:.1f}s", flush=True)


main()
