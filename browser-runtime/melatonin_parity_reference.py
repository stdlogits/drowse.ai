#!/usr/bin/env python3
"""Native drowse references for the melatonin browser parity check (webui/scripts/melatonin-model-check.mjs).

For each model it writes an f16 safetensors copy of the cached HF snapshot, so both executors load
the same weights, and runs native drowse (torch CPU fp32) on a fixed prompt under each case's
steering expression, 32 greedy tokens. Per case it records the expression, the PlanBuilder calls
the steering scope made (the browser rebuilds the identical drowse-core Program from them in wasm),
the unit gates' constructor arguments, the tokens, and each forward's fed ids, frame, gate scores
and last-position logits. The neutral activations the whitener is fitted from go beside them, so
wasm refits the same whitener.

GPT-2 has a second copy, ``model-gpt2-browser``, with ``wpe.weight`` flattened: melatonin's wasm
loader (v0.3.1) uploads every 2-D tensor as a matrix, and its GPT-2 graph then finds no position
embedding.

Usage: melatonin_parity_reference.py OUT_DIR [gpt2|pythia|gemma3 ...]
Then:  node webui/scripts/melatonin-model-check.mjs --parity pythia-70m-base=OUT_DIR/model-pythia \
           --parity gpt2-base=OUT_DIR/model-gpt2-browser
"""

from __future__ import annotations

import glob
import json
import os
import pathlib
import shutil
import sys
import time
import zlib

OUT = pathlib.Path(sys.argv[1]).resolve()
os.environ.setdefault("DROWSE_HOME", str(OUT / "drowse-home"))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from drowse.generation.sampling import SamplingConfig  # noqa: E402
from drowse.session.session import DrowseSession  # noqa: E402
from drowse.steering import composer as composer_module  # noqa: E402

MODELS = {
    "gpt2": "models--openai-community--gpt2",
    "pythia": "models--EleutherAI--pythia-70m",
    "gemma3": "models--google--gemma-3-270m",
}
#: Chat models: their prompt goes through the chat template, and their tokenizer files come from
#: the hosted repository at the locked revision (gemma3-270m-instruct's tokenizer.json is
#: byte-identical to gemma3-1b-instruct's; the base checkpoint's weights stand in for -it's).
CHAT_TOKENIZERS = {"gemma3": "models--stdlogits--drowse-web-gemma3-1b"}
#: Published MLC q4f32_1 repositories, run natively through mlc_q4_torch's fp32 oracle (the
#: dequantized checkpoint as a Transformers model); melatonin loads the repository as published.
MLC_MODELS = {
    "gemma3-1b-q4": "models--stdlogits--drowse-web-gemma3-1b",
    "qwen3-1.7b-q4": "models--stdlogits--drowse-web-qwen3-1.7b",
}
CHAT_MODELS = {"gemma3", "gemma3-1b-q4", "qwen3-1.7b-q4"}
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

    snapshot = pathlib.Path(glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{MLC_MODELS[name]}/snapshots/*"))[0])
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
    model.config._name_or_path = MLC_MODELS[name].removeprefix("models--").replace("--", "/")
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


def f16_copy(name: str) -> pathlib.Path:
    snapshot = pathlib.Path(glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{MODELS[name]}/snapshots/*"))[0])
    target = OUT / f"model-{name}"
    if (target / "model.safetensors").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    for path in snapshot.iterdir():
        if path.suffix in (".json", ".jinja", ".model", ".txt") and path.is_file():
            shutil.copy(path.resolve(), target / path.name)
    if name in CHAT_TOKENIZERS:
        pinned = pathlib.Path(glob.glob(os.path.expanduser(
            f"~/.cache/huggingface/hub/{CHAT_TOKENIZERS[name]}/snapshots/*"))[0])
        for file in ("tokenizer.json", "tokenizer_config.json"):
            (target / file).unlink(missing_ok=True)
            shutil.copy((pinned / file).resolve(), target / file)
    tensors = load_file(str(snapshot / "model.safetensors"))
    # HF's causal-mask buffers (gpt2 `attn.bias`/`attn.masked_bias`, GPT-NeoX's U8
    # `attention.bias`) are not weights: melatonin refuses a U8 tensor, and the model rebuilds them.
    buffers = (".attn.bias", ".attn.masked_bias", ".attention.bias", ".attention.masked_bias")
    weights = {
        k: v.to(torch.float16).contiguous() for k, v in tensors.items()
        if v.is_floating_point() and not k.endswith(buffers)
    }
    save_file(weights, str(target / "model.safetensors"), metadata={"format": "pt"})
    if "wpe.weight" in weights:
        browser = OUT / f"model-{name}-browser"
        browser.mkdir(exist_ok=True)
        weights["wpe.weight"] = weights["wpe.weight"].reshape(-1).contiguous()
        save_file(weights, str(browser / "model.safetensors"), metadata={"format": "pt"})
    return target


def run_case(session, expr: str, model_dir: pathlib.Path, case_id: str, max_tokens: int, chat: bool) -> dict:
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
        if expr:
            with session.steering(expr):
                program = manager.plan.program
                result = session.generate(PROMPT, raw=not chat, stateless=True, sampling=sampling)
                gates = unit_gate_args(session, program)
        else:
            result = session.generate(PROMPT, raw=not chat, stateless=True, sampling=sampling)
    finally:
        del manager.begin_forward
        for handle in handles:
            handle.remove()
    tokens = [int(t) for t in result.first.tokens]
    np.stack(logits).astype(np.float32).tofile(model_dir / f"logits-{case_id}.bin")
    return {
        "id": case_id, "expr": expr, "calls": list(CALLS), "unit_gates": gates,
        "tokens": tokens, "text": result.first.text, "ids": ids,
        "frames": frames if expr else [], "scores": scores if expr else [],
        "gen_steps": gen_steps if expr else [],
        "controls": None if program is None else len(program.controls),
        "forwards": len(logits),
    }


def main() -> None:
    record_builder()
    names = sys.argv[2:] or ["gpt2", "pythia"]
    for name in names:
        started = time.time()
        if name in MLC_MODELS:
            model_dir, session = mlc_session(name)
        else:
            model_dir = f16_copy(name)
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
        if name not in MLC_MODELS:
            fit_curve(session)
            curved = CURVED_CASES
        for case_id, expr in CASES + curved:
            try:
                cases.append(run_case(session, expr, model_dir, case_id, 32, name in CHAT_MODELS))
                print(f"{name} {case_id}: {cases[-1]['text']!r}", flush=True)
            except Exception as error:  # a case the model cannot run is reported, not fatal
                print(f"{name} {case_id}: SKIPPED {type(error).__name__}: {error}", flush=True)
        capture = capture_reference(session, model_dir)
        reference = {
            "model": name, "prompt": PROMPT, "vocab": int(session.model.config.vocab_size),
            "neutral": neutral, "cases": cases, "capture": capture,
            "chat": name in CHAT_MODELS,
            "prompt_ids": cases[0]["ids"][0] if cases else session.tokenizer.encode(PROMPT),
        }
        (model_dir / "reference.json").write_text(json.dumps(reference))
        browser = OUT / f"model-{name}-browser"
        if browser.exists():
            for path in model_dir.iterdir():
                if path.name != "model.safetensors" and not (browser / path.name).exists():
                    (browser / path.name).symlink_to(path)
        session.close()
        print(f"{name}: {len(cases)} cases in {time.time() - started:.1f}s", flush=True)


main()
