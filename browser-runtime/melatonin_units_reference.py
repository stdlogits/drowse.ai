#!/usr/bin/env python3
"""Native drowse references for the units and ``slens/`` readings of melatonin-model-check --units.

    python browser-runtime/melatonin_units_reference.py OUT MODEL_ID --core CORE_DIR --slens SLENS_DIR \
        [--f16-from DIR] [--words sea,water] [--atom ocean] [--alpha 2]

MODEL_ID is a runtime-lock id, loaded as melatonin_parity_reference loads it (a safetensors-f16
model as the catalog's f16 artifact, converted from its lock source unless ``--f16-from`` holds one
already; an mlc-q4f32_1 model through ``mlc_q4_torch``'s fp32 oracle over the published q4
weights). CORE_DIR is the model's hosted core pack (``neutral-statistics.*``,
``2048/neutral-whitener.*``) and SLENS_DIR its instruments repository's S-lens pack
(``packs/slens``). Native reads through the same inputs the browser reads:

* the core pack's whitener and neutral means become native's (``PackNeutral``, as
  melatonin_app_compile_reference builds them), and its neutral unit statistics native's
  ``UnitStats``, so a unit's reading scale is the pack's;
* the S read centres on the pack's ``out_mean`` (native's ``site_means("out")``), the S lens is the
  pack's (its manifest and shards load through native's own lens loader), and the S embedding
  statistics are the pack's (``mean_E``, ``Σ_E``, the mask and the embedding scale) over the
  loaded model's own embedding rows, which are the browser's.

Two cases run, greedy, ``--max-tokens`` tokens, with two unit probes (a neuron and a head) and two
``slens/`` probes attached and units live:

* ``plain``: unsteered;
* ``steered``: ``ALPHA slens/ATOM@when:WORD>T``, T the median of ``plain``'s per-token WORD reading,
  so the gate (one forward late) opens on some tokens and not others.

Per case: the tokens, each forward's fed ids and gate scores (native's ``begin_forward``), the units
token readings from native's measurement envelope (units are live), the ``slens/`` readings of
every forward from native's S read (``LensInstrument._input_readings``) over that forward's
block-output rows at the last position (the rows its live step reads; native streams S readings
per token only beside a live R readout, which needs an R lens this reference does not install),
and the aggregate envelope. The rows themselves are written (``hidden-CASE.bin``,
``[forwards, S layers, d]``) so the browser can read the same rows (math isolation). The steered
case also records native's program (drowse-core Program JSON), the atom's raw footprint
``K_L ẽ_v`` and its raised profile (``atom-raw.bin``, ``atom-raised.bin``, ``[S layers, d]``).
The pack files the page reads are linked into OUT/model-ID under flat names.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics as stats_module
import sys
import time

ARGS = argparse.ArgumentParser(description="Native references for melatonin-model-check --units.")
ARGS.add_argument("out", type=pathlib.Path)
ARGS.add_argument("model")
ARGS.add_argument("--core", type=pathlib.Path, required=True)
ARGS.add_argument("--slens", type=pathlib.Path, required=True)
ARGS.add_argument("--f16-from", type=pathlib.Path, default=None)
ARGS.add_argument("--prompt", default="Write one sentence about the sea.")
ARGS.add_argument("--max-tokens", type=int, default=32)
ARGS.add_argument("--words", default="sea,water")
ARGS.add_argument("--atom", default="ocean")
ARGS.add_argument("--alpha", type=float, default=2.0)
ARGS.add_argument("--context", type=int, default=2048)
ARGS = ARGS.parse_args()
OUT = ARGS.out.resolve()
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "browser-runtime"))
os.environ.setdefault("DROWSE_HOME", str(OUT / "drowse-home"))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

from drowse import _core  # noqa: E402
from drowse.generation.sampling import SamplingConfig  # noqa: E402
from drowse.geometry.whitener import LayerWhitener  # noqa: E402
from drowse.lens.footprint import TokenEmbeddings  # noqa: E402
from drowse.lens.store import _load_lens_at  # noqa: E402
from drowse.session.neutral import NeutralBaseline  # noqa: E402
from drowse.session.session import DrowseSession  # noqa: E402
from drowse.units.stats import LayerUnitStats, UnitStats  # noqa: E402

LOCK = json.loads((ROOT / "browser-runtime" / "runtime-lock.json").read_text(encoding="utf-8"))


def lock_model(model_id: str) -> dict:
    for model in LOCK["models"]:
        if model["id"] == model_id:
            return model
    raise SystemExit(f"unknown runtime-lock model {model_id}")


def cached_snapshot(repository: str, revision: str | None) -> pathlib.Path:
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


def link(target: pathlib.Path, source: pathlib.Path) -> None:
    if not target.exists():
        target.symlink_to(source.resolve())


def load_session(name: str) -> tuple[pathlib.Path, DrowseSession]:
    """melatonin_parity_reference's model: the f16 artifact, or the q4 oracle over the published
    q4 weights (its MlcLinears as nn.Linear over the same parameters)."""
    entry = lock_model(name)
    target = OUT / f"model-{name}"
    target.mkdir(parents=True, exist_ok=True)
    if entry["weightFormat"] == "mlc-q4f32_1":
        import mlc_q4_torch
        from transformers import AutoTokenizer

        snapshot = cached_snapshot(entry["convertedRepository"], entry["convertedRevision"])
        for path in snapshot.iterdir():
            link(target / path.name, path)
        model = mlc_q4_torch.build_transformers_model(snapshot).float().eval()
        for parent in list(model.modules()):
            for child_name, child in list(parent.named_children()):
                if isinstance(child, mlc_q4_torch.MlcLinear) and child.output_dtype is None:
                    linear = torch.nn.Linear(child.weight.shape[1], child.weight.shape[0], bias=child.bias is not None)
                    linear.weight, linear.bias = child.weight, child.bias
                    setattr(parent, child_name, linear)
        model.config._name_or_path = entry["convertedRepository"]
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
        return target, DrowseSession(model, tokenizer, probes=[])
    if ARGS.f16_from is not None:
        for path in ARGS.f16_from.iterdir():
            if path.is_file():
                link(target / path.name, path)
    if not (target / "model.safetensors").exists():
        import convert_f16_artifacts

        source = cached_snapshot(entry["sourceRepository"], entry["sourceRevision"])
        tokenizer = cached_snapshot(entry["convertedRepository"], entry["convertedRevision"])
        convert_f16_artifacts.convert(LOCK, name, source, tokenizer, target)
    return target, DrowseSession.from_pretrained(str(target), device="cpu", dtype=torch.float32, probes=[])


def install_packs(session: DrowseSession, model_dir: pathlib.Path) -> dict:
    """The core pack's neutral whitener, means and unit statistics, and the S-lens pack, as
    native's own (see the module docstring); the pack files linked for the page."""
    core = ARGS.core
    context = str(ARGS.context)
    sidecar = json.loads((core / context / "neutral-whitener.json").read_text())
    tensors = load_file(core / context / "neutral-whitener.safetensors")
    centered, ridge, means = {}, {}, {}
    for layer in sidecar["layer_map"]:
        eigenvalues = tensors[f"layer_{layer}.eigenvalues"].astype(np.float64)
        basis = tensors[f"layer_{layer}.basis"].astype(np.float64)
        if basis.shape[0] != eigenvalues.shape[0]:
            basis = basis.T
        centered[layer] = (np.sqrt(eigenvalues.shape[0] * eigenvalues)[:, None] * basis).astype(np.float32)
        ridge[layer] = float(sidecar["ridge_per_layer"][str(layer)])
        means[layer] = tensors[f"layer_{layer}.mean"].astype(np.float32).reshape(-1)
    whitener = LayerWhitener(_core.Whitener.from_factors(centered, ridge, means))
    neutral_means = {layer: torch.from_numpy(mean.copy()) for layer, mean in means.items()}

    stats_sidecar = json.loads((core / "neutral-statistics.json").read_text())
    statistics = load_file(core / stats_sidecar["tensor_file"])
    n_layers = int(stats_sidecar["model_layer_count"])
    head_shape = stats_sidecar["shapes"]["head_mean"]
    unit_stats = UnitStats(
        layers={
            layer: LayerUnitStats(
                neuron_mean=torch.from_numpy(statistics["neuron_mean"].reshape(n_layers, -1)[layer].copy()),
                neuron_scale=torch.from_numpy(statistics["neuron_scale"].reshape(n_layers, 2, -1)[layer].copy()),
                head_mean=torch.from_numpy(statistics["head_mean"].reshape(head_shape)[layer].copy()),
                head_scale=torch.from_numpy(statistics["head_scale"].reshape(n_layers, -1)[layer].copy()),
            )
            for layer in range(n_layers)
        },
        n_documents=int(stats_sidecar["n_documents"]),
    )

    class PackNeutral(NeutralBaseline):
        def ensure(self, *_args, **_kwargs):
            return None

        def require_means(self):
            return neutral_means

        @property
        def means(self):
            return neutral_means

        @property
        def resident_whitener(self):
            return whitener

        def whitener(self, *_args, **_kwargs):
            return whitener

        @property
        def unit_stats(self):
            return unit_stats

        @property
        def units_unavailable(self):
            return None

    session._neutral.__class__ = PackNeutral
    session._geometry_instrument._ensure_whitener = lambda: whitener
    session._geometry_instrument.adopt_whitener(whitener)

    # The S read's centring: the pack's out (and mid) means. The lens instrument took the
    # neutral baseline's bound `site_means` at construction, so it is replaced there.
    site = {
        key: {layer: torch.from_numpy(statistics[f"{key}_mean"].reshape(n_layers, -1)[layer].copy()) for layer in range(n_layers)}
        for key in ("out", "mid")
    }
    instrument = session.lens
    instrument._neutral_means = lambda name: site[name]
    # Likewise its whitener (an slens/ atom's profile is its footprint raised through it).
    instrument._whitener = lambda *_args, **_kwargs: whitener
    instrument._centre_stacks.clear() if hasattr(instrument._centre_stacks, "clear") else None

    # The S lens from the pack, through native's loader; the instrument's refresh keeps it (there
    # is no active S source on disk to reconcile with).
    slens = ARGS.slens / "packs" / "slens"
    manifest = json.loads((slens / "manifest.json").read_text())
    loaded = _load_lens_at(session.model_id, slens, manifest, label="S-lens pack")
    if loaded is None:
        raise SystemExit("the S-lens pack did not load")
    refresh = instrument._refresh

    def kept_refresh(*, load: bool, family: str = "R") -> bool:
        if family == "S":
            return instrument.input_runtime.lens is not None
        return refresh(load=load, family=family)

    instrument._refresh = kept_refresh
    instrument.adopt_input(*loaded)

    # The pack's S embedding statistics over the loaded model's own embedding rows.
    from drowse.model.anatomy import model_anatomy

    record = json.loads((slens / "embedding-statistics.json").read_text())
    embedding = load_file(slens / record["tensor_file"])
    words = np.fromfile(slens / record["mask_file"], dtype="<u4")
    rows = int(record["vocab_rows"])
    keep = ((words[np.arange(rows) >> 5] >> (np.arange(rows) & 31).astype(np.uint32)) & 1).astype(bool)
    anatomy = model_anatomy(session.model)
    weight = anatomy.embed.weight
    if int(weight.shape[0]) != rows:
        raise SystemExit(f"the pack's mask covers {rows} rows, the model's embedding {int(weight.shape[0])}")
    instrument._embeddings = TokenEmbeddings(
        weight, float(record["embedding_scale"]), torch.from_numpy(keep),
        torch.from_numpy(embedding["mean_E"].copy()), torch.from_numpy(embedding["sigma_E"].copy()),
        int(keep.sum()), record["mask"]["source"], record["mask"]["detail"],
    )
    instrument._embeddings_counts = instrument._token_counts()

    # The pack files, flat, beside the reference (the page's server serves one directory level).
    for path in (core / "neutral-statistics.json", core / stats_sidecar["tensor_file"]):
        link(model_dir / f"core-{path.name}", path)
    for path in (core / context).glob("neutral-whitener.*"):
        link(model_dir / f"core-{path.name}", path)
    for path in slens.iterdir():
        if path.name.startswith(("out.", "embedding-statistics.", "manifest.json", "pack.json")):
            link(model_dir / f"slens-{path.name}", path)
    return {
        "embedding_scale_native": float(anatomy.embed_scale),
        "embedding_scale_pack": float(record["embedding_scale"]),
        "whitener_vs_out_mean": max(
            float(np.abs(means[layer] - statistics["out_mean"].reshape(n_layers, -1)[layer]).max()) for layer in means
        ),
        "s_layers": [int(layer) for layer in loaded[0].layers("out")],
        "mask_kept": int(keep.sum()),
    }


def scalar(reading) -> dict:
    return reading.to_dict() if hasattr(reading, "to_dict") else dict(reading)


def run(session: DrowseSession, case_id: str, model_dir: pathlib.Path, s_layers: list[int], chat: bool,
        expression: str | None = None) -> dict:
    """One greedy generation with the probes attached: see the module docstring."""
    model = session.model
    manager = session._steering
    blocks = session._layers
    fed: list[list[int]] = []
    rows: list[np.ndarray] = []
    current: dict[int, torch.Tensor] = {}
    scores: list[dict | None] = []
    sources: list[str] = []
    hooked: list[np.ndarray] = []

    def pre(_module, args, kwargs):
        x = kwargs.get("input_ids", args[0] if args else None)
        fed.append([int(t) for t in x[0].tolist()])
        current.clear()

    capture = session.lens._capture
    seen: dict[int, object] = {}

    def post(_module, _args, _kwargs, _out):
        # Native's own capture of this forward's block outputs (what its S read and gates read,
        # after the forward's steering writes), where the capture took this forward; else the
        # block hooks' rows.
        latest = capture.latest_per_layer()
        fresh = all(layer in latest and latest[layer] is not seen.get(layer) for layer in s_layers)
        seen.update({layer: latest.get(layer) for layer in s_layers})
        source = "capture" if fresh else "hooks"
        sources.append(source)
        rows.append(np.stack([
            (latest[layer].reshape(-1).to(torch.float32).cpu() if fresh else current[layer]).numpy() for layer in s_layers
        ]))
        hooked.append(np.stack([current[layer].numpy() for layer in s_layers]))

    def block_hook(layer):
        def hook(_module, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            current[layer] = h[0, -1].detach().to(torch.float32).cpu().clone()
        return hook

    handles = [model.register_forward_pre_hook(pre, with_kwargs=True), model.register_forward_hook(post, with_kwargs=True)]
    handles += [blocks[layer].register_forward_hook(block_hook(layer)) for layer in s_layers]
    begin = manager.begin_forward

    def recording_begin(**kwargs):
        begin(**kwargs)
        s = kwargs.get("scores")
        scores.append(None if s is None else {k: float(v) for k, v in dict(s).items()})

    manager.begin_forward = recording_begin
    events = []
    program = None
    try:
        sampling = SamplingConfig(temperature=0, max_tokens=ARGS.max_tokens)
        kwargs = {"raw": not chat, "stateless": True, "sampling": sampling}
        if chat:
            kwargs["thinking"] = False

        def generate():
            stream = session.generate_stream(ARGS.prompt, live_scores=True, live_readouts=True, **kwargs)
            for event in stream:
                events.append(event)
            return stream.result

        if expression is None:
            result = generate()
        else:
            with session.steering(expression):
                program = manager.plan.program
                result = generate()
    finally:
        del manager.begin_forward
        for handle in handles:
            handle.remove()
    tokens = [int(t) for t in result.tokens]
    hidden = np.stack(rows).astype(np.float32)
    hidden.tofile(model_dir / f"hidden-{case_id}.bin")
    # Native's S read of each forward's rows: the reading the forward that sampled a token makes.
    instrument = session.lens
    specs = {name: spec for name, spec in instrument.probes.items()}
    slens_rows = []
    for forward in range(len(rows)):
        latest = {layer: torch.from_numpy(hidden[forward, index].copy()) for index, layer in enumerate(s_layers)}
        slens_rows.append({name: scalar(r) for name, r in instrument._input_readings(specs, latest).items()})
    token_rows = []
    for event in events:
        measurements = event.measurements or {}
        units = ((measurements.get("instruments") or {}).get("units") or {}).get("readings")
        token_rows.append({
            "token_id": int(event.token_id), "index": int(event.index), "raw_index": event.raw_index,
            "text": event.text, "units": units, "scores": measurements.get("scores"),
        })
    return {
        "id": case_id, "expr": expression or "", "tokens": tokens, "text": result.text, "ids": fed,
        "scores": scores if expression else [], "forwards": len(rows),
        "program_json": None if program is None else program.to_json(),
        "token_rows": token_rows, "slens": slens_rows, "row_sources": sources,
        "hook_vs_capture": float(max(np.abs(a - b).max() for a, b in zip(rows, hooked))),
        "aggregate": result.measurements,
    }


def main() -> None:
    started = time.time()
    name = ARGS.model
    chat = lock_model(name).get("modelType") != "base"
    model_dir, session = load_session(name)
    packs = install_packs(session, model_dir)
    s_layers = packs["s_layers"]
    n_layers = len(session._layers)
    info = session.model_info
    words = ARGS.words.split(",")
    for word in words:
        session._roster.attach(f"slens/{word}", as_name=word)
    unit_layer = n_layers // 2
    unit_probes = {"nrn": f"neuron/L{unit_layer}n7", "hd": f"head/L{unit_layer}h1"}
    for probe_name, selector in unit_probes.items():
        session._roster.attach(selector, as_name=probe_name)
    session.units.set_live(True)
    # Each unit's reading scale as native's tap divides by it.
    from drowse.naming import parse_unit_ref
    from drowse.units.instrument import UnitsInstrument

    runtime = session.units.runtime
    scales = runtime.scales(stats=runtime.stats())
    unit_scales = {}
    for probe_name, selector in unit_probes.items():
        namespace, _, text = selector.partition("/")
        ref = runtime.check(parse_unit_ref(namespace, text))
        unit_scales[probe_name] = [float(v) for v in UnitsInstrument._scale(scales, ref).float().reshape(-1).tolist()]
    instrument = session.lens
    slens_probes = {word: int(instrument.probes[word]["token_id"]) for word in words}

    cases = [run(session, "plain", model_dir, s_layers, chat)]
    print(f"{name} plain: {cases[0]['text']!r}", flush=True)
    gate_word = words[0]
    values = [row[gate_word]["value"] for row in cases[0]["slens"][: len(cases[0]["tokens"])]]
    threshold = round(stats_module.median(values), 4)
    expression = f"{ARGS.alpha:g} slens/{ARGS.atom}@when:{gate_word}>{threshold:g}"
    steered = run(session, "steered", model_dir, s_layers, chat, expression)
    print(f"{name} steered ({expression}): {steered['text']!r}", flush=True)
    cases.append(steered)

    # The atom's raw footprint K_L ẽ_v (native register_input_direction's read) and its raised
    # profile, as the steered program composed it.
    lens = instrument.input_runtime.lens
    embeddings = instrument._embeddings
    atom_id = instrument.resolve_token(ARGS.atom, family="S")
    with torch.inference_mode():
        footprint = embeddings.centred([atom_id])[0].cpu()
        raw = np.stack([lens.footprint(footprint, layer, "out").numpy() for layer in s_layers]).astype(np.float32)
    raw.tofile(model_dir / "atom-raw.bin")
    profile = session._registry.profiles.get(f"slens/{ARGS.atom}")
    raised_layers = []
    if profile is not None:
        tensors = profile.tensors if hasattr(profile, "tensors") else profile
        raised_layers = sorted(int(layer) for layer in tensors)
        np.stack([tensors[layer].detach().float().cpu().numpy() for layer in raised_layers]).astype(np.float32).tofile(
            model_dir / "atom-raised.bin")
    reference = {
        "model": name, "prompt": ARGS.prompt, "chat": chat, "thinking": False if chat else None,
        "vocab": int(session.model.config.vocab_size) if hasattr(session.model.config, "vocab_size") else None,
        "hidden_size": int(info["hidden_dim"]), "n_layers": n_layers,
        "packs": packs, "s_layers": s_layers, "context": ARGS.context,
        "unit_probes": unit_probes, "unit_scales": unit_scales,
        "slens_probes": slens_probes,
        "atom": {"word": ARGS.atom, "token_id": int(atom_id), "raised_layers": raised_layers},
        "gate": {"probe": gate_word, "threshold": threshold, "alpha": ARGS.alpha},
        "prompt_ids": cases[0]["ids"][0],
        "cases": cases,
    }
    (model_dir / "units-reference.json").write_text(json.dumps(reference, default=float))
    session.close()
    print(f"{name}: units reference in {time.time() - started:.1f}s", flush=True)


main()
