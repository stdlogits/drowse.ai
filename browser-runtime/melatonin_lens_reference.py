#!/usr/bin/env python3
"""Native drowse references for the melatonin live R-lens and SAE readouts
(webui/scripts/melatonin-model-check.mjs --readouts).

Models are runtime-lock ids, loaded as melatonin_parity_reference.py loads them: an f16 model from
the converted artifact (``--artifact ID=DIR`` links an existing one, else it is converted from the
lock source), an mlc-q4f32_1 model from the published repository through ``mlc_q4_torch``'s fp32
oracle. Each model's instrument packs come from ``--packs DIR`` (``lens-SHORT/packs/jlens``,
``sae-SHORT/packs/sae``, as the catalog revision's ``hf download`` lays them out).

One greedy generation of the parity prompt, unsteered: every forward's last-position residual after
each block (``resid_post``) goes to ``hidden.bin`` (``[forwards, layers, d]`` f32), and from those
rows the readouts native serves live, computed with native's own helpers:

* R lens (every fitted ``out`` layer): ``transport_rows`` (``J h``), the model's ``LogitReadout``,
  ``readout_probabilities``; per layer ``topk_probabilities`` (width 8); the aggregate
  ``aggregate_readout_tensors_from_probabilities`` with ``depths = l / (n_layers - 1)``; and the
  ``jlens/`` probes' readings (``mean_token_probability`` over the fitted layers, depth from
  ``_depth_moments``).
* SAE (numpy from the pack, which native cannot load as a local SAE): ``pre = (h - b_dec·apply) @
  W_enc + b_enc``, JumpReLU or ReLU, the top 8 raw activations, and two ``sae/`` probes' values
  (``raw / max_act`` with a positive ``max_act``, else ``raw``).

The pack files the browser reads are linked flat beside the references (``jlens-out.layer-N``,
``sae.safetensors``).

Usage: melatonin_lens_reference.py OUT --packs PACKS [--artifact ID=DIR] MODEL_ID ...
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

ARGS = argparse.ArgumentParser(description="Native references for melatonin-model-check --readouts.")
ARGS.add_argument("out", type=pathlib.Path)
ARGS.add_argument("models", nargs="+")
ARGS.add_argument("--packs", type=pathlib.Path, required=True)
ARGS.add_argument("--artifact", action="append", default=[], help="ID=DIR: an existing f16 artifact to link")
ARGS.add_argument("--max-tokens", type=int, default=24)
ARGS.add_argument("--width", type=int, default=8)
ARGS = ARGS.parse_args()
OUT = ARGS.out.resolve()
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "browser-runtime"))
os.environ.setdefault("DROWSE_HOME", str(OUT / "drowse-home"))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

from drowse.generation.sampling import SamplingConfig  # noqa: E402
from drowse.lens.jlens import (  # noqa: E402
    _depth_moments,
    aggregate_readout_tensors_from_probabilities,
    readout_probabilities,
    topk_probabilities,
    transport_rows,
)
from drowse.model.readout import LogitReadout  # noqa: E402
from drowse.session.session import DrowseSession  # noqa: E402

LOCK = json.loads((ROOT / "browser-runtime" / "runtime-lock.json").read_text(encoding="utf-8"))
PROMPT = "Hello there, how are you doing today?"
#: Pack directory names under --packs, by runtime-lock id.
SHORT = {"gemma3-270m-instruct": "gemma3-270m", "gemma3-1b-instruct": "gemma3-1b", "qwen3-1.7b": "qwen3-1.7b"}
#: jlens probe words, the first three the pack's curated vocabulary holds.
PROBE_WORDS = ["good", "happy", "well", "fine", "doing", "great", "day", "today", "you"]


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


def link_dir(source: pathlib.Path, target: pathlib.Path, *, weights_only: bool = False) -> None:
    """Link ``source``'s files into ``target`` (``weights_only``: the checkpoint and tokenizer,
    not another harness's references)."""
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if weights_only and (path.suffix == ".bin" or path.name.endswith("reference.json") or path.name == "units.json"):
            continue
        if path.is_file() and not (target / path.name).exists():
            (target / path.name).symlink_to(path.resolve())


def session_for(name: str) -> tuple[pathlib.Path, DrowseSession]:
    entry = lock_model(name)
    target = OUT / f"model-{name}"
    if entry["weightFormat"] == "mlc-q4f32_1":
        import mlc_q4_torch
        from transformers import AutoTokenizer

        snapshot = cached_snapshot(entry["convertedRepository"], entry["convertedRevision"])
        link_dir(snapshot, target)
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
    artifacts = dict(item.split("=", 1) for item in ARGS.artifact)
    if name in artifacts:
        link_dir(pathlib.Path(artifacts[name]), target, weights_only=True)
    elif not (target / "model.safetensors").exists():
        import convert_f16_artifacts

        source = cached_snapshot(entry["sourceRepository"], entry["sourceRevision"])
        tokenizer = cached_snapshot(entry["convertedRepository"], entry["convertedRevision"])
        convert_f16_artifacts.convert(LOCK, name, source, tokenizer, target)
    return target, DrowseSession.from_pretrained(str(target), device="cpu", dtype=torch.float32, probes=[])


def generate(session, max_tokens: int, chat: bool) -> tuple[list[int], np.ndarray, list[list[int]]]:
    """Greedy tokens and every forward's last-position block outputs ``[forwards, layers, d]``."""
    layers = session._layers
    rows: list[list[np.ndarray | None]] = []
    ids: list[list[int]] = []

    def pre(_mod, args, kwargs):
        x = kwargs.get("input_ids", args[0] if args else None)
        ids.append([int(t) for t in x[0].tolist()])
        rows.append([None] * len(layers))

    def keep(index):
        def hook(_mod, _args, out):
            hidden = out[0] if isinstance(out, tuple) else out
            rows[-1][index] = hidden[0, -1].detach().float().cpu().numpy().copy()
        return hook

    handles = [session.model.register_forward_pre_hook(pre, with_kwargs=True)]
    handles += [layer.register_forward_hook(keep(i)) for i, layer in enumerate(layers)]
    try:
        result = session.generate(
            PROMPT, raw=not chat, stateless=True, sampling=SamplingConfig(temperature=0, max_tokens=max_tokens),
        )
    finally:
        for handle in handles:
            handle.remove()
    hidden = np.stack([np.stack(row) for row in rows]).astype(np.float32)
    return [int(t) for t in result.first.tokens], hidden, ids


def lens_reference(session, pack: pathlib.Path, hidden: np.ndarray, probes: list[dict], width: int) -> list[dict]:
    """Native's live lens step over every fitted out layer, per forward."""
    fitted = sorted(int(p.name.split("-")[1].split(".")[0]) for p in pack.glob("out.layer-*.safetensors"))
    jacobians = torch.stack([
        torch.from_numpy(load_file(str(pack / f"out.layer-{layer}.safetensors"))[f"layer_{layer}"]) for layer in fitted
    ])
    readout = LogitReadout(session.model)
    n_layers = len(session._layers)
    depths = [layer / max(n_layers - 1, 1) for layer in fitted]
    depth_column = torch.tensor(depths, dtype=torch.float32).reshape(-1, 1)
    out = []
    with torch.no_grad():
        for forward in hidden:
            h = torch.from_numpy(forward[fitted])
            logits = readout(transport_rows(jacobians, h))
            probs = readout_probabilities(logits)
            vals, idxs = topk_probabilities(logits, width)
            agg_ids, stats = aggregate_readout_tensors_from_probabilities(probs, depths, top_k=width)
            readings = {}
            for probe in probes:
                p = probs[:, probe["token_id"]].reshape(-1, 1)
                com, spread = _depth_moments(p, depth_column)
                readings[probe["name"]] = {
                    "value": float(p.mean()),
                    "per_layer": {str(layer): float(p[i, 0]) for i, layer in enumerate(fitted)},
                    "center": float(com[0]),
                    "spread": float(spread[0]),
                }
            out.append({
                "layers": [
                    {"layer": layer, "ids": [int(v) for v in idxs[i]], "probs": [float(v) for v in vals[i]]}
                    for i, layer in enumerate(fitted)
                ],
                "aggregate": [
                    {"id": int(agg_ids[j]), "strength": float(stats[0, j]), "com": float(stats[1, j]), "spread": float(stats[2, j])}
                    for j in range(int(agg_ids.numel()))
                ],
                "readings": readings,
            })
    return out, fitted


def sae_reference(pack: pathlib.Path, hidden: np.ndarray, width: int) -> tuple[dict, list[dict], list[int]]:
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    tensors = load_file(str(pack / manifest["tensor_file"]))
    layer = int(manifest["layer"])
    apply = bool(manifest.get("apply_b_dec_to_input", False))
    rows = hidden[:, layer].astype(np.float64)
    pre = (rows - (tensors["b_dec"] if apply else 0)) @ tensors["W_enc"].astype(np.float64) + tensors["b_enc"]
    if manifest["activation"] == "jump_relu":
        acts = pre * (pre > tensors["threshold"])
    else:
        acts = np.maximum(pre, 0)
    # The two strongest features at the first forward are the probes.
    probe_ids = [int(i) for i in np.argsort(-acts[0], kind="stable")[:2]]
    out = []
    for row in acts:
        order = np.argsort(-row, kind="stable")[:width]
        out.append({
            "features": [{"id": int(i), "activation": float(row[i])} for i in order],
            "probes": {f"sae/{i}": float(row[i]) for i in probe_ids},
        })
    return {"layer": layer, "activation": manifest["activation"], "apply_b_dec_to_input": apply}, out, probe_ids


def main() -> None:
    for name in ARGS.models:
        started = time.time()
        entry = lock_model(name)
        chat = entry.get("modelType") != "base"
        model_dir, session = session_for(name)
        tokens, hidden, ids = generate(session, ARGS.max_tokens, chat)
        hidden.tofile(model_dir / "hidden.bin")
        short = SHORT.get(name)
        lens_pack = None if short is None else ARGS.packs / f"lens-{short}" / "packs" / "jlens"
        sae_pack = None if short is None else ARGS.packs / f"sae-{short}" / "packs" / "sae"
        reference = {
            "model": name, "prompt": PROMPT, "chat": chat, "tokens": tokens, "prompt_ids": ids[0],
            "forwards": int(hidden.shape[0]), "layers": int(hidden.shape[1]), "hidden_size": int(hidden.shape[2]),
            "lens": None, "sae": None, "text": {},
        }
        seen: set[int] = set(tokens)
        if lens_pack is not None and lens_pack.is_dir():
            vocabulary = json.loads((lens_pack / "browser-vocabulary.json").read_text(encoding="utf-8"))["words"]
            by_word = {item["word"]: item["token_id"] for item in vocabulary}
            words = [word for word in PROBE_WORDS if word in by_word][:3] or [item["word"] for item in vocabulary[:3]]
            probes = [{"name": f"jlens/{word}", "word": word, "token_id": int(by_word[word])} for word in words]
            rows, fitted = lens_reference(session, lens_pack, hidden, probes, ARGS.width)
            reference["lens"] = {"fitted": fitted, "probes": probes, "forwards": rows}
            for layer in fitted:
                link = model_dir / f"jlens-out.layer-{layer}.safetensors"
                if not link.exists():
                    link.symlink_to((lens_pack / f"out.layer-{layer}.safetensors").resolve())
            for row in rows:
                seen.update(i for item in row["layers"] for i in item["ids"])
                seen.update(item["id"] for item in row["aggregate"])
        if sae_pack is not None and sae_pack.is_dir():
            meta, rows, probe_ids = sae_reference(sae_pack, hidden, ARGS.width)
            reference["sae"] = {**meta, "probe_ids": probe_ids, "forwards": rows}
            link = model_dir / "sae.safetensors"
            if not link.exists():
                manifest = json.loads((sae_pack / "manifest.json").read_text(encoding="utf-8"))
                link.symlink_to((sae_pack / manifest["tensor_file"]).resolve())
        reference["text"] = {str(i): str(session.tokenizer.decode([i])) for i in sorted(seen)}
        (model_dir / "readouts-reference.json").write_text(json.dumps(reference))
        session.close()
        print(f"{name}: {len(tokens)} tokens, {hidden.shape[0]} forwards, lens {reference['lens'] is not None}, "
              f"sae {reference['sae'] is not None} in {time.time() - started:.1f}s", flush=True)


main()
