#!/usr/bin/env python3
"""One hosted model's ``safetensors-f16`` artifacts, converted from its source checkpoint.

melatonin reads Hugging Face's own layout for an f16 model (``MODEL_FILE_LAYOUT`` in drowse's
``webui/src/lib/runtime/modelFiles.ts``): ``config.json``, one ``model.safetensors`` whose
every tensor is F16, the tokenizer files and, when the source has one,
``generation_config.json``.  This tool writes that directory for one runtime-lock entry
(``browser-runtime/runtime-lock.json``, schema 3) from two local snapshots:

- ``--source``: the lock's ``sourceRepository`` at ``sourceRevision``.  ``config.json`` and
  ``generation_config.json`` are copied byte for byte.  Every floating tensor of its
  ``model.safetensors`` (or index-named shards) is cast to F16 under its Hugging Face name;
  the attention mask buffers and rotary caches some checkpoints store are dropped
  (``DROPPED_SUFFIXES``), since melatonin builds them itself and ``masked_bias`` (-1e9 in some
  checkpoints) does not fit F16.  A value that is not finite after the cast refuses the model;
  the largest magnitude, and how many non-zero values the cast flushed to zero, are reported.
- ``--tokenizer``: a snapshot of the lock's ``convertedRepository`` that holds the published
  tokenizer files (the revision the MLC catalog served).  ``tokenizer.json``,
  ``tokenizer_config.json`` and, when the lock names one, ``chat_template.jinja`` are copied
  byte for byte after their digests are checked against the lock, so the converted model
  tokenizes exactly as the published one did.

Beside the model files it writes ``lock-entry.json``: the files (path, role, bytes, sha256),
the ``weightsSha256`` they imply, the model identity (contracts.ts ``ModelIdentity``) and its
digest, and the conversion report.  ``webui/scripts/publish-hosted-model.mjs`` validates the
directory and uploads it (without ``lock-entry.json``); ``prepare-hosted-candidate-lock.mjs``
fills the lock entry from the uploaded revision.

``--logit-check`` loads the source checkpoint in transformers at fp32, then the same model
with the converted F16 weights upcast to fp32, and reports the largest logit difference over
a fixed prompt: what rounding the weights to F16 costs, before any runtime arithmetic.

Nothing is downloaded or uploaded here; run Python that reads downloads with ``-I``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

WEIGHT_FORMAT = "safetensors-f16"
WIRE_FORMAT = "melatonin-hook-program-v1"
LOCK_SCHEMA_VERSION = 3
ENTRY_SCHEMA_VERSION = 1

#: Buffers some checkpoints store that are not weights: causal masks (bool or float, and
#: ``masked_bias``, a large negative scalar), and rotary inverse frequencies.
DROPPED_SUFFIXES = (
    ".attn.bias",
    ".attn.masked_bias",
    ".attention.bias",
    ".attention.masked_bias",
    "rotary_emb.inv_freq",
)

#: Hugging Face config keys for the residual width and the layer count, by family.
HIDDEN_SIZE_KEYS = ("hidden_size", "n_embd", "d_model")
LAYER_COUNT_KEYS = ("num_hidden_layers", "n_layer", "num_layers")

#: Roles as ``MODEL_FILE_LAYOUT`` names them; ``weightsSha256`` covers the first three.
ROLES = {
    "config.json": "configuration",
    "model.safetensors": "weight",
    "tokenizer.json": "tokenizer",
    "tokenizer_config.json": "tokenizer_config",
    "chat_template.jinja": "chat_template",
    "generation_config.json": "generation_config",
}
WEIGHT_ROLES = ("configuration", "weight_manifest", "weight")

#: The prompt ``--logit-check`` reads, tokenized with the model's own tokenizer.
CHECK_PROMPT = (
    "The lighthouse keeper counted the ships that passed in the night, and wrote each name "
    "in a ledger bound in green cloth."
)


class ConversionError(Exception):
    """The source, tokenizer or lock does not make a valid f16 model directory."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collation_key(key: str) -> tuple[str, str]:
    # JavaScript's `localeCompare` (the catalog's canonical JSON) orders letters before case;
    # every key here is ASCII camelCase, where this key agrees with it.
    return (key.casefold(), key)


def canonical_json(value: Any) -> str:
    """The catalog's canonical JSON (``canonicalJson`` in ``hosted-runtime-identity.mjs``)."""
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: _collation_key(item[0]))
        return "{" + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{canonical_json(v)}" for k, v in items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical_json(entry) for entry in value) + "]"
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer() and math.isfinite(value):
        return str(int(value))
    return json.dumps(value)


def digest_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def weights_sha256(files: list[dict[str, Any]]) -> str:
    """``weightsSha256``: the digest of the path-sorted ``{path, sha256}`` list of the
    configuration, weight manifest and weight files."""
    entries = sorted(
        ({"path": f["path"], "sha256": f["sha256"]} for f in files if f["role"] in WEIGHT_ROLES),
        key=lambda entry: entry["path"],
    )
    return digest_canonical(entries)


def lock_model(lock: dict[str, Any], model_id: str) -> dict[str, Any]:
    if lock.get("schemaVersion") != LOCK_SCHEMA_VERSION:
        raise ConversionError(f"runtime lock schema {lock.get('schemaVersion')!r} is not {LOCK_SCHEMA_VERSION}")
    for entry in lock.get("models", []):
        if entry.get("id") == model_id:
            if entry.get("weightFormat") != WEIGHT_FORMAT:
                raise ConversionError(f"{model_id} is locked as {entry.get('weightFormat')!r}, not {WEIGHT_FORMAT}")
            return entry
    raise ConversionError(f"unknown runtime-lock model {model_id}")


def _config_value(config: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in config:
            return config[key]
    text = config.get("text_config")
    if isinstance(text, dict):
        return _config_value(text, keys)
    return None


def check_config(config_path: Path, model: dict[str, Any]) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != model["architecture"]:
        raise ConversionError(
            f"{model['id']} config.json model_type {config.get('model_type')!r} is not the lock's {model['architecture']!r}"
        )
    hidden = _config_value(config, HIDDEN_SIZE_KEYS)
    layers = _config_value(config, LAYER_COUNT_KEYS)
    if hidden != model["hiddenSize"] or layers != len(model["layerMap"]):
        raise ConversionError(
            f"{model['id']} config.json shape (hidden {hidden}, {layers} layers) differs from the lock "
            f"(hidden {model['hiddenSize']}, {len(model['layerMap'])} layers)"
        )
    return config


def source_weight_files(source: Path) -> list[Path]:
    index = source / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        shards = sorted(set(weight_map.values()))
        if not shards:
            raise ConversionError(f"{index} names no shards")
        return [source / shard for shard in shards]
    single = source / "model.safetensors"
    if single.is_file():
        return [single]
    raise ConversionError(f"{source} has no model.safetensors (or index); .bin checkpoints are not converted")


def convert_tensors(weight_files: list[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every floating tensor cast to F16 under its name; the report of what was dropped, the
    source dtypes and the cast's range."""
    import torch
    from safetensors import safe_open

    tensors: dict[str, Any] = {}
    dropped: list[str] = []
    source_dtypes: dict[str, int] = {}
    max_abs = 0.0
    max_abs_tensor = None
    flushed = 0
    parameters = 0
    for path in weight_files:
        with safe_open(str(path), framework="pt") as handle:
            for name in handle.keys():
                if name.endswith(DROPPED_SUFFIXES):
                    dropped.append(name)
                    continue
                if name in tensors:
                    raise ConversionError(f"tensor {name} appears in more than one shard")
                tensor = handle.get_tensor(name)
                source_dtypes[str(tensor.dtype).removeprefix("torch.")] = source_dtypes.get(
                    str(tensor.dtype).removeprefix("torch."), 0
                ) + 1
                if not tensor.is_floating_point():
                    raise ConversionError(f"tensor {name} is {tensor.dtype}, not a floating weight")
                wide = tensor.to(torch.float32)
                if not bool(torch.isfinite(wide).all()):
                    raise ConversionError(f"tensor {name} is not finite in the source")
                half = wide.to(torch.float16)
                if not bool(torch.isfinite(half).all()):
                    worst = float(wide.abs().max())
                    raise ConversionError(f"tensor {name} does not fit F16 (|w| up to {worst:.6g})")
                magnitude = float(wide.abs().max()) if wide.numel() else 0.0
                if magnitude > max_abs:
                    max_abs, max_abs_tensor = magnitude, name
                flushed += int(((half == 0) & (wide != 0)).sum())
                parameters += half.numel()
                tensors[name] = half.contiguous()
    if not tensors:
        raise ConversionError("the source has no weight tensors")
    report = {
        "tensorCount": len(tensors),
        "parameterCount": parameters,
        "sourceDtypes": dict(sorted(source_dtypes.items())),
        "droppedTensors": sorted(dropped),
        "maxAbsWeight": max_abs,
        "maxAbsWeightTensor": max_abs_tensor,
        "flushedToZero": flushed,
    }
    return tensors, report


def copy_checked(source: Path, target: Path, expected: str | None, label: str) -> None:
    if not source.is_file():
        raise ConversionError(f"{label}: {source} is missing")
    actual = sha256_file(source)
    if expected is not None and actual != expected:
        raise ConversionError(f"{label}: {source.name} is {actual}, the lock has {expected}")
    shutil.copyfile(source, target)


def model_identity(model: dict[str, Any], weights: str, wire_format: str) -> dict[str, Any]:
    """contracts.ts ``ModelIdentity`` (``lockedModelIdentity`` in hosted-runtime-identity.mjs)."""
    return {
        "sourceModel": model["sourceRepository"],
        "sourceRevision": model["sourceRevision"],
        "weightFormat": WEIGHT_FORMAT,
        "weightsSha256": weights,
        "tokenizerSha256": model["tokenizerSha256"],
        "tokenizerConfigSha256": model["tokenizerConfigSha256"],
        "chatTemplateSha256": model.get("chatTemplateSha256"),
        "wireFormat": wire_format,
        "hiddenSize": model["hiddenSize"],
        "layerMap": list(model["layerMap"]),
    }


def logit_check(source: Path, output: Path, tokenizer_json: Path, prompt_ids: list[int] | None = None) -> dict[str, Any]:
    """transformers at fp32 on the source weights against the converted F16 weights upcast to
    fp32, on ``CHECK_PROMPT``: the largest and mean absolute logit difference, and how often
    the top token agrees.  Both load through ``from_pretrained``, so tensor names resolve as
    they do for the source; a weight the converted file lacks fails the check."""
    import torch
    from transformers import AutoModelForCausalLM

    if prompt_ids is None:
        from tokenizers import Tokenizer

        prompt_ids = Tokenizer.from_file(str(tokenizer_json)).encode(CHECK_PROMPT).ids
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    logits = []
    for directory in (source, output):
        model, info = AutoModelForCausalLM.from_pretrained(
            str(directory), dtype=torch.float32, output_loading_info=True
        )
        missing = sorted(info.get("missing_keys", []))
        mismatched = info.get("mismatched_keys", [])
        if missing or mismatched:
            raise ConversionError(f"{directory} leaves weights unloaded: {(missing + list(mismatched))[:5]}")
        model.eval()
        with torch.no_grad():
            logits.append(model(input_ids=ids).logits[0].float())
    expected, actual = logits
    difference = (actual - expected).abs()
    return {
        "promptTokens": len(prompt_ids),
        "maxAbsLogitDiff": float(difference.max()),
        "meanAbsLogitDiff": float(difference.mean()),
        "maxAbsReferenceLogit": float(expected.abs().max()),
        "top1Agreement": float((actual.argmax(-1) == expected.argmax(-1)).float().mean()),
    }


def convert(
    lock: dict[str, Any],
    model_id: str,
    source: Path,
    tokenizer: Path,
    output: Path,
    *,
    check_logits: bool = False,
    prompt_ids: list[int] | None = None,
) -> dict[str, Any]:
    from safetensors.torch import save_file

    model = lock_model(lock, model_id)
    if output.exists() and any(output.iterdir()):
        raise ConversionError(f"{output} is not empty")
    check_config(source / "config.json", model)
    tensors, report = convert_tensors(source_weight_files(source))
    output.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(source / "config.json", output / "config.json")
        if (source / "generation_config.json").is_file():
            shutil.copyfile(source / "generation_config.json", output / "generation_config.json")
        copy_checked(tokenizer / "tokenizer.json", output / "tokenizer.json", model["tokenizerSha256"], model_id)
        copy_checked(
            tokenizer / "tokenizer_config.json", output / "tokenizer_config.json", model["tokenizerConfigSha256"], model_id
        )
        if model.get("chatTemplateSha256") is not None:
            copy_checked(
                tokenizer / "chat_template.jinja", output / "chat_template.jinja", model["chatTemplateSha256"], model_id
            )
        save_file(tensors, str(output / "model.safetensors"), metadata={"format": "pt"})
        files = [
            {"path": path.name, "role": ROLES[path.name], "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in sorted(output.iterdir())
            if path.name in ROLES
        ]
        weights = weights_sha256(files)
        identity = model_identity(model, weights, lock.get("wireFormat", WIRE_FORMAT))
        if check_logits:
            report["logitCheck"] = logit_check(source, output, output / "tokenizer.json", prompt_ids)
        entry = {
            "schemaVersion": ENTRY_SCHEMA_VERSION,
            "id": model_id,
            "weightFormat": WEIGHT_FORMAT,
            "sourceRepository": model["sourceRepository"],
            "sourceRevision": model["sourceRevision"],
            "convertedRepository": model["convertedRepository"],
            "weightsSha256": weights,
            "tokenizerSha256": model["tokenizerSha256"],
            "tokenizerConfigSha256": model["tokenizerConfigSha256"],
            "chatTemplateSha256": model.get("chatTemplateSha256"),
            "hiddenSize": model["hiddenSize"],
            "layerMap": list(model["layerMap"]),
            "files": files,
            "modelIdentity": identity,
            "modelIdentitySha256": digest_canonical(identity),
            "conversion": report,
        }
        (output / "lock-entry.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_id", help="runtime-lock model id (a safetensors-f16 entry)")
    parser.add_argument("--source", type=Path, required=True, help="snapshot of sourceRepository at sourceRevision")
    parser.add_argument("--tokenizer", type=Path, required=True, help="snapshot holding the published tokenizer files")
    parser.add_argument("--output", type=Path, required=True, help="empty or missing output directory")
    parser.add_argument(
        "--runtime-lock",
        type=Path,
        default=Path(__file__).resolve().parent / "runtime-lock.json",
        help="the runtime lock (default: browser-runtime/runtime-lock.json)",
    )
    parser.add_argument("--logit-check", action="store_true", help="compare fp32 logits against the F16 weights")
    args = parser.parse_args(argv)
    lock = json.loads(args.runtime_lock.read_text(encoding="utf-8"))
    try:
        entry = convert(lock, args.model_id, args.source, args.tokenizer, args.output, check_logits=args.logit_check)
    except ConversionError as error:
        print(f"convert_f16_artifacts: {error}", file=sys.stderr)
        return 1
    report = entry["conversion"]
    weight = next(f for f in entry["files"] if f["role"] == "weight")
    print(
        f"{entry['id']}: {report['tensorCount']} tensors, {report['parameterCount']:,} parameters, "
        f"model.safetensors {weight['bytes']:,} bytes; max |w| {report['maxAbsWeight']:.6g} "
        f"({report['maxAbsWeightTensor']}), {report['flushedToZero']} values flushed to zero; "
        f"dropped {len(report['droppedTensors'])}"
    )
    print(f"  weightsSha256 {entry['weightsSha256']}")
    print(f"  modelIdentitySha256 {entry['modelIdentitySha256']}")
    if "logitCheck" in report:
        check = report["logitCheck"]
        print(
            f"  logits fp32 vs f16 weights: max |Δ| {check['maxAbsLogitDiff']:.4g} "
            f"(mean {check['meanAbsLogitDiff']:.3g}, max |logit| {check['maxAbsReferenceLogit']:.4g}), "
            f"top-1 agreement {check['top1Agreement']:.3f} over {check['promptTokens']} tokens"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
