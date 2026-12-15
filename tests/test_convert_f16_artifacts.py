from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_ROOT = Path(__file__).parents[1]
_SPEC = importlib.util.spec_from_file_location("convert_f16_artifacts", _ROOT / "browser-runtime" / "convert_f16_artifacts.py")
assert _SPEC is not None and _SPEC.loader is not None
convert_f16 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(convert_f16)

VOCAB = ["<unk>", "the", "keeper", "counted", "ships", "night", "ledger", "green", "cloth", "a"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tiny_source(directory: Path, *, extra: dict[str, torch.Tensor] | None = None, dtype: torch.dtype = torch.float32) -> None:
    """A two-layer GPT-2 checkpoint as the Hub stores it, with the mask buffers old exports carry."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(7)
    config = GPT2Config(vocab_size=16, n_positions=32, n_embd=8, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1)
    model = GPT2LMHeadModel(config)
    model.save_pretrained(directory, safe_serialization=True)
    tensors = {name: tensor.to(dtype) for name, tensor in load_file(directory / "model.safetensors").items()}
    for layer in range(2):
        tensors[f"transformer.h.{layer}.attn.bias"] = torch.tril(torch.ones(1, 1, 32, 32))
        tensors[f"transformer.h.{layer}.attn.masked_bias"] = torch.tensor(-1e9)
    tensors.update(extra or {})
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})


def tiny_tokenizer(directory: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    directory.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(WordLevel({word: index for index, word in enumerate(VOCAB)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text('{"model_max_length": 32}\n')
    # A published repo also holds files the f16 layout does not ship.
    (directory / "mlc-chat-config.json").write_text("{}\n")


def tiny_lock(tokenizer: Path, **overrides: object) -> dict:
    model = {
        "id": "tiny-base",
        "modelType": "base",
        "architecture": "gpt2",
        "weightFormat": "safetensors-f16",
        "thinkingProfile": None,
        "sourceRepository": "fixture/tiny-gpt2",
        "sourceRevision": "a" * 40,
        "convertedRepository": "stdlogits/drowse-web-tiny",
        "convertedRevision": None,
        "weightsSha256": None,
        "tokenizerSha256": sha256(tokenizer / "tokenizer.json"),
        "tokenizerConfigSha256": sha256(tokenizer / "tokenizer_config.json"),
        "chatTemplateSha256": None,
        "hiddenSize": 8,
        "layerMap": [0, 1],
        "contextProfiles": [1024],
        "prefillChunkSize": 1024,
        "legacyRuntimeIdentitySha256": None,
    }
    model.update(overrides)
    return {"schemaVersion": 3, "status": "verified", "wireFormat": "melatonin-hook-program-v1", "models": [model]}


@pytest.fixture
def fixture_dirs(tmp_path: Path) -> tuple[Path, Path]:
    source, tokenizer = tmp_path / "source", tmp_path / "tokenizer"
    tiny_source(source)
    tiny_tokenizer(tokenizer)
    return source, tokenizer


def test_converts_every_weight_to_f16_and_writes_the_lock_entry(fixture_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    source, tokenizer = fixture_dirs
    output = tmp_path / "out" / "tiny-base"
    entry = convert_f16.convert(tiny_lock(tokenizer), "tiny-base", source, tokenizer, output, check_logits=True, prompt_ids=[1, 2, 3, 4, 5, 6])

    names = sorted(path.name for path in output.iterdir())
    assert names == [
        "config.json", "generation_config.json", "lock-entry.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    ]
    # Configuration and tokenizer files are the source's and the published repo's, byte for byte.
    assert (output / "config.json").read_bytes() == (source / "config.json").read_bytes()
    assert (output / "generation_config.json").read_bytes() == (source / "generation_config.json").read_bytes()
    assert (output / "tokenizer.json").read_bytes() == (tokenizer / "tokenizer.json").read_bytes()

    source_tensors = load_file(source / "model.safetensors")
    with safe_open(str(output / "model.safetensors"), framework="pt") as handle:
        converted = {name: handle.get_tensor(name) for name in handle.keys()}
        assert handle.metadata() == {"format": "pt"}
    assert all(tensor.dtype == torch.float16 for tensor in converted.values())
    kept = {name for name in source_tensors if not name.endswith(convert_f16.DROPPED_SUFFIXES)}
    assert set(converted) == kept
    for name in kept:
        assert torch.equal(converted[name], source_tensors[name].to(torch.float16))
    assert entry["conversion"]["droppedTensors"] == sorted(set(source_tensors) - kept)
    assert len(entry["conversion"]["droppedTensors"]) == 4
    assert entry["conversion"]["sourceDtypes"] == {"float32": len(kept)}
    assert entry["conversion"]["maxAbsWeight"] == max(float(source_tensors[name].abs().max()) for name in kept)

    files = {record["path"]: record for record in entry["files"]}
    assert set(files) == set(names) - {"lock-entry.json"}
    for path, record in files.items():
        assert record["bytes"] == (output / path).stat().st_size
        assert record["sha256"] == sha256(output / path)
    assert files["config.json"]["role"] == "configuration"
    assert files["model.safetensors"]["role"] == "weight"
    assert files["generation_config.json"]["role"] == "generation_config"
    # weightsSha256 covers the configuration and weights, not the tokenizer side.
    assert entry["weightsSha256"] == convert_f16.digest_canonical(
        [{"path": "config.json", "sha256": files["config.json"]["sha256"]},
         {"path": "model.safetensors", "sha256": files["model.safetensors"]["sha256"]}]
    )
    identity = entry["modelIdentity"]
    assert identity["weightsSha256"] == entry["weightsSha256"]
    assert identity["weightFormat"] == "safetensors-f16"
    assert identity["wireFormat"] == "melatonin-hook-program-v1"
    assert entry["modelIdentitySha256"] == convert_f16.digest_canonical(identity)
    assert json.loads((output / "lock-entry.json").read_text()) == entry

    check = entry["conversion"]["logitCheck"]
    assert check["promptTokens"] == 6
    assert 0 < check["maxAbsLogitDiff"] < 1e-2
    assert check["top1Agreement"] == 1.0


def test_conversion_is_reproducible(fixture_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    source, tokenizer = fixture_dirs
    lock = tiny_lock(tokenizer)
    first = convert_f16.convert(lock, "tiny-base", source, tokenizer, tmp_path / "one")
    second = convert_f16.convert(lock, "tiny-base", source, tokenizer, tmp_path / "two")
    assert first["weightsSha256"] == second["weightsSha256"]
    assert first["modelIdentitySha256"] == second["modelIdentitySha256"]


def test_sharded_bf16_source_becomes_one_f16_file(tmp_path: Path) -> None:
    source, tokenizer = tmp_path / "source", tmp_path / "tokenizer"
    tiny_source(source, dtype=torch.bfloat16)
    tiny_tokenizer(tokenizer)
    tensors = load_file(source / "model.safetensors")
    names = sorted(tensors)
    halves = {"model-00001-of-00002.safetensors": names[: len(names) // 2], "model-00002-of-00002.safetensors": names[len(names) // 2 :]}
    for shard, members in halves.items():
        save_file({name: tensors[name] for name in members}, str(source / shard), metadata={"format": "pt"})
    (source / "model.safetensors").unlink()
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {name: shard for shard, members in halves.items() for name in members}})
    )
    entry = convert_f16.convert(tiny_lock(tokenizer), "tiny-base", source, tokenizer, tmp_path / "out")
    assert [record["path"] for record in entry["files"] if record["role"] == "weight"] == ["model.safetensors"]
    assert not (tmp_path / "out" / "model.safetensors.index.json").exists()
    assert entry["conversion"]["sourceDtypes"] == {"bfloat16": entry["conversion"]["tensorCount"]}


def test_refusals_leave_no_output(fixture_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    source, tokenizer = fixture_dirs
    lock = tiny_lock(tokenizer)
    output = tmp_path / "out"

    with pytest.raises(convert_f16.ConversionError, match="tokenizer.json is .*, the lock has"):
        convert_f16.convert(tiny_lock(tokenizer, tokenizerSha256="0" * 64), "tiny-base", source, tokenizer, output)
    assert not output.exists()
    with pytest.raises(convert_f16.ConversionError, match="chat_template.jinja is missing"):
        convert_f16.convert(tiny_lock(tokenizer, chatTemplateSha256="0" * 64), "tiny-base", source, tokenizer, output)
    with pytest.raises(convert_f16.ConversionError, match="model_type 'gpt2' is not the lock's 'gpt_neox'"):
        convert_f16.convert(tiny_lock(tokenizer, architecture="gpt_neox"), "tiny-base", source, tokenizer, output)
    with pytest.raises(convert_f16.ConversionError, match=r"shape \(hidden 8, 2 layers\) differs"):
        convert_f16.convert(tiny_lock(tokenizer, layerMap=[0, 1, 2]), "tiny-base", source, tokenizer, output)
    with pytest.raises(convert_f16.ConversionError, match="locked as 'mlc-q4f32_1'"):
        convert_f16.convert(tiny_lock(tokenizer, weightFormat="mlc-q4f32_1"), "tiny-base", source, tokenizer, output)
    with pytest.raises(convert_f16.ConversionError, match="unknown runtime-lock model"):
        convert_f16.convert(lock, "other", source, tokenizer, output)
    with pytest.raises(convert_f16.ConversionError, match="schema 2 is not 3"):
        convert_f16.convert({**lock, "schemaVersion": 2}, "tiny-base", source, tokenizer, output)
    assert not output.exists()

    output.mkdir()
    (output / "stale").write_text("x")
    with pytest.raises(convert_f16.ConversionError, match="is not empty"):
        convert_f16.convert(lock, "tiny-base", source, tokenizer, output)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"transformer.h.0.mlp.big": torch.tensor([1.0, 7.0e4])}, r"does not fit F16 \(\|w\| up to 70000\)"),
        ({"transformer.h.0.mlp.nan": torch.tensor([float("nan")])}, "is not finite in the source"),
        ({"transformer.h.0.mlp.steps": torch.tensor([1, 2], dtype=torch.int64)}, "is torch.int64, not a floating weight"),
    ],
)
def test_weights_that_do_not_fit_f16_are_refused(tmp_path: Path, extra: dict, message: str) -> None:
    source, tokenizer = tmp_path / "source", tmp_path / "tokenizer"
    tiny_source(source, extra=extra)
    tiny_tokenizer(tokenizer)
    with pytest.raises(convert_f16.ConversionError, match=message):
        convert_f16.convert(tiny_lock(tokenizer), "tiny-base", source, tokenizer, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_flushed_values_are_counted(tmp_path: Path) -> None:
    source, tokenizer = tmp_path / "source", tmp_path / "tokenizer"
    tiny_source(source, extra={"transformer.h.0.mlp.tiny": torch.tensor([1e-9, 0.0, 1.0])})
    tiny_tokenizer(tokenizer)
    entry = convert_f16.convert(tiny_lock(tokenizer), "tiny-base", source, tokenizer, tmp_path / "out")
    assert entry["conversion"]["flushedToZero"] == 1


def test_canonical_json_is_the_catalogs() -> None:
    identity = {"layerMap": [0, 1], "hiddenSize": 8, "chatTemplateSha256": None, "wireFormat": "w", "weightsSha256": "x", "weightFormat": "f"}
    assert convert_f16.canonical_json(identity) == (
        '{"chatTemplateSha256":null,"hiddenSize":8,"layerMap":[0,1],"weightFormat":"f","weightsSha256":"x","wireFormat":"w"}'
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_digests_match_the_node_tools(fixture_dirs: tuple[Path, Path], tmp_path: Path) -> None:
    source, tokenizer = fixture_dirs
    entry = convert_f16.convert(tiny_lock(tokenizer), "tiny-base", source, tokenizer, tmp_path / "out")
    script = (
        "import { digestCanonical, weightsSha256 } from './hosted-runtime-identity.mjs';"
        "const entry = JSON.parse(process.argv[1]);"
        "console.log(JSON.stringify([digestCanonical(entry.modelIdentity), weightsSha256(entry.files)]));"
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script, json.dumps(entry)],
        cwd=_ROOT / "webui" / "scripts", check=True, capture_output=True, text=True,
    )
    assert json.loads(result.stdout) == [entry["modelIdentitySha256"], entry["weightsSha256"]]
