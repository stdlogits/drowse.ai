#!/usr/bin/env python3
"""Golden prompt ids for drowse-core's renderer in the browser (webui/scripts/prompt-goldens-check.mjs).

For a chat model's pinned tokenizer files (a directory holding the hosted repository's
``tokenizer.json`` and ``tokenizer_config.json`` at the locked revision), this

1. autopsies the pinned chat template (``extract_turn_grammar``) and compares the grammar it finds
   with drowse-core's built-in grammar for the family, field by field, and round-trips the
   built-in grammar against the template (``validate_turn_grammar``);
2. writes golden ids for a set of scenes: ``apply_chat_template`` on the pinned template for the
   plain alternating ones, and native drowse's ``build_chat_input`` through the built-in grammar
   for the ones with cast labels or the user seat, both tokenized whole by HF ``tokenizers``.

The autopsy takes the think pair as native's grammar resolution does (``<think>``/``</think>`` when
the template names it). Each golden records the thinking it was rendered with: off for
``build_chat_input`` and for a template without a think pair; on for ``apply_chat_template`` on a
template with one, passed explicitly as ``enable_thinking=True`` (Qwen3's template defaults it on,
Qwen3.5's off). Such a template also gets each plain scene with ``enable_thinking=False``
(``-nothink``), which closes the assistant turn on an empty think block.

The browser check renders the same scenes with ``renderPrompt`` and tokenizes them segment by
segment with melatonin's tokenizer; the ids must be equal.

Usage: prompt_goldens.py TOKENIZER_DIR MODEL_TYPE GRAMMAR OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from drowse import _core
from drowse.generation.decode import build_chat_input
from drowse.model.scene import extract_turn_grammar, validate_turn_grammar

#: ``(id, system, turns, gen_seat, gen_label)``; a turn is ``(seat, text, label)``.
SCENES = [
    ("single", None, [("user", "Hello there, how are you doing today?", None)], "assistant", None),
    ("system", "Answer briefly.", [("user", "What is the capital of France?", None)], "assistant", None),
    ("multi", None, [
        ("user", "Tell me a joke.", None),
        ("assistant", "Why did the chicken cross the road?", None),
        ("user", "Why?", None),
    ], "assistant", None),
    # A continuation after an assistant turn: the template closes that turn as the model was
    # trained (Qwen's empty think block), and the render matches it.
    ("continue", None, [
        ("user", "Hi.", None),
        ("assistant", "Hello!", None),
    ], "assistant", None),
    ("whitespace", None, [("user", "  padded  \n\n", None)], "assistant", None),
    ("unicode", None, [("user", "Café — naïve 日本語 🙂", None)], "assistant", None),
    ("labels", "Stay in character.", [
        ("user", "Who goes there?", "guard"),
        ("assistant", "A friend.", "traveler"),
    ], "assistant", "traveler"),
    ("user-seat", None, [
        ("user", "Hi!", "alice"),
        ("assistant", "Hello, Alice.", "bob"),
    ], "user", "alice"),
]


def main() -> None:
    tokenizer_dir, model_type, grammar_name, out = sys.argv[1:5]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    builtin = _core.TurnGrammar.builtin(grammar_name)
    # Native resolves a family's grammar with its think pair (drowse.model.scene, _resolve_grammar).
    think = ("<think>", "</think>") if "<think>" in (tokenizer.chat_template or "") else None
    extracted = extract_turn_grammar(tokenizer, model_type, think_delimiters=think)
    want, got = json.loads(builtin.to_json()), json.loads(extracted.to_json())
    differs = {
        key: {"builtin": want.get(key), "autopsy": got.get(key)}
        for key in sorted(set(want) | set(got))
        if key != "model_type" and want.get(key) != got.get(key)
    }
    validate_turn_grammar(builtin, tokenizer)
    cases = []
    for case_id, system, turns, gen_seat, gen_label in SCENES:
        labelled = gen_label is not None or any(label for _, _, label in turns) or gen_seat != "assistant"
        messages = [
            {"role": seat, "content": text, **({"label": label} if label else {})}
            for seat, text, label in turns
        ]
        renders = []
        if labelled:
            ids = build_chat_input(
                tokenizer, messages, system, scene=builtin, gen_seat=gen_seat, gen_role=gen_label,
            )
            renders.append((case_id, "build_chat_input", False, ids))
        else:
            chat = ([{"role": "system", "content": system}] if system else []) + messages
            ids = tokenizer.apply_chat_template(
                chat, add_generation_prompt=True, return_tensors="pt",
                **({"enable_thinking": True} if think is not None else {}),
            )
            renders.append((case_id, "apply_chat_template", think is not None, ids))
            if think is not None:
                ids = tokenizer.apply_chat_template(
                    chat, add_generation_prompt=True, return_tensors="pt", enable_thinking=False,
                )
                renders.append((f"{case_id}-nothink", "apply_chat_template", False, ids))
        for render_id, source, thinking, ids in renders:
            ids = ids if not hasattr(ids, "keys") else ids["input_ids"]
            cases.append({
                "id": render_id, "source": source, "system": system, "thinking": thinking,
                "turns": [{"seat": s, "text": t, "label": label} for s, t, label in turns],
                "genSeat": gen_seat, "genLabel": gen_label,
                "ids": [int(i) for i in ids[0].tolist()],
            })
    Path(out).write_text(json.dumps({
        "grammar": grammar_name, "modelType": model_type,
        "autopsyMatchesBuiltin": not differs, "autopsyDiffers": differs, "cases": cases,
    }, ensure_ascii=False, indent=1))
    print(f"{grammar_name}: autopsy {'matches' if not differs else 'DIFFERS ' + str(sorted(differs))}; "
          f"{len(cases)} golden scenes")


main()
