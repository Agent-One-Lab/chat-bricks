"""Tokenization of ``k2-horizon`` turns: labels and token-id splicing.

The think tag depends on the effort level a turn was sampled at, so the masked
prefix differs from turn to turn. The trained span must start right after that
turn's own tag, and spliced ``token_ids`` must directly follow the generation
prompt of the same level.
"""
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from chat_bricks import tokenize_conversations

MODEL = "IFM/K2-Horizon-7B"
END = "<|ifm|im_end|>"


@pytest.fixture(scope="module")
def tok():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL, trust_remote_code=False)
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"{MODEL} tokenizer unavailable offline: {e}")


def _tok(messages, tok, **kw):
    out = tokenize_conversations(
        [messages], tokenizer=tok, template="k2-horizon", max_length=None,
        return_reward_mask=False,
        add_generation_prompt=kw.pop("add_generation_prompt", False), **kw,
    )
    return {k: out[k][0].tolist() for k in ("input_ids", "action_mask")}


def _trained_spans(row):
    spans, current = [], []
    for token, flag in zip(row["input_ids"], row["action_mask"]):
        if flag:
            current.append(token)
        elif current:
            spans.append(current)
            current = []
    if current:
        spans.append(current)
    return spans


def test_trained_spans_start_after_each_turns_own_tag(tok):
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "reasoning_content": "deep", "reasoning_effort": "high", "content": "A1"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "reasoning_content": "quick", "reasoning_effort": "low", "content": "A2"},
    ]
    spans = [tok.decode(span) for span in _trained_spans(_tok(messages, tok))]
    assert spans == ["deep</ifm|think>A1" + END, "quick</ifm|think_faster>A2" + END]


@pytest.mark.parametrize("level,tag", [("high", "ifm|think"), ("medium", "ifm|think_fast"), ("low", "ifm|think_faster")])
def test_spliced_ids_continue_the_generation_prompt(tok, level, tag):
    sampled = tok.encode(f"THOUGHT</{tag}>Answer.", add_special_tokens=False) + [
        tok.convert_tokens_to_ids(END)
    ]
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "reasoning_content": "THOUGHT", "content": "Answer.",
         "reasoning_effort": level, "token_ids": sampled},
    ]
    prompt = _tok(messages[:1], tok, add_generation_prompt=True, reasoning_effort=level)["input_ids"]
    full = _tok(messages, tok)
    assert full["input_ids"] == prompt + sampled
    assert _trained_spans(full) == [sampled]
