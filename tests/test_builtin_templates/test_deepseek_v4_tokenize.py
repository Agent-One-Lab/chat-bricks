"""Tokenization of ``deepseek-v4`` thinking turns: labels and token-id splicing.

Two invariants:

* Text path – the trained span of a turn is its reasoning, the closing tag, the
  answer and the terminator; the ``<think>`` prefill the model was handed is not
  trained on.
* Splice path – for a turn carrying sampled ``token_ids``, the tokenized
  conversation up to that turn equals the generation prompt's ids followed by
  the sampled ids, with nothing inserted between them.
"""
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from chat_bricks import tokenize_conversations

MODEL = "deepseek-ai/DeepSeek-V4-Pro"
EOS = "<｜end▁of▁sentence｜>"


@pytest.fixture(scope="module")
def tok():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL)
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"{MODEL} tokenizer unavailable offline: {e}")


def _tok(messages, tok, **kw):
    out = tokenize_conversations(
        [messages], tokenizer=tok, template="deepseek-v4", max_length=None,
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


def _sampled(tok, text):
    return tok.encode(text, add_special_tokens=False) + [tok.convert_tokens_to_ids(EOS)]


TEXT_MESSAGES = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet.", "content": "Hi!"},
    {"role": "user", "content": "Capital of France?"},
    {"role": "assistant", "reasoning_content": "It is Paris.", "content": "Paris."},
]


def test_trained_spans_cover_reasoning_but_not_the_prefill(tok):
    row = _tok(TEXT_MESSAGES, tok)
    spans = [tok.decode(span) for span in _trained_spans(row)]
    assert spans == ["Hi!" + EOS, "It is Paris.</think>Paris." + EOS]


def test_thinking_off_trains_only_the_answer(tok):
    row = _tok(TEXT_MESSAGES, tok, enable_thinking=False)
    spans = [tok.decode(span) for span in _trained_spans(row)]
    assert spans == ["Hi!" + EOS, "Paris." + EOS]


def test_text_and_prompt_tokenization_agree(tok):
    """The tokenized conversation starts with the tokenized generation prompt."""
    full = _tok(TEXT_MESSAGES, tok)["input_ids"]
    prompt = _tok(TEXT_MESSAGES[:-1], tok, add_generation_prompt=True)["input_ids"]
    assert full[: len(prompt)] == prompt


@pytest.mark.parametrize("kwargs", [{}, {"reasoning_effort": "max"}, {"enable_thinking": False}])
def test_spliced_ids_continue_the_generation_prompt(tok, kwargs):
    thinking = kwargs.get("enable_thinking", True)
    s1 = "THOUGHT_ONE</think>First answer." if thinking else "First answer."
    s2 = "THOUGHT_TWO</think>Second answer." if thinking else "Second answer."
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "First answer.", "token_ids": _sampled(tok, s1)},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "Second answer.", "token_ids": _sampled(tok, s2)},
    ]
    # preserve_thinking keeps the first turn's prompt identical once a second
    # user message arrives, so both turns can be checked against their prompts.
    kwargs = dict(kwargs, preserve_thinking=True)
    full = _tok(messages, tok, **kwargs)
    prompt_1 = _tok(messages[:1], tok, add_generation_prompt=True, **kwargs)["input_ids"]
    upto_1 = _tok(messages[:2], tok, **kwargs)["input_ids"]
    assert upto_1 == prompt_1 + messages[1]["token_ids"]

    prompt_2 = _tok(messages[:3], tok, add_generation_prompt=True, **kwargs)["input_ids"]
    assert full["input_ids"] == prompt_2 + messages[3]["token_ids"]
    assert _trained_spans(full) == [messages[1]["token_ids"], messages[3]["token_ids"]]
