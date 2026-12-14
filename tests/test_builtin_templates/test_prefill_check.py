"""The tokenize-time prefill check and ``train_on_last_turn_only`` on both paths.

A trained assistant turn must start where the generation prompt ends. For
``qwen3`` a turn is written from the message (with or without a think block)
while the generation prompt follows ``enable_thinking``, so the two can
disagree; tokenizing such a conversation raises unless told otherwise.
"""
import logging
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from chat_bricks import Chat, PrefillMismatchError, tokenize_conversations

QWEN3 = "Qwen/Qwen3-8B"
END = "<|im_end|>"


@pytest.fixture(scope="module")
def tok():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return transformers.AutoTokenizer.from_pretrained(QWEN3)
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"{QWEN3} tokenizer unavailable offline: {e}")


def _tok(messages, tok, template="qwen3", **kw):
    out = tokenize_conversations(
        [messages], tokenizer=tok, template=template, max_length=None,
        return_reward_mask=False, **kw,
    )
    return {k: out[k][0].tolist() for k in ("input_ids", "action_mask")}


def _trained(row, tok):
    spans, current = [], []
    for token, flag in zip(row["input_ids"], row["action_mask"]):
        if flag:
            current.append(token)
        elif current:
            spans.append(tok.decode(current))
            current = []
    if current:
        spans.append(tok.decode(current))
    return spans


USER = {"role": "user", "content": "Hello"}
WITH_REASONING = [USER, {"role": "assistant", "reasoning_content": "Greet.", "content": "Hi!"}]
WITHOUT_REASONING = [USER, {"role": "assistant", "content": "Hi!"}]


# --- Consistent pairings tokenize ------------------------------------------


def test_reasoning_with_thinking_on(tok):
    assert _trained(_tok(WITH_REASONING, tok), tok) == ["<think>\nGreet.\n</think>\n\nHi!" + END]


def test_no_reasoning_with_thinking_off(tok):
    row = _tok(WITHOUT_REASONING, tok, enable_thinking=False)
    assert _trained(row, tok) == ["Hi!" + END]
    prompt = _tok(WITHOUT_REASONING[:1], tok, enable_thinking=False, add_generation_prompt=True)
    assert row["input_ids"][: len(prompt["input_ids"])] == prompt["input_ids"]


# --- Mismatched pairings raise ---------------------------------------------


def test_no_reasoning_with_thinking_on_raises(tok):
    with pytest.raises(PrefillMismatchError, match="has no reasoning.*enable_thinking=False"):
        _tok(WITHOUT_REASONING, tok)


def test_reasoning_with_thinking_off_raises(tok):
    with pytest.raises(PrefillMismatchError, match="has reasoning.*enable_thinking=True"):
        _tok(WITH_REASONING, tok, enable_thinking=False)


def test_mismatch_can_be_downgraded(tok, caplog):
    assert _tok(WITHOUT_REASONING, tok, on_prefill_mismatch="ignore")["input_ids"]
    with caplog.at_level(logging.WARNING):
        _tok(WITHOUT_REASONING, tok, on_prefill_mismatch="warn")
    assert "has no reasoning" in caplog.text
    with pytest.raises(ValueError):
        _tok(WITHOUT_REASONING, tok, on_prefill_mismatch="maybe")


def test_rendering_a_prompt_never_raises():
    chat = Chat("qwen3", WITHOUT_REASONING)
    assert chat.prompt().endswith("Hi!" + END + "\n")


# --- What the check leaves alone -------------------------------------------


def test_only_trained_turns_are_checked(tok):
    """An earlier mismatched turn does not matter once only the last is trained."""
    messages = WITHOUT_REASONING + [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "reasoning_content": "Sum.", "content": "4"},
    ]
    row = _tok(messages, tok, train_on_last_turn_only=True)
    assert _trained(row, tok) == ["<think>\nSum.\n</think>\n\n4" + END]


def test_history_the_template_rewrites_is_not_a_mismatch(tok):
    """Reasoning dropped before the last user message is the template's own
    behaviour; no argument would change it, so it is not reported."""
    messages = WITH_REASONING + [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "reasoning_content": "Sum.", "content": "4"},
    ]
    assert _trained(_tok(messages, tok), tok) == [
        "Hi!" + END,
        "<think>\nSum.\n</think>\n\n4" + END,
    ]


def test_spliced_turns_are_consistent_by_construction(tok):
    sampled = tok.encode("Hi!", add_special_tokens=False) + [tok.convert_tokens_to_ids(END)]
    messages = [USER, {"role": "assistant", "content": "Hi!", "token_ids": sampled}]
    for thinking in (True, False):
        row = _tok(messages, tok, enable_thinking=thinking)
        prompt = _tok(messages[:1], tok, enable_thinking=thinking, add_generation_prompt=True)
        assert row["input_ids"] == prompt["input_ids"] + sampled + tok.encode("\n", add_special_tokens=False)


@pytest.mark.parametrize("template,kwargs", [
    ("deepseek-v4", {}),
    ("deepseek-v4", {"enable_thinking": False}),
    ("k2-horizon", {"strict": False}),  # strict K2 rejects the message without reasoning outright
])
def test_argument_driven_templates_never_mismatch(template, kwargs):
    for messages in (WITH_REASONING, WITHOUT_REASONING):
        chat = Chat(template, messages)
        *_, mismatches = chat.template._render_checked(chat.messages, None, None, False, False, kwargs)
        assert mismatches == []


# --- train_on_last_turn_only on the Hugging Face path ----------------------


def test_last_turn_only_on_hf_template(tok):
    messages = [
        USER,
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
    ]
    every = _tok(messages, tok, template=QWEN3, enable_thinking=False)
    last = _tok(messages, tok, template=QWEN3, enable_thinking=False, train_on_last_turn_only=True)
    assert every["input_ids"] == last["input_ids"]
    assert len(_trained(every, tok)) == 2
    assert len(_trained(last, tok)) == 1
    assert _trained(last, tok)[0] == _trained(every, tok)[1]
