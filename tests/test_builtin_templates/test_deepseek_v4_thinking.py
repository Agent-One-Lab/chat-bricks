"""Thinking mode, reasoning history and effort for the ``deepseek-v4`` builtin.

The files in ``fixtures/deepseek_v4`` (downloaded by ``fetch.py`` there; not tracked)
are the input/output pairs shipped with the
model's reference encoder (``deepseek-ai/DeepSeek-V4-Pro``, ``encoding/tests``).
Each output is what that encoder produces for the input with
``thinking_mode="thinking"``, so they pin the format byte-for-byte without
running the encoder here.
"""

import json
from pathlib import Path

import pytest

from chat_bricks import Chat, TemplateArgumentError, get_template
from chat_bricks.registry.builtin import DEEPSEEK_V4_EFFORT_MAX

FIXTURES = Path(__file__).parent / "fixtures" / "deepseek_v4"
if not (FIXTURES / "test_input_1.json").exists():
    pytest.skip("fixtures/deepseek_v4 is not tracked; run fixtures/deepseek_v4/fetch.py first", allow_module_level=True)
BOS = "<｜begin▁of▁sentence｜>"


def _load(case: int):
    data = json.loads((FIXTURES / f"test_input_{case}.json").read_text(encoding="utf-8"))
    gold = (FIXTURES / f"test_output_{case}.txt").read_text(encoding="utf-8")
    return data, gold


# --- Reference parity --------------------------------------------------------


def test_thinking_with_tools_matches_reference():
    """Case 1: tools defined, so every turn keeps its reasoning."""
    data, gold = _load(1)
    prompt = Chat("deepseek-v4", data["messages"], tools=data["tools"]).prompt()
    assert prompt == gold


def test_thinking_with_tools_matches_reference_raw_messages():
    """Same case through ``Template.render`` with un-normalized messages."""
    data, gold = _load(1)
    prompt, _, _, _ = get_template("deepseek-v4").render(
        data["messages"], tools=data["tools"]
    )
    assert prompt == gold


def test_thinking_without_tools_drops_earlier_reasoning():
    """Case 2: no tools, so reasoning before the last user turn is dropped."""
    messages, gold = _load(2)
    prompt = Chat("deepseek-v4", messages).prompt()
    assert prompt == gold
    assert "The user said hello" not in prompt


def test_developer_and_latest_reminder_roles_match_reference():
    """Case 3: extra roles, with the tool catalogue attached to the developer
    message (so it is written there, not in the system prompt)."""
    messages, gold = _load(3)
    assert Chat("deepseek-v4", messages).prompt() == gold
    prompt, _, _, _ = get_template("deepseek-v4").render(messages)
    assert prompt == gold


# --- Arguments ---------------------------------------------------------------

MESSAGES = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet.", "content": "Hi!"},
    {"role": "user", "content": "Capital of France?"},
    {"role": "assistant", "reasoning_content": "Paris.", "content": "Paris."},
]


def test_thinking_is_on_by_default():
    prompt = Chat("deepseek-v4", MESSAGES[:1]).prompt(add_generation_prompt=True)
    assert prompt == BOS + "<｜User｜>Hello<｜Assistant｜><think>"


def test_thinking_off_closes_the_block_and_ignores_reasoning():
    chat = Chat("deepseek-v4", MESSAGES)
    prompt = chat.prompt(enable_thinking=False)
    assert prompt == (
        BOS + "<｜User｜>Hello<｜Assistant｜></think>Hi!<｜end▁of▁sentence｜>"
        "<｜User｜>Capital of France?<｜Assistant｜></think>Paris.<｜end▁of▁sentence｜>"
    )
    assert chat.prompt(add_generation_prompt=True, enable_thinking=False).endswith(
        "<｜Assistant｜></think>"
    )


def test_native_argument_names_are_aliases():
    chat = Chat("deepseek-v4", MESSAGES)
    assert chat.prompt(thinking_mode="chat") == chat.prompt(enable_thinking=False)
    assert chat.prompt(thinking_mode="thinking") == chat.prompt(enable_thinking=True)
    assert chat.prompt(drop_thinking=False) == chat.prompt(preserve_thinking=True)


def test_preserve_thinking_keeps_earlier_reasoning():
    chat = Chat("deepseek-v4", MESSAGES)
    assert "<think>Greet.</think>Hi!" not in chat.prompt()
    assert "<｜Assistant｜></think>Hi!" in chat.prompt()
    assert "<｜Assistant｜><think>Greet.</think>Hi!" in chat.prompt(preserve_thinking=True)


def test_turn_without_reasoning_has_an_empty_block_in_thinking_mode():
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}]
    prompt = Chat("deepseek-v4", messages).prompt()
    assert prompt.endswith("<｜Assistant｜><think></think>Hi!<｜end▁of▁sentence｜>")


def test_max_effort_adds_the_instruction_after_bos_in_thinking_mode_only():
    chat = Chat("deepseek-v4", MESSAGES)
    default = chat.prompt()
    assert chat.prompt(reasoning_effort="max") == (
        BOS + DEEPSEEK_V4_EFFORT_MAX + default[len(BOS):]
    )
    assert chat.prompt(reasoning_effort="high") == default
    assert chat.prompt(reasoning_effort="max", enable_thinking=False) == chat.prompt(
        enable_thinking=False
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enable_thinkin": True},  # misspelled
        {"reasoning_effort": "low"},  # not a DeepSeek-V4 level
        {"thinking_mode": "adaptive"},  # not a native value
        {"thinking_mode": "chat", "enable_thinking": False},  # same switch twice
        {"enable_thinking": "yes"},  # wrong type
    ],
)
def test_unsupported_arguments_are_rejected(kwargs):
    with pytest.raises(TemplateArgumentError):
        Chat("deepseek-v4", MESSAGES).prompt(**kwargs)


# --- Training mask -----------------------------------------------------------


def _split(prompt_kwargs=None, messages=MESSAGES, **render_kwargs):
    chat = Chat("deepseek-v4", messages)
    prompt, elements, mask_flags, _ = chat.template.render(
        messages=chat.messages, **render_kwargs
    )
    assert "".join(elements) == prompt
    return list(zip(elements, mask_flags))


def test_mask_trains_reasoning_but_not_the_prefill():
    parts = _split()
    trained = [e for e, masked in parts if not masked]
    assert trained == [
        "Hi!<｜end▁of▁sentence｜>",  # earlier turn: reasoning dropped
        "Paris.</think>Paris.<｜end▁of▁sentence｜>",  # last turn: reasoning trained
    ]
    masked = "".join(e for e, m in parts if m)
    assert masked.endswith("<｜User｜>Capital of France?<｜Assistant｜><think>")


def test_trained_turn_starts_where_the_generation_prompt_ends():
    """M2: the last turn's masked prefix is exactly the generation prompt."""
    for kwargs in ({}, {"enable_thinking": False}, {"reasoning_effort": "max"}):
        chat = Chat("deepseek-v4", MESSAGES)
        _, elements, mask_flags, _ = chat.template.render(messages=chat.messages, **kwargs)
        last_trained = max(i for i, masked in enumerate(mask_flags) if not masked)
        context = "".join(elements[:last_trained])
        generation = Chat("deepseek-v4", MESSAGES[:-1]).prompt(
            add_generation_prompt=True, **kwargs
        )
        assert context == generation


def test_train_on_last_turn_only():
    parts = _split(train_on_last_turn_only=True)
    assert [e for e, masked in parts if not masked] == [
        "Paris.</think>Paris.<｜end▁of▁sentence｜>"
    ]
