"""Masks, defaults and splicing for the ``qwen3`` builtin (now a reasoning policy)."""

import pytest

from chat_bricks import (Chat, ReasoningPolicy, Template,
                         TemplateArgumentError, get_template)
from chat_bricks.templates import Qwen3Template

HEAD = "<|im_start|>assistant\n"
EMPTY = "<think>\n\n</think>\n\n"

MESSAGES = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet.", "content": "Hi!"},
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "reasoning_content": "Sum.", "content": "4"},
]


def _parts(messages, **kwargs):
    chat = Chat("qwen3", messages)
    prompt, elements, mask_flags, ids = chat.template.render(messages=chat.messages, **kwargs)
    if not any(entry is not None for entry in ids):
        # Text-encoded turns re-join to the prompt. A spliced turn need not: its
        # masked prefix is the prompt it was sampled from, and its ids stand in
        # for the text.
        assert "".join(elements) == prompt
    return list(zip(elements, mask_flags)), ids


def test_thinking_is_on_by_default():
    chat = Chat("qwen3", MESSAGES[:1])
    assert chat.prompt(add_generation_prompt=True).endswith("<|im_end|>\n" + HEAD)
    assert chat.prompt(add_generation_prompt=True, enable_thinking=False).endswith(HEAD + EMPTY)


def test_mask_trains_the_think_block_the_model_opens_itself():
    parts, _ = _parts(MESSAGES)
    assert [e for e, masked in parts if not masked] == [
        "Hi!<|im_end|>",  # earlier turn: reasoning dropped
        "<think>\nSum.\n</think>\n\n4<|im_end|>",
    ]


def test_empty_think_block_of_a_reasoning_free_last_turn_is_masked():
    messages = [MESSAGES[0], {"role": "assistant", "content": "Hi!"}]
    parts, _ = _parts(messages)
    assert parts[0] == ("<|im_start|>user\nHello<|im_end|>\n" + HEAD + EMPTY, True)
    assert parts[1] == ("Hi!<|im_end|>", False)


def test_train_on_last_turn_only_now_works():
    parts, _ = _parts(MESSAGES, train_on_last_turn_only=True)
    assert [e for e, masked in parts if not masked] == ["<think>\nSum.\n</think>\n\n4<|im_end|>"]


@pytest.mark.parametrize("thinking,prefill", [(True, ""), (False, EMPTY)])
def test_spliced_turn_is_prefixed_by_the_generation_prompt(thinking, prefill):
    """Sampled ids follow the prompt the arguments say the model was given, even
    though the stored message (no reasoning field) would be written differently."""
    messages = [MESSAGES[0], {"role": "assistant", "content": "Hi!", "token_ids": [1, 2, 3]}]
    parts, ids = _parts(messages, enable_thinking=thinking)
    generation = Chat("qwen3", messages[:1]).prompt(
        add_generation_prompt=True, enable_thinking=thinking
    )
    assert parts[0] == (generation, True)
    assert generation.endswith(HEAD + prefill)
    assert ids[1][0] == [1, 2, 3]


def test_token_ids_of_a_turn_whose_reasoning_is_dropped_are_not_spliced():
    messages = [
        MESSAGES[0],
        dict(MESSAGES[1], token_ids=[1, 2, 3]),
        MESSAGES[2],
        dict(MESSAGES[3], token_ids=[4, 5, 6]),
    ]
    _, ids = _parts(messages)
    spliced = [entry[0] for entry in ids if entry is not None]
    assert spliced == [[4, 5, 6]]


def test_deepseek_dropped_turn_is_not_spliced_either():
    messages = [
        MESSAGES[0],
        dict(MESSAGES[1], token_ids=[1, 2, 3]),
        MESSAGES[2],
        dict(MESSAGES[3], token_ids=[4, 5, 6]),
    ]
    chat = Chat("deepseek-v4", messages)
    _, _, _, ids = chat.template.render(messages=chat.messages)
    assert [entry[0] for entry in ids if entry is not None] == [[4, 5, 6]]
    _, _, _, ids = chat.template.render(messages=chat.messages, preserve_thinking=True)
    assert [entry[0] for entry in ids if entry is not None] == [[1, 2, 3], [4, 5, 6]]


def test_qwen3_builtin_is_a_plain_template():
    assert type(get_template("qwen3")) is Template


def test_qwen3template_is_deprecated_and_needs_a_policy():
    bricks = dict(
        name="old-style",
        user_template="<u>{content}",
        assistant_template="<a>{content}",
        stop_words=["<e>"],
    )
    with pytest.warns(DeprecationWarning), pytest.raises(TemplateArgumentError):
        Qwen3Template(**bricks)
    with pytest.warns(DeprecationWarning):
        template = Qwen3Template(
            **dict(bricks, assistant_template="<a>{think_block}{content}"),
            reasoning=ReasoningPolicy(think_block="<think>{reasoning_content}</think>"),
        )
    assert template.reasoning is not None
