"""``ReasoningPolicy(preserve_overrides_off=True)``: with thinking off and
``preserve_thinking=True`` earlier turns keep their reasoning; only the generation
prefill is off (Kimi K2.6)."""

import pytest

from chat_bricks import Chat, Drop, ReasoningPolicy, Template, TemplateArgumentError


def toy(**reasoning):
    fields = dict(think_block="<think>{reasoning_content}</think>", off="<think></think>", history=Drop(leaves="<think></think>"))
    fields.update(reasoning)
    return Template(
        name="toy-preserve-off",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{think_block}{content}</assistant>",
        generation_prompt="<assistant>{think_prefill}",
        stop_words=["</assistant>"],
        reasoning=ReasoningPolicy(preserve_overrides_off=True, **fields),
    )


MESSAGES = [
    {"role": "user", "content": "Q1"},
    {"role": "assistant", "reasoning_content": "R1", "content": "A1"},
    {"role": "user", "content": "Q2"},
]


def test_thinking_off_and_preserve_keep_earlier_reasoning():
    prompt = Chat(toy(), MESSAGES).prompt(add_generation_prompt=True, enable_thinking=False, preserve_thinking=True)
    assert prompt.endswith("<assistant><think>R1</think>A1</assistant><user>Q2</user><assistant><think></think>")


def test_thinking_off_alone_is_off_everywhere():
    prompt = Chat(toy(), MESSAGES).prompt(add_generation_prompt=True, enable_thinking=False)
    assert prompt.endswith("<assistant><think></think>A1</assistant><user>Q2</user><assistant><think></think>")


@pytest.mark.parametrize("fields", [{"off": None}, {"past_thinking_from": "message"}])
def test_needs_an_off_form_and_argument_driven_thinking(fields):
    with pytest.raises(TemplateArgumentError, match="preserve_overrides_off needs"):
        toy(**fields)
