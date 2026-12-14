"""ReasoningPolicy(empty_reasoning_block=False): a turn without reasoning has
no think block (MiniMax-M2)."""

import pytest

from chat_bricks import Chat, ReasoningPolicy, Template, TemplateArgumentError
from chat_bricks.policies import Drop, Keep


def toy(history, empty_reasoning_block=False):
    return Template(
        name="toy-empty-reasoning-block",
        user_template="<u>{content}</u>",
        assistant_template="<a>{think_block}{content}</a>",
        generation_prompt="<a>{think_prefill}",
        stop_words=["</a>"],
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            history=history,
            empty_reasoning_block=empty_reasoning_block,
        ),
    )


def turns(*replies):
    messages = []
    for reply in replies:
        messages += [{"role": "user", "content": "q"}, {"role": "assistant", **reply}]
    return messages


@pytest.mark.parametrize("history", [Keep(), Drop(leaves="")])
@pytest.mark.parametrize("reply", [{"content": "A"}, {"content": "A", "reasoning_content": ""}])
def test_a_turn_without_reasoning_has_no_block(history, reply):
    assert Chat(toy(history), turns(reply)).prompt() == "<u>q</u><a>A</a>"


def test_a_turn_with_reasoning_keeps_its_block():
    messages = turns({"content": "A", "reasoning_content": "R"}, {"content": "B"})
    assert Chat(toy(Keep()), messages).prompt() == "<u>q</u><a><think>R</think>A</a><u>q</u><a>B</a>"


def test_default_writes_an_empty_block():
    assert Chat(toy(Keep(), True), turns({"content": "A"})).prompt() == "<u>q</u><a><think></think>A</a>"


def test_the_generation_prompt_is_unchanged():
    assert Chat(toy(Keep()), [{"role": "user", "content": "q"}]).prompt(add_generation_prompt=True) == "<u>q</u><a><think>"


def test_only_with_past_thinking_from_argument():
    with pytest.raises(TemplateArgumentError, match="empty_reasoning_block=False"):
        ReasoningPolicy(
            think_block="<t>{reasoning_content}</t>", off="<t></t>", past_thinking_from="message",
            empty_reasoning_block=False,
        )


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="empty_reasoning_block"):
        toy(Keep()).jinja_template()
