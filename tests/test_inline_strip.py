"""ReasoningPolicy.inline_strip: inline reasoning and the content after it are
stripped; reasoning and content from their own fields are not (MiniMax)."""

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ReasoningPolicy, Template, TemplateArgumentError, ToolCallPolicy


def toy():
    return Template(
        name="toy-inline-strip",
        user_template="<u>{content}</u>",
        assistant_template="<a>{think_block}{content}</a>",
        generation_prompt="<a>{think_prefill}",
        stop_words=["</a>"],
        tool_call_policy=ToolCallPolicy(tool_call="<c {name}>"),
        reasoning=ReasoningPolicy(
            think_block="<think>\n{reasoning_content}\n</think>\n\n",
            inline_tags=("<think>", "</think>"),
            inline_strip="\n",
        ),
    )


CASES = [
    ({"content": "\n<think>\n\nR \n\n</think>\n\n A \n\n"}, "<think>\nR \n</think>\n\n A </a>"),
    ({"content": "\nA\n", "reasoning_content": "\nR\n"}, "<think>\n\nR\n\n</think>\n\n\nA\n</a>"),
    ({"content": "x<think>\nR</think>\n"}, "<think>\nR\n</think>\n\n</a>"),
]


@pytest.mark.parametrize("fields, ending", CASES)
def test_only_inline_reasoning_is_stripped(fields, ending):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", **fields}]
    assert Chat(toy(), messages).prompt().endswith(ending)


@pytest.mark.parametrize("fields, ending", CASES)
def test_generated_jinja_strips_the_same(fields, ending):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", **fields}]
    rendered, _ = render_jinja_template(conversations=[messages], chat_template=toy().jinja_template())
    assert rendered[0] == Chat(toy(), messages).prompt()


def test_needs_inline_tags():
    with pytest.raises(TemplateArgumentError, match="inline_strip needs inline_tags"):
        ReasoningPolicy(think_block="<t>{reasoning_content}</t>", inline_strip="\n")
