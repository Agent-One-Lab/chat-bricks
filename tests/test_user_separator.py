"""GlobalPolicy.user_separator: consecutive user messages become one user turn."""

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, GlobalPolicy, SystemPolicy, Template, ToolResultPolicy


def toy(**overrides):
    fields = dict(
        name="toy-users",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{content}</assistant>",
        stop_words=["</assistant>"],
        global_policy=GlobalPolicy(user_separator="|"),
        system_policy=SystemPolicy(use_system_without_system_message=False),
    )
    fields.update(overrides)
    return Template(**fields)


def user(content):
    return {"role": "user", "content": content}


def test_consecutive_users_are_joined():
    messages = [user("a"), user("b"), user("c"), {"role": "assistant", "content": "x"}, user("d")]
    assert Chat(toy(), messages).prompt() == (
        "<user>a|b|c</user><assistant>x</assistant><user>d</user>"
    )


def test_content_parts_are_joined_with_a_text_part():
    messages = [user([{"type": "text", "text": "a"}]), user("b")]
    assert Chat(toy(), messages).prompt() == "<user>a|b</user>"


def test_without_a_separator_each_user_message_is_a_turn():
    assert Chat(toy(global_policy=None), [user("a"), user("b")]).prompt() == (
        "<user>a</user><user>b</user>"
    )


def test_the_input_messages_are_not_changed():
    messages = [user("a"), user("b")]
    Chat(toy(), messages).prompt()
    assert messages == [user("a"), user("b")]


def test_users_after_tool_results_join_them():
    template = toy(
        observations_template="<tool>{observation}</tool>",
        tool_result_policy=ToolResultPolicy(
            tool_results="<user>{tool_result}</user>",
            tool_result="<r>{content}</r>",
            merge_following_user=True,
            separator="|",
        ),
    )
    messages = [
        user("q"),
        {"role": "assistant", "content": "x"},
        {"role": "tool", "content": "t"},
        user("a"),
        user("b"),
    ]
    assert Chat(template, messages).prompt().endswith("<user><r>t</r>|a|b</user>")


@pytest.mark.parametrize(
    "messages",
    [
        [user("a"), user("b"), user("c"), {"role": "assistant", "content": "x"}, user("d")],
        [user([{"type": "text", "text": "a"}]), user("b")],
    ],
)
def test_jinja_export_joins_users_as_the_renderer_does(messages):
    template = toy()
    rendered, _ = render_jinja_template(
        conversations=[messages], chat_template=template.jinja_template(), add_generation_prompt=True
    )
    assert rendered[0] == Chat(template, messages).prompt(add_generation_prompt=True)


def test_deepseek_v4_joins_consecutive_users_as_its_encoder_does():
    prompt = Chat("deepseek-v4", [user("a"), user("b")]).prompt(
        enable_thinking=False, add_generation_prompt=True
    )
    assert prompt == "<｜begin▁of▁sentence｜><｜User｜>a\n\nb<｜Assistant｜></think>"
