"""GlobalPolicy(refuse_none_content=True): content given as None is refused
for user and assistant messages (MiniMax-M2.5 writes it as "None")."""

import pytest

from chat_bricks import Chat, ConversationError, GlobalPolicy, ReasoningPolicy, Template, ToolCallPolicy
from chat_bricks.policies import Keep


def toy(refuse=True):
    return Template(
        name="toy-refuse-none",
        system_template="<s>{system_message}</s>",
        user_template="<u>{content}</u>",
        assistant_template="<a>{think_block}{content}</a>",
        stop_words=["</a>"],
        tool_call_policy=ToolCallPolicy(tool_call="<c {name}>"),
        reasoning=ReasoningPolicy(think_block="{reasoning_content}", history=Keep()),
        global_policy=GlobalPolicy(refuse_none_content=refuse),
    )


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_none_is_refused(role):
    messages = [{"role": "user", "content": "q"}, {"role": role, "content": None}]
    with pytest.raises(ConversationError, match="content None"):
        Chat(toy(), messages).prompt()
    with pytest.raises(ConversationError, match="content None"):
        toy().render(messages)


def test_missing_content_and_empty_strings_are_written():
    messages = [{"role": "user", "content": ""}, {"role": "assistant"}]
    assert Chat(toy(), messages).prompt() == "<s></s><u></u><a></a>"


def test_a_system_message_is_not_affected():
    assert Chat(toy(), [{"role": "system", "content": None}, {"role": "user", "content": "q"}]).prompt() == "<s></s><u>q</u>"


def test_off_by_default():
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": None}]
    assert Chat(toy(False), messages).prompt() == "<s></s><u>q</u><a></a>"


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="refuse_none_content"):
        toy().jinja_template()
