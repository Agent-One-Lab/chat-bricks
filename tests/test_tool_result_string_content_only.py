"""ToolResultPolicy(string_content_only=True): a tool message's content must
be a string (MiniMax-M2 writes a list of parts differently)."""

import pytest

from chat_bricks import Chat, ConversationError, Template, ToolResultPolicy


def toy(**policy):
    return Template(
        name="toy-string-content-only",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}</a>",
        stop_words=["</a>"],
        tool_result_policy=ToolResultPolicy(tool_result="<r>{content}</r>", **policy),
    )


def prompt(content, template=None):
    messages = [{"role": "user", "content": "q"}, {"role": "tool", "content": content}]
    return Chat(template or toy(string_content_only=True), messages).prompt()


@pytest.mark.parametrize("content", ["r", ""])
def test_a_string_is_written(content):
    assert prompt(content) == f"<u>q</u><r>{content}</r>"


@pytest.mark.parametrize("content", [[{"type": "text", "text": "r"}], [], None])
def test_anything_else_is_refused(content):
    with pytest.raises(ConversationError, match="only as a string"):
        prompt(content)


def test_off_by_default():
    assert prompt([{"type": "text", "text": "r"}], toy()) == "<u>q</u><r>r</r>"


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="string_content_only"):
        toy(string_content_only=True).jinja_template()
