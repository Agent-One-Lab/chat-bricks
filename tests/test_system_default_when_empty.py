"""SystemPolicy.default_when_empty: a first system message with empty content
is written with the default system message (MiniMax-M2)."""

import pytest

from chat_bricks import Chat, SystemPolicy, Template


def toy(default_when_empty=True):
    return Template(
        name="toy-default-when-empty",
        system_template="<s>{system_message}</s>",
        system_message="DEFAULT",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}</a>",
        stop_words=["</a>"],
        system_policy=SystemPolicy(default_when_empty=default_when_empty),
    )


def prompt(system, template=None):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "q"}]
    return Chat(template or toy(), messages).prompt()


@pytest.mark.parametrize("content", ["", None, []])
def test_empty_content_is_written_as_the_default(content):
    assert prompt(content) == "<s>DEFAULT</s><u>q</u>"


@pytest.mark.parametrize(
    "content, written",
    [("S", "S"), ([{"type": "text", "text": ""}], ""), ([{"type": "text", "text": "P"}], "P")],
)
def test_other_content_is_written_as_given(content, written):
    assert prompt(content) == f"<s>{written}</s><u>q</u>"


def test_off_by_default():
    assert prompt("", toy(default_when_empty=False)) == "<s></s><u>q</u>"


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="default_when_empty"):
        toy().jinja_template()
