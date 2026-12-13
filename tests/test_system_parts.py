"""A system message given as several text parts is written whole (all parts
joined), first or later, in Chat and in the exported Jinja."""

import pytest
from transformers.utils.chat_template_utils import _compile_jinja_template

from chat_bricks import Chat, SystemPolicy, Template

PARTS = [{"type": "text", "text": "Be "}, {"type": "text", "text": "brief."}]


def toy():
    return Template(
        name="toy-system-parts",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{content}</assistant>",
        stop_words=["</assistant>"],
        system_policy=SystemPolicy(system_message_anywhere=True),
    )


@pytest.mark.filterwarnings("ignore:.*a system message that is not the first message")
@pytest.mark.parametrize(
    "messages, expected",
    [
        ([{"role": "system", "content": PARTS}, {"role": "user", "content": "Hi"}], "<sys>Be brief.</sys><user>Hi</user>"),
        (
            [{"role": "user", "content": "Hi"}, {"role": "system", "content": PARTS}],
            "<sys></sys><user>Hi</user><sys>Be brief.</sys>",
        ),
    ],
)
def test_all_parts_are_written(messages, expected):
    chat = Chat(toy(), messages)
    assert chat.prompt() == expected
    assert _compile_jinja_template(toy().jinja_template()).render(messages=chat.messages) == expected
