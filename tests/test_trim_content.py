"""GlobalPolicy.trim_content: every message's text without whitespace at either
end, in the Python renderer and in the generated Jinja."""

import warnings

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, GlobalPolicy, SystemPolicy, Template

IMAGE = {"type": "image"}


def text(t):
    return {"type": "text", "text": t}


def toy(trim=True):
    return Template(
        name="toy-trim",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{content}</assistant>",
        observations_template="<tool>{observation}</tool>",
        generation_prompt="<assistant>",
        stop_words=["</assistant>"],
        image_token="<img>",
        vision_start="",
        vision_end="",
        global_policy=GlobalPolicy(trim_content=trim),
        system_policy=SystemPolicy(system_message_anywhere=True),
    )


USER_CONTENTS = {
    "string": "  hi \n",
    "text parts": [text(" \n"), text("  a "), text(" b "), text("\n ")],
    "image in the middle": [text("  a "), IMAGE, text(" b  ")],
    "image first": [IMAGE, text("  a  ")],
    "image last": [text("  a  "), IMAGE],
    "only whitespace": [text("  "), IMAGE, text(" "), IMAGE, text("\n")],
}


def conversation(user_content):
    return [
        {"role": "system", "content": "  Be kind. \n"},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": "\n  Hello  "},
        {"role": "tool", "content": [text("  "), text(" result "), text(" ")]},
        {"role": "system", "content": "\n later  "},
        {"role": "user", "content": " why? "},
    ]


@pytest.mark.parametrize("trim", [True, False], ids=["trim", "no trim"])
@pytest.mark.parametrize("user_content", USER_CONTENTS)
def test_jinja_export_matches(user_content, trim):
    template = toy(trim)
    messages = conversation(USER_CONTENTS[user_content])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a later system message warns
        expected = Chat(template, messages).prompt(add_generation_prompt=True)
    rendered, _ = render_jinja_template(
        conversations=[messages], chat_template=template.jinja_template(), add_generation_prompt=True
    )
    assert rendered[0] == expected


def test_trimmed_prompt():
    messages = conversation(USER_CONTENTS["image in the middle"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        prompt = Chat(toy(), messages).prompt(add_generation_prompt=True)
    assert prompt == (
        "<sys>Be kind.</sys><user>a <img> b</user><assistant>Hello</assistant>"
        "<tool>result</tool><sys>later</sys><user>why?</user><assistant>"
    )
