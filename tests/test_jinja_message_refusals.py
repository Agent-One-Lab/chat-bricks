"""Messages the renderer refuses are refused by the generated Jinja too, instead of
being rendered:

* a first message without a role or a content (``Chat._detect_labels``); a later
  message without a content still renders, as empty content, in both;
* a tool call without a name, for templates that write calls through a
  ``ToolCallPolicy`` (``ToolCallPolicy._normalize``);
* an image or video part in a template without that token
  (``Renderer._vision_placeholder``).
"""

import jinja2
import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ConversationError
from chat_bricks.registry import TEMPLATES
from chat_bricks.templates.jinja_generator import JinjaGenerator


def _exportable():
    names = []
    for name, template in sorted(TEMPLATES.items()):
        try:
            JinjaGenerator(template).generate_jinja_template()
        except Exception:
            continue
        names.append(name)
    return names


EXPORTABLE = _exportable()


def _render_jinja(template, messages):
    rendered = render_jinja_template(
        conversations=[messages],
        chat_template=JinjaGenerator(template).generate_jinja_template(),
        add_generation_prompt=False,
        bos_token="",
    )
    return rendered[0][0]


def _both_refuse(template, messages, error, jinja_error):
    with pytest.raises(error):
        Chat(template, messages).prompt()
    with pytest.raises(jinja2.exceptions.TemplateError, match=jinja_error):
        _render_jinja(template, messages)


@pytest.mark.parametrize("name", EXPORTABLE)
def test_first_message_without_content_is_refused(name):
    messages = [{"role": "user"}, {"role": "assistant", "content": "Sunny."}]
    _both_refuse(
        TEMPLATES[name], messages, ConversationError, "Cannot find role label and content label"
    )


@pytest.mark.parametrize("name", EXPORTABLE)
def test_later_message_without_content_renders_empty(name):
    template = TEMPLATES[name]
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello.", "reasoning_content": ""},
        {"role": "user"},
    ]
    assert _render_jinja(template, messages) == Chat(template, messages).prompt()


@pytest.mark.parametrize(
    "name", [n for n in EXPORTABLE if TEMPLATES[n].tool_call_policy is not None]
)
def test_tool_call_without_a_name_is_refused(name):
    messages = [
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "",
            "tool_calls": [{"type": "function", "function": {"arguments": {"city": "Paris"}}}],
        },
        {"role": "tool", "content": "Sunny."},
    ]
    _both_refuse(TEMPLATES[name], messages, KeyError, "A tool call has no name")


MEDIA = {
    "user image": [{"role": "user", "content": [{"type": "text", "text": "See"}, {"type": "image"}]}],
    "user image_url": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
    "tool image": [
        {"role": "user", "content": "Look."},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "",
            "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {}}}],
        },
        {"role": "tool", "content": [{"type": "image"}]},
    ],
}


@pytest.mark.parametrize("case", sorted(MEDIA))
@pytest.mark.parametrize("name", [n for n in EXPORTABLE if TEMPLATES[n].image_token is None])
def test_image_part_without_an_image_token_is_refused(name, case):
    template = TEMPLATES[name]
    with pytest.raises(ConversationError, match=f"Template '{name}' has no image token"):
        Chat(template, MEDIA[case]).prompt()
    with pytest.raises(jinja2.exceptions.TemplateError, match=f"Template '{name}' has no image token"):
        _render_jinja(template, MEDIA[case])
