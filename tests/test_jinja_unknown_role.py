"""Generated Jinja refuses a role the template does not define, as the renderer
does (``ConversationError: Invalid role``), instead of leaving the message out."""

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


MESSAGES = [
    {"role": "user", "content": "Hi"},
    {"role": "critic", "content": "Too short."},
    {"role": "user", "content": "Why?"},
]


@pytest.mark.parametrize("name", _exportable())
def test_undefined_role_is_refused(name):
    template = TEMPLATES[name]
    with pytest.raises(ConversationError, match="Invalid role: critic"):
        Chat(template, MESSAGES).prompt(add_generation_prompt=True)
    with pytest.raises(jinja2.exceptions.TemplateError, match="Invalid role: critic"):
        render_jinja_template(
            conversations=[MESSAGES],
            chat_template=JinjaGenerator(template).generate_jinja_template(),
            add_generation_prompt=True,
        )
