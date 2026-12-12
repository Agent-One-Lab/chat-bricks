"""Generated Jinja for templates with ``use_system_without_system_message=False``:
without a system message, the system block is written only when tools are
passed, as the renderer does."""

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, SystemPolicy, Template, get_template

TOOLS = [
    {
        "type": "function",
        "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}},
    }
]

CONVERSATIONS = {
    "user": [{"role": "user", "content": "Hi"}],
    "system": [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "Hi"}],
    "two turns": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Why?"},
    ],
}

TOY = Template(
    name="toy-no-default-system",
    system_template="<sys>{system_message}{tools}</sys>",
    tools_template="<tools>{tools}</tools>",
    system_message="Default.",
    user_template="<user>{content}</user>",
    assistant_template="<assistant>{content}</assistant>",
    observations_template="<tool>{observation}</tool>",
    stop_words=["</assistant>"],
    system_policy=SystemPolicy(use_system_without_system_message=False),
)


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["no tools", "tools"])
@pytest.mark.parametrize("conversation", CONVERSATIONS)
@pytest.mark.parametrize("template", ["glm-4", "deepseek-v3.1", TOY], ids=["glm-4", "deepseek-v3.1", "toy"])
def test_generated_jinja_matches_renderer(template, conversation, tools):
    template = get_template(template) if isinstance(template, str) else template
    messages = CONVERSATIONS[conversation]
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=template.jinja_template(),
        add_generation_prompt=True,
    )
    assert rendered[0] == Chat(template, messages, tools=tools).prompt(add_generation_prompt=True)
