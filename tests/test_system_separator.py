"""SystemPolicy.separator: the system block built from its sections (the
placeholders of system_template), joined only where they are not empty."""

import pytest

from chat_bricks import Chat, Effort, Keep, ReasoningPolicy, SystemPolicy, Template, TemplateArgumentError

TOOLS = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}]


def sectioned_template(**overrides):
    fields = dict(
        name="toy-sections",
        system_template="<sys>{effort_text}{tools}{system_message}</sys>",
        tools_template="TOOLS",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{think_block}{content}</assistant>",
        generation_prompt="<assistant>{think_prefill}",
        stop_words=["</assistant>"],
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="<think></think>",
            history=Keep(),
            effort=Effort(levels=["high", "medium"], default="high", text={"high": "EFFORT"},
                          needs_thinking=True),
        ),
        system_policy=SystemPolicy(separator="|"),
    )
    fields.update(overrides)
    return Template(**fields)


USER = [{"role": "user", "content": "Q"}]
SYSTEM = [{"role": "system", "content": "S"}] + USER


@pytest.mark.parametrize(
    "messages,tools,kwargs,block",
    [
        (USER, None, {}, "<sys>EFFORT</sys>"),
        (USER, None, {"reasoning_effort": "medium"}, ""),
        (USER, None, {"enable_thinking": False}, ""),
        (SYSTEM, None, {}, "<sys>EFFORT|S</sys>"),
        (SYSTEM, None, {"reasoning_effort": "medium"}, "<sys>S</sys>"),
        (USER, TOOLS, {"reasoning_effort": "medium"}, "<sys>TOOLS</sys>"),
        (SYSTEM, TOOLS, {}, "<sys>EFFORT|TOOLS|S</sys>"),
        ([{"role": "system", "content": ""}] + USER, None, {"reasoning_effort": "medium"}, ""),
    ],
)
def test_block_joins_the_sections_that_are_not_empty(messages, tools, kwargs, block):
    prompt = Chat(sectioned_template(), messages, tools=tools).prompt(**kwargs)
    assert prompt == block + "<user>Q</user>"


def test_placeholders_must_be_adjacent():
    with pytest.raises(TemplateArgumentError, match="next to each other"):
        sectioned_template(system_template="<sys>{effort_text}\n{system_message}</sys>")


def test_separator_and_system_message_with_tools_cannot_be_combined():
    with pytest.raises(TemplateArgumentError, match="cannot be combined"):
        sectioned_template(
            system_policy=SystemPolicy(separator="|", system_message_with_tools="|{system_message}")
        )


def test_no_jinja_export_with_a_separator():
    with pytest.raises(NotImplementedError, match="system-block separator"):
        sectioned_template(reasoning=None, system_template="<sys>{tools}{system_message}</sys>").jinja_template()
