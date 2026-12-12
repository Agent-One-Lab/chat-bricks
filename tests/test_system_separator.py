"""SystemPolicy.separator: the system block built from its sections (the
placeholders of system_template), joined only where they are not empty."""

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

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


EMPTY_SYSTEM = [{"role": "system", "content": ""}] + USER


@pytest.mark.parametrize(
    "empty,tools,block",
    [
        ("drop", None, ""),
        ("drop", TOOLS, "<sys>TOOLS</sys>"),
        ("block_only", None, "<sys></sys>"),
        ("block_only", TOOLS, "<sys>TOOLS</sys>"),
        ("keep", None, "<sys></sys>"),
        ("keep", TOOLS, "<sys>TOOLS|</sys>"),
    ],
)
def test_empty_system_message(empty, tools, block):
    template = sectioned_template(
        system_policy=SystemPolicy(separator="|", empty_system_message=empty)
    )
    prompt = Chat(template, EMPTY_SYSTEM, tools=tools).prompt(reasoning_effort="medium")
    assert prompt == block + "<user>Q</user>"


@pytest.mark.parametrize("empty", ["drop", "block_only", "keep"])
def test_empty_system_message_does_not_apply_without_a_system_message(empty):
    template = sectioned_template(
        system_policy=SystemPolicy(separator="|", empty_system_message=empty)
    )
    assert Chat(template, USER).prompt(reasoning_effort="medium") == "<user>Q</user>"


def test_empty_system_message_defaults_to_drop():
    assert SystemPolicy(separator="|").empty_system_message == "drop"


def test_empty_system_message_needs_a_separator():
    with pytest.raises(TemplateArgumentError, match="only with a separator"):
        SystemPolicy(empty_system_message="keep")


def test_empty_system_message_rejects_unknown_values():
    with pytest.raises(TemplateArgumentError, match="must be one of"):
        SystemPolicy(separator="|", empty_system_message="always")


def test_use_system_without_system_message_still_applies():
    """Without a system message or tools there is no block, even though the
    effort text would fill one."""
    template = sectioned_template(
        system_policy=SystemPolicy(separator="|", use_system_without_system_message=False)
    )
    assert Chat(template, USER).prompt() == "<user>Q</user>"
    assert Chat(template, USER, tools=TOOLS).prompt() == "<sys>EFFORT|TOOLS</sys><user>Q</user>"


@pytest.mark.parametrize("empty", ["drop", "block_only", "keep"])
@pytest.mark.parametrize("tools", [None, TOOLS])
@pytest.mark.parametrize("system", [None, "", "S"])
def test_jinja_export_matches(empty, tools, system):
    """The generated Jinja joins the sections as the Python renderer does."""
    template = sectioned_template(
        reasoning=None,
        system_template="<sys>{system_message}{tools}</sys>",
        assistant_template="<assistant>{content}{tool_calls}</assistant>",
        generation_prompt="<assistant>",
        observations_template="<tool>{observation}</tool>",
        system_policy=SystemPolicy(separator="|", empty_system_message=empty),
    )
    messages = USER if system is None else [{"role": "system", "content": system}] + USER
    expected = Chat(template, messages, tools=tools).prompt()
    rendered, _ = render_jinja_template(
        conversations=[messages], tools=tools, chat_template=template.jinja_template()
    )
    assert rendered[0] == expected
