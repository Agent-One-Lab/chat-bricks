"""Tool-call and tool-result policies.

The ``deepseek-v4`` cases here go beyond the model's shipped fixtures (which
have one call and one result per turn). Their expected strings follow the
reference encoder's source (``encode_arguments_to_dsml``, ``merge_tool_messages``,
``sort_tool_results_by_call_order``); they were not produced by running it.
"""

import pytest

from chat_bricks import (Argument, By, Chat, JsonObject, PerArgument, Template,
                         TemplateArgumentError, ToolCallPolicy,
                         ToolResultPolicy)
from chat_bricks.policies.tool_call_policy import fill

DSML = "｜DSML｜"


def call(name, arguments, call_id=None):
    out = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        out["id"] = call_id
    return out


def dsv4(messages, **kwargs):
    return Chat("deepseek-v4", messages).prompt(**kwargs)


# --- DeepSeek-V4 tool calls --------------------------------------------------


def test_dsml_value_types_and_parallel_calls():
    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                call("a", {"s": "text", "n": 3, "b": True, "l": ["x", 1], "o": {"k": "é"}}),
                call("b", '{"q": "json string"}'),
                call("c", {}),
                call("d", "not json"),
            ],
        },
    ]
    turn = dsv4(messages, enable_thinking=False).split("<｜Assistant｜></think>")[1]
    assert turn == (
        f"\n\n<{DSML}tool_calls>\n"
        f'<{DSML}invoke name="a">\n'
        f'<{DSML}parameter name="s" string="true">text</{DSML}parameter>\n'
        f'<{DSML}parameter name="n" string="false">3</{DSML}parameter>\n'
        f'<{DSML}parameter name="b" string="false">true</{DSML}parameter>\n'
        f'<{DSML}parameter name="l" string="false">["x", 1]</{DSML}parameter>\n'
        f'<{DSML}parameter name="o" string="false">{{"k": "é"}}</{DSML}parameter>\n'
        f"</{DSML}invoke>\n"
        f'<{DSML}invoke name="b">\n'
        f'<{DSML}parameter name="q" string="true">json string</{DSML}parameter>\n'
        f"</{DSML}invoke>\n"
        f'<{DSML}invoke name="c">\n\n</{DSML}invoke>\n'
        f'<{DSML}invoke name="d">\n'
        f'<{DSML}parameter name="arguments" string="true">not json</{DSML}parameter>\n'
        f"</{DSML}invoke>\n"
        f"</{DSML}tool_calls><｜end▁of▁sentence｜>"
    )


# --- DeepSeek-V4 tool results ------------------------------------------------

PARALLEL = [
    {"role": "user", "content": "go"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [call("a", {}, "id_a"), call("b", {}, "id_b")],
    },
]


def _after_calls(prompt):
    return prompt.split("</｜DSML｜tool_calls><｜end▁of▁sentence｜>")[1]


def test_parallel_results_share_a_user_turn_a_blank_line_apart():
    messages = PARALLEL + [
        {"role": "tool", "tool_call_id": "id_a", "content": "A"},
        {"role": "tool", "tool_call_id": "id_b", "content": "B"},
    ]
    assert _after_calls(dsv4(messages, add_generation_prompt=True)) == (
        "<｜User｜><tool_result>A</tool_result>\n\n<tool_result>B</tool_result>"
        "<｜Assistant｜><think>"
    )


def test_results_are_sorted_by_call_order():
    messages = PARALLEL + [
        {"role": "tool", "tool_call_id": "id_b", "content": "B"},
        {"role": "tool", "tool_call_id": "id_a", "content": "A"},
    ]
    assert _after_calls(dsv4(messages)) == (
        "<｜User｜><tool_result>A</tool_result>\n\n<tool_result>B</tool_result>"
    )


def test_results_without_ids_keep_message_order():
    messages = PARALLEL + [
        {"role": "tool", "content": "B"},
        {"role": "tool", "content": "A"},
    ]
    assert _after_calls(dsv4(messages)) == (
        "<｜User｜><tool_result>B</tool_result>\n\n<tool_result>A</tool_result>"
    )


def test_user_text_after_results_joins_the_same_turn():
    messages = PARALLEL + [
        {"role": "tool", "tool_call_id": "id_a", "content": "A"},
        {"role": "user", "content": "and now?"},
    ]
    assert _after_calls(dsv4(messages, add_generation_prompt=True)) == (
        "<｜User｜><tool_result>A</tool_result>\n\nand now?<｜Assistant｜><think>"
    )


def test_tool_results_are_never_trained_on():
    messages = PARALLEL + [
        {"role": "tool", "tool_call_id": "id_a", "content": "RESULT_A"},
        {"role": "assistant", "reasoning_content": "R", "content": "done"},
    ]
    chat = Chat("deepseek-v4", messages)
    _, elements, mask_flags, _ = chat.template.render(messages=chat.messages)
    trained = "".join(e for e, masked in zip(elements, mask_flags) if not masked)
    assert "RESULT_A" not in trained
    assert trained.endswith("R</think>done<｜end▁of▁sentence｜>")


# --- DeepSeek-V4 extra roles -------------------------------------------------


def test_earlier_developer_messages_are_dropped_with_the_reasoning():
    """Not reference parity: when the dropped developer message was the only
    thing before an assistant turn, the reference encoder also loses that turn's
    ``<｜Assistant｜></think>`` header (it is emitted by the preceding message).
    chat-bricks keeps the header."""
    messages = [
        {"role": "developer", "content": "D1"},
        {"role": "assistant", "reasoning_content": "R1", "content": "A1"},
        {"role": "user", "content": "U2"},
        {"role": "assistant", "reasoning_content": "R2", "content": "A2"},
    ]
    bos = "<｜begin▁of▁sentence｜>"
    assert dsv4(messages) == (
        bos + "<｜Assistant｜></think>A1<｜end▁of▁sentence｜>"
        "<｜User｜>U2<｜Assistant｜><think>R2</think>A2<｜end▁of▁sentence｜>"
    )
    assert dsv4(messages, preserve_thinking=True) == (
        bos + "<｜User｜>D1<｜Assistant｜><think>R1</think>A1<｜end▁of▁sentence｜>"
        "<｜User｜>U2<｜Assistant｜><think>R2</think>A2<｜end▁of▁sentence｜>"
    )


def test_unknown_role_is_still_rejected():
    with pytest.raises(ValueError):
        dsv4([{"role": "narrator", "content": "x"}])


# --- Generic policies on a made-up template ----------------------------------

FORMATS = By(
    "tool_call_format",
    {
        "xml": ToolCallPolicy(
            tool_calls="<calls>{tool_call}\n</calls>",
            tool_call="\n<call>{name}\n{arguments}</call>",
            arguments=PerArgument("<k>{key}</k><v>{value}</v>\n"),
        ),
        "json": ToolCallPolicy(
            tool_calls="<calls>{tool_call}\n</calls>",
            tool_call='\n<call>{{"name": "{name}", "arguments": {arguments}}}</call>',
            arguments=JsonObject(),
        ),
    },
)


def toy(**overrides):
    fields = dict(
        name="toy-tools",
        user_template="<user>{content}<end>",
        assistant_template="<assistant>{content}{tool_calls}<end>",
        stop_words=["<end>"],
        arguments=[Argument("tool_call_format", ["xml", "json"], default="xml")],
        tool_call_policy=FORMATS,
        tool_result_policy=ToolResultPolicy(
            tool_result="<tool>{content}<end>", merge=False
        ),
    )
    fields.update(overrides)
    return Template(**fields)


TOY_MESSAGES = [
    {"role": "user", "content": "go"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [call("f", {"city": "Paris", "days": 3}), call("g", {})],
    },
    {"role": "tool", "content": "one"},
    {"role": "tool", "content": "two"},
]


def test_by_selects_the_whole_call_format():
    chat = Chat(toy(), TOY_MESSAGES)
    assert chat.prompt() == (
        "<user>go<end><assistant><calls>"
        "\n<call>f\n<k>city</k><v>Paris</v>\n<k>days</k><v>3</v>\n</call>"
        "\n<call>g\n</call>"
        "\n</calls><end><tool>one<end><tool>two<end>"
    )
    assert chat.prompt(tool_call_format="json") == (
        "<user>go<end><assistant><calls>"
        '\n<call>{"name": "f", "arguments": {"city": "Paris", "days": 3}}</call>'
        '\n<call>{"name": "g", "arguments": {}}</call>'
        "\n</calls><end><tool>one<end><tool>two<end>"
    )


def test_by_must_cover_every_value_of_its_argument():
    with pytest.raises(TemplateArgumentError):
        toy(arguments=[Argument("tool_call_format", ["xml", "json", "py"], default="xml")])
    with pytest.raises(TemplateArgumentError):
        toy(arguments=None)


def test_call_id_and_index_placeholders():
    template = toy(
        arguments=None,
        tool_call_policy=ToolCallPolicy(
            tool_call="[{index}:{id}:{name}:{arguments}]", arguments=JsonObject()
        ),
    )
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [call("f", {}, "c1"), call("g", {"a": 1}, "c2")]},
    ]
    assert Chat(template, messages).prompt().endswith(
        '<assistant>[0:c1:f:{}][1:c2:g:{"a": 1}]<end>'
    )


def test_fill_substitutes_once_and_leaves_other_braces_alone():
    assert fill("{{a}} {a} {b}", a="{b}") == "{a} {b} {b}"
    assert fill('{{"x": {v}}}', v='{"y": 1}') == '{"x": {"y": 1}}'


def test_policy_definition_checks():
    # A call may be written without its name (Kimi writes only the id)
    ToolCallPolicy(tool_call="<call {id}>{arguments}</call>")
    with pytest.raises(ValueError):
        ToolResultPolicy(tool_result="no placeholder")
    with pytest.raises(ValueError):
        ToolResultPolicy(merge=False, merge_following_user=True)
    with pytest.raises(ValueError):
        PerArgument("{key}:{type}")
    with pytest.raises(TemplateArgumentError):
        toy(extra_roles={"user": "<u>{content}"})


def test_call_instructions_come_from_the_selected_call_policy():
    template = toy(
        system_template="<system>{system_message}{tools}<end>",
        tools_template="TOOLS:{tools}|HOW:{call_instructions}",
        tool_call_policy=By(
            "tool_call_format",
            {
                "xml": ToolCallPolicy(tool_call="<call>{name}</call>", instructions="write xml"),
                "json": ToolCallPolicy(tool_call="{name}", instructions="write {json}"),
            },
        ),
    )
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    chat = Chat(template, [{"role": "user", "content": "go"}], tools=tools)
    assert "|HOW:write xml<end>" in chat.prompt()
    assert "|HOW:write {json}<end>" in chat.prompt(tool_call_format="json")


def test_call_instructions_placeholder_needs_a_tool_call_policy():
    with pytest.raises(TemplateArgumentError, match="call_instructions"):
        toy(arguments=None, tool_call_policy=None, tools_template="{tools}{call_instructions}")
    with pytest.raises(TemplateArgumentError, match="effort_text"):
        toy(system_template="{effort_text}{system_message}")
