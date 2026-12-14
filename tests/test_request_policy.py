"""RequestPolicy: the text a template writes for ``tool_choice`` and
``response_format`` (Kimi K3), after the last message and before the
generation prompt, recomputed on every render."""

import pytest

from chat_bricks import Chat, ConversationError, Json, RequestPolicy, Segments, Template
from chat_bricks.policies import TemplateArgumentError

SCHEMA = {"type": "object", "properties": {"b": {"type": "string"}, "a": {"title": "é"}}}
SCHEMA_TEXT = '{"properties":{"a":{"title":"é"},"b":{"type":"string"}},"type":"object"}'


def policy():
    return RequestPolicy(
        tool_choice={"required": "<must call>", "none": "<must not call>"},
        response_format={"json_object": "<json>", "json_schema": "<schema {schema}>"},
        schema_json=Json(ensure_ascii=False, separators=(",", ":"), sort_keys=True),
    )


def toy(**fields):
    values = dict(
        name="toy-request",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}</a>",
        generation_prompt="<a>",
        stop_words=["</a>"],
        request_policy=policy(),
    )
    values.update(fields)
    return Template(**values)


USER = [{"role": "user", "content": "q"}]
REPLIED = USER + [{"role": "assistant", "content": "r"}]


def prompt(messages, add_generation_prompt=True, template=None, **kwargs):
    return (template or toy()).render(messages, add_generation_prompt=add_generation_prompt, **kwargs)[0]


@pytest.mark.parametrize(
    "kwargs, text",
    [
        ({}, ""),
        ({"tool_choice": None}, ""),
        ({"tool_choice": "auto"}, ""),
        ({"tool_choice": "required"}, "<must call>"),
        ({"tool_choice": "none"}, "<must not call>"),
        ({"response_format": None}, ""),
        ({"response_format": {"type": "text"}}, ""),
        ({"response_format": "text"}, ""),
        ({"response_format": {"type": "json_object"}}, "<json>"),
        ({"response_format": "json_object"}, "<json>"),
        (
            {"response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": SCHEMA}}},
            f"<schema {SCHEMA_TEXT}>",
        ),
        ({"tool_choice": "none", "response_format": "json_object"}, "<must not call><json>"),
    ],
)
def test_text_goes_after_the_last_message_and_before_the_generation_prompt(kwargs, text):
    assert prompt(USER, **kwargs) == f"<u>q</u>{text}<a>"


def test_without_a_generation_prompt_the_text_follows_the_last_message():
    assert prompt(REPLIED, add_generation_prompt=False, tool_choice="required") == "<u>q</u><a>r</a><must call>"


def test_the_text_is_not_kept_in_the_history():
    later = REPLIED + [{"role": "user", "content": "q2"}]
    assert prompt(later, tool_choice="required") == "<u>q</u><a>r</a><u>q2</u><must call><a>"
    assert prompt(later) == "<u>q</u><a>r</a><u>q2</u><a>"


def test_the_text_is_masked():
    _, elements, masks, _ = toy().render(REPLIED, add_generation_prompt=False, tool_choice="required")
    assert [e for e, m in zip(elements, masks) if not m] == ["r</a>"]
    assert elements[-1].endswith("<must call>") and masks[-1]


def test_a_copy_keeps_the_policy():
    assert prompt(USER, template=toy().copy(), tool_choice="required") == "<u>q</u><must call><a>"


def test_chat_passes_the_arguments():
    assert Chat(toy(), USER).prompt(add_generation_prompt=True, tool_choice="none") == "<u>q</u><must not call><a>"


@pytest.mark.parametrize(
    "tool_choice",
    ["any", {"type": "function", "function": {"name": "f"}}],
)
def test_other_tool_choices_are_refused(tool_choice):
    with pytest.raises(TemplateArgumentError, match="tool_choice"):
        prompt(USER, tool_choice=tool_choice)


@pytest.mark.parametrize(
    "response_format, match",
    [
        ({"type": "grammar"}, "type 'grammar' is not supported"),
        ("yaml", "type 'yaml' is not supported"),
        ({"json_schema": {"schema": SCHEMA}}, "give a type name"),
        (42, "give a type name"),
        ("json_schema", "needs the schema"),
        ({"type": "json_schema"}, "needs the schema"),
        ({"type": "json_schema", "json_schema": {"name": "n", "strict": True}}, "needs the schema"),
        ({"type": "json_schema", "json_schema": {"schema": None}}, "needs the schema"),
        ({"type": "json_schema", "json_schema": {"schema": {1, 2}}}, "schema is not JSON"),
    ],
)
def test_other_response_formats_are_refused(response_format, match):
    with pytest.raises(ConversationError, match=match):
        prompt(USER, response_format=response_format)


def test_without_the_policy_the_arguments_are_refused():
    with pytest.raises(TemplateArgumentError, match="does not accept"):
        prompt(USER, template=toy(request_policy=None), tool_choice="required")


def test_a_response_format_type_the_policy_lacks_is_refused():
    template = toy(request_policy=RequestPolicy(response_format={"json_object": "<json>"}))
    with pytest.raises(ConversationError, match="type 'json_schema' is not supported"):
        prompt(USER, template=template, response_format={"type": "json_schema", "json_schema": {"schema": {}}})


def test_with_segments_a_schema_holding_a_control_token_is_refused():
    template = toy(segments=Segments(("<u>", "</u>", "<a>", "</a>")))
    schema = {"description": "<u>"}
    with pytest.raises(ConversationError, match="response_format schema"):
        prompt(USER, template=template, response_format={"type": "json_schema", "json_schema": {"schema": schema}})


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"tool_choice": {"auto": "x"}}, "write nothing"),
        ({"tool_choice": {None: "x"}}, "write nothing"),
        ({"response_format": {"text": "x"}}, "unknown type"),
        ({"response_format": {"json_schema": "no placeholder"}}, "must contain"),
        ({"response_format": {"json_object": "<{schema}>"}}, "must contain"),
    ],
)
def test_policy_definition_checks(fields, match):
    with pytest.raises(ValueError, match=match):
        RequestPolicy(**fields)


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="RequestPolicy"):
        toy().jinja_template()
