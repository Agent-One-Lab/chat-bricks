"""JsonType: PerArgument's {type} from the JSON type of the value."""

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from chat_bricks import ConversationError, JsonType, PerArgument, ToolCallPolicy

VALUES = [
    (True, "boolean"),
    (False, "boolean"),
    (None, "null"),
    (0, "number"),
    (1.5, "number"),
    ("1", "string"),
    ({"a": 1}, "object"),
    ([1, 2], "array"),
]


@pytest.mark.parametrize("value, expected", VALUES)
def test_json_type(value, expected):
    assert JsonType()(None, "f", "k", value) == expected


@pytest.mark.parametrize("value, expected", VALUES)
def test_jinja_form_agrees(value, expected):
    expression = JsonType().jinja("tools", "name", "k", "v")
    template = ImmutableSandboxedEnvironment().from_string("{{ " + expression + " }}")
    assert template.render(v=value, tools=None, name="f", k="k") == expected


def test_not_a_json_value_is_refused():
    with pytest.raises(ConversationError, match="not a JSON value"):
        JsonType()(None, "f", "k", {1, 2})


def test_in_per_argument():
    policy = ToolCallPolicy(
        tool_call="{arguments}",
        arguments=PerArgument('<{key} type="{type}">{value}</{key}>', type_from=JsonType()),
    )
    call = {"function": {"name": "f", "arguments": {"a": 1, "b": "x", "c": [True]}}}
    assert policy.render([call]) == '<a type="number">1</a><b type="string">x</b><c type="array">[true]</c>'
