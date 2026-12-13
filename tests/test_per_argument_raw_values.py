"""PerArgument(raw_values="keep"): values keep their text from the arguments string."""

import json

import pytest

from chat_bricks import ConversationError, PerArgument, ToolCallPolicy
from chat_bricks.policies import Json

KEEP = PerArgument("<{key}>{value}</{key}>", raw_values="keep", json=Json(ensure_ascii=False))
REENCODE = PerArgument("<{key}>{value}</{key}>", json=Json(ensure_ascii=False))


def render(policy, arguments):
    call = ToolCallPolicy(tool_call="{arguments}", arguments=policy)
    return call.render([{"function": {"name": "f", "arguments": arguments}}])


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"q":"x","ids":[1,2],"o":{"a":1}}', '<q>x</q><ids>[1,2]</ids><o>{"a":1}</o>'),
        ('{"q": "x", "ids": [1, 2], "o": {"a": 1}}', '<q>x</q><ids>[1, 2]</ids><o>{"a": 1}</o>'),
        ('{"l":["\\u00e9"]}', '<l>["\\u00e9"]</l>'),
        ('{"l":["é"]}', '<l>["é"]</l>'),
        ('{"s":"\\u00e9"}', "<s>é</s>"),
        ("{}", ""),
    ],
)
def test_keep_writes_the_original_text(raw, expected):
    assert render(KEEP, raw) == expected


def test_reencode_is_the_default():
    assert render(REENCODE, '{"ids":[1,2]}') == "<ids>[1, 2]</ids>"


@pytest.mark.parametrize(
    "raw",
    [
        '{"n":1e2}',
        '{"n":1.50}',
        '{"a":1,"a":2}',
        '{"a": 1,"b":2}',
        '{\n  "a": 1\n}',
        ' {"a":1}',
    ],
)
def test_keep_refuses_text_it_cannot_reproduce(raw):
    with pytest.raises(ConversationError, match="text from the string"):
        render(KEEP, raw)


def test_keep_reads_a_double_encoded_string():
    assert render(KEEP, json.dumps('{"ids":[1,2]}')) == "<ids>[1,2]</ids>"


def test_keep_leaves_object_arguments_to_json():
    assert render(KEEP, {"ids": [1, 2], "s": "é"}) == "<ids>[1, 2]</ids><s>é</s>"


def test_keep_with_as_argument_writes_the_string():
    policy = PerArgument("<{key}>{value}</{key}>", raw_values="keep", unparsed_string="as_argument")
    assert render(policy, "Paris") == "<arguments>Paris</arguments>"


def test_settings_are_checked():
    with pytest.raises(ValueError, match="raw_values"):
        PerArgument("{value}", raw_values="slice")
    with pytest.raises(ValueError, match="scalars='json'"):
        PerArgument("{value}", raw_values="keep", scalars="python")
