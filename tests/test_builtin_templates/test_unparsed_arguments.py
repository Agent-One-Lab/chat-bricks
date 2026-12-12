"""Tool-call arguments given as a string that is not JSON, in templates that write
one tag per argument (PerArgument).

Such arguments have no keys. They are rejected, except by deepseek-v4, whose
reference encoder writes them as one ``arguments`` parameter. A JSON object
string is parsed and written as usual."""

import pytest

from chat_bricks import Chat, ConversationError
from chat_bricks.policies import PerArgument

PER_ARGUMENT = ["qwen3.5", "qwen3.6", "qwen3.8", "k2-horizon", "deepseek-v4"]
UNPARSED = ["", "Paris", '{"city": "Paris"', "[1, 2]", "5", "null"]


def _messages(arguments):
    return [
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Look it up.",
            "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": arguments}}
            ],
        },
        {"role": "tool", "content": "Sunny"},
    ]


def _prompt(name, arguments):
    # strict=False: k2-horizon otherwise refuses every string before this point.
    kwargs = {"strict": False} if name == "k2-horizon" else {}
    return Chat(name, _messages(arguments)).prompt(**kwargs)


@pytest.mark.parametrize("arguments", UNPARSED)
@pytest.mark.parametrize("name", [n for n in PER_ARGUMENT if n != "deepseek-v4"])
def test_rejected(name, arguments):
    with pytest.raises(ConversationError, match="get_weather"):
        _prompt(name, arguments)


@pytest.mark.parametrize("arguments", ["", "Paris"])
def test_deepseek_v4_writes_one_arguments_parameter(arguments):
    """As ``encode_arguments_to_dsml`` in DeepSeek-V4's reference encoder."""
    expected = (
        '<｜DSML｜invoke name="get_weather">\n'
        f'<｜DSML｜parameter name="arguments" string="true">{arguments}</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>"
    )
    assert expected in _prompt("deepseek-v4", arguments)


@pytest.mark.parametrize("arguments", ["[1, 2]", "5", "null"])
def test_deepseek_v4_rejects_json_that_is_not_an_object(arguments):
    """The reference encoder fails on these too (they have no ``items()``)."""
    with pytest.raises(ConversationError, match="get_weather"):
        _prompt("deepseek-v4", arguments)


@pytest.mark.parametrize("name", PER_ARGUMENT)
def test_json_object_string_is_parsed(name):
    from_string = _prompt(name, '{"city": "Paris"}')
    assert from_string == _prompt(name, {"city": "Paris"})
    assert "Paris" in from_string


def test_unparsed_string_rejects_unknown_values():
    with pytest.raises(ValueError, match="unparsed_string"):
        PerArgument("{value}", unparsed_string="drop")
