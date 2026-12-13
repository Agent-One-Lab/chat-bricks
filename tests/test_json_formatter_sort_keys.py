"""``JsonFormatter(sort_keys=...)``: an explicit choice of key order, written the
same by ``format`` and by the formatter's Jinja (HF's ``tojson`` filter)."""

import pytest
from transformers.utils.chat_template_utils import _compile_jinja_template

from chat_bricks.policies.tool_policy import JsonCompactFormatter, JsonFormatter

TOOLS = [
    {"type": "function", "function": {"name": "café", "parameters": {"z": 1, "a": {"y": [2, 1], "b": None}}}},
    {"type": "function", "function": {"name": "ping"}},
]

FORMATTERS = {
    "compact, kept order (Kimi)": JsonCompactFormatter(sort_keys=False, ensure_ascii=False),
    "compact, sorted": JsonCompactFormatter(sort_keys=True),
    "indented, sorted, one per tool": JsonFormatter(sort_keys=True, indent=2, tool_separator="\n\n"),
    "spaced, kept order, one per tool": JsonFormatter(sort_keys=False, tool_separator=" | ", ensure_ascii=False),
    "minified list, sorted": JsonFormatter(sort_keys=True, json_separators=(",", ":"), format_as_list=True),
}


@pytest.mark.parametrize("name", sorted(FORMATTERS))
def test_format_and_jinja_agree(name):
    formatter = FORMATTERS[name]
    assert _compile_jinja_template(formatter.jinja()).render(tools=TOOLS) == formatter.format(TOOLS)


def test_kept_order_is_the_given_order():
    text = JsonCompactFormatter(sort_keys=False, ensure_ascii=False).format(TOOLS)
    assert text.startswith('[{"type":"function","function":{"name":"café","parameters":{"z":1,')


def test_without_sort_keys_the_compact_formatter_still_sorts():
    assert JsonCompactFormatter().format(TOOLS).startswith('[{"function":{"name":"caf\\u00e9"')
