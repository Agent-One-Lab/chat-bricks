"""``TypeScriptFormatter``: Kimi's TypeScript-style tool declaration.

The expected texts below are what the official encoder (moonshotai/Kimi-K2.6,
``tool_declaration_ts.py``, through the tokenizer) writes for the same tools.
``test_builtin_templates/test_kimi_k2_golden.py`` checks many more schemas
against fixtures rendered by the official tokenizers.
"""

import pytest
from transformers.utils.chat_template_utils import _compile_jinja_template

from chat_bricks import ConversationError, TypeScriptFormatter


def fn(name, parameters, description):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


POINT = {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"], "description": "A point"}
REFS = fn(
    "r",
    {
        "type": "object",
        "properties": {"p": {"$ref": "#/$defs/Point"}, "ps": {"type": "array", "items": {"$ref": "#/$defs/Point"}}},
        "required": ["p"],
        "$defs": {"Point": POINT, "Color": {"type": "string", "enum": ["red", "blue"]}},
    },
    "uses refs",
)
TREE = fn(
    "tree",
    {"type": "object", "properties": {"value": {"type": "integer"}, "children": {"type": "array", "items": {"$ref": "#"}}}, "required": ["value"]},
    "A tree",
)


def test_definitions_and_references():
    assert TypeScriptFormatter().format([REFS]) == (
        "# Tools\n\n## functions\nnamespace functions {\n"
        'interface Color "red" | "blue"\n'
        "// A point\ninterface Point {\n  x: number,\n  y: number\n}\n"
        "// uses refs\ntype r = (_: {\n  p: Point,\n  ps?: Array<Point>\n}) => any;\n}\n"
    )


def test_a_schema_that_refers_to_itself():
    assert TypeScriptFormatter().format([TREE]) == (
        "# Tools\n\n## functions\nnamespace functions {\n"
        "interface parameters {\n  children?: Array<parameters>,\n  value: number\n}\n"
        "// A tree\ntype tree = (_: parameters) => any;\n}\n"
    )


def test_without_function_tools_the_sorted_json_list_is_written():
    assert TypeScriptFormatter().format([{"type": "_plugin", "_plugin": {"name": "x"}}]) == '[{"_plugin":{"name":"x"},"type":"_plugin"}]'


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#/$defs/Missing"},
        {"$ref": "other.json"},
        {"type": "string", "enum": [1]},
        {"type": ["string", "integer", "null"], "enum": ["a"]},
        {"description": "no type"},
        {"type": ["string", "date"]},
    ],
)
def test_a_schema_the_encoder_cannot_write_is_refused(schema):
    # The official tokenizer prints a message and writes the JSON list instead.
    tool = fn("x", {"type": "object", "properties": {"e": schema}}, "x")
    with pytest.raises(ConversationError, match="cannot be written in TypeScript style"):
        TypeScriptFormatter().format([tool])


def test_the_jinja_form_writes_the_sorted_json_list():
    tools = [REFS, TREE]
    text = _compile_jinja_template(TypeScriptFormatter().jinja()).render(tools=tools)
    assert text == TypeScriptFormatter().fallback.format(tools)
    assert text.startswith('[{"function":{"description":"uses refs"')
