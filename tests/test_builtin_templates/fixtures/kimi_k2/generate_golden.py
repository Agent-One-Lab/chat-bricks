"""Regenerate ``golden_<model>.json``: what an official Kimi K2.x tokenizer renders.

Usage::

    python generate_golden.py <model> <repo id or local path>

for example ``python generate_golden.py k2.6 moonshotai/Kimi-K2.6``. ``<model>``
names the output file. The model's own tokenizer is loaded with
``trust_remote_code=True`` (its ``tokenization_kimi.py``) and
``apply_chat_template`` is called over the cases below, so the fixtures include
what that code does before the template: it sorts the tools' keys, and from
K2.5 on builds ``tools_ts_str`` from them. Each record keeps its inputs next to
the output, so the tests need neither the model files nor network access.
Keyword arguments a model does not read are passed anyway: they are ignored,
which the tests rely on to use one case list for every model.
"""

import copy
import json
import sys
from pathlib import Path



def fn(name, description, parameters):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


WEATHER = fn(
    "get_weather",
    "Get the weather for a city.",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "The city name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city"],
    },
)
PING = fn("ping", "Check that the service is up.", {"type": "object", "properties": {}})
TOOLS = [WEATHER, PING]
TOOLS_TS = "namespace functions {\n// Get the weather for a city.\ntype get_weather = (_: { city: string }) => any;\n}"


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


SYSTEM = {"role": "system", "content": "You are a careful assistant."}

BASIC = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet back.", "content": "Hi!"},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "reasoning_content": "Simple sum.", "content": "4"},
]

REASONING_ALIAS = [
    {"role": "user", "content": "one"},
    {"role": "assistant", "reasoning": "alias field", "content": "A1"},
    {"role": "user", "content": "two"},
    {"role": "assistant", "reasoning": "alias", "reasoning_content": "both fields", "content": "A2"},
    {"role": "user", "content": "three"},
    {"role": "assistant", "content": "no reasoning"},
]

TOOL_ROUND = [
    {"role": "user", "content": "Weather in Paris?"},
    {
        "role": "assistant",
        "reasoning_content": "Look it up.",
        "content": "Let me check.",
        "tool_calls": [
            call("functions.get_weather:0", "get_weather", {"city": "Paris", "unit": "celsius"}),
            call("functions.ping:1", "ping", "{}"),
        ],
    },
    {"role": "tool", "tool_call_id": "functions.get_weather:0", "content": '{"temp": 21}'},
    {"role": "tool", "tool_call_id": "functions.ping:1", "content": [{"type": "text", "text": "pong"}]},
    {"role": "assistant", "reasoning_content": "Summarize.", "content": "21°C in Paris, café weather."},
]

# The turn after the last plain answer keeps its reasoning in the templates that
# drop it before that answer.
AFTER_ANSWER = TOOL_ROUND + [
    {"role": "user", "content": "And tomorrow?"},
    {
        "role": "assistant",
        "reasoning_content": "Again.",
        "content": "",
        "tool_calls": [call("functions.get_weather:2", "get_weather", {"city": "Paris"})],
    },
    {"role": "tool", "tool_call_id": "functions.get_weather:2", "content": "rain"},
]

TOOL_ONLY_TURN = [
    {"role": "user", "content": "ping it"},
    {"role": "assistant", "content": None, "tool_calls": [call("functions.ping:0", "ping", {})]},
    {"role": "tool", "tool_call_id": "functions.ping:0", "content": "pong"},
]

MID_SYSTEM = [
    SYSTEM,
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet.", "content": "Hi!"},
    {"role": "system", "content": "Answer in French from now on."},
    {"role": "user", "content": "Again"},
]

MEDIA = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Compare "},
            {"type": "image_url", "image_url": {"url": "a.png"}},
            {"type": "text", "text": "with"},
            {"type": "image", "image": "b.png"},
            {"type": "video_url", "video_url": {"url": "c.mp4"}},
            {"type": "text", "text": " please."},
        ],
    },
]

LIST_CONTENT = [
    {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
    {"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]},
    {"role": "assistant", "reasoning_content": "Greet.", "content": [{"type": "text", "text": "Hello."}]},
]

# A message's ``name`` replaces the role in the header in the official templates;
# chat-bricks always writes the role (a known difference the tests check for).
NAMES = [
    {"role": "user", "name": "alice", "content": "Weather?"},
    {
        "role": "assistant",
        "reasoning_content": "Look.",
        "content": "",
        "tool_calls": [call("functions.get_weather:0", "get_weather", {"city": "Paris"})],
    },
    {"role": "tool", "name": "get_weather", "tool_call_id": "functions.get_weather:0", "content": "sun"},
]


# A tool description outside ASCII, and a result without a tool_call_id
TRANSLATE = fn("translate", "Traduire un texte — 翻译文本.", {"type": "object", "properties": {"text": {"type": "string"}}})
UNMATCHED_RESULT = [
    {"role": "user", "content": "Traduis « bonjour »."},
    {"role": "assistant", "content": "", "tool_calls": [call("functions.translate:0", "translate", {"text": "bonjour"})]},
    {"role": "tool", "content": "你好"},
]


# Tool schemas covering every branch of the K2.5+ TypeScript-style encoder
# (tool_declaration_ts.py); earlier models write them as JSON.
def schema_tool(name, params=None, description=None):
    function = {"name": name}
    if description is not None:
        function["description"] = description
    if params is not None:
        function["parameters"] = params
    return {"type": "function", "function": function}


OBJ = lambda props, req=None, **kw: dict({"type": "object", "properties": props}, **({"required": req} if req else {}), **kw)
SCHEMAS = {
 "scalars": [schema_tool("s", OBJ({"a": {"type": "string", "description": "line1\n\nline3", "maxLength": 5, "minLength": 1, "pattern": "^x"},
                         "b": {"type": "integer", "minimum": 0, "maximum": 9}, "c": {"type": "number"}, "d": {"type": "boolean"},
                         "e": {"type": "null"}, "z": {}}, ["b", "a"]), "Multi\nline description")],
 "defaults": [schema_tool("d", OBJ({"s": {"type": "string", "default": "héllo"}, "i": {"type": "integer", "default": 3},
                          "f": {"type": "number", "default": 1.5}, "b": {"type": "boolean", "default": False},
                          "l": {"type": "array", "default": [1, "a"]}, "o": {"type": "object", "default": {"k": None}}}))],
 "nested": [schema_tool("n", OBJ({"o": OBJ({"x": {"type": "string", "description": "inner"}, "y": OBJ({"deep": {"type": "integer"}}, ["deep"])}, ["x"], description="outer obj"),
                        "empty": {"type": "object"}, "emptyprops": OBJ({})}, ["o"]))],
 "arrays": [schema_tool("a", OBJ({"plain": {"type": "array", "items": {"type": "string"}}, "noitems": {"type": "array"},
                        "described": {"type": "array", "items": {"type": "integer", "description": "an id", "minimum": 1}, "minItems": 1, "maxItems": 3},
                        "objs": {"type": "array", "items": OBJ({"k": {"type": "string"}}, ["k"], description="item")},
                        "nested": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}))],
 "enums": [schema_tool("e", OBJ({"s": {"type": "string", "enum": ["a", "b"]}, "mixed": {"enum": ["x", 1, 2.5, True, None]},
                       "nullable": {"type": ["string", "null"], "enum": ["a", None]}, "single": {"type": ["integer"], "enum": [1, 2]},
                       "described": {"enum": [1], "description": "only one"}}))],
 "unions": [schema_tool("u", OBJ({"any": {"anyOf": [{"type": "string"}, {"type": "integer", "description": "num"}, OBJ({"q": {"type": "string"}})]},
                        "list": {"type": ["string", "integer", "boolean", "null", "object", "array", "number"]}}))],
 "refs": [schema_tool("r", dict(OBJ({"p": {"$ref": "#/$defs/Point"}, "ps": {"type": "array", "items": {"$ref": "#/$defs/Point"}}}, ["p"]),
                       **{"$defs": {"Point": OBJ({"x": {"type": "number"}, "y": {"type": "number"}}, ["x", "y"], description="A point"),
                                    "Color": {"type": "string", "enum": ["red", "blue"]}}}), "uses refs")],
 "self_ref": [schema_tool("tree", OBJ({"value": {"type": "integer"}, "children": {"type": "array", "items": {"$ref": "#"}}}, ["value"]), "A tree")],
 "self_ref_empty": [schema_tool("loop", OBJ({"me": {"$ref": "#"}}))],
 "additional": [schema_tool("ad", OBJ({"a": {"type": "string"}}, additionalProperties=True)), schema_tool("ad2", OBJ({}, additionalProperties=False)),
                schema_tool("ad3", {"type": "object", "additionalProperties": {"type": "integer", "description": "count"}}),
                schema_tool("ad4", OBJ({"m": {"type": "object", "additionalProperties": {"type": "string"}}}))],
 "booleans": [schema_tool("b", OBJ({"t": True, "f": False}))],
 "no_params": [schema_tool("p"), schema_tool("q", None, "described"), schema_tool("r", {})],
 "mixed_tools": [{"type": "_plugin", "_plugin": {"name": "x"}}, schema_tool("ok", OBJ({"a": {"type": "string"}}))],
 "only_plugins": [{"type": "_plugin", "_plugin": {"name": "x"}}],
 "empty_function": [{"type": "function", "function": {}}, schema_tool("ok")],
 "unicode": [schema_tool("翻译", OBJ({"文本": {"type": "string", "description": "要翻译的文本 — «texte»"}}, ["文本"]), "Traduire — 翻译")],
 "key_order": [{"function": {"parameters": {"required": ["b"], "properties": {"b": {"type": "string"}, "a": {"type": "string"}}, "type": "object"}, "description": "order", "name": "ko"}, "type": "function"}],
}


# Reasoning after the last answer (kept), in one field or both
def _kept_reasoning(**fields):
    return [
        {"role": "user", "content": "Weather?"},
        dict({"role": "assistant", "content": "", "tool_calls": [call("functions.ping:0", "ping", {})]}, **fields),
        {"role": "tool", "tool_call_id": "functions.ping:0", "content": "up"},
    ]


KEPT_REASONING_ALIAS = _kept_reasoning(reasoning="alias only")
KEPT_REASONING_BOTH = _kept_reasoning(reasoning="from reasoning", reasoning_content="from reasoning_content")


def cases():
    out = []

    def add(name, messages, tools=None, add_generation_prompt=False, **kwargs):
        out.append(dict(name=name, messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, kwargs=kwargs))

    for gen in (False, True):
        add("basic", BASIC, add_generation_prompt=gen)
        add("basic_system", [SYSTEM] + BASIC, add_generation_prompt=gen)
        add("user_only", BASIC[:1], add_generation_prompt=gen)
        add("reasoning_alias", REASONING_ALIAS, add_generation_prompt=gen)
        add("tool_round", TOOL_ROUND, tools=TOOLS, add_generation_prompt=gen)
        add("after_answer", AFTER_ANSWER, tools=TOOLS, add_generation_prompt=gen)
        add("tool_only_turn", TOOL_ONLY_TURN, tools=[PING], add_generation_prompt=gen)
        add("mid_system", MID_SYSTEM, add_generation_prompt=gen)
        add("media", MEDIA, add_generation_prompt=gen)
        add("list_content", LIST_CONTENT, add_generation_prompt=gen)
    for thinking in (True, False):
        for preserve in (None, True, False):
            extra = {} if preserve is None else {"preserve_thinking": preserve}
            add("switches", BASIC, add_generation_prompt=True, thinking=thinking, **extra)
            add("switches_tools", AFTER_ANSWER, tools=TOOLS, add_generation_prompt=True, thinking=thinking, **extra)
    add("preserve_thinking", BASIC, preserve_thinking=True)
    add("tools_ts_str", TOOL_ROUND, tools=TOOLS, tools_ts_str=TOOLS_TS)
    add("tools_ts_str_without_tools", BASIC, tools_ts_str=TOOLS_TS)
    add("tools_on_system_message", [dict(SYSTEM, tools=TOOLS)] + BASIC[:1], add_generation_prompt=True)
    add("names", NAMES, tools=TOOLS)
    add("kept_reasoning_alias", KEPT_REASONING_ALIAS, tools=[PING], add_generation_prompt=True)
    add("kept_reasoning_both_fields", KEPT_REASONING_BOTH, tools=[PING], add_generation_prompt=True)
    add("unmatched_result_non_ascii", UNMATCHED_RESULT, tools=[TRANSLATE], add_generation_prompt=True)
    for name, tools in SCHEMAS.items():
        add(f"tool_schema_{name}", [{"role": "user", "content": "Hi"}], tools=tools, add_generation_prompt=True)
    return out


def main(model, source):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    records = []
    for case in cases():
        output = tokenizer.apply_chat_template(
            copy.deepcopy(case["messages"]),
            tools=copy.deepcopy(case["tools"]),
            add_generation_prompt=case["add_generation_prompt"],
            tokenize=False,
            **case["kwargs"],
        )
        records.append(dict(case, output=output))
    target = Path(__file__).parent / f"golden_{model}.json"
    target.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} cases to {target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
