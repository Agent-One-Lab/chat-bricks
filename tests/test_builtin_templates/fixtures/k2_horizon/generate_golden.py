"""Regenerate ``golden.json``: what the official K2-Horizon chat template renders.

Usage::

    python generate_golden.py /path/to/chat_template.jinja

The official template (``IFM/K2-Horizon-*``, ``chat_template.jinja``) is compiled
exactly as ``tokenizer.apply_chat_template`` compiles it and rendered over the
cases below. Each record keeps its inputs next to the output, so the tests need
neither the template file nor network access.
"""

import itertools
import json
import sys
from pathlib import Path

from transformers.utils.chat_template_utils import _compile_jinja_template

BOS = "<|ifm|begin_of_text|>"

EFFORTS = ["high", "medium", "low"]
PRESENTATIONS = ["markdown", "xml", "json"]
CALL_FORMATS = ["xml", "xml_typed", "json"]


def fn(name, description, parameters, **extra):
    return {"type": "function", "function": dict(name=name, description=description, parameters=parameters, **extra)}


WEATHER = fn(
    "get_weather",
    "Get the weather for a city.",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "The city name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
            "days": {"type": "integer", "description": "Forecast length", "default": 1},
        },
        "required": ["city"],
    },
)

SEARCH = fn(
    "search",
    "Search the web.\nReturns the top results.",
    {
        "type": "object",
        "properties": {
            "queries": {"type": "array", "items": {"type": "string"}, "description": "Search queries"},
            "filters": {
                "type": "object",
                "description": "Optional filters",
                "properties": {
                    "site": {"type": "string"},
                    "after": {"type": ["string", "null"], "description": "ISO date"},
                    "safe": {"type": "boolean", "default": True},
                },
                "required": ["site"],
            },
            "limit": {"anyOf": [{"type": "integer"}, {"type": "string"}], "description": "Max results"},
        },
        "required": ["queries"],
    },
)

NO_ARGS = fn("ping", "Check that the service is up.", {"type": "object", "properties": {}})

WITH_REFS = fn(
    "book",
    "Book a trip.",
    {
        "type": "object",
        "properties": {
            "origin": {"$ref": "#/$defs/Place"},
            "destination": {"$ref": "#/$defs/Place", "description": "Where to"},
            "tags": {"type": "array", "items": {"type": "object", "properties": {"k": {"type": "string"}, "v": {"type": "number"}}}},
            "mode": {"oneOf": [{"type": "string", "enum": ["air", "rail"]}, {"type": "null"}]},
        },
        "required": ["origin", "destination"],
        "$defs": {
            "Place": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "code": {"type": "string", "description": "IATA code"}},
                "required": ["name"],
            }
        },
    },
    returns={"type": "object", "properties": {"id": {"type": "string"}}},
)

# An unknown container-valued key: the official template falls back to JSON for
# the whole tool list.
UNRENDERABLE = fn(
    "odd",
    "A tool the pretty renderers cannot show.",
    {"type": "object", "properties": {"x": {"type": "string", "x-meta": {"nested": {"a": 1}}}}},
)

TOOLS = [WEATHER, SEARCH]
ALL_TOOLS = [WEATHER, SEARCH, NO_ARGS, WITH_REFS]


def call(name, arguments, call_id=None):
    out = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id:
        out["id"] = call_id
    return out


SYSTEM = {"role": "system", "content": "You are a careful assistant."}

BASIC = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet back.", "content": "Hi!"},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "reasoning_content": "Simple sum.", "content": "4"},
]

EFFORT_FIELDS = [
    {"role": "user", "content": "one"},
    {"role": "assistant", "think": "deep", "content": "A1"},
    {"role": "user", "content": "two"},
    {"role": "assistant", "think_fast": "quick", "content": "A2"},
    {"role": "user", "content": "three"},
    {"role": "assistant", "think_faster": "", "content": "A3"},
    {"role": "user", "content": "four"},
    {"role": "assistant", "reasoning": "alias", "content": "A4"},
    {"role": "user", "content": "five"},
    {"role": "assistant", "reasoning_content": "", "content": "A5"},
]

TOOL_ROUND = [
    {"role": "user", "content": "Weather in Paris and news about it?"},
    {
        "role": "assistant",
        "reasoning_content": "Two lookups.",
        "content": "Let me check.",
        "tool_calls": [
            call("get_weather", {"city": "Paris", "unit": "celsius", "days": 3}, "c1"),
            call(
                "search",
                {"queries": ["Paris news", "Paris événements"], "filters": {"site": "example.com", "after": None, "safe": False}, "limit": 5},
                "c2",
            ),
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'},
    {"role": "tool", "tool_call_id": "c2", "content": "result one\nresult two"},
    {"role": "assistant", "reasoning_content": "Summarize.", "content": "21°C and two stories."},
]

TOOL_ONLY_TURN = [
    {"role": "user", "content": "ping it"},
    {"role": "assistant", "reasoning_content": "", "content": None, "tool_calls": [call("ping", {})]},
    {"role": "tool", "content": "pong"},
]

REF_CALLS = [
    {"role": "user", "content": "book it"},
    {
        "role": "assistant",
        "reasoning_content": "Book.",
        "content": "",
        "tool_calls": [
            call(
                "book",
                {
                    "origin": {"name": "Abu Dhabi", "code": "AUH"},
                    "destination": {"name": "Paris"},
                    "tags": [{"k": "a", "v": 1.5}],
                    "mode": "air",
                },
            ),
            call("search", {"queries": ["x"], "limit": "ten"}),
            call("unknown_tool", {"flag": True, "n": 1.5, "nothing": None}),
        ],
    },
]

MID_SYSTEM = [
    SYSTEM,
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet.", "content": "Hi!"},
    {"role": "system", "content": "Answer in French from now on."},
    {"role": "user", "content": "Again"},
]


# Turns with two reasoning fields: the official template reads think,
# think_fast, think_faster, reasoning_content, reasoning, first string wins
TWO_FIELDS = [
    {"role": "user", "content": "one"},
    {"role": "assistant", "think_fast": "quick", "reasoning_content": "canonical", "content": "A1"},
    {"role": "user", "content": "two"},
    {"role": "assistant", "think_faster": "fastest", "think": "deep", "content": "A2"},
    {"role": "user", "content": "three"},
    {"role": "assistant", "reasoning": "alias", "reasoning_content": "canonical", "content": "A3"},
    {"role": "user", "content": "four"},
]


def cases():
    out = []

    def add(name, messages, tools=None, add_generation_prompt=False, **kwargs):
        out.append(dict(name=name, messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, kwargs=kwargs))

    for gen in (False, True):
        add("basic", BASIC, add_generation_prompt=gen)
        add("basic_system", [SYSTEM] + BASIC, add_generation_prompt=gen)
        add("user_only", BASIC[:1], add_generation_prompt=gen)
        add("effort_fields", EFFORT_FIELDS, add_generation_prompt=gen)
        add("two_reasoning_fields", TWO_FIELDS, add_generation_prompt=gen)
        add("mid_system", MID_SYSTEM, add_generation_prompt=gen)
        add("tool_only_turn", TOOL_ONLY_TURN, tools=[NO_ARGS], add_generation_prompt=gen)
    for effort in EFFORTS:
        add("effort", BASIC, add_generation_prompt=True, reasoning_effort=effort)
        add("effort_fields_arg", EFFORT_FIELDS, add_generation_prompt=True, reasoning_effort=effort)
    for presentation, call_format in itertools.product(PRESENTATIONS, CALL_FORMATS):
        kwargs = dict(tool_presentation_format=presentation, tool_call_format=call_format)
        add("tool_round", TOOL_ROUND, tools=TOOLS, **kwargs)
        add("tool_round_system", [SYSTEM] + TOOL_ROUND, tools=TOOLS, add_generation_prompt=True, **kwargs)
        add("ref_calls", REF_CALLS, tools=ALL_TOOLS, **kwargs)
        add("fallback_to_json", TOOL_ROUND[:1], tools=TOOLS + [UNRENDERABLE], add_generation_prompt=True, **kwargs)
    add("tools_no_system_defaults", TOOL_ROUND, tools=TOOLS, add_generation_prompt=True)
    add("tools_on_system_message", [dict(SYSTEM, tools=TOOLS)] + TOOL_ROUND)
    for effort in EFFORTS:
        add("tools_effort", TOOL_ROUND, tools=ALL_TOOLS, add_generation_prompt=True, reasoning_effort=effort, tool_call_format="xml_typed")
    return out


def main(template_path):
    compiled = _compile_jinja_template(Path(template_path).read_text(encoding="utf-8"))
    records = []
    for case in cases():
        output = compiled.render(
            messages=case["messages"],
            tools=case["tools"],
            add_generation_prompt=case["add_generation_prompt"],
            bos_token=BOS,
            **case["kwargs"],
        )
        records.append(dict(case, output=output))
    target = Path(__file__).parent / "golden.json"
    target.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} cases to {target}")


if __name__ == "__main__":
    main(sys.argv[1])
