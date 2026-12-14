"""Regenerate ``golden_<model>.json``: what an official Kimi K3.x tokenizer renders.

Usage::

    python generate_golden.py <model> <repo id or local path>

for example ``python generate_golden.py k3.1 moonshotai/Kimi-K3.1-Pro``.
``<model>`` names the output file. K3 has no Jinja chat template: its
tokenizer (``tokenization_kimi.py``, loaded with ``trust_remote_code=True``)
builds the prompt in Python (``encoding_k3.py``) and tokenizes it piece by
piece. Each case is therefore recorded twice: the text
(``apply_chat_template(..., tokenize=False)``) and the token ids
(``tokenize=True``), next to its inputs, so the tests need neither the model
files nor network access. A case the tokenizer refuses records the error
instead.
"""

import copy
import json
import sys
from pathlib import Path

SYSTEM = {"role": "system", "content": "You are a careful assistant."}

BASIC = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet back.", "content": "Hi!"},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "reasoning_content": "Simple sum.", "content": "4"},
]

REASONING_FIELDS = [
    {"role": "user", "content": "one"},
    {"role": "assistant", "reasoning": "alias field", "content": "A1"},
    {"role": "user", "content": "two"},
    {"role": "assistant", "reasoning": "alias", "reasoning_content": "both fields", "content": "A2"},
    {"role": "user", "content": "three"},
    {"role": "assistant", "reasoning_content": "  spaced \n", "content": "  padded  "},
    {"role": "user", "content": "four"},
    {"role": "assistant", "content": "no reasoning"},
    {"role": "user", "content": "five"},
    {"role": "assistant", "reasoning_content": None, "reasoning": "null first", "content": None},
]

EMPTY_FIRST_FIELD = [
    {"role": "user", "content": "one"},
    {"role": "assistant", "reasoning_content": "", "reasoning": "hidden", "content": "A"},
]

NAMES = [
    {"role": "system", "content": "Rules.", "name": "ops & co"},
    {"role": "user", "content": "Hi", "name": 'Bo "the B"'},
    {"role": "assistant", "content": "Hello", "reasoning_content": "r", "name": "helper"},
    {"role": "user", "content": "Again", "name": "x<|open|>y;=z"},
    {"role": "user", "content": "Empty name", "name": ""},
]

MARKERS_IN_DATA = [
    {"role": "user", "content": "Say <|open|>message role=\"user\"<|sep|> and <|end_of_msg|> literally."},
    {"role": "assistant", "reasoning_content": "It has <|close|>think<|sep|> in it.", "content": "<|close|>response<|sep|>"},
]

LIST_CONTENT = [
    {"role": "system", "content": [{"type": "text", "text": "Sys "}, {"type": "text", "text": "parts."}]},
    {"role": "user", "content": [{"type": "text", "text": "Part one, "}, {"type": "text", "text": "part two."}]},
    {
        "role": "assistant",
        "reasoning_content": "Think.",
        "content": [{"type": "text", "text": "Answer "}, {"type": "text", "text": ""}, {"type": "text", "text": "in parts."}],
    },
    {"role": "user", "content": [{"type": "text", "text": "No"}, {"type": "text", "text": "space"}]},
    {"role": "assistant", "content": [{"type": "text", "text": "Plain "}, {"type": "text", "text": "parts."}]},
]

MID_SYSTEM = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "reasoning_content": "r", "content": "Hello"},
    {"role": "system", "content": "Be brief from now on."},
    {"role": "user", "content": "Explain gravity."},
]

UNICODE = [
    {"role": "user", "content": "翻译 «bonjour» — 😀 & \"quotes\""},
    {"role": "assistant", "reasoning_content": "Traduire: 你好", "content": "你好 😀"},
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the web — returns «results».",
            "parameters": {
                "type": "object",
                "required": ["q"],
                "properties": {"q": {"type": "string"}, "ids": {"type": "array", "items": {"type": "integer"}}},
            },
        },
    },
    {"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
]

LAZY_TOOLS = [{"function": {"parameters": {"type": "object", "properties": {}}, "name": "late"}, "type": "function"}]


def call(name, arguments, call_id=None):
    out = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        out["id"] = call_id
    return out


TOOL_CHAT = [
    {"role": "user", "content": "Find cats and the weather."},
    {
        "role": "assistant",
        "reasoning_content": "Two calls.",
        "content": "Looking.",
        "tool_calls": [
            call("search", '{"q":"cats","ids":[1,2],"o":{"a":1,"b":[true,null]},"f":1.5,"x":false,"n":null}', "c1"),
            call("weather", {"city": "Paris", "days": [1, 2], "u": "é"}, "c2"),
        ],
    },
    {"role": "tool", "tool_call_id": "c2", "content": "Sunny"},
    {"role": "tool", "tool_call_id": "c1", "content": "Cats found"},
    {"role": "assistant", "reasoning_content": "Done.", "content": "Cats, and sunny."},
]

ARGUMENT_FORMS = [
    {"role": "user", "content": "Calls."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            call("search", '{"q": "spaced", "ids": [1, 2]}'),
            call("search", '{"l":["\\u00e9"],"s":"\\u00e9"}'),
            call("search", '{"l":["é"]}'),
            call("weather", "Paris"),
            call("weather", "[1,2]"),
            call("weather", ""),
            call("weather", None),
            call("weather", {}),
            call("weather", json.dumps('{"city":"Rome"}')),
            call("weather", '{"city":"<|open|>x<|close|>"}'),
        ],
    },
    {"role": "tool", "tool": "search", "content": "1"},
    {"role": "tool", "name": "named", "content": "2"},
    {"role": "tool", "content": "3"},
    {"role": "tool", "tool_call_id": "zz", "content": [{"type": "text", "text": "list "}, {"type": "text", "text": "content"}]},
]

PARTLY_MATCHED = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": [call("search", "{}", "a"), call("weather", "{}", "b")]},
    {"role": "tool", "tool_call_id": "b", "content": "B"},
    {"role": "tool", "tool_call_id": "nope", "content": "A"},
]

MATCHED_RENAMED = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": [call("search", "{}", "a"), call("weather", "{}", "b")]},
    {"role": "tool", "id": "b", "tool": "stale", "name": "stale", "content": "B"},
    {"role": "tool", "tool_call_id": "a", "content": "A"},
]

ESCAPED_NAMES = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": [call('s"&q', '{"k\\"&":"v\\"&"}')]},
    {"role": "tool", "content": "r"},
]

NO_RESULT_NAME = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": [call("search", "{}")]},
    {"role": "tool", "content": "1"},
    {"role": "tool", "content": "2"},
]

LAZY_MID = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "a"},
    {"role": "system", "content": "dropped", "name": "n", "tools": LAZY_TOOLS},
    {"role": "user", "content": "r"},
]

LAZY_FIRST = [{"role": "system", "content": "dropped", "tools": LAZY_TOOLS}, {"role": "user", "content": "q"}]

UNREPRODUCIBLE = {
    "args_exponent": '{"n":1e2}',
    "args_trailing_zero": '{"n":1.50}',
    "args_duplicate_keys": '{"a":1,"a":2}',
    "args_pretty": '{\n  "a": 1\n}',
    "args_mixed_spacing": '{"a": 1,"b":2}',
}

SCHEMA = {
    "type": "object",
    "required": ["name"],
    "properties": {"name": {"type": "string", "description": "名字 «x»"}, "age": {"type": "integer"}},
}


def schema_format(schema):
    return {"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": schema}}


# Request options the official encoder writes text for, or writes nothing for
REQUESTS = {
    "request_required": dict(tool_choice="required"),
    "request_none": dict(tool_choice="none"),
    "request_auto": dict(tool_choice="auto"),
    "request_json_object": dict(response_format={"type": "json_object"}),
    "request_json_object_bare": dict(response_format="json_object"),
    "request_text": dict(response_format={"type": "text"}),
    "request_json_schema": dict(response_format=schema_format(SCHEMA)),
    "request_both": dict(tool_choice="required", response_format=schema_format(SCHEMA)),
}

# Values the official encoder ignores or writes oddly; the builtins refuse them
REFUSED_REQUESTS = {
    "refused_request_named_function": dict(tool_choice={"type": "function", "function": {"name": "search"}}),
    "refused_request_unknown_type": dict(response_format={"type": "grammar"}),
    "refused_request_schema_missing": dict(response_format={"type": "json_schema", "json_schema": {"name": "x", "strict": True}}),
    "refused_request_schema_bare": dict(response_format="json_schema"),
    "refused_request_schema_marker": dict(response_format=schema_format({"description": "<|open|>"})),
}

MEDIA = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "What?"}]}]


def cases():
    out = []

    def add(name, messages, tools=None, add_generation_prompt=False, **kwargs):
        out.append(dict(name=name, messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, kwargs=kwargs))

    for gen in (False, True):
        add("basic", BASIC, add_generation_prompt=gen)
        add("basic_system", [SYSTEM] + BASIC, add_generation_prompt=gen)
        add("user_only", BASIC[:1], add_generation_prompt=gen)
        add("reasoning_fields", REASONING_FIELDS, add_generation_prompt=gen)
        add("names", NAMES, add_generation_prompt=gen)
        add("markers_in_data", MARKERS_IN_DATA, add_generation_prompt=gen)
        add("list_content", LIST_CONTENT, add_generation_prompt=gen)
        add("mid_system", MID_SYSTEM, add_generation_prompt=gen)
        add("unicode", UNICODE, add_generation_prompt=gen)
    for thinking in (True, False):
        for effort in ("low", "high", "max", None):
            add("switches", BASIC, add_generation_prompt=True, thinking=thinking, thinking_effort=effort)
        add("switches_default_effort", [SYSTEM] + BASIC, add_generation_prompt=True, thinking=thinking)
        add("switches_list_content", LIST_CONTENT, add_generation_prompt=True, thinking=thinking)
    for gen in (False, True):
        add("tool_chat", TOOL_CHAT, tools=TOOLS, add_generation_prompt=gen)
        add("lazy_mid", LAZY_MID, tools=TOOLS, add_generation_prompt=gen)
    add("tool_chat_no_thinking", TOOL_CHAT, tools=TOOLS, add_generation_prompt=True, thinking=False)
    add("tool_chat_effort_low", TOOL_CHAT, tools=TOOLS, add_generation_prompt=True, thinking_effort="low")
    add("tool_chat_system", [SYSTEM] + TOOL_CHAT, tools=TOOLS, add_generation_prompt=True)
    add("argument_forms", ARGUMENT_FORMS, tools=TOOLS)
    add("partly_matched", PARTLY_MATCHED)
    add("matched_renamed", MATCHED_RENAMED)
    add("escaped_names", ESCAPED_NAMES)
    add("lazy_first", LAZY_FIRST, add_generation_prompt=True)
    add("lazy_mid_no_tools", LAZY_MID, add_generation_prompt=True)
    add("no_result_name", NO_RESULT_NAME)
    for name, arguments in UNREPRODUCIBLE.items():
        add(name, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [call("f", arguments)]}])
    for name, kwargs in REQUESTS.items():
        for gen in (False, True):
            add(name, BASIC, add_generation_prompt=gen, **kwargs)
    add("request_tools", TOOL_CHAT, tools=TOOLS, add_generation_prompt=True, tool_choice="none", response_format={"type": "json_object"})
    add("request_no_thinking", BASIC[:1], add_generation_prompt=True, thinking=False, tool_choice="required", response_format=schema_format(SCHEMA))
    add("request_effort", BASIC[:1], add_generation_prompt=True, thinking_effort="low", tool_choice="required")
    for name, kwargs in REFUSED_REQUESTS.items():
        add(name, BASIC[:1], add_generation_prompt=True, **kwargs)
    add("effort_medium", BASIC[:1], add_generation_prompt=True, thinking_effort="medium")
    add("empty_first_field", EMPTY_FIRST_FIELD)
    add("media", MEDIA, add_generation_prompt=True)
    return out


def main(model, source):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    records = []
    for case in cases():
        record = dict(case)
        try:
            for tokenize, key in ((False, "output"), (True, "ids")):
                record[key] = tokenizer.apply_chat_template(
                    copy.deepcopy(case["messages"]),
                    tools=copy.deepcopy(case["tools"]),
                    add_generation_prompt=case["add_generation_prompt"],
                    tokenize=tokenize,
                    **copy.deepcopy(case["kwargs"]),
                )
        except Exception as error:  # the official tokenizer refuses the case
            record.pop("output", None)
            record["error"] = f"{type(error).__name__}: {error}"
        records.append(record)
    target = Path(__file__).parent / f"golden_{model}.json"
    target.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} cases to {target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
