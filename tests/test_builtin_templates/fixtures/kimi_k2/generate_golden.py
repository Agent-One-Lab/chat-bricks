"""Regenerate ``golden_<model>.json``: what an official Kimi K2.x chat template renders.

Usage::

    python generate_golden.py <model> /path/to/chat_template.jinja

``<model>`` names the output file (for example ``k2.6`` writes
``golden_k2.6.json``). The official template (``moonshotai/Kimi-K2-*``,
``chat_template.jinja``) is compiled exactly as ``tokenizer.apply_chat_template``
compiles it and rendered over the cases below, with the tools sorted first as
the model's tokenizer does. Each record keeps its inputs next
to the output, so the tests need neither the template file nor network access.
Keyword arguments a template does not read are passed anyway: a chat template
ignores them, which the tests rely on to use one case list for every model.
"""

import json
import sys
from pathlib import Path

from transformers.utils.chat_template_utils import _compile_jinja_template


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
    add("unmatched_result_non_ascii", UNMATCHED_RESULT, tools=[TRANSLATE], add_generation_prompt=True)
    return out


def deep_sort_dict(obj):
    """What every Kimi K2 tokenizer's apply_chat_template does to the tools
    before rendering (tokenization_kimi.py)."""
    if isinstance(obj, dict):
        return {k: deep_sort_dict(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [deep_sort_dict(item) for item in obj]
    return obj


def main(model, template_path):
    compiled = _compile_jinja_template(Path(template_path).read_text(encoding="utf-8"))
    records = []
    for case in cases():
        output = compiled.render(
            messages=case["messages"],
            tools=deep_sort_dict(case["tools"]),
            add_generation_prompt=case["add_generation_prompt"],
            **case["kwargs"],
        )
        records.append(dict(case, output=output))
    target = Path(__file__).parent / f"golden_{model}.json"
    target.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} cases to {target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
