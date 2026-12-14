"""Regenerate the golden files: what the official Qwen3.5 / 3.6 / 3.8 chat
templates render.

Usage::

    python generate_golden.py

Each template is downloaded from the Hugging Face model and compiled exactly
as ``tokenizer.apply_chat_template`` compiles it. Each record keeps its
inputs next to the output, so the tests need neither the tokenizer nor network
access.
"""

import json
from pathlib import Path

from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

HERE = Path(__file__).parent

MODELS = {
    "qwen3.5": "Qwen/Qwen3.5-9B",
    "qwen3.6": "Qwen/Qwen3.6-27B",
    "qwen3.8": "Qwen/Qwen3.8-27B",
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two numbers — café style",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look something up",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    },
]


def call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


SYSTEM = {"role": "system", "content": "You are helpful."}

FIELD = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "Greet back.", "content": "Hi!"},
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "reasoning_content": "\nSum.\n", "content": "\n4"},
]

INLINE = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "<think>\nGreet back.\n</think>\n\nHi!"},
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": "<think> Sum. </think> 4"},
]

NO_REASONING = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi!"},
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": "4"},
]

EMPTY_REASONING = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "reasoning_content": "", "content": "Hi!"},
]

# Surrounding whitespace everywhere: every template trims it.
WHITESPACE = [
    {"role": "system", "content": "  \nYou are helpful.\n\n"},
    {"role": "user", "content": "\n  Hello  \n"},
    {"role": "assistant", "reasoning_content": "  Greet back. \n", "content": "\n\n Hi! \n"},
    {"role": "user", "content": " 2+2? "},
]

# Content given as typed parts, with an image between text parts.
PARTS = [
    {"role": "user", "content": [
        {"type": "text", "text": "  \n"},
        {"type": "text", "text": " Look: "},
        {"type": "image"},
        {"type": "text", "text": " what is it?  "},
    ]},
    {"role": "assistant", "reasoning_content": "A cat.", "content": [{"type": "text", "text": " A cat. "}]},
]

# Arguments of every JSON type.
TYPED_ARGUMENTS = {
    "x": 3, "y": 1.5, "flag": True, "missing": None,
    "items": [1, True, None, "a"], "options": {"deep": None, "on": False}, "q": " spaced ",
}

AGENT = [
    {"role": "user", "content": "3*5 then look it up"},
    {"role": "assistant", "reasoning_content": "Multiply first.", "content": "", "tool_calls": [call("multiply", {"x": 3, "y": 5})]},
    {"role": "tool", "content": "15"},
    {"role": "assistant", "content": "Now looking up.", "tool_calls": [call("lookup", {"q": "quinze é"}), call("lookup", {"q": "second"})]},
    {"role": "tool", "content": "found A"},
    {"role": "tool", "content": " found B \n"},
    {"role": "assistant", "reasoning_content": "Done.", "content": "15, and I found A and B."},
]

AGENT_THEN_USER = AGENT + [
    {"role": "user", "content": "Thanks, again with 2*2"},
    {"role": "assistant", "reasoning_content": "Again.", "content": None, "tool_calls": [call("multiply", {"x": 2, "y": 2})]},
    {"role": "tool", "content": "4"},
]

# Tool-call turns that all carry reasoning.
AGENT_ALL_REASONING = [
    {"role": "user", "content": "3*5 then look it up"},
    {"role": "assistant", "reasoning_content": "Multiply first.", "content": "", "tool_calls": [call("multiply", {"x": 3, "y": 5})]},
    {"role": "tool", "content": "15"},
    {"role": "assistant", "reasoning_content": "Look up next.", "content": "Looking up.", "tool_calls": [call("lookup", {"q": "15"})]},
    {"role": "tool", "content": "found"},
    {"role": "assistant", "reasoning_content": "Done.", "content": "Found it."},
]

TYPED_CALL = [
    {"role": "user", "content": "call with everything"},
    {"role": "assistant", "reasoning_content": "Call.", "content": "Calling.", "tool_calls": [call("multiply", TYPED_ARGUMENTS)]},
    {"role": "tool", "content": "ok"},
]

CALL_WITH_INLINE = [
    {"role": "user", "content": "go"},
    {"role": "assistant", "content": "<think>plan</think>\n\nCalling.", "tool_calls": [call("multiply", {"x": 1, "y": 2})]},
    {"role": "tool", "content": "2"},
    {"role": "assistant", "content": "<think>wrap up</think>", "tool_calls": [call("lookup", {"q": "z"})]},
]

EMPTY_SYSTEM = [{"role": "system", "content": ""}] + FIELD[:2]


def kwargs_for(model):
    sets = [{}, {"enable_thinking": True}, {"enable_thinking": False}]
    if model in ("qwen3.6", "qwen3.8"):
        sets += [{"preserve_thinking": True}, {"preserve_thinking": False}]
    if model == "qwen3.8":
        sets += [
            {"reasoning_effort": level, **extra}
            for level in ("xhigh", "medium", "low")
            for extra in ({}, {"enable_thinking": False})
        ]
    return sets


def cases(model):
    out = []
    scenarios = {
        "field": (FIELD, None),
        "field_system": ([SYSTEM] + FIELD, None),
        "inline": (INLINE, None),
        "no_reasoning": (NO_REASONING, None),
        "empty_reasoning": (EMPTY_REASONING, None),
        "whitespace": (WHITESPACE, None),
        "whitespace_tools": (WHITESPACE, TOOLS),
        "parts": (PARTS, None),
        "empty_system": (EMPTY_SYSTEM, None),
        "agent": (AGENT, TOOLS),
        "agent_system": ([SYSTEM] + AGENT, TOOLS),
        "agent_then_user": (AGENT_THEN_USER, TOOLS),
        "agent_all_reasoning": (AGENT_ALL_REASONING, TOOLS),
        "typed_call": (TYPED_CALL, TOOLS),
        "call_with_inline": (CALL_WITH_INLINE, TOOLS),
        "tools_no_calls": (FIELD, TOOLS),
    }
    full_prefixes = ("field", "agent", "agent_all_reasoning")
    for name, (messages, tools) in scenarios.items():
        # Every prefix of the conversation: with a generation prompt where the
        # model would be asked to answer, without one where it just did.
        for end in range(1, len(messages) + 1):
            prefix = messages[:end]
            if prefix[-1]["role"] == "system":
                continue
            generate = prefix[-1]["role"] != "assistant"
            if not generate and end != len(messages) and name not in full_prefixes:
                continue
            for kwargs in kwargs_for(model):
                out.append(dict(name=f"{name}[:{end}]", messages=prefix, tools=tools,
                                add_generation_prompt=generate, kwargs=kwargs))
    return out


def load_template(model_id):
    return AutoTokenizer.from_pretrained(model_id).chat_template


def main():
    for model, model_id in MODELS.items():
        compiled = _compile_jinja_template(load_template(model_id))
        records = []
        for case in cases(model):
            output = compiled.render(
                messages=case["messages"],
                tools=case["tools"],
                add_generation_prompt=case["add_generation_prompt"],
                **case["kwargs"],
            )
            records.append(dict(case, output=output))
        target = HERE / f"golden_{model}.json"
        target.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {len(records)} cases to {target}")


if __name__ == "__main__":
    main()
