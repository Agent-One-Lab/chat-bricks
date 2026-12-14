"""Regenerate ``golden.json``: what the official Qwen3 chat template renders.

Usage::

    python generate_golden.py            # uses the template of Qwen/Qwen3-8B

The template is compiled exactly as ``tokenizer.apply_chat_template`` compiles
it. Each record keeps its inputs next to the output, so the tests need neither
the tokenizer nor network access.
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

MODEL = "Qwen/Qwen3-8B"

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

AGENT = [
    {"role": "user", "content": "3*5 then look it up"},
    {"role": "assistant", "reasoning_content": "Multiply first.", "content": "", "tool_calls": [call("multiply", {"x": 3, "y": 5})]},
    {"role": "tool", "content": "15"},
    {"role": "assistant", "content": "Now looking up.", "tool_calls": [call("lookup", {"q": "quinze é"}), call("lookup", '{"q": "raw string"}')]},
    {"role": "tool", "content": "found A"},
    {"role": "tool", "content": "found B"},
    {"role": "assistant", "reasoning_content": "Done.", "content": "15, and I found A and B."},
]

AGENT_THEN_USER = AGENT + [
    {"role": "user", "content": "Thanks, again with 2*2"},
    {"role": "assistant", "reasoning_content": "Again.", "content": None, "tool_calls": [call("multiply", {"x": 2, "y": 2})]},
    {"role": "tool", "content": "4"},
]

CALL_WITH_INLINE = [
    {"role": "user", "content": "go"},
    {"role": "assistant", "content": "<think>plan</think>\n\nCalling.", "tool_calls": [call("multiply", {"x": 1, "y": 2})]},
    {"role": "tool", "content": "2"},
    {"role": "assistant", "content": "<think>wrap up</think>", "tool_calls": [call("lookup", {"q": "z"})]},
]


def cases():
    out = []
    scenarios = {
        "field": (FIELD, None),
        "field_system": ([SYSTEM] + FIELD, None),
        "inline": (INLINE, None),
        "no_reasoning": (NO_REASONING, None),
        "empty_reasoning": (EMPTY_REASONING, None),
        "agent": (AGENT, TOOLS),
        "agent_system": ([SYSTEM] + AGENT, TOOLS),
        "agent_then_user": (AGENT_THEN_USER, TOOLS),
        "call_with_inline": (CALL_WITH_INLINE, TOOLS),
        "tools_no_calls": (FIELD, TOOLS),
    }
    for name, (messages, tools) in scenarios.items():
        # Every prefix of the conversation: with a generation prompt where the
        # model would be asked to answer, without one where it just did.
        for end in range(1, len(messages) + 1):
            prefix = messages[:end]
            if prefix[-1]["role"] == "system":
                continue
            generate = prefix[-1]["role"] != "assistant"
            if not generate and end != len(messages) and name not in ("field", "agent"):
                continue
            for kwargs in ({}, {"enable_thinking": True}, {"enable_thinking": False}):
                out.append(dict(name=f"{name}[:{end}]", messages=prefix, tools=tools,
                                add_generation_prompt=generate, kwargs=kwargs))
    return out


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    compiled = _compile_jinja_template(tokenizer.chat_template)
    records = []
    for case in cases():
        output = compiled.render(
            messages=case["messages"],
            tools=case["tools"],
            add_generation_prompt=case["add_generation_prompt"],
            **case["kwargs"],
        )
        records.append(dict(case, output=output))
    target = Path(__file__).parent / "golden.json"
    target.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} cases to {target}")


if __name__ == "__main__":
    main()
