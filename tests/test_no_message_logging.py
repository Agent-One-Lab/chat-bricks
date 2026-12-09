"""Rendering and tokenizing never log conversation content, even at DEBUG.

Training frameworks (xllm) run with the root logger at DEBUG; a per-conversation
dump of the messages wrote gigabytes of log and, built as an f-string, cost CPU on
every call even when DEBUG was off.
"""
import logging

import pytest

from chat_bricks import Chat, tokenize_conversation

MARK = "zq-marker-7f3a"
TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": f"tool {MARK}",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]
MESSAGES = [
    {"role": "system", "content": f"system {MARK}"},
    {"role": "user", "content": f"user {MARK}"},
    {"role": "assistant", "reasoning_content": f"think {MARK}", "content": f"answer {MARK}"},
]


@pytest.mark.parametrize("template", ["k2-horizon", "qwen3"])
def test_prompt_logs_no_message_content(template, caplog):
    with caplog.at_level(logging.DEBUG):
        prompt = Chat(template, MESSAGES, tools=TOOLS).prompt()
    assert MARK in prompt
    assert MARK not in caplog.text


def test_tokenize_logs_no_message_content(caplog):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Qwen/Qwen3-8B tokenizer unavailable offline: {e}")
    with caplog.at_level(logging.DEBUG):
        out = tokenize_conversation(MESSAGES, tok, "qwen3", tools=TOOLS, max_length=None, return_tensors=None)
    assert out["input_ids"]
    assert MARK not in caplog.text
