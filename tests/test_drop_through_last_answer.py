"""``Drop(through_last_answer=True)``: reasoning is dropped from every turn up to
and including the last assistant message without tool calls (Kimi K2.x)."""

import pytest

from chat_bricks import Chat, Drop, ReasoningPolicy, Template, TemplateArgumentError, ToolCallPolicy


def toy(**drop):
    return Template(
        name="toy-last-answer",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{think_block}{content}{tool_calls}</assistant>",
        generation_prompt="<assistant>{think_prefill}",
        observations_template="<tool>{observation}</tool>",
        tool_call_policy=ToolCallPolicy(tool_call="<call {name}>{arguments}</call>"),
        stop_words=["</assistant>"],
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="<think></think>",
            history=Drop(leaves="<think></think>", through_last_answer=True, **drop),
        ),
    )


def call(call_id):
    return {"id": call_id, "type": "function", "function": {"name": "f", "arguments": {}}}


def thinks(prompt):
    return [part.split("</think>")[0] for part in prompt.split("<think>")[1:]]


def test_a_finished_exchange_drops_even_the_final_answer():
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "reasoning_content": "R1", "content": "A1"},
    ]
    assert thinks(Chat(toy(), messages).prompt()) == [""]


def test_the_current_tool_loop_keeps_its_reasoning():
    messages = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning_content": "R1", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "reasoning_content": "R2", "content": "", "tool_calls": [call("c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": "x"},
        {"role": "assistant", "reasoning_content": "R3", "content": "", "tool_calls": [call("c2")]},
        {"role": "tool", "tool_call_id": "c2", "content": "y"},
    ]
    assert thinks(Chat(toy(), messages).prompt()) == ["", "R2", "R3"]


def test_tool_calls_before_the_last_answer_are_dropped_too():
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "reasoning_content": "R1", "content": "", "tool_calls": [call("c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": "x"},
        {"role": "assistant", "reasoning_content": "R2", "content": "A"},
        {"role": "user", "content": "Q2"},
    ]
    assert thinks(Chat(toy(), messages).prompt()) == ["", ""]


def test_without_a_plain_answer_nothing_is_dropped():
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "reasoning_content": "R1", "content": "", "tool_calls": [call("c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": "x"},
    ]
    assert thinks(Chat(toy(), messages).prompt()) == ["R1"]


def test_preserve_thinking_keeps_everything():
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "reasoning_content": "R1", "content": "A1"},
    ]
    assert thinks(Chat(toy(), messages).prompt(preserve_thinking=True)) == ["R1"]


def test_boundary_roles_cannot_be_combined():
    with pytest.raises(TemplateArgumentError, match="replaces boundary_roles"):
        toy(boundary_roles=("user", "developer"))
