"""ToolResultPolicy(order="call_when_ids_unique") (GLM-5.3): a run of tool
results is put in call order only when the ids allow it."""

import pytest

from chat_bricks import Chat, Template, ToolCallPolicy, ToolResultPolicy


def toy(**policy):
    fields = dict(tool_result="[{content}]", tool_results="<obs>{tool_result}", order="call_when_ids_unique")
    fields.update(policy)
    return Template(
        name="toy-ids-unique",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}{tool_calls}</a>",
        generation_prompt="<a>",
        stop_words=["</a>"],
        tool_call_policy=ToolCallPolicy(tool_call="<c {name}>"),
        tool_result_policy=ToolResultPolicy(**fields),
    )


def call(name, call_id=None, **extra):
    out = {"function": {"name": name, "arguments": {}}, **extra}
    if call_id is not None:
        out["id"] = call_id
    return out


def result(text, **ids):
    return {"role": "tool", "content": text, **ids}


def order(calls, results, between=()):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": calls}]
    messages += list(between) + list(results)
    text = Chat(toy(), messages).prompt()
    return [piece.split("]")[0] for piece in text.split("[")[1:]]


CALLS = [call("x", "a"), call("y", "b"), call("z", "c")]


def test_results_follow_the_calls():
    results = [result("C", tool_call_id="c"), result("A", tool_call_id="a"), result("B", tool_call_id="b")]
    assert order(CALLS, results) == ["A", "B", "C"]


def test_answering_some_calls_is_enough():
    assert order(CALLS, [result("C", tool_call_id="c"), result("A", tool_call_id="a")]) == ["A", "C"]


def test_id_is_tool_call_id_else_id_and_compared_as_text():
    calls = [call("x", 1), call("y", tool_call_id="t")]
    results = [result("T", tool_call_id="", id="t"), result("ONE", tool_call_id="1")]
    assert order(calls, results) == ["ONE", "T"]


@pytest.mark.parametrize(
    "calls, results",
    [
        # a call without an id
        ([call("x", "a"), call("y")], [result("B", tool_call_id="b"), result("A", tool_call_id="a")]),
        # a call id repeated
        ([call("x", "a"), call("y", "b"), call("z", "a")], [result("B", tool_call_id="b"), result("A", tool_call_id="a")]),
        # a result without an id
        (CALLS, [result("B", tool_call_id="b"), result("N")]),
        # a result id repeated
        (CALLS, [result("B", tool_call_id="b"), result("A", tool_call_id="a"), result("A2", tool_call_id="a")]),
        # a result id that is no call's
        (CALLS, [result("B", tool_call_id="b"), result("A", tool_call_id="a"), result("Z", tool_call_id="zz")]),
    ],
)
def test_otherwise_the_run_keeps_its_order(calls, results):
    assert order(calls, results) == [r["content"] for r in results]


def test_only_a_run_right_after_the_assistant_message_is_sorted():
    results = [result("B", tool_call_id="b"), result("A", tool_call_id="a")]
    between = [{"role": "user", "content": "u"}]
    assert order(CALLS, results, between) == ["B", "A"]


def test_unknown_order_is_refused():
    with pytest.raises(ValueError, match="call_when_ids_unique"):
        ToolResultPolicy(order="sideways")


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="call_when_ids_unique"):
        toy().jinja_template()
