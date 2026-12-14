"""ToolResultPolicy's {tool_name} and {index}: which tool a result came from,
and its position since the last assistant message."""

import pytest

from chat_bricks import Chat, ConversationError, Template, ToolCallPolicy, ToolResultPolicy


def toy(**policy):
    fields = dict(tool_result="[{tool_name} {index}]{content}", merge=False)
    fields.update(policy)
    return Template(
        name="toy-result-labels",
        system_template="<s>{system_message}</s>",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}{tool_calls}</a>",
        generation_prompt="<a>",
        stop_words=["</a>"],
        tool_call_policy=ToolCallPolicy(tool_call="<c {name}>"),
        tool_result_policy=ToolResultPolicy(**fields),
    )


def call(name, call_id=None):
    return {"id": call_id, "function": {"name": name, "arguments": {}}}


def prompt(template, messages):
    return Chat(template, messages).prompt()


def results(text):
    return [piece.split("]")[0] for piece in text.split("[")[1:]]


def test_names_come_from_tool_then_name_then_the_call():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b"), call("c")]},
        {"role": "tool", "content": "1", "tool": "t", "name": "n"},
        {"role": "tool", "content": "2", "name": "n"},
        {"role": "tool", "content": "3"},
    ]
    assert results(prompt(toy(), messages)) == ["t 0", "n 1", "c 2"]


def test_index_start_and_count_since_the_last_assistant_message():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
        {"role": "tool", "content": "1"},
        {"role": "user", "content": "more"},
        {"role": "tool", "content": "2"},
        {"role": "assistant", "content": "", "tool_calls": [call("c")]},
        {"role": "tool", "content": "3"},
    ]
    assert results(prompt(toy(index_start=1), messages)) == ["a 1", "b 2", "c 1"]


def test_merged_results_are_numbered_in_turn():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
        {"role": "tool", "content": "1"},
        {"role": "tool", "content": "2"},
    ]
    assert results(prompt(toy(merge=True), messages)) == ["a 0", "b 1"]


def test_a_result_without_a_name_is_refused():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a")]},
        {"role": "tool", "content": "1"},
        {"role": "tool", "content": "2"},
    ]
    with pytest.raises(ConversationError, match="Tool result 2 .* no tool name"):
        prompt(toy(), messages)


def test_names_are_needed_only_when_written():
    messages = [{"role": "user", "content": "q"}, {"role": "tool", "content": "1"}]
    assert prompt(toy(tool_result="[{index}]{content}"), messages).endswith("[0]1")


def test_jinja_export_refuses_the_labels():
    for tool_result in ("[{tool_name}]{content}", "[{index}]{content}"):
        with pytest.raises(Exception, match="placeholders"):
            toy(tool_result=tool_result).jinja_template()


SORTED = dict(order="call_when_all_match")


def answers(*ids, **fields):
    return [{"role": "tool", "content": f"r{i}", "tool_call_id": i, **fields} for i in ids]


def calls_ab():
    return [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a", "1"), call("b", "2")]},
    ]


@pytest.mark.parametrize("merge", [False, True])
def test_a_run_is_sorted_when_every_result_matches(merge):
    text = prompt(toy(merge=merge, **SORTED), calls_ab() + answers("2", "1", tool="stale"))
    assert results(text) == ["a 0", "b 1"]
    assert text.index("r1") < text.index("r2")


def test_a_run_with_an_unmatched_result_is_left_as_it_is():
    messages = calls_ab() + answers("2", "9", tool="t")
    assert results(prompt(toy(**SORTED), messages)) == ["t 0", "t 1"]
    assert prompt(toy(**SORTED), messages).index("r2") < prompt(toy(**SORTED), messages).index("r9")


def test_id_is_read_when_there_is_no_tool_call_id():
    messages = calls_ab() + [{"role": "tool", "content": "r2", "id": "2"}, {"role": "tool", "content": "r1", "id": "1"}]
    text = prompt(toy(**SORTED), messages)
    assert text.index("r1") < text.index("r2")


def test_a_matched_name_field_is_renamed_too():
    from chat_bricks.policies.tool_call_policy import ToolResultPolicy

    messages = calls_ab() + answers("2", name="x") + answers("1")
    reordered = ToolResultPolicy(**SORTED).reorder(messages)
    assert [(m.get("tool"), m.get("name")) for m in reordered[2:]] == [("a", None), ("b", "b")]
    assert messages[2]["name"] == "x" and "tool" not in messages[2]


def test_sorting_needs_the_last_assistant_turn():
    messages = calls_ab() + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "q"}]
    messages += answers("2", "1", tool="t")
    text = prompt(toy(**SORTED), messages)
    assert text.index("r2") < text.index("r1")


def test_jinja_export_refuses_the_order():
    with pytest.raises(Exception, match="call_when_all_match"):
        toy(tool_result="{content}", **SORTED).jinja_template()
