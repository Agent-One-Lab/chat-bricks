"""The ``k2-horizon`` builtin against the official K2-Horizon chat template.

``fixtures/k2_horizon/golden.json`` holds what the official Jinja template
renders for each case (see ``generate_golden.py`` next to it): every combination
of tool presentation format and tool-call format, the three effort levels, turns
recorded at different effort levels, mid-conversation system messages, and a
tool list that falls back to JSON.
"""

import copy
import json
from pathlib import Path

import pytest

from chat_bricks import Chat, TemplateArgumentError, get_template

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "k2_horizon" / "golden.json"
if not GOLDEN_PATH.exists():
    pytest.skip("fixtures/k2_horizon/golden.json is not tracked; run fixtures/k2_horizon/generate_golden.py first", allow_module_level=True)
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _id(case):
    kwargs = ",".join(f"{k}={v}" for k, v in case["kwargs"].items())
    gen = "+gen" if case["add_generation_prompt"] else ""
    return f"{case['name']}[{kwargs}]{gen}"


@pytest.mark.parametrize("case", GOLDEN, ids=_id)
def test_chat_matches_official_template(case):
    chat = Chat("k2-horizon", copy.deepcopy(case["messages"]), tools=case["tools"])
    prompt = chat.prompt(add_generation_prompt=case["add_generation_prompt"], **case["kwargs"])
    assert prompt == case["output"]


@pytest.mark.parametrize("case", GOLDEN, ids=_id)
def test_raw_render_matches_official_template(case):
    prompt, elements, _, _ = get_template("k2-horizon").render(
        copy.deepcopy(case["messages"]),
        tools=case["tools"],
        add_generation_prompt=case["add_generation_prompt"],
        **case["kwargs"],
    )
    assert prompt == case["output"]
    assert "".join(elements) == prompt


def _case(name, **kwargs):
    return next(
        c for c in GOLDEN
        if c["name"] == name and all(c["kwargs"].get(k) == v for k, v in kwargs.items())
    )


def test_mask_trains_reasoning_calls_and_answers_only():
    case = _case("tool_round", tool_presentation_format="markdown", tool_call_format="xml")
    chat = Chat("k2-horizon", copy.deepcopy(case["messages"]), tools=case["tools"])
    _, elements, mask_flags, _ = chat.template.render(messages=chat.messages, tools=case["tools"])
    trained = [e for e, masked in zip(elements, mask_flags) if not masked]
    assert len(trained) == 2
    assert trained[0].startswith("Two lookups.</ifm|think>Let me check.<ifm|tool_calls>")
    assert trained[0].endswith("</ifm|tool_calls><|ifm|im_end|>")
    assert trained[1] == "Summarize.</ifm|think>21°C and two stories.<|ifm|im_end|>"
    masked = "".join(e for e, m in zip(elements, mask_flags) if m)
    assert '{"temp": 21}' in masked and "## get_weather" in masked


def test_trained_turn_starts_where_the_generation_prompt_ends():
    """A turn recorded at a level is trained right after that level's prefill."""
    for level, field in (("high", "think"), ("medium", "think_fast"), ("low", "think_faster")):
        messages = [
            {"role": "user", "content": "Q"},
            {"role": "assistant", field: "R", "content": "A"},
        ]
        chat = Chat("k2-horizon", messages)
        _, elements, mask_flags, _ = chat.template.render(messages=chat.messages)
        context = "".join(e for e, masked in zip(elements, mask_flags) if masked)
        generation = Chat("k2-horizon", messages[:1]).prompt(
            add_generation_prompt=True, reasoning_effort=level
        )
        assert context == generation


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enable_thinking": False},
        {"reasoning_effort": "max"},
        {"tool_call_format": "yaml"},
        {"tool_presentation": "json"},
    ],
)
def test_unsupported_arguments_are_rejected(kwargs):
    with pytest.raises(TemplateArgumentError):
        Chat("k2-horizon", [{"role": "user", "content": "hi"}]).prompt(**kwargs)


def test_malformed_tool_definition_raises_the_official_message():
    tools = [{"type": "function", "function": {"name": "bad", "description": "x"}}]
    with pytest.raises(ValueError, match="missing required 'parameters' field"):
        Chat("k2-horizon", [{"role": "user", "content": "hi"}], tools=tools).prompt()


def test_jinja_export_is_the_official_template():
    assert get_template("k2-horizon").jinja_template().startswith("{{- bos_token }}")
