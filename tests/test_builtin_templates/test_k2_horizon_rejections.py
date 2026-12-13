"""Does the ``k2-horizon`` builtin accept and reject the same conversations as the official template?

``fixtures/k2_horizon/rejections.json`` records, for well-formed and malformed conversations, whether the official
K2-Horizon template renders them (with the output) or rejects them (see ``generate_rejections.py``). A training
pipeline skips rejected records, so a difference here changes which data is trained on.

Checked here:

* the builtin never fails with anything but a "skip this record" error;
* by default it accepts and rejects the same conversations as the official template, with the same text;
* the differences that are known and not yet resolved are listed below. They are expected failures, so the test
  for one starts failing (as an unexpected pass) the moment the builtin's behaviour changes;
* ``strict=False`` accepts what the official template rejects for a missing reasoning field, non-object tool-call
  arguments or empty tool content.
"""

import copy
import json
from pathlib import Path

import pytest

from chat_bricks import Chat, ConversationError

CASES_PATH = Path(__file__).parent / "fixtures" / "k2_horizon" / "rejections.json"
if not CASES_PATH.exists():
    pytest.skip("fixtures/k2_horizon/rejections.json is not tracked; run fixtures/k2_horizon/generate_rejections.py first", allow_module_level=True)
CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))
BY_NAME = {case["name"]: case for case in CASES}

# What a data pipeline may treat as "this record cannot be rendered".
SKIPPABLE = (ConversationError, TypeError, KeyError)

# The builtin is stricter than the official template here: it rejects records the official template renders.
KNOWN_DIFFERENCES = {
    "tool_content_dict": "official writes the dict as JSON",
    "role_unknown": "official leaves the message out and renders the rest",
    "valid_tools_on_first_user_message": "official ignores tools on a user message; the builtin refuses them",
}

# Rejected by default, as the official template does; accepted with strict=False, written as shown.
RELAXED = {
    "assistant_no_thinking_field": "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>a<|ifm|im_end|>",
    "assistant_think_null": "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>a<|ifm|im_end|>",
    "assistant_think_number": "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>a<|ifm|im_end|>",
    "call_arguments_json_string_xml": "<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n",
    "call_arguments_json_string_json": '{"name": "get_weather", "arguments": {"city": "Paris"}}',
    "call_arguments_null_xml": "<ifm|tool_call>get_weather\n</ifm|tool_call>",
    "tool_content_null": "<|ifm|im_start|>tool\n<|ifm|im_end|>",
    "tool_content_empty_list": "<|ifm|im_start|>tool\n<|ifm|im_end|>",
}


def outcome(case, **extra):
    try:
        prompt = Chat("k2-horizon", copy.deepcopy(case["messages"])).prompt(**case["kwargs"], **extra)
    except SKIPPABLE:
        return "rejected", None
    return "accepted", prompt


@pytest.mark.parametrize("case", [pytest.param(c, id=c["name"]) for c in CASES])
def test_only_skippable_errors(case):
    """Whatever the data, the builtin either renders it or raises an error a pipeline can skip on."""
    outcome(case)  # anything outside SKIPPABLE propagates and fails the test
    outcome(case, strict=False)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            c,
            id=c["name"],
            marks=[pytest.mark.xfail(reason=KNOWN_DIFFERENCES[c["name"]], strict=True)]
            if c["name"] in KNOWN_DIFFERENCES
            else [],
        )
        for c in CASES
    ],
)
def test_same_outcome_as_official_template(case):
    verdict, prompt = outcome(case)
    assert verdict == case["official"]
    if verdict == "accepted":
        assert prompt == case["output"]


@pytest.mark.parametrize("name", sorted(RELAXED))
def test_strict_false_accepts_what_the_official_template_rejects(name):
    case = BY_NAME[name]
    assert case["official"] == "rejected"
    assert outcome(case) == ("rejected", None)
    verdict, prompt = outcome(case, strict=False)
    assert verdict == "accepted"
    assert RELAXED[name] in prompt


def test_strict_false_changes_nothing_for_accepted_conversations():
    for case in CASES:
        if case["official"] == "accepted" and case["name"] not in KNOWN_DIFFERENCES:
            if case["name"] == "call_arguments_null_json":
                continue  # null arguments: `null` when strict, `{}` when relaxed
            assert outcome(case, strict=False) == outcome(case), case["name"]


def test_rejections_say_how_to_relax():
    with pytest.raises(ConversationError, match="strict=False"):
        Chat("k2-horizon", copy.deepcopy(BY_NAME["assistant_no_thinking_field"]["messages"])).prompt()


def test_strict_is_only_offered_by_templates_with_requirements():
    from chat_bricks import TemplateArgumentError, get_template

    assert "strict" in [a.name for a in get_template("k2-horizon").declared_arguments()]
    with pytest.raises(TemplateArgumentError):
        Chat("qwen3", [{"role": "user", "content": "hi"}]).prompt(strict=False)


def test_fixture_covers_both_outcomes_and_known_names():
    officially = [case["official"] for case in CASES]
    assert officially.count("accepted") >= 15 and officially.count("rejected") >= 15
    assert set(KNOWN_DIFFERENCES) | set(RELAXED) <= set(BY_NAME)
