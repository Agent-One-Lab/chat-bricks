"""Policy options added for the Qwen3.5 family."""

import pytest

from chat_bricks.policies import Drop, Keep, PerArgument, ReasoningPolicy
from chat_bricks.policies.arguments import TemplateArgumentError

BLOCK = "<think>{reasoning_content}</think>"


def _preserve_default(policy):
    return next(a.default for a in policy.arguments() if a.name == "preserve_thinking")


def test_preserve_thinking_default_follows_history():
    assert _preserve_default(ReasoningPolicy(BLOCK, off="", history=Keep())) is True
    assert _preserve_default(ReasoningPolicy(BLOCK, off="", history=Drop())) is False


def test_drop_history_can_default_to_preserving():
    policy = ReasoningPolicy(BLOCK, off="", history=Drop(), default_preserve_thinking=True)
    assert _preserve_default(policy) is True


def test_keep_history_cannot_default_to_dropping():
    with pytest.raises(TemplateArgumentError):
        ReasoningPolicy(BLOCK, off="", history=Keep(), default_preserve_thinking=False)


@pytest.mark.parametrize("scalars, expected", [
    ("json", "3|1.5|true|null|[1, true]|{\"a\": null}|s"),
    ("python", "3|1.5|True|None|[1, true]|{\"a\": null}|s"),
])
def test_per_argument_scalars(scalars, expected):
    policy = PerArgument("{value}", separator="|", scalars=scalars)
    arguments = {"a": 3, "b": 1.5, "c": True, "d": None, "e": [1, True], "f": {"a": None}, "g": "s"}
    assert policy.format(arguments) == expected


def test_per_argument_rejects_unknown_scalars():
    with pytest.raises(ValueError):
        PerArgument("{value}", scalars="yaml")
