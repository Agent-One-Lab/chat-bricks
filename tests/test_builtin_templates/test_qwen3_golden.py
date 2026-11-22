"""The ``qwen3`` builtin against the official Qwen3 chat template.

``fixtures/qwen3/golden.json`` holds what the official template renders (see
``generate_golden.py`` next to it) for conversations whose reasoning arrives in
the ``reasoning_content`` field, inline in the content, or not at all; for agent
loops with several tool steps; and for every prefix of each conversation, with
``enable_thinking`` unset, on and off.
"""

import copy
import json
from pathlib import Path

import pytest

from chat_bricks import Chat, get_template

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "qwen3" / "golden.json"
if not GOLDEN_PATH.exists():
    pytest.skip("fixtures/qwen3/golden.json is not tracked; run fixtures/qwen3/generate_golden.py first", allow_module_level=True)
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _id(case):
    kwargs = ",".join(f"{k}={v}" for k, v in case["kwargs"].items())
    return f"{case['name']}[{kwargs}]"


@pytest.mark.parametrize("case", GOLDEN, ids=_id)
def test_chat_matches_official_template(case):
    chat = Chat("qwen3", copy.deepcopy(case["messages"]), tools=case["tools"])
    prompt = chat.prompt(add_generation_prompt=case["add_generation_prompt"], **case["kwargs"])
    assert prompt == case["output"]


@pytest.mark.parametrize("case", GOLDEN, ids=_id)
def test_raw_render_matches_official_template(case):
    prompt, elements, _, _ = get_template("qwen3").render(
        copy.deepcopy(case["messages"]),
        tools=case["tools"],
        add_generation_prompt=case["add_generation_prompt"],
        **case["kwargs"],
    )
    assert prompt == case["output"]
    assert "".join(elements) == prompt
