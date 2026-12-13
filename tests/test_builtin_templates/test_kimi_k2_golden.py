"""The Kimi K2.x builtins against the official chat templates.

``fixtures/kimi_k2/golden_<model>.json`` holds what each official template
renders. The files are not tracked; ``generate_golden.py`` next to them writes
them, and a model's tests are skipped until its file exists.

Known differences, each checked below:

* refused: image and video parts, tools carried by a message (pass
  ``tools=...``), and template arguments the model does not declare (the
  official templates ignore them);
* a message's ``name`` field is not written: the role label always is;
* the shared reasoning arguments (``preserve_thinking``) work on models whose
  official template has no such switch and ignores them.
"""

import copy
import json
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import _compile_jinja_template

from chat_bricks import Chat, ConversationError, TemplateArgumentError, get_template

FIXTURES = Path(__file__).parent / "fixtures" / "kimi_k2"
# golden file name -> builtin template
MODELS = {
    "k2-instruct": "kimi-k2-instruct",
    "k2-instruct-0905": "kimi-k2-instruct-0905",
    "k2-thinking": "kimi-k2-thinking",
}
# Shared arguments a model accepts although its official template ignores them
SHARED_ONLY = {"k2-thinking": {"preserve_thinking"}}
# Cases the builtins refuse, with the error they raise
REFUSED = {"media": ConversationError, "tools_on_system_message": ConversationError}
# Cases written differently on purpose
NAME_IGNORED = {"names"}


def _load(model):
    path = FIXTURES / f"golden_{model}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


CASES = [(model, case) for model in MODELS for case in _load(model)]
if not CASES:
    pytest.skip(
        "golden files are not tracked; run fixtures/kimi_k2/generate_golden.py first",
        allow_module_level=True,
    )


def _id(item):
    model, case = item
    kwargs = ",".join(f"{k}={v!r:.20}" for k, v in case["kwargs"].items())
    return f"{model}:{case['name']}:{'gen' if case['add_generation_prompt'] else 'nogen'}[{kwargs}]"


def _undeclared(model, case):
    declared = {a.name for a in get_template(MODELS[model]).declared_arguments()}
    return sorted(set(case["kwargs"]) - declared)


def _default(model, name):
    return {a.name: a.default for a in get_template(MODELS[model]).declared_arguments()}[name]


def _ours(model, case, messages=None):
    chat = Chat(MODELS[model], copy.deepcopy(messages or case["messages"]), tools=case["tools"])
    return chat.prompt(add_generation_prompt=case["add_generation_prompt"], **case["kwargs"])


@pytest.mark.filterwarnings("ignore:.*a system message that is not the first message")
@pytest.mark.parametrize("item", CASES, ids=[_id(item) for item in CASES])
def test_chat_matches_official_template(item):
    model, case = item
    if _undeclared(model, case):
        with pytest.raises(TemplateArgumentError, match="does not accept argument"):
            _ours(model, case)
    elif case["name"] in REFUSED:
        with pytest.raises(REFUSED[case["name"]]):
            _ours(model, case)
    elif SHARED_ONLY.get(model, set()) & set(case["kwargs"]):
        without = {k: v for k, v in case["kwargs"].items() if k not in SHARED_ONLY[model]}
        if any(case["kwargs"][k] != _default(model, k) for k in SHARED_ONLY[model] & set(case["kwargs"])):
            assert _ours(model, case) != case["output"]
        else:
            assert _ours(model, dict(case, kwargs=without)) == _ours(model, case) == case["output"]
    elif case["name"] in NAME_IGNORED:
        nameless = [{k: v for k, v in m.items() if k != "name"} for m in case["messages"]]
        assert _ours(model, case) == _ours(model, case, nameless) != case["output"]
    else:
        assert _ours(model, case) == case["output"]


@pytest.fixture(scope="module")
def generated():
    return {model: _compile_jinja_template(get_template(name).jinja_template()) for model, name in MODELS.items()}


@pytest.mark.filterwarnings("ignore:.*a system message that is not the first message")
@pytest.mark.parametrize("item", CASES, ids=[_id(item) for item in CASES])
def test_generated_jinja_matches_chat(item, generated):
    """The exported Jinja writes what Chat writes and refuses what it refuses;
    arguments the model does not declare it cannot see, so it renders as Chat
    does without them (the official template ignores them too)."""
    model, case = item

    def jinja():
        return generated[model].render(
            messages=copy.deepcopy(case["messages"]),
            tools=case["tools"],
            add_generation_prompt=case["add_generation_prompt"],
            **case["kwargs"],
        )

    undeclared = _undeclared(model, case)
    if undeclared:
        declared = {k: v for k, v in case["kwargs"].items() if k not in undeclared}
        assert jinja() == _ours(model, dict(case, kwargs=declared))
        return
    if SHARED_ONLY.get(model, set()) & set(case["kwargs"]):
        assert jinja() == _ours(model, case)
        return
    try:
        ours = _ours(model, case)
    except (ConversationError, TemplateArgumentError):
        with pytest.raises(Exception):
            jinja()
        return
    assert jinja() == ours
