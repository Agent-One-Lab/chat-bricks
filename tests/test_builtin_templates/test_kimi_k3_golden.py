"""The Kimi K3.x builtins against the official tokenizers.

``fixtures/kimi_k3/golden_<model>.json`` holds what each official tokenizer
renders, as text and as token ids. The files are not tracked;
``generate_golden.py`` next to them writes them, and a model's tests are
skipped until its file exists. The token ids are compared with the official
tokenizer (``trust_remote_code``), when it is in the local Hugging Face cache.

Cases the official tokenizer refuses are refused too. Known differences, each
refused rather than written differently:

* an empty reasoning field hiding a later one (``empty_first_field``);
* image and video parts (``media``);
* tool-call arguments given as a string that ``json.dumps`` cannot write back
  exactly (``args_*``), since each value is written with its text from it;
* request options the official encoder ignores or writes oddly
  (``refused_request_*``): a ``tool_choice`` naming a function, an unknown
  ``response_format`` type, a ``json_schema`` format without
  ``json_schema.schema``, and a schema holding a control token.
"""

import copy
import json
from pathlib import Path

import pytest

from chat_bricks import Chat, ConversationError, TemplateArgumentError, get_template

FIXTURES = Path(__file__).parent / "fixtures" / "kimi_k3"
# golden file name -> (builtin template, official tokenizer)
MODELS = {
    "k3": ("kimi-k3", "moonshotai/Kimi-K3"),
    "k3.1": ("kimi-k3.1", "moonshotai/Kimi-K3.1-Pro"),
}
# Cases only the builtins refuse
REFUSED = {"empty_first_field", "media"}
REFUSED_PREFIXES = ("args_", "refused_request_")


def _load(model):
    path = FIXTURES / f"golden_{model}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


CASES = [(model, case) for model in MODELS for case in _load(model)]
if not CASES:
    pytest.skip(
        "golden files are not tracked; run fixtures/kimi_k3/generate_golden.py first",
        allow_module_level=True,
    )


def _id(item):
    model, case = item
    kwargs = ",".join(f"{k}={v!r:.20}" for k, v in case["kwargs"].items())
    return f"{model}:{case['name']}:{'gen' if case['add_generation_prompt'] else 'nogen'}[{kwargs}]"


def _refused(case):
    return "error" in case or case["name"] in REFUSED or case["name"].startswith(REFUSED_PREFIXES)


def _chat(model, case):
    return Chat(MODELS[model][0], copy.deepcopy(case["messages"]), tools=copy.deepcopy(case["tools"]))


_TOKENIZERS = {}


def _tokenizer(model):
    if model not in _TOKENIZERS:
        from transformers import AutoTokenizer

        try:
            _TOKENIZERS[model] = AutoTokenizer.from_pretrained(
                MODELS[model][1], trust_remote_code=True, local_files_only=True
            )
        except Exception as error:  # not in the local cache
            _TOKENIZERS[model] = error
    tokenizer = _TOKENIZERS[model]
    if isinstance(tokenizer, Exception):
        pytest.skip(f"the official {model} tokenizer is not in the local cache: {tokenizer}")
    return tokenizer


@pytest.mark.filterwarnings("ignore:.*a system message that is not the first message")
@pytest.mark.parametrize("item", CASES, ids=[_id(item) for item in CASES])
def test_text_matches_official(item):
    model, case = item
    prompt = lambda: _chat(model, case).prompt(add_generation_prompt=case["add_generation_prompt"], **case["kwargs"])
    if _refused(case):
        with pytest.raises((ConversationError, TemplateArgumentError)):
            prompt()
    else:
        assert prompt() == case["output"]


@pytest.mark.filterwarnings("ignore:.*a system message that is not the first message")
@pytest.mark.parametrize("item", [item for item in CASES if not _refused(item[1])], ids=_id)
def test_ids_match_official(item):
    model, case = item
    tokenizer = _tokenizer(model)
    ids = _chat(model, case).tokenize(
        tokenizer, add_generation_prompt=case["add_generation_prompt"], return_tensors=None, **case["kwargs"]
    )["input_ids"]
    assert list(ids) == case["ids"]


@pytest.mark.parametrize("model", MODELS)
def test_jinja_export_is_refused(model):
    with pytest.raises(Exception):
        get_template(MODELS[model][0]).jinja_template()
