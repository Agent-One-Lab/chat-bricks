"""The ``qwen3.5`` and ``qwen3.6`` builtins against the official chat templates.

``fixtures/qwen3_5/golden_<model>.json`` holds what each official template
renders. The files are not tracked (too large); ``generate_golden.py`` next to
them writes them, and this module is skipped until it has been run. They cover: reasoning in the field, inline
or absent; whitespace around content; typed content parts; agent loops with
tool calls whose arguments cover every JSON type; every prefix of each
conversation; and the template arguments each model accepts.
"""

import copy
import json
from pathlib import Path

import pytest

from chat_bricks import Chat, get_template

FIXTURES = Path(__file__).parent / "fixtures" / "qwen3_5"
MODELS = ("qwen3.5", "qwen3.6")


GOLDEN = {model: FIXTURES / f"golden_{model}.json" for model in MODELS}
if not all(path.exists() for path in GOLDEN.values()):
    pytest.skip(
        "golden files are not tracked; run fixtures/qwen3_5/generate_golden.py first",
        allow_module_level=True,
    )


def _load(model):
    return json.loads(GOLDEN[model].read_text(encoding="utf-8"))


CASES = [(model, case) for model in MODELS for case in _load(model)]


EMPTY_BLOCK_TURN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _check(prompt, expected):
    """Compare, letting through only the known gap: the official templates
    give an empty think block to an assistant turn without reasoning that comes
    after the last user message (or to every turn when 3.6 preserves
    thinking), unless it is the last message; chat-bricks writes no block for
    such a turn. Any other difference fails."""
    if prompt == expected:
        return
    without = lambda text: text.replace(EMPTY_BLOCK_TURN, "<|im_start|>assistant\n")
    if without(prompt) == without(expected) and prompt.count(EMPTY_BLOCK_TURN) < expected.count(
        EMPTY_BLOCK_TURN
    ):
        pytest.xfail("known gap: empty think block on a turn without reasoning")
    assert prompt == expected


def _id(item):
    model, case = item
    kwargs = ",".join(f"{k}={v}" for k, v in case["kwargs"].items())
    return f"{model}:{case['name']}[{kwargs}]"


@pytest.mark.parametrize("item", CASES, ids=[_id(item) for item in CASES])
def test_chat_matches_official_template(item):
    model, case = item
    chat = Chat(model, copy.deepcopy(case["messages"]), tools=case["tools"])
    prompt = chat.prompt(add_generation_prompt=case["add_generation_prompt"], **case["kwargs"])
    _check(prompt, case["output"])


@pytest.mark.parametrize("item", CASES, ids=[_id(item) for item in CASES])
def test_raw_render_matches_official_template(item):
    model, case = item
    prompt, elements, _, _ = get_template(model).render(
        copy.deepcopy(case["messages"]),
        tools=case["tools"],
        add_generation_prompt=case["add_generation_prompt"],
        **case["kwargs"],
    )
    assert "".join(elements) == prompt
    _check(prompt, case["output"])


# ---------------------------------------------------------------------------
# Token ids: element-wise tokenization against tokenizing the official text.
# Downloads each tokenizer from Hugging Face; skipped when that fails (offline).
# chat-bricks needs a processor to tokenize with any vision template, even for
# text-only conversations, so this uses a text-only copy of each template
# (same text for conversations without images).
# ---------------------------------------------------------------------------
TOKENIZERS = {"qwen3.5": "Qwen/Qwen3.5-9B", "qwen3.6": "Qwen/Qwen3.6-27B"}
TEXT_CASES = [
    (model, case)
    for model, case in CASES
    if not any(isinstance(m.get("content"), list) for m in case["messages"])
]


@pytest.fixture(scope="module")
def text_only():
    import dataclasses

    from chat_bricks.registry import register_template

    names = {}
    for model in MODELS:
        name = f"{model}-text-only-test"
        register_template(
            dataclasses.replace(
                get_template(model), name=name,
                image_token=None, video_token=None, vision_start=None, vision_end=None,
            )
        )
        names[model] = name
    return names


@pytest.fixture(scope="module")
def tokenizers():
    transformers = pytest.importorskip("transformers")
    loaded = {}
    for model, model_id in TOKENIZERS.items():
        try:
            loaded[model] = transformers.AutoTokenizer.from_pretrained(model_id)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"{model_id} tokenizer unavailable: {e}")
    return loaded


@pytest.mark.parametrize("item", TEXT_CASES, ids=[_id(item) for item in TEXT_CASES])
def test_token_ids_match_official_text(item, tokenizers, text_only):
    from chat_bricks.utils import tokenize_conversation

    model, case = item
    tokenizer = tokenizers[model]
    out = tokenize_conversation(
        copy.deepcopy(case["messages"]), tokenizer, text_only[model], max_length=None,
        tools=case["tools"], add_generation_prompt=case["add_generation_prompt"],
        return_tensors=None, on_prefill_mismatch="ignore", **case["kwargs"],
    )
    official = tokenizer(case["output"], add_special_tokens=False)["input_ids"]
    if out["input_ids"] != official:
        _check(tokenizer.decode(out["input_ids"]), case["output"])
        assert out["input_ids"] == official
