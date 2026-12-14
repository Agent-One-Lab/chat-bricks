"""Two things a data pipeline needs from tokenization.

* ``ConversationError`` for a conversation the template cannot render because of
  its data, so the pipeline can skip that record. Setup problems (an argument the
  template does not accept, data that does not match the thinking setting) are
  different errors and must not be mistaken for it.
* ``return_tensors=None`` returning plain lists for one conversation.
"""
import os

import pytest

from chat_bricks import (Chat, ConversationError, PrefillMismatchError,
                         TemplateArgumentError, tokenize_conversation)

USER = {"role": "user", "content": "hi"}
BAD_TOOL = [{"type": "function", "function": {"name": "bad", "description": "no parameters"}}]


@pytest.mark.parametrize(
    "template,messages,tools",
    [
        ("qwen3", [], None),  # empty conversation
        ("qwen3", [{"speaker": "user", "text": "hi"}], None),  # no role/content
        ("qwen3", [USER, {"role": "narrator", "content": "x"}], None),  # unknown role
        ("qwen3", [{"role": "user", "content": [{"type": "audio", "audio": "x"}]}], None),  # unknown part
        ("qwen3.6", [USER, {"role": "system", "content": "late"}], None),  # system not first
        ("k2-horizon", [USER], BAD_TOOL),  # the official template rejects the tool
        ("k2-horizon", [USER, {"role": "assistant", "reasoning_content": "r", "reasoning_effort": "max", "content": "a"}], None),
    ],
)
def test_bad_data_raises_conversation_error(template, messages, tools):
    with pytest.raises(ConversationError):
        Chat(template, messages, tools=tools).prompt()


def test_conversation_error_is_a_value_error():
    """Existing ``except ValueError`` handlers keep working."""
    assert issubclass(ConversationError, ValueError)


def test_setup_errors_are_not_conversation_errors():
    assert not issubclass(TemplateArgumentError, ConversationError)
    assert not issubclass(PrefillMismatchError, ConversationError)
    with pytest.raises(TemplateArgumentError) as info:
        Chat("qwen3", [USER]).prompt(enable_thinkin=True)
    assert not isinstance(info.value, ConversationError)


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"Qwen/Qwen3-8B tokenizer unavailable offline: {e}")


TALK = [USER, {"role": "assistant", "reasoning_content": "greet", "content": "hello"}]


def test_hf_template_rejection_is_a_conversation_error(tok):
    """A Hugging Face chat template rejects data by raising a Jinja error."""
    import copy

    bad = copy.copy(tok)
    bad.chat_template = "{{ raise_exception('no thanks') }}"
    with pytest.raises(ConversationError, match="no thanks"):
        tokenize_conversation(TALK, bad, "Qwen/Qwen3-8B", max_length=None, return_tensors=None)


@pytest.mark.parametrize("template", ["qwen3", "Qwen/Qwen3-8B"])
def test_return_tensors_none_gives_plain_lists(tok, template):
    pytest.importorskip("torch")
    lists = tokenize_conversation(TALK, tok, template, max_length=None, return_tensors=None)
    tensors = tokenize_conversation(TALK, tok, template, max_length=None)
    assert set(lists) == set(tensors)
    for key, value in lists.items():
        assert isinstance(value, list) and all(isinstance(v, int) for v in value)
        assert value == tensors[key][0].tolist()
        assert tuple(tensors[key].shape) == (1, len(value))


def test_max_length_truncates_lists(tok):
    out = tokenize_conversation(TALK, tok, "qwen3", max_length=5, return_tensors=None)
    assert all(len(out[key]) == 5 for key in ("input_ids", "attention_mask", "labels", "action_mask"))
