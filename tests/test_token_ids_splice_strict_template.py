"""Splicing sampled ``token_ids`` under a template that requires a reasoning field (K2-Horizon).

K2-Horizon's chat template raises on an assistant message without a thinking field, so the
assistant-glue probe (an assistant message with content only) used to fail. The glue then stayed
empty, and a spliced turn whose ids carry no terminator (cut at the token limit) was left unclosed:
``...answer<|ifm|im_start|>tool``. The probe now retries with an empty ``reasoning_content``.
"""
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from chat_bricks import tokenize_conversations

K2 = "IFM/K2-Horizon-MoVA-36B-A4B"
IM_END = "<|ifm|im_end|>"


@pytest.fixture(scope="module")
def tok():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(K2, trust_remote_code=True)
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"{K2} tokenizer unavailable offline: {e}")
    tokenizer.pad_token = tokenizer.eos_token  # K2 defines no pad token; batching needs one
    return tokenizer


def _prompt_ids(messages, tok):
    out = tokenize_conversations(
        [messages], tokenizer=tok, template=K2, max_length=None, return_reward_mask=False, add_generation_prompt=True
    )
    return out["input_ids"][0].tolist()


def _conversation(tok, terminated: bool):
    """user -> assistant(spliced; reasoning, answer) -> tool, and the token sequence the model was sampled on."""
    sampled = tok.encode("THOUGHT</ifm|think>ANSWER", add_special_tokens=False)
    if terminated:
        sampled = sampled + [tok.convert_tokens_to_ids(IM_END)]
    user = [{"role": "user", "content": "q"}]
    messages = user + [
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "THOUGHT", "token_ids": sampled},
        {"role": "tool", "content": "obs"},
    ]
    expected = (
        _prompt_ids(user, tok)
        + tok.encode("THOUGHT</ifm|think>ANSWER" + IM_END, add_special_tokens=False)
        + tok.encode("<|ifm|im_start|>tool\nobs" + IM_END + "<|ifm|im_start|>assistant\n<ifm|think>\n", add_special_tokens=False)
    )
    return messages, expected


def test_generation_prompt_opens_reasoning(tok):
    assert tok.decode(_prompt_ids([{"role": "user", "content": "q"}], tok)).endswith("<|ifm|im_start|>assistant\n<ifm|think>\n")


@pytest.mark.parametrize("terminated", [True, False])
def test_spliced_turn_is_closed_once(tok, terminated):
    """With or without a sampled terminator, the turn ends with exactly one ``<|ifm|im_end|>``."""
    messages, expected = _conversation(tok, terminated)
    assert _prompt_ids(messages, tok) == expected


def test_text_path_matches_splice(tok):
    """Canonical ids: re-encoding the two fields from text gives the same sequence as the splice."""
    messages, expected = _conversation(tok, True)
    for m in messages:
        m.pop("token_ids", None)
    assert _prompt_ids(messages, tok) == expected
