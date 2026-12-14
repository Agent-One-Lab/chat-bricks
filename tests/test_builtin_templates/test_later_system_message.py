"""A system message that is not the first message.

A built-in template accepts one only where its official template writes it in
place, as a system turn; it is then written the same way, with a warning. Every
other built-in template rejects it: where the official template rejects it too,
moves it to the start or drops it, or where there is no official template."""

import warnings

import pytest
from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ConversationError, get_template
from chat_bricks.registry import TEMPLATES

# Opens with a system message, so that only the later one is under test.
MESSAGES = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello"},
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Why?"},
]

# Templates that accept it, with the Hugging Face model whose official template
# they follow (None: the template's own ``chat_template``).
ACCEPTING = {
    "qwen2.5": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-no-system-tool": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-vl": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2.5-vl-system-tool": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen3": "Qwen/Qwen3-8B",
    "qwen3-instruct": "Qwen/Qwen3-4B-Instruct-2507",
    "llama-3.2": "meta-llama/Llama-3.2-3B-Instruct",
    "glm-4": "THUDM/glm-4-9b-chat",
    "glm-4.5": "zai-org/GLM-4.5",
    "glm-4.7": "zai-org/GLM-4.7",
    "glm-5": "zai-org/GLM-5",
    "phi-4": "microsoft/Phi-4",
    "kimi-k2-instruct": "moonshotai/Kimi-K2-Instruct",
    "kimi-k2-instruct-0905": "moonshotai/Kimi-K2-Instruct-0905",
    "kimi-k2-thinking": "moonshotai/Kimi-K2-Thinking",
    "kimi-k2.5": "moonshotai/Kimi-K2.5",
    "kimi-k2.6": "moonshotai/Kimi-K2.6",
    "kimi-k2.7-code": "moonshotai/Kimi-K2.7-Code",
    "kimi-k3": "moonshotai/Kimi-K3",
    "kimi-k3.1": "moonshotai/Kimi-K3.1-Pro",
    "glm-5.3": "zai-org/GLM-5.3",
    "k2-horizon": None,
    "deepseek-v4.1": None,
}
REJECTING = sorted(set(TEMPLATES) - set(ACCEPTING))


def _messages(name):
    """k2-horizon requires every assistant message to carry its reasoning."""
    if name != "k2-horizon":
        return MESSAGES
    return [
        dict(m, reasoning_content="Greet back.") if m["role"] == "assistant" else m
        for m in MESSAGES
    ]

_tokenizers = {}


def _official(name):
    model_id = ACCEPTING[name]
    if model_id is None:
        # Only the part around the later system message is compared, so the
        # begin-of-text token (left to the tokenizer by K2's) does not matter.
        template = get_template(name)
        rendered, _ = render_jinja_template(
            conversations=[_messages(name)],
            chat_template=template.chat_template,
            add_generation_prompt=True,
        )
        return rendered[0]
    if model_id not in _tokenizers:
        try:
            _tokenizers[model_id] = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        except Exception as e:  # offline, or no access to the model
            _tokenizers[model_id] = e
    if isinstance(_tokenizers[model_id], Exception):
        pytest.skip(f"Tokenizer {model_id} not available: {_tokenizers[model_id]}")
    return _tokenizers[model_id].apply_chat_template(
        MESSAGES, tokenize=False, add_generation_prompt=True
    )


def _around_later_system(prompt):
    """From the end of the reply before the later system message to the start of
    the user message after it. Only this part is compared with the official
    template: elsewhere, some templates differ in ways tested on their own."""
    start = prompt.index("Hello") + len("Hello")
    return prompt[start : prompt.index("Why?")]


@pytest.mark.parametrize("name", ACCEPTING)
def test_written_as_the_official_template_does_with_a_warning(name):
    with pytest.warns(UserWarning, match="not the first message"):
        ours = Chat(name, _messages(name)).prompt(add_generation_prompt=True)
    assert _around_later_system(ours) == _around_later_system(_official(name))


def _generated_jinja(name):
    """Whether the template's Jinja is generated: it has no ``chat_template``
    and the generator supports it (not Segments, for example)."""
    template = get_template(name)
    if template.chat_template:
        return False
    try:
        template.jinja_template()
    except NotImplementedError:
        return False
    return True


@pytest.mark.parametrize("name", [n for n in ACCEPTING if _generated_jinja(n)])
def test_generated_jinja_writes_it_too(name):
    rendered, _ = render_jinja_template(
        conversations=[MESSAGES],
        chat_template=get_template(name).jinja_template(),
        add_generation_prompt=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert rendered[0] == Chat(name, MESSAGES).prompt(add_generation_prompt=True)


@pytest.mark.parametrize("name", REJECTING)
def test_rejected(name):
    with pytest.raises(ConversationError, match="only accepts a system message at the start"):
        Chat(name, _messages(name)).prompt()


def test_tools_attached_to_it_are_written_with_it():
    """Its own tools, as DeepSeek-V4.1 writes them; never the conversation's."""
    tools = [{"type": "function", "function": {"name": "search", "description": "Search.",
                                                "parameters": {"type": "object", "properties": {}}}}]
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "system", "content": "Be brief.", "tools": tools},
        {"role": "user", "content": "Why?"},
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with_own = Chat("deepseek-v4.1", messages).prompt(enable_thinking=False)
        without = Chat("deepseek-v4.1", [dict(m) for m in messages[:2]] + [
            {"role": "system", "content": "Be brief."}, messages[3]
        ], tools=tools).prompt(enable_thinking=False)
    later = lambda p: p[p.index("<｜System｜>Be brief.") : p.index("<｜User｜>Why?")]
    assert later(with_own).startswith("<｜System｜>Be brief.\n\n## Tools")
    assert later(without) == "<｜System｜>Be brief."
