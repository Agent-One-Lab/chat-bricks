"""The system block of the templates built from sections (SystemPolicy.separator):
no system message, an empty one and a non-empty one, each with and without tools.

Templates with an official chat template are compared with it; the others with
their own generated Jinja template."""

import pytest
from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, get_template

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather of a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
USER = {"role": "user", "content": "Hi"}
SYSTEMS = {"no system": None, "empty system": "", "system": "You are helpful."}

OFFICIAL = {
    "qwen2.5": ("Qwen/Qwen2.5-3B-Instruct", {}),
    "qwen3": ("Qwen/Qwen3-8B", {}),
    "qwen3-instruct": ("Qwen/Qwen3-4B-Instruct-2507", {}),
    "qwen3-vl-instruct": ("Qwen/Qwen3-VL-30B-A3B-Instruct", {}),
    "qwen3.5": ("Qwen/Qwen3.5-27B", {}),
    "qwen3.6": ("Qwen/Qwen3.6-27B", {}),
    "qwen3.8": ("Qwen/Qwen3.8-27B", {}),
    # Without the effort sentence, an empty system message is the only section.
    "qwen3.8 medium": ("Qwen/Qwen3.8-27B", {"reasoning_effort": "medium"}),
    # None: the template's own chat_template.
    "k2-horizon": (None, {}),
}
GENERATED = ["qwen2.5-vl-system-tool", "qwen2.5-think", "toolgen-qwen2.5"]


def _messages(system):
    return [USER] if system is None else [{"role": "system", "content": system}, USER]


_tokenizers = {}


def _official(name, messages, tools, kwargs):
    model_id = OFFICIAL[name][0]
    if model_id is None:
        # The official K2 template leaves the begin-of-text token to the tokenizer.
        template = get_template(name)
        rendered, _ = render_jinja_template(
            conversations=[messages],
            tools=tools,
            chat_template=template.chat_template,
            add_generation_prompt=True,
            **kwargs,
        )
        return template.global_policy.prefix + rendered[0]
    return _tokenizer(model_id).apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, **kwargs
    )


def _tokenizer(model_id):
    if model_id not in _tokenizers:
        try:
            _tokenizers[model_id] = AutoTokenizer.from_pretrained(model_id)
        except Exception as e:  # offline, or no access to the model
            _tokenizers[model_id] = e
    if isinstance(_tokenizers[model_id], Exception):
        pytest.skip(f"Tokenizer {model_id} not available: {_tokenizers[model_id]}")
    return _tokenizers[model_id]


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["no tools", "tools"])
@pytest.mark.parametrize("system", SYSTEMS.values(), ids=SYSTEMS.keys())
@pytest.mark.parametrize("case", OFFICIAL)
def test_matches_the_official_template(case, system, tools):
    kwargs = OFFICIAL[case][1]
    messages = _messages(system)
    official = _official(case, messages, tools, kwargs)
    ours = Chat(case.split()[0], messages, tools=tools).prompt(add_generation_prompt=True, **kwargs)
    assert ours == official


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["no tools", "tools"])
@pytest.mark.parametrize("system", SYSTEMS.values(), ids=SYSTEMS.keys())
@pytest.mark.parametrize("name", GENERATED)
def test_matches_the_generated_jinja(name, system, tools):
    messages = _messages(system)
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=get_template(name).jinja_template(),
        add_generation_prompt=True,
    )
    assert rendered[0] == Chat(name, messages, tools=tools).prompt(add_generation_prompt=True)
