"""``Template(segments=Segments(...))``: the prompt tokenized piece by piece, as
Kimi K3 does -- control tokens as special tokens, each piece of message data on
its own as plain text, the template text between them as one piece."""

import dataclasses

import pytest

from chat_bricks import (Chat, ConversationError, Drop, PerArgument, ReasoningPolicy,
                         Segments, Template, TemplateArgumentError, ToolCallPolicy,
                         ToolResultPolicy)
from chat_bricks.policies.segments import DATA_END, DATA_START

CONTROL = ("<|o|>", "<|s|>", "<|c|>", "<|e|>")
TOOLS = [{"type": "function", "function": {"name": "f", "description": "F.", "parameters": {"type": "object", "properties": {}}}}]


def toy(segments=Segments(CONTROL), **overrides):
    fields = dict(
        name="toy-segments",
        system_template="<|o|>system<|s|>{tools}{system_message}<|c|>",
        tools_template="tools: {tools}\n",
        user_template='<|o|>message role="user"<|s|>{content}<|c|>',
        assistant_template='<|o|>message role="assistant"<|s|>{think_block}{content}{tool_calls}<|c|><|e|>',
        generation_prompt='<|o|>message role="assistant"<|s|>{think_prefill}',
        stop_words=["<|e|>"],
        reasoning=ReasoningPolicy(
            think_block="<|o|>think<|s|>{reasoning_content}<|c|>", off="", history=Drop(leaves="")
        ),
        tool_call_policy=ToolCallPolicy(
            tool_call='<|o|>call tool="{name}"<|s|>{arguments}<|c|>',
            arguments=PerArgument('<|o|>argument key="{key}"<|s|>{value}<|c|>'),
        ),
        tool_result_policy=ToolResultPolicy(tool_result="<|o|>tool id={tool_call_id}<|s|>{content}<|c|>", merge=False),
        segments=segments,
    )
    fields.update(overrides)
    return Template(**fields)


class RecordingTokenizer:
    """Records each encode call; one id per character, offset by whether
    special-token parsing was on, so tests can read both off the ids."""

    bos_token = None

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=False, split_special_tokens=False):
        special = not split_special_tokens
        self.calls.append((text, special))
        if special and text in CONTROL:
            return [-1 - CONTROL.index(text)]
        return [ord(ch) for ch in text]


class KimiStyleTokenizer(RecordingTokenizer):
    """Kimi's tokenizer: ``allow_special_tokens``, and any other keyword is an error."""

    def encode(self, text, allow_special_tokens=True, **kwargs):
        assert not kwargs, kwargs
        return super().encode(text, split_special_tokens=not allow_special_tokens)


CONVERSATION = [
    {"role": "system", "content": "Be <|o|> brief."},
    {"role": "user", "content": "Hi there"},
    {
        "role": "assistant",
        "reasoning_content": "Think",
        "content": "Calling.",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"q": "x y"}}}],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "result"},
    {"role": "assistant", "reasoning_content": "Done", "content": "All done."},
]


def test_text_and_elements_do_not_change():
    plain = toy(segments=None)
    marked = toy()
    for add_generation_prompt in (False, True):
        expected = plain.render(CONVERSATION, tools=TOOLS, add_generation_prompt=add_generation_prompt)
        actual = marked.render(CONVERSATION, tools=TOOLS, add_generation_prompt=add_generation_prompt)
        assert actual[:3] == expected[:3]
        assert DATA_START not in actual[0] and DATA_END not in "".join(actual[1])
    assert Chat(marked, CONVERSATION, tools=TOOLS).prompt() == Chat(plain, CONVERSATION, tools=TOOLS).prompt()


def test_pieces():
    tokenizer = RecordingTokenizer()
    toy().encode(CONVERSATION[:2], tokenizer)
    assert tokenizer.calls == [
        ("<|o|>", True), ("system", False), ("<|s|>", True),
        ("Be <|o|> brief.", False),
        ("<|c|>", True),
        ("<|o|>", True), ('message role="user"', False), ("<|s|>", True),
        ("Hi there", False),
        ("<|c|>", True),
    ]


def test_tool_calls_and_results_are_data():
    tokenizer = RecordingTokenizer()
    toy().encode(CONVERSATION[:4], tokenizer)
    plain = [text for text, special in tokenizer.calls if not special and text not in CONTROL]
    for data in ("Think", "Calling.", "f", "q", "x y", "c1", "result"):
        assert data in plain
    assert ('call tool="', False) in tokenizer.calls and ('"', False) in tokenizer.calls


def test_a_typed_control_token_stays_plain():
    tokenizer = RecordingTokenizer()
    ids = toy().encode(CONVERSATION[:2], tokenizer)["input_ids"]
    assert ("Be <|o|> brief.", False) in tokenizer.calls
    assert ids.count(-1) == 2  # the two real <|o|>


def test_kimi_style_tokenizer():
    hf, kimi = RecordingTokenizer(), KimiStyleTokenizer()
    hf_ids = toy().encode(CONVERSATION, hf, tools=TOOLS)
    kimi_ids = toy().encode(CONVERSATION, kimi, tools=TOOLS)
    assert hf_ids == kimi_ids and hf.calls == kimi.calls


def decode(ids):
    return "".join(CONTROL[-1 - i] if i < 0 else chr(i) for i in ids)


def test_masks_follow_the_elements():
    inputs = toy().encode(CONVERSATION, RecordingTokenizer(), tools=TOOLS)
    prompt, elements, mask_flags, _ = toy().render(CONVERSATION, tools=TOOLS)
    assert decode(inputs["input_ids"]) == prompt
    trained = [label for label in inputs["labels"] if label != -100]
    assert decode(trained) == "".join(e for e, masked in zip(elements, mask_flags) if not masked)


def test_spliced_ids_are_kept():
    tokenizer = RecordingTokenizer()
    messages = [CONVERSATION[1], {"role": "assistant", "content": "ok", "token_ids": [7, 8, 9]}]
    ids = toy().encode(messages, tokenizer)["input_ids"]
    assert decode(ids).endswith('<|o|>think<|s|>' + decode([7, 8, 9]) + "<|c|><|e|>")


@pytest.mark.parametrize("mark", [DATA_START, DATA_END])
def test_data_with_a_mark_character_is_refused(mark):
    with pytest.raises(ConversationError, match="private-use character"):
        toy().render([{"role": "user", "content": "a" + mark}])


def test_a_tool_list_with_a_control_token_is_refused():
    tools = [{"type": "function", "function": {"name": "f", "description": "Says <|c|>.", "parameters": {}}}]
    with pytest.raises(ConversationError, match="tool list contains"):
        toy().render(CONVERSATION[:2], tools=tools)


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="piece by piece"):
        toy().jinja_template()


def test_without_segments_elements_are_encoded_whole():
    tokenizer = RecordingTokenizer()
    toy(segments=None).encode(CONVERSATION[:2], tokenizer)
    assert tokenizer.calls == [
        ('<|o|>system<|s|>Be <|o|> brief.<|c|><|o|>message role="user"<|s|>Hi there<|c|>', True)
    ]


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(tool_call_policy=None), "tool_call_policy"),
        (dict(tool_result_policy=None, observations_template="<|o|>tool<|s|>{observation}<|c|>"), "tool_result_policy"),
        (dict(image_token="<img>"), "image or video"),
    ],
)
def test_unsupported_settings_are_refused(overrides, match):
    with pytest.raises(TemplateArgumentError, match=match):
        toy(**overrides)


def test_control_tokens_are_required():
    with pytest.raises(ValueError):
        Segments(())
    assert dataclasses.is_dataclass(Segments)


def test_copies_keep_segments():
    assert toy().copy().segments == Segments(CONTROL)


PARTS = [{"type": "text", "text": "One "}, {"type": "text", "text": ""}, {"type": "text", "text": "two"}]


def plain_calls(template, messages):
    tokenizer = RecordingTokenizer()
    template.encode(messages, tokenizer)
    return [text for text, special in tokenizer.calls if not special]


@pytest.mark.parametrize("text_parts", ["join", "separate_with_reasoning"])
def test_parts_without_reasoning_are_one_piece(text_parts):
    template = toy(segments=Segments(CONTROL, text_parts=text_parts))
    messages = [{"role": "user", "content": PARTS}, {"role": "assistant", "content": PARTS, "reasoning_content": ""}]
    assert plain_calls(template, messages).count("One two") == 2


def test_parts_with_reasoning_are_separate_pieces():
    messages = [
        {"role": "user", "content": PARTS},
        {"role": "assistant", "content": PARTS, "reasoning": "R"},
    ]
    separate = toy(segments=Segments(CONTROL, text_parts="separate_with_reasoning"))
    head = ["system", 'message role="user"', "One two", 'message role="assistant"', "think", "R"]
    assert plain_calls(separate, messages) == head + ["One ", "two"]  # the empty part is no piece
    assert plain_calls(toy(), messages) == head + ["One two"]
    # Only the cuts differ, never the text
    assert separate.render(messages)[:3] == toy().render(messages)[:3]


def test_text_parts_must_be_known():
    with pytest.raises(ValueError, match="text_parts"):
        Segments(CONTROL, text_parts="split")


def test_separate_parts_refuses_rewriting_content():
    from chat_bricks import GlobalPolicy

    with pytest.raises(TemplateArgumentError, match="trim_content"):
        toy(segments=Segments(CONTROL, text_parts="separate_with_reasoning"), global_policy=GlobalPolicy(trim_content=True))
