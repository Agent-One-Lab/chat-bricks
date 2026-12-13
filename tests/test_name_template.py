"""``Template.name_template`` (``{name}`` in the system, user and assistant
bricks) and ``GlobalPolicy.attribute_escape``, as Kimi K3 writes names."""

import pytest

from chat_bricks import (Chat, Drop, GlobalPolicy, ReasoningPolicy, Segments, SystemPolicy,
                         Template, TemplateArgumentError, xml_attribute)

CONTROL = ("<|o|>", "<|s|>", "<|c|>")


def toy(**overrides):
    fields = dict(
        name="toy-names",
        system_template='<|o|>message role="system"{name}<|s|>{system_message}<|c|>',
        user_template='<|o|>message role="user"{name}<|s|>{content}<|c|>',
        assistant_template='<|o|>message role="assistant"{name}<|s|>{think_block}{content}<|c|>',
        generation_prompt='<|o|>message role="assistant"<|s|>{think_prefill}',
        stop_words=["<|c|>"],
        reasoning=ReasoningPolicy(think_block="[{reasoning_content}]", off="", history=Drop(leaves="")),
        name_template=' name="{name}"',
        global_policy=GlobalPolicy(attribute_escape=xml_attribute),
        system_policy=SystemPolicy(system_message_anywhere=True),
    )
    fields.update(overrides)
    return Template(**fields)


MESSAGES = [
    {"role": "system", "content": "S", "name": "Ops & co"},
    {"role": "user", "content": "Hi", "name": 'Bo "B"'},
    {"role": "assistant", "content": "Hello", "name": "bot"},
    {"role": "user", "content": "Bye", "name": ""},
]


def test_names_are_written_and_escaped():
    assert Chat(toy(), MESSAGES).prompt() == (
        '<|o|>message role="system" name="Ops &amp; co"<|s|>S<|c|>'
        '<|o|>message role="user" name="Bo &quot;B&quot;"<|s|>Hi<|c|>'
        '<|o|>message role="assistant" name="bot"<|s|>Hello<|c|>'
        '<|o|>message role="user"<|s|>Bye<|c|>'
    )


def test_without_an_escape_names_are_written_as_given():
    prompt = Chat(toy(global_policy=None), MESSAGES).prompt()
    assert 'name="Ops & co"' in prompt and 'name="Bo "B""' in prompt


def test_a_later_system_message_is_named():
    messages = MESSAGES[1:3] + [{"role": "system", "content": "Later", "name": "x"}]
    with pytest.warns(UserWarning):
        prompt = Chat(toy(), messages).prompt()
    assert prompt.endswith('<|o|>message role="system" name="x"<|s|>Later<|c|>')


def test_the_named_assistant_turn_keeps_its_masks():
    _prompt, elements, mask_flags, _ = toy().render(MESSAGES[1:3])
    trained = [e for e, masked in zip(elements, mask_flags) if not masked]
    unnamed = [dict(m, name="") for m in MESSAGES[1:3]]
    _prompt, plain, plain_flags, _ = toy().render(unnamed)
    assert trained == [e for e, masked in zip(plain, plain_flags) if not masked]
    assert elements[-2].endswith('<|o|>message role="assistant" name="bot"<|s|>[')


def test_no_prefill_mismatch_is_reported_for_a_named_turn():
    class Tokenizer:
        bos_token = None

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

    toy().encode(MESSAGES[1:3], Tokenizer())  # raises on a mismatch


def test_the_name_is_its_own_piece():
    calls = []

    class Tokenizer:
        bos_token = None

        def encode(self, text, add_special_tokens=False, split_special_tokens=False):
            calls.append(text)
            return [0]

    toy(segments=Segments(CONTROL)).encode(MESSAGES[1:2], Tokenizer())
    assert calls[calls.index('message role="user" name="'):][:3] == [
        'message role="user" name="', "Bo &quot;B&quot;", '"'
    ]


def test_templates_without_name_template_ignore_names():
    template = toy(
        name_template=None,
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{think_block}{content}</assistant>",
        generation_prompt="<assistant>{think_prefill}",
        stop_words=["</assistant>"],
    )
    assert "Bo" not in Chat(template, MESSAGES).prompt()


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(name_template=None), "use {name} but no name_template"),
        (dict(name_template=" name"), "must contain {name}"),
        (dict(reasoning=None, generation_prompt='<|o|>message role="assistant"<|s|>'), "needs a reasoning policy"),
        (dict(system_policy=SystemPolicy(separator="\n")), "SystemPolicy.separator"),
    ],
)
def test_misuse_is_refused(overrides, match):
    with pytest.raises(TemplateArgumentError, match=match):
        toy(**overrides)


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="name_template"):
        toy().jinja_template()


def test_copies_keep_the_name_template():
    assert toy().copy().name_template == ' name="{name}"'


def test_xml_attribute():
    assert xml_attribute('a&"b') == "a&amp;&quot;b"
