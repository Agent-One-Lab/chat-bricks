"""The reasoning policy and template arguments, on small made-up templates.

These cover behaviour no builtin exercises yet: a think tag chosen by effort
(recorded per message), a model that cannot turn thinking off, an explicit
prefill override, and the definition-time checks.
"""

import pytest

from chat_bricks import (Aliases, Argument, By, Chat, ConversationError, Drop, Effort, Keep,
                         ReasoningPolicy, Template, TemplateArgumentError)
from chat_bricks.policies import resolve_by

TAGS = {"high": "think", "medium": "think_fast", "low": "think_faster"}


def tagged_template(**overrides):
    """A template whose think tag depends on the effort level (K2 style)."""
    fields = dict(
        name="toy-tagged",
        user_template="<user>{content}<end>",
        assistant_template="<assistant>{think_block}{content}<end>",
        generation_prompt="<assistant>{think_prefill}",
        stop_words=["<end>"],
        reasoning=ReasoningPolicy(
            think_block="<{think_tag}>\n{reasoning_content}</{think_tag}>",
            off=None,
            history=Keep(),
            effort=Effort(levels=["high", "medium", "low"], default="high", tag=TAGS),
        ),
        aliases=Aliases(
            message_effort={"think": "high", "think_fast": "medium", "think_faster": "low"}
        ),
    )
    fields.update(overrides)
    return Template(**fields)


USER = {"role": "user", "content": "Q"}


# --- Effort selects the tag --------------------------------------------------


@pytest.mark.parametrize("level,tag", TAGS.items())
def test_generation_prefill_tag_follows_the_argument(level, tag):
    prompt = Chat(tagged_template(), [USER]).prompt(
        add_generation_prompt=True, reasoning_effort=level
    )
    assert prompt == f"<user>Q<end><assistant><{tag}>\n"


def test_default_effort():
    prompt = Chat(tagged_template(), [USER]).prompt(add_generation_prompt=True)
    assert prompt.endswith("<assistant><think>\n")


def test_past_turn_tag_follows_the_message_not_the_argument():
    messages = [
        USER,
        {"role": "assistant", "reasoning_content": "R1", "reasoning_effort": "medium", "content": "A1"},
        USER,
        {"role": "assistant", "reasoning_content": "R2", "reasoning_effort": "low", "content": "A2"},
    ]
    prompt = Chat(tagged_template(), messages).prompt(
        add_generation_prompt=True, reasoning_effort="high"
    )
    assert prompt == (
        "<user>Q<end><assistant><think_fast>\nR1</think_fast>A1<end>"
        "<user>Q<end><assistant><think_faster>\nR2</think_faster>A2<end>"
        "<assistant><think>\n"
    )


def test_message_without_a_recorded_level_uses_the_default_level():
    """A turn that records no level is written at the default level, whatever
    ``reasoning_effort`` is passed for the next generation."""
    messages = [USER, {"role": "assistant", "reasoning_content": "R", "content": "A"}]
    prompt = Chat(tagged_template(), messages).prompt(reasoning_effort="low")
    assert prompt == "<user>Q<end><assistant><think>\nR</think>A<end>"


def test_native_message_fields_record_the_level():
    messages = [USER, {"role": "assistant", "think_fast": "R", "content": "A"}]
    prompt = Chat(tagged_template(), messages).prompt()
    assert prompt == "<user>Q<end><assistant><think_fast>\nR</think_fast>A<end>"


def test_reasoning_alias_field():
    messages = [USER, {"role": "assistant", "reasoning": "R", "content": "A"}]
    prompt = Chat(tagged_template(), messages).prompt()
    assert prompt == "<user>Q<end><assistant><think>\nR</think>A<end>"


def test_turn_without_reasoning_gets_an_empty_block():
    messages = [USER, {"role": "assistant", "content": "A"}]
    prompt = Chat(tagged_template(), messages).prompt()
    assert prompt == "<user>Q<end><assistant><think>\n</think>A<end>"


def test_mask_splits_after_the_tag_of_each_turn():
    messages = [
        USER,
        {"role": "assistant", "reasoning_content": "R1", "reasoning_effort": "medium", "content": "A1"},
    ]
    chat = Chat(tagged_template(), messages)
    _, elements, mask_flags, _ = chat.template.render(messages=chat.messages)
    assert list(zip(elements, mask_flags)) == [
        ("<user>Q<end><assistant><think_fast>\n", True),
        ("R1</think_fast>A1<end>", False),
    ]


def test_unknown_recorded_level_is_rejected():
    messages = [USER, {"role": "assistant", "reasoning_content": "R", "reasoning_effort": "max", "content": "A"}]
    with pytest.raises(ConversationError):  # a problem in the data, not in the arguments
        Chat(tagged_template(), messages).prompt()


# --- Switches a model does not have ------------------------------------------


def test_thinking_cannot_be_turned_off_without_an_off_form():
    chat = Chat(tagged_template(), [USER])
    assert chat.prompt(enable_thinking=True) == chat.prompt()
    with pytest.raises(TemplateArgumentError):
        chat.prompt(enable_thinking=False)


def test_keep_history_rejects_preserve_thinking_false():
    with pytest.raises(TemplateArgumentError):
        Chat(tagged_template(), [USER]).prompt(preserve_thinking=False)


def test_template_without_reasoning_accepts_no_thinking_arguments():
    plain = Template(
        name="toy-plain",
        user_template="<user>{content}<end>",
        assistant_template="<assistant>{content}<end>",
        stop_words=["<end>"],
    )
    assert Chat(plain, [USER]).prompt() == "<user>Q<end>"
    with pytest.raises(TemplateArgumentError):
        Chat(plain, [USER]).prompt(enable_thinking=True)


# --- Prefill override and history --------------------------------------------


def dropping_template(**policy):
    fields = dict(
        think_block="<think>\n{reasoning_content}\n</think>\n\n",
        off="<think>\n\n</think>\n\n",
        history=Drop(),
    )
    fields.update(policy)
    return Template(
        name="toy-dropping",
        user_template="<user>{content}<end>",
        assistant_template="<assistant>{think_block}{content}<end>",
        stop_words=["<end>"],
        reasoning=ReasoningPolicy(**fields),
    )


def test_generation_prompt_is_derived_when_not_given():
    chat = Chat(dropping_template(), [USER])
    assert chat.prompt(add_generation_prompt=True) == "<user>Q<end><assistant><think>\n"
    assert chat.prompt(add_generation_prompt=True, enable_thinking=False) == (
        "<user>Q<end><assistant><think>\n\n</think>\n\n"
    )


def test_empty_prefill_override_lets_the_model_open_the_block():
    chat = Chat(dropping_template(prefill=""), [USER, {"role": "assistant", "reasoning_content": "R", "content": "A"}])
    _, elements, mask_flags, _ = chat.template.render(messages=chat.messages)
    assert list(zip(elements, mask_flags)) == [
        ("<user>Q<end><assistant>", True),
        ("<think>\nR\n</think>\n\nA<end>", False),
    ]
    assert Chat(dropping_template(prefill=""), [USER]).prompt(
        add_generation_prompt=True
    ) == "<user>Q<end><assistant>"


def test_drop_removes_reasoning_before_the_last_user_message():
    messages = [
        USER,
        {"role": "assistant", "reasoning_content": "R1", "content": "A1"},
        USER,
        {"role": "assistant", "reasoning_content": "R2", "content": "A2"},
    ]
    chat = Chat(dropping_template(), messages)
    assert chat.prompt() == (
        "<user>Q<end><assistant>A1<end>"
        "<user>Q<end><assistant><think>\nR2\n</think>\n\nA2<end>"
    )
    assert "<think>\nR1\n</think>" in chat.prompt(preserve_thinking=True)


# --- Definition-time checks --------------------------------------------------


def test_think_block_must_be_in_the_assistant_template():
    with pytest.raises(TemplateArgumentError):
        tagged_template(assistant_template="<assistant>{content}<end>")


def test_generation_prompt_must_take_the_prefill():
    with pytest.raises(TemplateArgumentError):
        tagged_template(generation_prompt="<assistant>")


def test_think_tag_needs_effort_tags():
    with pytest.raises(TemplateArgumentError):
        ReasoningPolicy(think_block="<{think_tag}>{reasoning_content}</{think_tag}>")


def test_prefill_override_must_start_the_block():
    with pytest.raises(TemplateArgumentError):
        ReasoningPolicy(think_block="<think>{reasoning_content}</think>", prefill="<reason>")


def test_effort_default_must_be_a_level():
    with pytest.raises(TemplateArgumentError):
        Effort(levels=["high", "low"], default="medium")


def test_duplicate_argument_names_are_rejected():
    with pytest.raises(TemplateArgumentError):
        tagged_template(arguments=[Argument("reasoning_effort", ["a"], default="a")])


# --- Model-specific arguments and By -----------------------------------------


def test_declared_argument_defaults_and_validation():
    template = tagged_template(
        arguments=[Argument("tool_call_format", ["xml", "json"], default="xml")]
    )
    assert template.resolve_arguments({})["tool_call_format"] == "xml"
    assert template.resolve_arguments({"tool_call_format": "json"})["tool_call_format"] == "json"
    with pytest.raises(TemplateArgumentError):
        template.resolve_arguments({"tool_call_format": "yaml"})


def test_by_picks_a_value_by_argument():
    choice = By("tool_call_format", {"xml": "<call>", "json": "{call}"})
    assert resolve_by(choice, {"tool_call_format": "json"}) == "{call}"
    assert resolve_by("fixed", {"tool_call_format": "json"}) == "fixed"
    declared = {"tool_call_format": Argument("tool_call_format", ["xml", "json", "py"], default="xml")}
    with pytest.raises(TemplateArgumentError):
        choice.check(declared)  # no choice for "py"
    with pytest.raises(TemplateArgumentError):
        By("missing", {}).check(declared)


def test_copy_keeps_reasoning_arguments_and_aliases():
    template = tagged_template(arguments=[Argument("x", ["a", "b"], default="a")])
    copy = template.copy()
    assert copy.reasoning == template.reasoning
    assert copy.aliases == template.aliases
    assert [a.name for a in copy.declared_arguments()] == [
        a.name for a in template.declared_arguments()
    ]


def test_jinja_export_is_refused_for_now():
    with pytest.raises(NotImplementedError):
        tagged_template().jinja_template()


# --- Empty think blocks when past turns follow the message --------------------


def message_template(**reasoning):
    """A template whose past turns follow the message (Qwen style)."""
    return Template(
        name="toy-message",
        user_template="<user>{content}<end>",
        assistant_template="<assistant>{think_block}{content}<end>",
        generation_prompt="<assistant>{think_prefill}",
        stop_words=["<end>"],
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="<think></think>",
            history=Drop(),
            past_thinking_from="message",
            **reasoning,
        ),
    )


NO_REASONING = [
    USER,
    {"role": "assistant", "content": "a1"},
    {"role": "user", "content": "Q2"},
    {"role": "assistant", "content": "a2"},
    {"role": "assistant", "content": "a3"},
]
HEAD = "<user>Q<end><assistant>a1<end><user>Q2<end>"


def test_last_turn_is_the_default():
    assert message_template().reasoning.empty_think_block == "last_turn"
    prompt = Chat(message_template(), NO_REASONING).prompt()
    assert prompt == HEAD + "<assistant>a2<end><assistant><think></think>a3<end>"


def test_every_turn_after_the_last_user_message_gets_an_empty_block():
    prompt = Chat(message_template(empty_think_block="every_turn"), NO_REASONING).prompt()
    assert prompt == (
        HEAD + "<assistant><think></think>a2<end><assistant><think></think>a3<end>"
    )


def test_every_turn_with_preserve_thinking_reaches_the_whole_history():
    prompt = Chat(message_template(empty_think_block="every_turn"), NO_REASONING).prompt(
        preserve_thinking=True
    )
    assert prompt == (
        "<user>Q<end><assistant><think></think>a1<end><user>Q2<end>"
        "<assistant><think></think>a2<end><assistant><think></think>a3<end>"
    )


def test_turn_with_reasoning_keeps_its_block_under_every_turn():
    messages = NO_REASONING[:3] + [{"role": "assistant", "content": "a2", "reasoning_content": "r"}]
    prompt = Chat(message_template(empty_think_block="every_turn"), messages).prompt()
    assert prompt == HEAD + "<assistant><think>r</think>a2<end>"


def test_empty_think_block_needs_past_thinking_from_message():
    with pytest.raises(TemplateArgumentError, match="only with past_thinking_from='message'"):
        ReasoningPolicy(think_block="<think>{reasoning_content}</think>", off="<think></think>",
                        empty_think_block="every_turn")


def test_empty_think_block_rejects_unknown_values():
    with pytest.raises(TemplateArgumentError, match="'last_turn' or 'every_turn'"):
        message_template(empty_think_block="always")
