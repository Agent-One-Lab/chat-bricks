"""SystemPolicy.message_fields: fields of the first system message written
after its text (MiniMax-M2's current_date / current_location)."""

import pytest

from chat_bricks import Chat, ConversationError, SystemPolicy, Template

FIELDS = {"current_date": "\nCurrent date: {value}", "current_location": "\nCurrent location: {value}"}


def toy(**policy):
    return Template(
        name="toy-message-fields",
        system_template="<s>{system_message}</s>",
        system_message="DEFAULT",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}</a>",
        stop_words=["</a>"],
        system_policy=SystemPolicy(message_fields=FIELDS, system_message_anywhere=True, **policy),
    )


def prompt(system, template=None):
    return Chat(template or toy(), [system, {"role": "user", "content": "q"}]).prompt()


def test_fields_follow_the_text_in_the_policy_order():
    system = {"role": "system", "content": "S", "current_location": "Paris", "current_date": "2026-01-01"}
    assert prompt(system) == "<s>S\nCurrent date: 2026-01-01\nCurrent location: Paris</s><u>q</u>"


def test_fields_follow_the_default_text():
    system = {"role": "system", "content": "", "current_date": "d"}
    assert prompt(system, toy(default_when_empty=True)) == "<s>DEFAULT\nCurrent date: d</s><u>q</u>"


@pytest.mark.parametrize("value", ["", None])
def test_an_empty_field_writes_nothing(value):
    assert prompt({"role": "system", "content": "S", "current_date": value}) == "<s>S</s><u>q</u>"


def test_a_value_that_is_not_a_string_is_refused():
    with pytest.raises(ConversationError, match="must be a string"):
        prompt({"role": "system", "content": "S", "current_date": 20260101})


def test_a_field_on_a_later_system_message_is_refused():
    messages = [{"role": "user", "content": "q"}, {"role": "system", "content": "S", "current_date": "d"}]
    with pytest.warns(UserWarning), pytest.raises(ConversationError, match="only for the first system message"):
        Chat(toy(), messages).prompt()


def test_text_must_contain_value():
    with pytest.raises(ValueError, match="must contain"):
        SystemPolicy(message_fields={"current_date": "no placeholder"})


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="message_fields"):
        toy().jinja_template()
