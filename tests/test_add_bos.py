"""``GlobalPolicy(add_bos=...)``: whether ``Template.encode`` starts with the
tokenizer's BOS token, over the tokenizer's own ``add_bos_token``."""

import pytest

from chat_bricks import GlobalPolicy, Template

BOS = -1  # no character encodes to it


class Tokenizer:
    bos_token = "[BOS]"
    bos_token_id = BOS

    def __init__(self, **attributes):
        self.__dict__.update(attributes)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def toy(add_bos):
    return Template(
        name="toy-add-bos",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{content}</assistant>",
        stop_words=["</assistant>"],
        global_policy=GlobalPolicy(add_bos=add_bos),
    )


@pytest.mark.parametrize(
    "add_bos, attributes, starts_with_bos",
    [
        (None, {}, True),  # no add_bos_token attribute: added, as before
        (None, {"add_bos_token": False}, False),
        (None, {"add_bos_token": True}, True),
        (False, {}, False),
        (False, {"add_bos_token": True}, False),
        (True, {"add_bos_token": False}, True),
    ],
)
def test_bos(add_bos, attributes, starts_with_bos):
    ids = toy(add_bos).encode([{"role": "user", "content": "Hi"}], Tokenizer(**attributes))["input_ids"]
    assert (ids[0] == BOS) == starts_with_bos
    assert ids[1 if starts_with_bos else 0] == ord("<")


@pytest.mark.parametrize(
    "name",
    ["kimi-k2-instruct", "kimi-k2-instruct-0905", "kimi-k2-thinking", "kimi-k2.5", "kimi-k2.6", "kimi-k2.7-code"],
)
def test_kimi_encodes_without_bos(name):
    """Kimi's tokenizer defines a BOS but has no add_bos_token; the official
    apply_chat_template(tokenize=True) starts without it."""
    from chat_bricks import get_template

    ids = get_template(name).encode([{"role": "user", "content": "Hi"}], Tokenizer())["input_ids"]
    assert BOS not in ids
