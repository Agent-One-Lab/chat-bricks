"""Chat keeps string content as a string for chat-bricks templates, so a
template can write a string differently from a list of parts."""

from chat_bricks import Chat

PARTS = [{"type": "text", "text": "a"}]


def test_string_content_stays_a_string():
    chat = Chat("qwen3", [{"role": "user", "content": "a"}, {"role": "tool", "content": ""}])
    assert [m["content"] for m in chat.messages] == ["a", ""]


def test_list_content_stays_a_list():
    chat = Chat("qwen3", [{"role": "user", "content": PARTS}])
    assert chat.messages[0]["content"] == PARTS


def test_both_render_the_same_where_the_template_joins_parts():
    as_string = Chat("qwen3", [{"role": "user", "content": "a"}]).prompt()
    assert as_string == Chat("qwen3", [{"role": "user", "content": PARTS}]).prompt()
