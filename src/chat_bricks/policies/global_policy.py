import dataclasses
from typing import Callable, Optional


def xml_attribute(text: str) -> str:
    """``text`` escaped for a double-quoted tag attribute: ``&`` and ``"``, as
    Kimi K3's encoder escapes attribute values."""
    return str(text).replace("&", "&amp;").replace('"', "&quot;")


@dataclasses.dataclass
class GlobalPolicy:
    """Settings for the whole conversation: the text that opens the prompt, and
    how messages are prepared before any of them is rendered.

    Attributes:
        prefix: Written once at the start of the prompt (e.g. a begin-of-sequence
            token).
        trim_content: Strip whitespace from both ends of every message's text and
            of its reasoning, as templates that apply Jinja's ``|trim`` to all
            content do (Qwen3.5 and later).
        user_separator: Consecutive user messages become one user turn, their
            text joined with this (e.g. ``"\\n\\n"`` for DeepSeek-V4). None: each
            is its own turn.
        attribute_escape: Applied to message data the template writes inside a
            tag attribute (``name_template``'s ``{name}``, a tool call's
            ``{name}``, a ``PerArgument`` ``{key}`` and a tool result's
            ``{tool_name}``), e.g. ``xml_attribute``. Content, reasoning and template text are never
            escaped. None: written as given.
        add_bos: Whether ``Template.encode`` starts the ids with the tokenizer's
            BOS token. None: as the tokenizer's ``add_bos_token`` says (added
            when the attribute is missing). ``False`` for models whose official
            encoding has none although the tokenizer defines one (Kimi).
        refuse_none_content: A user or assistant message whose content is
            given as None raises ``ConversationError`` (MiniMax-M2.5's template
            writes it as the text "None"). A message without content is not
            affected.
    """

    prefix: str = None
    trim_content: bool = False
    user_separator: str = None
    attribute_escape: Optional[Callable[[str], str]] = None
    add_bos: Optional[bool] = None
    refuse_none_content: bool = False
