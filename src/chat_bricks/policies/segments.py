"""Tokenizing a prompt piece by piece, as Kimi K3 does.

Most models tokenize the whole prompt string at once. Kimi K3's official
encoder instead tokenizes small pieces separately: its structural markers
(``<|open|>``, ``<|close|>``, ``<|sep|>``, ``<|end_of_msg|>``) as special
tokens, and every other piece as plain text, so that BPE never merges across
a piece boundary and a marker typed inside a message stays plain text.

A template opts in with ``Template(segments=Segments(control_tokens=...))``.
It is then tokenized as:

* each control token in the template's own text: a special token;
* each piece of message data the renderer fills in (content, reasoning,
  names, tool-call names, arguments, tool results): on its own, as plain text;
* the template text between them: one piece of plain text.

While rendering, the renderer wraps each piece of data in two private-use
characters (``DATA_START``, ``DATA_END``); they are removed from every text it
returns and only used to cut the elements into pieces when encoding.
"""

import dataclasses
import inspect
import re
from typing import List, Tuple

from ..errors import ConversationError

# Supplementary Private Use Area-A: never part of real text
DATA_START = "\U000F0001"
DATA_END = "\U000F0002"
_MARKS = (DATA_START, DATA_END)
TEXT_PARTS = ("join", "separate_with_reasoning")


class Parts(str):
    """A message's text parts joined, remembering where each part starts, so
    that each is tokenized on its own (``Segments.text_parts``). String
    operations return a plain ``str``, which is one piece."""

    def __new__(cls, parts):
        parts = tuple(str(part) for part in parts)
        text = super().__new__(cls, "".join(parts))
        text.parts = parts
        return text


@dataclasses.dataclass
class Segments:
    """Tokenize a template's prompt piece by piece (see the module docstring).

    Args:
        control_tokens: The special tokens the template's text is cut at.
        text_parts: How the text parts of a message's content are tokenized.
            ``"join"``: as one piece (Kimi K3). ``"separate_with_reasoning"``:
            one piece per part when the message has a non-empty reasoning
            field, otherwise as one piece (Kimi K3.1). Empty parts are no piece.
    """

    control_tokens: Tuple[str, ...]
    text_parts: str = "join"

    def __post_init__(self):
        if self.text_parts not in TEXT_PARTS:
            raise ValueError(f"Segments.text_parts must be one of {TEXT_PARTS}.")
        self.control_tokens = tuple(self.control_tokens)
        if not self.control_tokens or not all(isinstance(t, str) and t for t in self.control_tokens):
            raise ValueError("Segments.control_tokens must be non-empty strings.")

    def mark(self, value) -> str:
        """``value`` wrapped as one piece of data (``Parts``: one per part);
        empty text stays empty."""
        if isinstance(value, Parts):
            return "".join(self.mark(part) for part in value.parts)
        value = "" if value is None else str(value)
        if any(mark in value for mark in _MARKS):
            raise ConversationError(
                "Message text contains a private-use character that chat-bricks reserves "
                "for marking data (U+F0001 or U+F0002)."
            )
        return DATA_START + value + DATA_END if value else value

    def check_template_text(self, text: str, what: str, template_name: str) -> None:
        """Refuse text the template makes (a tool list, ...) that contains a
        control token: it would be taken for one."""
        found = [token for token in self.control_tokens if token in text]
        if found:
            raise ConversationError(
                f"Template '{template_name}': the {what} contains {found!r}, which this "
                f"template uses as control tokens. The official encoder writes it as plain "
                f"text, which chat-bricks cannot tell apart from the template's own markers."
            )

    def pieces(self, element: str) -> List[Tuple[str, bool]]:
        """``element`` cut into ``(text, is_control_token)`` pieces."""
        pieces: List[Tuple[str, bool]] = []
        splitter = re.compile("(" + "|".join(map(re.escape, self.control_tokens)) + ")")
        # Data between DATA_START and DATA_END, template text elsewhere
        position = 0
        while position < len(element):
            start = element.find(DATA_START, position)
            template_text = element[position:] if start == -1 else element[position:start]
            for piece in splitter.split(template_text):
                if piece:
                    pieces.append((piece, piece in self.control_tokens))
            if start == -1:
                break
            end = element.index(DATA_END, start)
            pieces.append((element[start + 1:end], False))
            position = end + 1
        return pieces


def strip_marks(text: str) -> str:
    """``text`` without the data marks."""
    return text.replace(DATA_START, "").replace(DATA_END, "") if text else text


def encode_piece(tokenizer, text: str, special: bool) -> List[int]:
    """Token ids of one piece: with ``special``, special-token strings in it are
    special tokens; without, they are plain text."""
    if "allow_special_tokens" in inspect.signature(tokenizer.encode).parameters:
        # Kimi's tiktoken tokenizer: any other keyword sends it down another path
        return list(tokenizer.encode(text, allow_special_tokens=special))
    return list(tokenizer.encode(text, add_special_tokens=False, split_special_tokens=not special))


def encode_pieces(tokenizer, segments: Segments, element: str) -> List[int]:
    """Token ids of ``element``, each piece tokenized on its own."""
    ids: List[int] = []
    for text, is_control in segments.pieces(element):
        ids += encode_piece(tokenizer, text, is_control)
    return ids
