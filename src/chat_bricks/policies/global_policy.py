import dataclasses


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
    """

    prefix: str = None
    trim_content: bool = False
    user_separator: str = None
