"""Errors that callers may want to tell apart."""


class ConversationError(ValueError):
    """A conversation cannot be rendered by the template because of its data.

    Raised for a problem in the messages or tools themselves: an unknown role,
    a content part the template has no form for, a malformed tool definition, a
    turn the template rejects. It is deterministic for a given conversation and
    template, so a data pipeline can skip the record and carry on.

    It is *not* raised for problems in the setup, which should stop a run: an
    argument the template does not accept (``TemplateArgumentError``), data that
    does not match the thinking setting (``PrefillMismatchError``), or a
    malformed template definition.
    """


def content_part_type(part) -> str:
    """The ``type`` of a message content part; ``ConversationError`` when the
    part is not a dict with one."""
    if not isinstance(part, dict) or "type" not in part:
        raise ConversationError(f"A content part must be a dict with a 'type', got {part!r}.")
    return part["type"]
