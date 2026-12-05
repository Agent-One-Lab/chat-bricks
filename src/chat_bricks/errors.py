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
