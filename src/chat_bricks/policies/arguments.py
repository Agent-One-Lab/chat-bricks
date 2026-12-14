"""Template arguments: the named switches a template accepts at render time.

A template declares every argument it understands. Passing anything else is an
error, so a misspelled or unsupported switch can never be silently ignored.

Three pieces live here:

* :class:`Argument` – one declared switch (name, allowed values, default).
* :class:`By`       – picks a value according to an argument, wherever a policy
  field would otherwise hold a fixed value.
* :class:`Aliases`  – a model's native names mapped onto the library's shared
  names (``thinking_mode="chat"`` -> ``enable_thinking=False``).
"""

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple


class TemplateArgumentError(ValueError):
    """An argument the template does not accept, or a value it does not allow."""


@dataclasses.dataclass
class Argument:
    """One declared template argument.

    Args:
        name: The keyword passed to ``render`` / ``encode`` / ``Chat.prompt``.
        choices: The allowed values. ``None`` means any value of ``type``.
        default: The value used when the caller passes nothing.
        type: Required Python type when ``choices`` is not given (e.g. ``bool``).
    """

    name: str
    choices: Optional[Sequence] = None
    default: Any = None
    type: Optional[type] = None

    def __post_init__(self):
        if self.choices is not None:
            self.choices = list(self.choices)
            if self.default not in self.choices:
                raise TemplateArgumentError(
                    f"Argument '{self.name}': default {self.default!r} is not one of "
                    f"the allowed values {self.choices!r}."
                )

    def validate(self, value, template_name: str = ""):
        where = f" for template '{template_name}'" if template_name else ""
        if self.choices is not None:
            if value not in self.choices:
                raise TemplateArgumentError(
                    f"{self.name}={value!r} is not supported{where}. "
                    f"Allowed values: {self.choices!r}."
                )
        elif self.type is not None and not isinstance(value, self.type):
            raise TemplateArgumentError(
                f"{self.name}={value!r} must be of type {self.type.__name__}{where}."
            )
        return value


@dataclasses.dataclass
class By:
    """Choose a value by a template argument.

    ``By("tool_call_format", {"xml": A, "json": B})`` stands in for a policy
    field; at render time it resolves to ``A`` or ``B`` depending on the current
    value of ``tool_call_format``. The choice depends only on arguments, never on
    message content, so it is identical at every step of a conversation.
    """

    argument: str
    choices: Dict[Any, Any]

    def resolve(self, arguments: Dict[str, Any]):
        if self.argument not in arguments:
            raise TemplateArgumentError(
                f"By('{self.argument}', ...) refers to an argument the template "
                f"does not declare."
            )
        value = arguments[self.argument]
        if value not in self.choices:
            raise TemplateArgumentError(
                f"By('{self.argument}', ...) has no choice for {value!r}. "
                f"Choices: {list(self.choices)!r}."
            )
        return self.choices[value]

    def check(self, declared: Dict[str, "Argument"], template_name: str = ""):
        """Definition-time check: the argument exists and every value is covered."""
        where = f" in template '{template_name}'" if template_name else ""
        if self.argument not in declared:
            raise TemplateArgumentError(
                f"By('{self.argument}', ...){where} refers to an undeclared argument. "
                f"Declared: {sorted(declared)!r}."
            )
        allowed = declared[self.argument].choices
        if allowed is not None:
            missing = [v for v in allowed if v not in self.choices]
            if missing:
                raise TemplateArgumentError(
                    f"By('{self.argument}', ...){where} has no choice for {missing!r}."
                )


def resolve_by(value, arguments: Dict[str, Any]):
    """Resolve ``value`` if it is a :class:`By`; otherwise return it unchanged."""
    if isinstance(value, By):
        return value.resolve(arguments)
    return value


@dataclasses.dataclass
class Aliases:
    """A model's native names for shared arguments and message fields.

    Args:
        arguments: ``{native_name: (shared_name, {native_value: shared_value})}``.
            Example: ``{"thinking_mode": ("enable_thinking",
            {"thinking": True, "chat": False})}``.
        message_effort: ``{message_field: effort_level}`` for templates that
            record a turn's effort by which field holds its reasoning.
            Example (K2): ``{"think_fast": "medium"}`` means a message with a
            ``think_fast`` field has that text as its reasoning at ``medium``.
        reasoning_fields: The message fields a turn's reasoning is read from,
            in the order the official template tries them: the first one
            holding a string is used. ``None`` means ``reasoning_content``,
            ``reasoning``, then the ``message_effort`` fields. Must list every
            ``message_effort`` field. Example (Kimi K2.6):
            ``("reasoning", "reasoning_content")``.
        empty_reasoning: A reasoning field holding ``""`` while a later one
            holds text. ``"use"``: the empty one is read (it is the first
            string). ``"refuse"``: raise ``ConversationError``, for templates
            whose official code reads the first non-empty field (Kimi K3's
            ``reasoning_content or reasoning``).
    """

    arguments: Dict[str, Tuple[str, Dict[Any, Any]]] = dataclasses.field(default_factory=dict)
    message_effort: Dict[str, str] = dataclasses.field(default_factory=dict)
    reasoning_fields: Optional[Tuple[str, ...]] = None
    empty_reasoning: str = "use"

    def __post_init__(self):
        if self.empty_reasoning not in ("use", "refuse"):
            raise TemplateArgumentError("Aliases.empty_reasoning must be 'use' or 'refuse'.")
        if self.reasoning_fields is None:
            return
        self.reasoning_fields = tuple(self.reasoning_fields)
        if len(set(self.reasoning_fields)) != len(self.reasoning_fields):
            raise TemplateArgumentError(f"Aliases.reasoning_fields lists a field twice: {self.reasoning_fields!r}.")
        missing = [f for f in self.message_effort if f not in self.reasoning_fields]
        if missing:
            raise TemplateArgumentError(
                f"Aliases.reasoning_fields must list every message_effort field; missing {missing!r}."
            )

    def apply(self, kwargs: Dict[str, Any], template_name: str = "") -> Dict[str, Any]:
        """Translate native argument names in ``kwargs`` to the shared names."""
        out: Dict[str, Any] = {}
        native_source: Dict[str, str] = {}
        for key, value in kwargs.items():
            if key in self.arguments:
                shared, mapping = self.arguments[key]
                if value not in mapping:
                    raise TemplateArgumentError(
                        f"{key}={value!r} is not supported for template "
                        f"'{template_name}'. Allowed values: {list(mapping)!r}."
                    )
                key_out, value = shared, mapping[value]
                native_source[shared] = key
            else:
                key_out = key
            if key_out in out:
                other = native_source.get(key_out, key_out)
                raise TemplateArgumentError(
                    f"'{key}' and '{other}' set the same switch ('{key_out}') for "
                    f"template '{template_name}'; pass only one."
                )
            out[key_out] = value
        return out


DEFAULT_REASONING_FIELDS = ("reasoning_content", "reasoning")


def empty_reasoning_refusal(field: str, later: str) -> str:
    """The message for ``Aliases(empty_reasoning="refuse")``."""
    return (
        f"Assistant message has an empty '{field}' but a non-empty '{later}': the official "
        f"template reads the first non-empty field and chat-bricks would read '{field}'. "
        f"Remove the empty field or fill it."
    )


def reasoning_fields(aliases: Optional[Aliases]) -> Tuple[str, ...]:
    """The fields a turn's reasoning is read from, first match wins
    (``Aliases.reasoning_fields``)."""
    if aliases is None:
        return DEFAULT_REASONING_FIELDS
    if aliases.reasoning_fields is not None:
        return aliases.reasoning_fields
    return DEFAULT_REASONING_FIELDS + tuple(aliases.message_effort)


def resolve_arguments(
    declared: List[Argument],
    kwargs: Dict[str, Any],
    aliases: Optional[Aliases] = None,
    template_name: str = "",
) -> Dict[str, Any]:
    """Validate ``kwargs`` against the declared arguments and fill in defaults."""
    if aliases is not None:
        kwargs = aliases.apply(kwargs, template_name)
    by_name = {a.name: a for a in declared}
    unknown = [k for k in kwargs if k not in by_name]
    if unknown:
        accepted = sorted(by_name)
        if aliases is not None:
            accepted += sorted(aliases.arguments)
        raise TemplateArgumentError(
            f"Template '{template_name}' does not accept argument(s) {unknown!r}. "
            f"Accepted arguments: {accepted!r}."
        )
    resolved = {}
    for name, argument in by_name.items():
        if name in kwargs:
            resolved[name] = argument.validate(kwargs[name], template_name)
        else:
            resolved[name] = argument.default
    return resolved
