import dataclasses
import datetime
import string
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Tuple

from .arguments import TemplateArgumentError

_EMPTY_SYSTEM_MESSAGE = ("drop", "block_only", "keep")


@dataclasses.dataclass
class SystemPolicy:
    use_system: bool = True  # Global control
    use_system_without_system_message: bool = True  # When no system message is provided, use the system message even it is empty (will use the default one if provided)
    use_system_with_tools_provided: bool = True  # When tools are provided, use the system message with tools even no system message is provided
    content_processor: Callable[[str], str] = None
    # How the system message is written when the tool catalogue shares the system
    # block with it, e.g. "\n\n{system_message}" for a template that puts tools
    # first and separates the two only when both exist. None: written as is.
    system_message_with_tools: str = None
    # Whether a system message may come after the first message, as the official
    # template allows. It is written with ``system_template``, filled with that
    # message and the tools attached to it only: no conversation tools, skills
    # or effort text, no content processor, no separator. Writing one warns,
    # since models are rarely trained on it.
    # False: such a message raises ConversationError.
    system_message_anywhere: bool = False
    # Text between the sections of the system block: the placeholders of
    # ``system_template`` (e.g. ``{effort_text}{tools}{system_message}``), which
    # must stand next to each other. Empty sections are skipped, and the block is
    # written only if some section is not empty (see ``empty_system_message`` for
    # a system message given as ""). ``system_message_with_tools`` must then be
    # None. None: the template is filled as written.
    separator: str = None
    # With a ``separator``, how a system message given as "" is treated (only
    # with a separator; defaults to "drop" there):
    #   "drop"       as if there were no system message
    #   "block_only" the block is written, but the message is not a section, so
    #                no separator stands next to it
    #   "keep"       a section like any other: the block is written, and the
    #                separator stands between it and the next section
    empty_system_message: str = None
    # A first system message whose content is empty ("", None or an empty
    # list) is written with the template's default ``system_message`` instead,
    # in ``system_template`` (MiniMax-M2). A list of empty parts is not empty.
    default_when_empty: bool = False
    # ``{field: text}``: fields of the first system message written after its
    # text (or the default one), in this order; ``text`` contains ``{value}``,
    # e.g. ``{"current_date": "\nCurrent date: {value}"}`` (MiniMax-M2). An empty
    # value writes nothing; a value that is not a string, and a field on a
    # later system message, raise ConversationError.
    message_fields: Dict[str, str] = None

    def __post_init__(self):
        for field, text in (self.message_fields or {}).items():
            if "{value}" not in text:
                raise TemplateArgumentError(
                    f"SystemPolicy.message_fields[{field!r}] must contain {{value}}."
                )
        if self.separator is None:
            if self.empty_system_message is not None:
                raise TemplateArgumentError(
                    "SystemPolicy.empty_system_message applies only with a separator."
                )
            return
        if self.empty_system_message is None:
            self.empty_system_message = "drop"
        if self.empty_system_message not in _EMPTY_SYSTEM_MESSAGE:
            raise TemplateArgumentError(
                f"SystemPolicy.empty_system_message must be one of "
                f"{', '.join(map(repr, _EMPTY_SYSTEM_MESSAGE))}, "
                f"not {self.empty_system_message!r}."
            )

    def check_sections(self, system_template: str, template_name: str) -> None:
        """With a ``separator``, the system template must be ``head`` + adjacent
        placeholders + ``tail``."""
        if self.separator is None or system_template is None:
            return
        if self.system_message_with_tools is not None:
            raise TemplateArgumentError(
                f"Template '{template_name}': SystemPolicy.separator and "
                f"system_message_with_tools cannot be combined; the separator already "
                f"goes between the tools and the system message."
            )
        self._sections(system_template, template_name)

    def join_sections(
        self, system_template: str, values: Dict[str, str], system_message_given: bool = False
    ) -> str:
        """The system block: non-empty sections joined with ``separator``, or ""
        when there are none. ``system_message_given``: the conversation starts
        with a system message, so ``empty_system_message`` applies when it is ""."""
        head, fields, tail = self._sections(system_template)
        empty_given = system_message_given and not values.get("system_message")
        parts = []
        for field in fields:
            value = values.get(field, "")
            if value or (field == "system_message" and empty_given
                         and self.empty_system_message == "keep"):
                parts.append(value)
        if not parts and not (empty_given and self.empty_system_message == "block_only"):
            return ""
        return head + self.separator.join(parts) + tail

    @staticmethod
    def _sections(system_template: str, template_name: str = "") -> Tuple[str, List[str], str]:
        parsed = list(string.Formatter().parse(system_template))
        fields = [field for _, field, _, _ in parsed if field is not None]
        head = parsed[0][0] if parsed else ""
        tail = parsed[-1][0] if parsed and parsed[-1][1] is None else ""
        between = [literal for literal, field, _, _ in parsed[1:] if field is not None]
        if not fields or any(between):
            raise TemplateArgumentError(
                f"Template '{template_name}': with SystemPolicy.separator, "
                f"system_template must hold its placeholders next to each other, "
                f"between a fixed head and tail: {system_template!r}"
            )
        return head, fields, tail


class SystemContentProcessor(ABC):
    @abstractmethod
    def __call__(self, system_message: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def jinja(self) -> str:
        raise NotImplementedError


class Llama32DateProcessor(SystemContentProcessor):
    """
    A system content processor that adds date information to system messages.

    In Python mode, it dynamically computes the current date.
    In Jinja mode, it provides a template with placeholders that can be processed.

    Usage in Jinja templates:
        - The template includes '__CURRENT_DATE__' placeholder
        - Replace '__CURRENT_DATE__' with the actual formatted date during processing
        - Format should be 'dd MMM yyyy' (e.g., '15 Dec 2024')
        - No external context variables required
    """

    def __call__(self, system_message: str, tools: str) -> str:
        return f"Cutting Knowledge Date: December 2023\nToday Date: {datetime.datetime.now().strftime('%d %b %Y')}\n\n{system_message}"

    def jinja(self) -> str:
        # For Jinja templates used by external systems (like vLLM), we need a self-contained approach
        # Since external systems can't provide context variables, we use a placeholder approach
        # The external system should replace __CURRENT_DATE__ with the actual date
        return """Cutting Knowledge Date: December 2023
Today Date: __CURRENT_DATE__

{{ system_message }}"""
