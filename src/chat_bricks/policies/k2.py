"""K2-Horizon (IFM) tool presentation and argument types.

K2-Horizon shows tool definitions to the model as Markdown, XML or JSON, and its
``xml_typed`` call format writes each argument's declared type. Both walk JSON
schemas recursively (``$ref`` inlining, ``anyOf``/``oneOf``, a fallback to JSON
for constructs the pretty forms cannot show), which format-string bricks cannot
express.

Rather than re-implement that logic, these classes run the macros of the
model's own chat template (kept unmodified as a string in
``registry/k2_horizon_template.py``). The conversation itself is still written
by bricks; only schema rendering is delegated, so it is the official output by
construction.
"""

import functools
import json
from typing import Dict, List

from ..errors import ConversationError
from .tool_policy import ToolFormatter

# The macro definitions sit between these two markers of the official template;
# what precedes them reads template arguments and what follows renders messages.
_MACROS_START = "{#- Renderability state"
_MACROS_END = "{%- set available_tools ="

PRESENTATION_FORMATS = ("markdown", "xml", "json")


def official_template() -> str:
    """The official K2-Horizon chat template, unmodified."""
    # Imported here: the registry package imports the policies, not the reverse.
    from ..registry.k2_horizon_template import K2_HORIZON_CHAT_TEMPLATE

    return K2_HORIZON_CHAT_TEMPLATE


def _raise(message):
    # The official template's own complaints about a tool definition or message.
    raise ConversationError(message)


@functools.lru_cache(maxsize=None)
def _compiled(entry: str):
    """Compile the official macros followed by one ``entry`` expression."""
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as e:  # pragma: no cover - environment dependent
        raise ImportError(
            "The k2-horizon template needs jinja2 to render tool definitions. "
            "Install it with: pip install jinja2"
        ) from e

    source = official_template()
    macros = source[source.index(_MACROS_START) : source.index(_MACROS_END)]
    # Same environment settings transformers uses for chat templates.
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, **kwargs: json.dumps(
        value, ensure_ascii=kwargs.get("ensure_ascii", False), indent=kwargs.get("indent")
    )
    env.globals["raise_exception"] = _raise
    return env.from_string(macros + entry)


def _render(template, **variables) -> str:
    """Render official macros; data they cannot handle is a ConversationError.

    Besides its own ``raise_exception`` complaints, the template fails with a
    Jinja error on shapes it does not expect (a tool without a name, say). Both
    mean the conversation cannot be rendered.
    """
    from jinja2.exceptions import TemplateError

    try:
        return template.render(**variables)
    except TemplateError as error:
        raise ConversationError(f"K2-Horizon template: {type(error).__name__}: {error}") from error


class K2ToolPresentation(ToolFormatter):
    """The tool list as K2-Horizon presents it, in one of its three formats.

    Malformed tool definitions raise ``ConversationError`` with the official template's
    message. A tool the Markdown/XML forms cannot represent makes the whole list
    fall back to the JSON form, as the official template does.
    """

    def __init__(self, presentation_format: str = "markdown"):
        if presentation_format not in PRESENTATION_FORMATS:
            raise ValueError(
                f"Unsupported presentation format {presentation_format!r}. "
                f"Supported: {PRESENTATION_FORMATS!r}."
            )
        self.presentation_format = presentation_format

    def format(self, tools: List[Dict]) -> str:
        template = _compiled(
            "{{- validate_tools(tools, fmt != 'json') }}"
            "{{- render_tool_presentation(tools, fmt) }}"
        )
        return _render(template, tools=tools, fmt=self.presentation_format)

    def jinja(self) -> str:
        raise NotImplementedError(
            "K2ToolPresentation has no stand-alone Jinja snippet; the k2-horizon "
            "template ships the official chat template instead."
        )


class K2ArgumentType:
    """``{type}`` for K2-Horizon's ``xml_typed`` call format: the argument's
    declared type in compact form (``array[string]``), or the type of the actual
    value when the declaration is a union or the tool/argument is unknown."""

    def __call__(self, tools, tool_name: str, key: str, value) -> str:
        template = _compiled("{{- render_arg_type(tools, tool_name, key, value) }}")
        return _render(template, tools=tools or [], tool_name=tool_name, key=key, value=value)
