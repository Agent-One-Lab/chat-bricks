"""Text a template writes for the request options ``tool_choice`` and
``response_format`` (Kimi K3).

The text is computed on every render from that render's arguments and written
after the last message, before the generation prompt. It is never stored in
the conversation: rendering the conversation again without the arguments
writes nothing, and with them writes the text after the new last message, as
the official encoder does.
"""

import dataclasses
from typing import Dict, List, Optional

from ..errors import ConversationError
from .arguments import Argument
from .tool_call_policy import Json, fill

# Values that ask for nothing (OpenAI semantics): nothing is written for them.
NO_TOOL_CHOICE = (None, "auto")
NO_RESPONSE_FORMAT = "text"
RESPONSE_FORMAT_TYPES = ("json_object", "json_schema")


@dataclasses.dataclass
class RequestPolicy:
    """How a template writes the request options ``tool_choice`` and
    ``response_format``.

    Declares both as template arguments. The text is written after the last
    message and before the generation prompt, ``tool_choice``'s first, and is
    masked. It belongs to the render it is asked for, not to the conversation
    (see the module docstring).

    Args:
        tool_choice: ``{value: text}``, e.g. ``{"required": ..., "none": ...}``.
            ``None`` and ``"auto"`` write nothing; any other value (a dict
            naming a function included) is refused.
        response_format: ``{type: text}`` for ``"json_object"`` and
            ``"json_schema"``. The ``"json_schema"`` text contains ``{schema}``,
            filled with ``response_format["json_schema"]["schema"]``. ``None``
            and the type ``"text"`` write nothing; any other value is refused.
            The type may be given bare (``"json_object"``) or as
            ``{"type": ...}``.
        schema_json: How the schema is JSON-encoded.
    """

    tool_choice: Dict[str, str] = dataclasses.field(default_factory=dict)
    response_format: Dict[str, str] = dataclasses.field(default_factory=dict)
    schema_json: Json = dataclasses.field(default_factory=Json)

    def __post_init__(self):
        clashing = [value for value in self.tool_choice if value in NO_TOOL_CHOICE]
        if clashing:
            raise ValueError(f"RequestPolicy.tool_choice: {clashing!r} write nothing and take no text.")
        unknown = [kind for kind in self.response_format if kind not in RESPONSE_FORMAT_TYPES]
        if unknown:
            raise ValueError(
                f"RequestPolicy.response_format: unknown type(s) {unknown!r}; "
                f"supported: {list(RESPONSE_FORMAT_TYPES)!r}."
            )
        for kind, text in self.response_format.items():
            if ("{schema}" in text) != (kind == "json_schema"):
                raise ValueError(
                    "RequestPolicy.response_format: the 'json_schema' text must contain "
                    "{schema}, and only it."
                )

    def arguments(self) -> List[Argument]:
        """The template arguments this policy declares."""
        return [
            Argument("tool_choice", choices=list(NO_TOOL_CHOICE) + list(self.tool_choice)),
            Argument("response_format"),
        ]

    def text(self, arguments: Dict, template_name: str = "") -> str:
        """The text for this render's ``tool_choice`` and ``response_format``."""
        text = self.tool_choice.get(arguments.get("tool_choice"), "")
        return text + self._response_format_text(arguments.get("response_format"), template_name)

    def schema_text(self, response_format, template_name: str = "") -> Optional[str]:
        """The JSON schema a ``json_schema`` response format writes, or None."""
        if self._type(response_format, template_name) != "json_schema":
            return None
        return self._schema(response_format, template_name)

    def _response_format_text(self, response_format, template_name: str) -> str:
        kind = self._type(response_format, template_name)
        if kind is None:
            return ""
        if kind == "json_schema":
            return fill(self.response_format[kind], schema=self._schema(response_format, template_name))
        return self.response_format[kind]

    def _type(self, response_format, template_name: str) -> Optional[str]:
        """The response format's type; None when nothing is written."""
        if response_format is None:
            return None
        if isinstance(response_format, str):
            kind = response_format
        elif isinstance(response_format, dict) and isinstance(response_format.get("type"), str):
            kind = response_format["type"]
        else:
            raise ConversationError(
                f"Template '{template_name}': response_format={response_format!r} is not "
                f"supported; give a type name or a dict with a 'type'."
            )
        if kind == NO_RESPONSE_FORMAT:
            return None
        if kind not in self.response_format:
            raise ConversationError(
                f"Template '{template_name}': response_format type {kind!r} is not supported. "
                f"Supported: {[NO_RESPONSE_FORMAT] + list(self.response_format)!r}."
            )
        return kind

    def _schema(self, response_format, template_name: str) -> str:
        json_schema = response_format.get("json_schema") if isinstance(response_format, dict) else None
        schema = json_schema.get("schema") if isinstance(json_schema, dict) else None
        if schema is None:
            raise ConversationError(
                f"Template '{template_name}': response_format type 'json_schema' needs the "
                f"schema in response_format['json_schema']['schema']."
            )
        try:
            return self.schema_json.dumps(schema)
        except (TypeError, ValueError) as error:
            raise ConversationError(
                f"Template '{template_name}': the response_format schema is not JSON: {error}"
            ) from error
