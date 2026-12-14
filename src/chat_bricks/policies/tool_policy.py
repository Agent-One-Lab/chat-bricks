import dataclasses
import json
from abc import ABC, abstractmethod
from typing import Dict  # Added for content processor typing
from typing import Any, Callable, List, Optional, Tuple

from ..constants import ToolPlacement
from ..errors import ConversationError
from ._deprecation import _UNSET, renamed, renamed_property


# Convert ToolFormatter into an abstract base class
class ToolFormatter(ABC):
    """
    Strategy that converts an in-memory list[dict] describing tools
    into the textual representation expected by the target model.
    """

    @abstractmethod
    def format(self, tools: List[Dict]) -> str:
        """Format a list of tool dictionaries into a string representation."""
        raise NotImplementedError

    @abstractmethod
    def jinja(self) -> str:
        """Return a Jinja template that can be used to format the tools."""
        raise NotImplementedError


class ToolContentProcessor(ABC):
    """
    Strategy that processes the content of a tool before it is serialized.
    """

    @abstractmethod
    def __call__(self, tool: Dict) -> Dict:
        raise NotImplementedError

    @abstractmethod
    def jinja(self) -> str:
        """Return a Jinja template that can be used to process the content of a tool."""
        raise NotImplementedError


class ToolMainContentProcessor(ToolContentProcessor):
    """
    Strategy that processes the main content of a tool before it is serialized.
    """

    def __call__(self, tool: Dict) -> Dict:
        assert isinstance(tool, dict), "Tool must be a dictionary"
        if "function" in tool:
            content = tool["function"]
            assert "name" in content, "Tool function must have a name"
            assert "parameters" in content, "Tool function must have parameters"
            return content
        elif "name" in tool and "parameters" in tool:
            return tool
        else:
            raise ValueError(
                f"Tool must have a function or name and parameters: {tool}"
            )

    # The main-content extraction cannot be replicated in pure Jinja, so we
    # fall back to the identity behaviour at template-generation time.  This
    # means the processor is *ignored* in frozen chat-templates; users who
    # require it must rely on the Python render path.

    def jinja(self) -> str:
        #  We deliberately document the limitation by returning a simple pass-
        #  through expression.
        return "{{ tool }}"


# Make JsonFormatter inherit the ToolFormatter base class
class JsonFormatter(ToolFormatter):
    """General JSON formatter with configurable indent, JSON separators and tool separator."""

    def __init__(
        self,
        *,
        indent: int | None = None,
        json_separators: Tuple[str, str] | None = _UNSET,
        tool_separator: str = _UNSET,
        format_as_list: bool = False,
        content_processor: ToolContentProcessor = None,
        ensure_ascii: bool = True,
        sort_keys: Optional[bool] = None,
        separators=_UNSET,
        joiner=_UNSET,
    ):
        """Create a new JsonFormatter.

        Args:
            indent: Indentation level passed to ``json.dumps``. ``None`` means no pretty-print.
            json_separators: The ``(item_separator, key_separator)`` pair passed to
                ``json.dumps`` as ``separators``: the punctuation inside each tool's
                JSON, e.g. ``(",", ":")`` for minified output. ``None``: json's default.
            tool_separator: Text between the tools' JSON strings when
                ``format_as_list`` is *False*. Default ``"\n"``.
            format_as_list: If *True*, the entire ``tools`` list is serialised in a single
                ``json.dumps`` call, ignoring ``tool_separator``. This is handy when the target
                model expects a single JSON array instead of multiple individual objects.
            content_processor: Optional callable applied to each individual tool dictionary
                before serialisation. Defaults to the identity function.
            ensure_ascii: Passed to ``json.dumps``. ``False`` writes non-ASCII
                characters as they are instead of ``\\uXXXX`` escapes.
            sort_keys: Passed to ``json.dumps``. ``None`` keeps the historical
                rule: keys are sorted for compact output (no indent and
                ``(",", ":")`` separators) and kept in order otherwise.
            separators: Deprecated name of ``json_separators``.
            joiner: Deprecated name of ``tool_separator``.
        """
        owner = type(self).__name__
        self.ensure_ascii = ensure_ascii
        self.sort_keys = sort_keys
        self.indent = indent
        self.json_separators = renamed(owner, "separators", "json_separators", separators, json_separators, None)
        self.tool_separator = renamed(owner, "joiner", "tool_separator", joiner, tool_separator, "\n")
        self.format_as_list = format_as_list

    def format(self, tools: List[Dict]) -> str:  # noqa: D401
        """Return a single string obtained by dumping every tool to JSON then joining them.

        Args:
            tools: A list of tool dictionaries to be stringified.

        Returns:
            A string representation of the tools, formatted according to the
            given ``indent``/``json_separators`` and concatenated with ``tool_separator``.
        """
        # For string tools, we just join them with the tool separator
        if all(isinstance(tool, str) for tool in tools):
            return self.tool_separator.join(tools)

        if self.sort_keys is not None:
            sort_keys = self.sort_keys
        elif self.indent is None and self.json_separators == (",", ":"):
            sort_keys = True
        else:
            sort_keys = False

        if self.format_as_list:
            # Serialize the whole list in one go – tool_separator is irrelevant in this mode.
            return json.dumps(
                tools,
                indent=self.indent,
                separators=self.json_separators,
                sort_keys=sort_keys,
                ensure_ascii=self.ensure_ascii,
            )

        # Default behaviour: dump each tool individually then concatenate.
        return self.tool_separator.join(
            json.dumps(
                t,
                indent=self.indent,
                separators=self.json_separators,
                sort_keys=sort_keys,
                ensure_ascii=self.ensure_ascii,
            )
            for t in tools
        )

    # ------------------------------------------------------------------
    # Jinja support
    # ------------------------------------------------------------------
    def _escape_separator(self, separator: str) -> str:  # local helper
        """Return *separator* escaped so it is safe inside a single‐quoted Jinja
        string literal (the HF chat-template parser understands the Python
        backslash escapes)."""

        return separator.replace("\\", "\\\\").replace("'", "\\'")

    def jinja(self) -> str:  # noqa: D401
        """Return a **Jinja-mini** snippet that serialises the *tools* variable
        with the same settings as :py:meth:`format`.

        The template assumes that a ``tools`` list is present in the Jinja
        context.  Because the Hugging-Face chat-template dialect only supports
        a limited subset of Jinja, we restrict ourselves to `map`, `tojson`,
        `join`, and optional indent on a *single* tojson call when
        ``format_as_list`` is *True*.

        When ``format_as_list`` is *False* and ``indent`` is specified, we use
        a Jinja loop to apply indentation to each individual tool.
        """

        if self.sort_keys is not None:
            return self._jinja_explicit()

        # Serialise whole list -> one tojson call (supports indent argument)
        if self.format_as_list:
            if self.indent is None:
                # Check if we need compact format (no spaces) to match format() behavior
                if self.json_separators == (",", ":"):
                    # Use tojson with compact separators to match format() behavior
                    return "{{ tools | tojson(separators=(',', ':')) }}"
                else:
                    # Use tojson as-is (spaced format)
                    return "{{ tools | tojson }}"
            else:
                return f"{{{{ tools | tojson(indent={self.indent}) }}}}"

        # Individual objects: use loop if indent is needed, otherwise use map
        if self.indent is not None:
            # Use loop to apply indentation to each individual tool
            # For separators containing newlines, we need to avoid whitespace control to preserve them
            # For other separators, we can use whitespace control for cleaner output

            if "\n" in self.tool_separator:
                # The separator contains newlines - use Jinja's string replacement to convert \n to actual newlines
                # We'll create a Jinja variable with the proper newlines
                separator_var = (
                    '{% set tool_separator = "'
                    + self.tool_separator.replace("\n", "\\n")
                    + '" | replace("\\\\n", "\n") %}'
                )
                return (
                    separator_var
                    + f"{{% for tool in tools %}}{{{{ tool | tojson(indent={self.indent}) }}}}{{% if not loop.last %}}{{{{ tool_separator }}}}{{% endif %}}{{% endfor %}}"
                )
            else:
                # The separator doesn't contain newlines - safe to use whitespace control and escaping
                separator_escaped = self._escape_separator(self.tool_separator)
                return f"{{%- for tool in tools -%}}{{{{ tool | tojson(indent={self.indent}) }}}}{{%- if not loop.last -%}}{separator_escaped}{{%- endif -%}}{{%- endfor -%}}"
        else:
            # No indentation needed, use the simpler map approach
            separator_escaped = self._escape_separator(self.tool_separator)
            return "{{ tools | map('tojson') | join('" + separator_escaped + "') }}"


    def _jinja_explicit(self) -> str:
        """``jinja()`` for a formatter given ``sort_keys``: every ``json.dumps``
        option is passed to HF's ``tojson`` filter, which accepts them all."""
        options = f"indent={self.indent!r}, separators={self.json_separators!r}, sort_keys={self.sort_keys!r}, ensure_ascii={self.ensure_ascii!r}"
        if self.format_as_list:
            return f"{{{{ tools | tojson({options}) }}}}"
        separator = self._escape_separator(self.tool_separator).replace("\n", "\\n")
        return (
            f"{{%- for tool in tools -%}}{{{{ tool | tojson({options}) }}}}"
            f"{{%- if not loop.last -%}}{{{{ '{separator}' }}}}{{%- endif -%}}{{%- endfor -%}}"
        )


JsonFormatter.separators = renamed_property("JsonFormatter", "separators", "json_separators")
JsonFormatter.joiner = renamed_property("JsonFormatter", "joiner", "tool_separator")

class JsonMinifiedFormatter(JsonFormatter):
    """Single-line JSON objects without extra whitespace (legacy alias)."""

    def __init__(
        self,
        tool_separator: str = _UNSET,
        *,
        content_processor: Callable[[Dict], Any] | None = None,
        joiner=_UNSET,
    ):
        super().__init__(
            indent=None,
            json_separators=(",", ":"),
            tool_separator=renamed(type(self).__name__, "joiner", "tool_separator", joiner, tool_separator, "\n"),
            content_processor=content_processor,
        )


class JsonIndentedFormatter(JsonFormatter):
    """
    Pretty printed JSON with configurable indent (default 4).
    Frequently required by models like Mistral-v0.3.
    (legacy alias)
    """

    def __init__(
        self, indent: int = 4, *, tool_separator: str = _UNSET, format_as_list: bool = False,
        joiner=_UNSET,
    ):
        super().__init__(
            indent=indent,
            json_separators=None,
            tool_separator=renamed(type(self).__name__, "joiner", "tool_separator", joiner, tool_separator, "\n\n"),
            format_as_list=format_as_list,
        )


class JsonCompactFormatter(JsonFormatter):
    """Single-line JSON objects without extra whitespace."""

    def __init__(
        self,
        *,
        format_as_list: bool = True,
        content_processor: Callable[[Dict], Any] | None = None,
        ensure_ascii: bool = True,
        sort_keys: Optional[bool] = None,
    ):
        super().__init__(
            indent=None,
            json_separators=(",", ":"),
            format_as_list=format_as_list,
            content_processor=content_processor,
            ensure_ascii=ensure_ascii,
            sort_keys=sort_keys,
        )


class JsonQwenFormatter(JsonFormatter):
    """
    JSON formatter for Qwen models.
    """

    def __init__(self, ensure_ascii: bool = True):
        super().__init__(
            indent=None,
            json_separators=None,
            format_as_list=False,
            content_processor=None,
            ensure_ascii=ensure_ascii,
        )

    # No special behaviour – inherits .jinja from JsonFormatter


class JsonFormatterNoBreakLine(JsonFormatter):
    """
    JSON formatter for Qwen models.
    """

    def __init__(self):
        super().__init__(
            indent=None,
            json_separators=None,
            format_as_list=False,
            content_processor=None,
            tool_separator="",
        )


class FunctionJsonFormatter(ToolFormatter):
    """Each tool's ``function`` object (the tool itself when it has none) as
    ``json.dumps``, each followed by ``tool_suffix`` (GLM-5.3).

    Args:
        drop_keys: Keys of the function object that are not written.
        skip_deferred: Leave out tools whose function object has a true
            ``defer_loading`` (loaded later by tool search).
        ensure_ascii: Passed to ``json.dumps``.
        tool_suffix: Text after each tool's JSON.
        require_function: A tool without a ``function`` object raises
            ``ConversationError`` instead of being written as it is
            (MiniMax-M2's template fails on one).
    """

    def __init__(
        self,
        drop_keys: Tuple[str, ...] = ("strict", "defer_loading"),
        skip_deferred: bool = True,
        ensure_ascii: bool = False,
        tool_suffix: str = "\n",
        require_function: bool = False,
    ):
        self.drop_keys = tuple(drop_keys)
        self.skip_deferred = skip_deferred
        self.ensure_ascii = ensure_ascii
        self.tool_suffix = tool_suffix
        self.require_function = require_function

    def format(self, tools: List[Dict]) -> str:
        out = []
        for tool in tools:
            if self.require_function and not (isinstance(tool, dict) and isinstance(tool.get("function"), dict)):
                raise ConversationError(f"A tool must have a 'function' object, got {tool!r}.")
            function = tool["function"] if isinstance(tool, dict) and "function" in tool else tool
            if not isinstance(function, dict):
                raise ValueError(f"FunctionJsonFormatter: a tool must be a dict, got {function!r}.")
            if self.skip_deferred and function.get("defer_loading"):
                continue
            kept = {key: value for key, value in function.items() if key not in self.drop_keys}
            out.append(json.dumps(kept, ensure_ascii=self.ensure_ascii) + self.tool_suffix)
        return "".join(out)

    def jinja(self) -> str:
        raise NotImplementedError("FunctionJsonFormatter has no Jinja form yet.")


try:
    import yaml as _yaml  # optional dependency

    class YamlFormatter(ToolFormatter):  # type: ignore
        def format(self, tools: List[Dict]) -> str:  # noqa: D401
            return _yaml.safe_dump(tools, sort_keys=False)
except ModuleNotFoundError:  # pragma: no cover
    YamlFormatter = None  # type: ignore


@dataclasses.dataclass
class ToolPolicy:
    """
    Encapsulates every configuration decision about how *tools*
    appear in the prompt for a given template.

    ``message_tools``: whether a message may carry its own ``tools`` field, as the
    official format reads it. Tools passed for the whole conversation (the
    ``tools`` argument) are always accepted.

    * ``None``: no message may carry tools; a message that does is refused.
    * ``"first"``: a system message at the start of the conversation may; its
      tools stand in for the conversation's when none are passed (K2-Horizon).
    * ``"in_place"``: system messages, and extra roles whose template has
      ``{tools}``, may; their tools are written inside that message, wherever
      it is (DeepSeek-V4).
    * ``"instead"``: system messages, wherever they are, may; such a message is
      written as ``message_tools_template`` filled with its tools, and its
      content and name are not written (Kimi K3's "New Tools Available").
      These tools are not the conversation's.

    ``message_tools_template``: the text for a message's tools with
    ``message_tools="instead"``; contains ``{tools}``, the formatted list.

    ``text_from``: the name of a declared string argument whose value, when the
    caller passes one, is written instead of the formatted list of the
    conversation's tools (Kimi's ``tools_ts_str``). Without tools nothing is
    written, whatever the argument says.
    """

    placement: "ToolPlacement" = ToolPlacement.SYSTEM
    content_processor: Callable[[Dict], Any] = None
    tool_call_content_processor: Callable[[Dict], Any] = None
    formatter: ToolFormatter = dataclasses.field(
        default_factory=lambda: JsonQwenFormatter()
    )
    message_tools: Optional[str] = None
    text_from: Optional[str] = None
    message_tools_template: Optional[str] = None

    def __post_init__(self):
        if self.message_tools not in (None, "first", "in_place", "instead"):
            raise ValueError("ToolPolicy.message_tools must be None, 'first', 'in_place' or 'instead'.")
        if (self.message_tools == "instead") != (self.message_tools_template is not None):
            raise ValueError("ToolPolicy.message_tools_template is needed with message_tools='instead', and only then.")
        if self.message_tools_template is not None and "{tools}" not in self.message_tools_template:
            raise ValueError("ToolPolicy.message_tools_template must contain {tools}.")

    def format_tools(self, tools: List[Dict], formatter: ToolFormatter = None) -> str:
        """
        Convert `tools` into ready-to-inject text according to the chosen formatter.

        ``formatter`` overrides ``self.formatter``; the renderer passes it when
        the policy's formatter is a ``By`` that it has resolved for the current
        template arguments.
        """
        if self.content_processor is not None:
            processed_tools = [self.content_processor(t) for t in tools]
        else:
            processed_tools = tools
        return (formatter or self.formatter).format(processed_tools)


def message_tools_roles(extra_roles) -> Tuple[str, ...]:
    """Roles whose messages may carry ``tools`` with ``message_tools="in_place"``:
    system, and extra roles whose template has ``{tools}``."""
    return ("system",) + tuple(role for role, text in (extra_roles or {}).items() if "{tools}" in text)


def message_tools_refusal(template_name: str, mode: Optional[str], roles, index, role) -> str:
    """The error for a message carrying ``tools`` where ``message_tools`` does not
    allow it. ``roles``: the roles allowed with ``"in_place"``."""
    where = {
        None: "only from the tools argument",
        "first": "from the tools argument, or from a system message at the start of the conversation",
        "in_place": f"from the tools argument, or from messages of role {', '.join(roles)}",
        "instead": "from the tools argument, or from system messages",
    }[mode]
    return (
        f"Template '{template_name}' reads tools {where}, but message {index} "
        f"(role {role}) carries tools: pass them as tools=... instead."
    )


class KimiK2ToolCallContentProcessor(ToolContentProcessor):
    """
    Strategy that processes the content of a tool for Kimi-K2.
    """

    def __call__(self, tool: Dict) -> Dict:
        assert isinstance(tool, dict), "Tool call must be a dictionary"
        arguments = ""
        id = ""

        if "id" in tool:
            id = tool["id"]

        if "type" in tool and tool["type"] == "function":
            tool_call = tool["function"]
        else:
            tool_call = tool

        if "arguments" in tool_call:
            arguments = json.dumps(tool_call["arguments"])

        return f"{id}<|tool_call_argument_begin|>{arguments}"

    def jinja(self) -> str:
        """Return a Jinja template that processes a tool call for Kimi-K2 format.

        The template extracts the id, function/arguments, and formats them as:
        {id}<|tool_call_argument_begin|>{arguments_json}
        """
        return (
            "{% set tool_id = tool['id'] if 'id' in tool else '' %}"
            "{% set tool_call = tool['function'] if 'type' in tool and tool['type'] == 'function' else tool %}"
            "{% set arguments = tool_call['arguments'] | tojson if 'arguments' in tool_call else '' %}"
            "{{ tool_id }}<|tool_call_argument_begin|>{{ arguments }}"
        )


# The DSML token used by DeepSeek-V4 to delimit structured markup. The bars are
# the full-width form ``U+FF5C`` (｜), matching the model's special tokens.
DEEPSEEK_V4_DSML_TOKEN = "｜DSML｜"


class DeepSeekV4ToolCallContentProcessor(ToolContentProcessor):
    """Serialize a single tool call into DeepSeek-V4's DSML ``invoke`` block.

    DeepSeek-V4 does not encode tool-call arguments as one JSON blob. Instead
    each argument becomes its own ``<｜DSML｜parameter>`` element, and the
    serialization depends on the *value type*:

    - ``string`` values are emitted verbatim with ``string="true"``.
    - everything else (numbers, booleans, arrays, objects) is JSON-encoded with
      ``string="false"``.

    The produced text is a complete ``invoke`` block::

        <｜DSML｜invoke name="get_weather">
        <｜DSML｜parameter name="location" string="true">Beijing</｜DSML｜parameter>
        <｜DSML｜parameter name="unit" string="false">["c","f"]</｜DSML｜parameter>
        </｜DSML｜invoke>

    It mirrors ``encode_arguments_to_dsml`` from the model's reference
    ``encoding_dsv4.py``. Parallel calls are joined and wrapped by the
    template's ``tool_calls_template`` / ``single_tool_call_template``.
    """

    DSML = DEEPSEEK_V4_DSML_TOKEN

    def __call__(self, tool: Dict) -> str:
        assert isinstance(tool, dict), "Tool call must be a dictionary"

        if "type" in tool and tool["type"] == "function":
            tool_call = tool["function"]
        else:
            tool_call = tool

        name = tool_call["name"]
        raw_args = tool_call.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                arguments = json.loads(raw_args)
            except Exception:
                # Match the reference: un-parseable args become a single
                # ``arguments`` string parameter rather than crashing.
                arguments = {"arguments": raw_args}
        else:
            arguments = raw_args

        param_lines = []
        for key, value in arguments.items():
            is_str = isinstance(value, str)
            rendered = value if is_str else json.dumps(value, ensure_ascii=False)
            param_lines.append(
                f'<{self.DSML}parameter name="{key}" string="{"true" if is_str else "false"}">'
                f"{rendered}</{self.DSML}parameter>"
            )

        params = "\n".join(param_lines)
        return f'<{self.DSML}invoke name="{name}">\n{params}\n</{self.DSML}invoke>'

    def jinja(self) -> str:
        """Best-effort Jinja mirror of :meth:`__call__`.

        DeepSeek-V4 ships a Python encoder (``encoding_dsv4.py``), not a Jinja
        ``chat_template``, so there is no upstream template to match byte-for-
        byte. This snippet reproduces the DSML ``invoke`` block when ``arguments``
        is already a mapping; the Python render path is authoritative.
        """
        dsml = self.DSML
        return (
            "{%- set tc = tool['function'] if 'type' in tool and tool['type'] == 'function' else tool -%}"
            f'<{dsml}invoke name="{{{{ tc["name"] }}}}">\n'
            "{%- for k, v in tc['arguments'].items() %}\n"
            f'<{dsml}parameter name="{{{{ k }}}}" string="{{{{ \'true\' if v is string else \'false\' }}}}">'
            f"{{{{ v if v is string else (v | tojson) }}}}</{dsml}parameter>"
            "{%- endfor %}\n"
            f"</{dsml}invoke>"
        )
