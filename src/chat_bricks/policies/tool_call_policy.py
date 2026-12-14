"""Tool-call and tool-result policies: how calls and their results are written.

A tool call is written from three nested strings, each named after the
placeholder it fills:

* ``tool_calls`` – the wrapper around all calls of a turn; fills ``{tool_calls}``
  in ``assistant_template`` and contains ``{tool_call}``.
* ``tool_call``  – one call; usually contains ``{name}`` and ``{arguments}``,
  and may use ``{id}`` / ``{index}`` (Kimi writes only the id, which carries
  the name). A call without a name is refused either way.
* ``arguments``  – how the arguments dictionary becomes text: a
  :class:`JsonObject` or one piece of text per argument (:class:`PerArgument`).

A policy may also carry ``instructions``: the text that tells the model how to
write a call in this format. It fills ``{call_instructions}`` in the tools or
system template, so the format and its description are defined in one place.

Tool results follow the same shape: ``tool_results`` wraps the turn and contains
``{tool_result}``; ``tool_result`` wraps one result and contains ``{content}``.

All strings follow ``str.format`` conventions (``{{`` and ``}}`` are literal
braces), but only the placeholders listed above are substituted, in one pass, so
values that themselves contain braces are safe.
"""

import dataclasses
import json
import re
from typing import Any, Callable, Dict, List, Optional, Union

from ..errors import ConversationError


def fill(template: str, **values) -> str:
    """Substitute ``{name}`` placeholders in one pass; ``{{``/``}}`` are braces.

    Unlike ``str.format`` the substituted values are never re-scanned, and
    unknown ``{...}`` text is left alone.
    """
    if not values:
        return template.replace("{{", "{").replace("}}", "}")
    names = "|".join(re.escape(name) for name in values)
    pattern = re.compile(r"\{\{|\}\}|\{(" + names + r")\}")

    def substitute(match):
        if match.group(0) == "{{":
            return "{"
        if match.group(0) == "}}":
            return "}"
        return str(values[match.group(1)])

    return pattern.sub(substitute, template)


@dataclasses.dataclass
class Json:
    """How a value is JSON-encoded inside a tool call."""

    ensure_ascii: bool = False
    separators: Optional[tuple] = None
    sort_keys: bool = False

    def dumps(self, value) -> str:
        return json.dumps(
            value,
            ensure_ascii=self.ensure_ascii,
            separators=self.separators,
            sort_keys=self.sort_keys,
        )


class JsonType:
    """``PerArgument.type_from`` giving the JSON type of the value itself:
    ``boolean``, ``null``, ``number``, ``string``, ``object`` or ``array``
    (Kimi K3). The tool's declared types are not read."""

    def __call__(self, tools, tool_name: str, key: str, value) -> str:
        if isinstance(value, bool):
            return "boolean"
        if value is None:
            return "null"
        if isinstance(value, (int, float)):
            return "number"
        if isinstance(value, str):
            return "string"
        if isinstance(value, dict):
            return "object"
        if isinstance(value, (list, tuple)):
            return "array"
        raise ConversationError(
            f"Argument '{key}' of tool call '{tool_name}' is a {type(value).__name__}, not a JSON value."
        )

    def jinja(self, tools: str, tool_name: str, key: str, value: str) -> str:
        """A Jinja expression for ``__call__`` with the given expressions."""
        v = value
        return (
            f"('boolean' if {v} is boolean else 'null' if {v} is none else 'number' if {v} is number"
            f" else 'string' if {v} is string else 'object' if {v} is mapping else 'array')"
        )


@dataclasses.dataclass
class JsonObject:
    """Arguments written as one JSON object: ``{"city": "Paris", "days": 3}``.

    Args:
        json: Encoding of an arguments dictionary.
        raw_strings: Arguments that arrive as a string are written exactly as
            given (what most chat templates do). When False a JSON string is
            parsed and re-encoded with ``json``. A string that is not valid JSON
            is always written as is.
    """

    json: Json = dataclasses.field(default_factory=Json)
    raw_strings: bool = True

    def format(self, arguments, name: str = "", tools=None, raw: str = None, mark=None, attribute=None) -> str:
        """``mark`` wraps message data (``Template.segments``). ``attribute`` is
        not used: the arguments are not written inside an attribute."""
        mark = mark or (lambda text: text)
        if raw is not None and self.raw_strings:
            return mark(raw)
        if isinstance(arguments, str):
            return mark(arguments)
        return mark(self.json.dumps(arguments))


@dataclasses.dataclass
class PerArgument:
    """Arguments written as one piece of text per argument, joined together.

    Args:
        argument: The text for one argument. Placeholders: ``{key}`` (the
            argument name), ``{value}``, ``{is_string}`` (``true``/``false``) and
            ``{type}`` (needs ``type_from``).
        separator: Text between arguments.
        strings: ``"verbatim"`` writes string values as they are; ``"json"``
            JSON-quotes them like every other value.
        json: Encoding of non-string values.
        scalars: How numbers, booleans and null are written. ``"json"``:
            ``true`` / ``null``. ``"python"``: Python's ``str()`` (``True`` /
            ``None``), as Jinja's ``|string`` filter writes them (Qwen3.5).
            Objects and lists are always JSON.
        type_from: ``(tools, tool_name, key, value) -> str`` giving ``{type}``,
            for formats that write each argument's declared type.
        unparsed_string: Arguments given as a string that is not a JSON object
            (e.g. ``""``, ``"Paris"`` or ``"[1, 2]"``) have no keys. ``"reject"``
            raises ``ConversationError``. ``"as_argument"`` writes the string as
            one argument named ``arguments``, as DeepSeek-V4's encoders do.
            ``"block"`` writes the string once into ``block`` instead of the
            arguments, and ``""`` as no arguments, as Kimi K3 does; the string
            is not decoded a second time.
        block: The text for an unparsed string with ``unparsed_string="block"``;
            contains ``{value}``.
        raw_values: How values are written when the arguments arrive as a JSON
            object string. ``"reencode"`` encodes them again with ``json``.
            ``"keep"`` writes each value with its text in the string (``[1,2]``
            stays ``[1,2]``), as Kimi K3 does: the string must be exactly what
            ``json.dumps`` writes with compact or default separators, with or
            without ``ensure_ascii``; any other string (``1e2``, duplicate keys,
            other spacing) raises ``ConversationError``. Arguments given as an
            object always use ``json``.

    Arguments given as a JSON object string are parsed first, also when encoded
    twice. Arguments that are not an object nor a string (a list, a number)
    cannot be written one per key and raise ``ConversationError``.
    """

    argument: str
    separator: str = ""
    strings: str = "verbatim"
    json: Json = dataclasses.field(default_factory=Json)
    type_from: Optional[Callable[[Any, str, str, Any], str]] = None
    scalars: str = "json"
    unparsed_string: str = "reject"
    raw_values: str = "reencode"
    block: str = ""

    def __post_init__(self):
        if self.strings not in ("verbatim", "json"):
            raise ValueError("PerArgument.strings must be 'verbatim' or 'json'.")
        if self.scalars not in ("json", "python"):
            raise ValueError("PerArgument.scalars must be 'json' or 'python'.")
        if self.unparsed_string not in ("reject", "as_argument", "block"):
            raise ValueError("PerArgument.unparsed_string must be 'reject', 'as_argument' or 'block'.")
        if (self.unparsed_string == "block") != ("{value}" in self.block):
            raise ValueError("PerArgument.block must contain {value}, and is used only with unparsed_string='block'.")
        if self.raw_values not in ("reencode", "keep"):
            raise ValueError("PerArgument.raw_values must be 'reencode' or 'keep'.")
        if self.raw_values == "keep" and self.scalars == "python":
            raise ValueError("PerArgument.raw_values='keep' writes JSON text; it needs scalars='json'.")
        if "{type}" in self.argument and self.type_from is None:
            raise ValueError("PerArgument uses {type} but no type_from is given.")

    def _unparsed(self, arguments: str, name: str):
        """Arguments still a string here: a JSON object encoded twice, or not a
        JSON object at all. Returns the arguments and the JSON object string
        they were read from (None when there is none)."""
        value, source = arguments, None
        for _ in range(2):
            if not isinstance(value, str):
                break
            try:
                value, source = json.loads(value), value
            except ValueError:
                break
        if isinstance(value, dict):
            return value, source
        if self.unparsed_string == "as_argument":
            return {"arguments": arguments}, None
        raise ConversationError(
            f"Arguments of tool call '{name}' must be an object or a JSON object "
            f"string to be written one per argument, got {arguments!r}."
        )

    @staticmethod
    def _raw_encoding(source: str, arguments: Dict, name: str) -> "Json":
        """The ``json.dumps`` settings that write ``arguments`` back as exactly
        ``source``; each value's text is then its text in ``source``."""
        for ensure_ascii in (False, True):
            for separators in ((", ", ": "), (",", ":")):
                encoding = Json(ensure_ascii=ensure_ascii, separators=separators)
                if encoding.dumps(arguments) == source:
                    return encoding
        raise ConversationError(
            f"Arguments of tool call '{name}' are written with each value's text from "
            f"the string, which must be exactly what json.dumps writes (compact or "
            f"default separators); got {source!r}. Give the arguments as an object, "
            f"or as such a string."
        )

    def format(self, arguments, name: str = "", tools=None, raw: str = None, mark=None, attribute=None) -> str:
        """``mark`` wraps message data (``Template.segments``): each key and
        value. ``attribute`` escapes each key."""
        mark = mark or (lambda text: text)
        escape = attribute or str
        source = raw if isinstance(arguments, dict) else None
        if isinstance(arguments, str) and self.unparsed_string == "block":
            return fill(self.block, value=mark(arguments)) if arguments else ""
        if isinstance(arguments, str):
            arguments, source = self._unparsed(arguments, name)
        if not isinstance(arguments, dict):
            raise ConversationError(
                f"Arguments of tool call '{name}' must be an object to be written one "
                f"per argument, got {type(arguments).__name__}."
            )
        encoding = self.json
        if self.raw_values == "keep" and source is not None:
            encoding = self._raw_encoding(source, arguments, name)
        pieces = []
        for key, value in arguments.items():
            is_string = isinstance(value, str)
            if is_string and self.strings == "verbatim":
                text = value
            elif (
                not is_string
                and self.scalars == "python"
                and not isinstance(value, (dict, list, tuple))
            ):
                text = str(value)
            else:
                text = encoding.dumps(value)
            values = dict(key=mark(escape(key)), value=mark(text), is_string="true" if is_string else "false")
            if self.type_from is not None:
                values["type"] = self.type_from(tools, name, key, value)
            pieces.append(fill(self.argument, **values))
        return self.separator.join(pieces)


@dataclasses.dataclass
class ToolCallPolicy:
    """How an assistant turn's tool calls are written. See the module docstring."""

    tool_call: str
    arguments: Union[JsonObject, PerArgument] = dataclasses.field(default_factory=JsonObject)
    tool_calls: str = "{tool_call}"
    separator: str = ""
    # Text between the turn's content and its tool calls, written only when the
    # content is not empty (e.g. Qwen puts a newline there).
    after_content: str = ""
    # How to write a call in this format, as told to the model. Fills
    # ``{call_instructions}`` in the tools / system template.
    instructions: str = ""
    # A call's arguments must arrive as an object: a JSON string raises
    # ``ConversationError`` instead of being parsed, and null arguments are not
    # read as "no arguments". Enforced unless rendered with ``strict=False``.
    require_object_arguments: bool = False
    # The ``{index}`` of a turn's first call (Kimi K3 counts from 1).
    index_start: int = 0

    def __post_init__(self):
        if "{tool_call}" not in self.tool_calls:
            raise ValueError("ToolCallPolicy.tool_calls must contain {tool_call}.")

    @staticmethod
    def _normalize(tool_call: Dict, require_object: bool = False):
        """(name, arguments, id, raw) from an OpenAI-style or flat tool call.
        Arguments given as a JSON string are parsed (an unparseable string is
        kept); ``raw`` is that original string, or None. With ``require_object``
        a string is refused and null stays null."""
        function = tool_call["function"] if "function" in tool_call else tool_call
        arguments = function.get("arguments", {})
        if require_object:
            if isinstance(arguments, str):
                raise ConversationError(
                    f"Arguments of tool call '{function.get('name')}' must be an object, "
                    f"not a JSON string. Parse them first, or render with strict=False."
                )
            return function["name"], arguments, tool_call.get("id", function.get("id", "")), None
        raw = arguments if isinstance(arguments, str) else None
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
                if isinstance(parsed, dict):
                    arguments = parsed
            except Exception:
                pass
        if arguments is None:
            arguments = {}
        call_id = tool_call.get("id", function.get("id", ""))
        return function["name"], arguments, call_id, raw

    def render(
        self,
        tool_calls: List[Dict],
        tools=None,
        has_content: bool = False,
        strict: bool = True,
        mark=None,
        attribute=None,
    ) -> str:
        """``mark`` wraps message data (``Template.segments``): the name, id and
        arguments of each call. ``attribute`` escapes the name and each
        ``PerArgument`` key (``GlobalPolicy.attribute_escape``)."""
        mark = mark or (lambda text: text)
        escape = attribute or str
        extra = {"attribute": attribute} if attribute is not None else {}
        rendered = []
        require_object = self.require_object_arguments and strict
        for index, tool_call in enumerate(tool_calls):
            name, arguments, call_id, raw = self._normalize(tool_call, require_object)
            rendered.append(
                fill(
                    self.tool_call,
                    name=mark(escape(name)),
                    arguments=self.arguments.format(
                        arguments, name=name, tools=tools, raw=raw, mark=mark, **extra
                    ),
                    id=mark(call_id or ""),
                    index=index + self.index_start,
                )
            )
        block = fill(self.tool_calls, tool_call=self.separator.join(rendered))
        return (self.after_content if has_content else "") + block


def _call_positions(tool_calls: List) -> Dict[str, tuple]:
    """``{str(id): (position, name)}`` of a turn's calls; the first of
    repeated ids counts, calls without an id are skipped."""
    positions: Dict[str, tuple] = {}
    for position, call in enumerate(tool_calls):
        if not isinstance(call, dict) or call.get("id") is None:
            continue
        function = call.get("function")
        name = function.get("name") if isinstance(function, dict) else call.get("name")
        positions.setdefault(str(call["id"]), (position, name))
    return positions


def _answered_by(result: Dict, name: Optional[str]) -> Dict:
    """A tool message named after the call it answers."""
    if name is None:
        return result
    result = dict(result, tool=name)
    if "name" in result:
        result["name"] = name
    return result


def _id_of(item) -> str:
    """GLM-5.3's id of a call or result: ``tool_call_id``, else ``id``, as
    text; empty when neither is set (or both are empty)."""
    for key in ("tool_call_id", "id"):
        value = item.get(key) if isinstance(item, dict) else None
        if value:
            return str(value)
    return ""


def _in_call_order_when_ids_unique(run: List[Dict], previous: Optional[Dict]) -> List[Dict]:
    """``order="call_when_ids_unique"``: ``run`` in the order of the calls of
    ``previous``, when the ids allow it (see ``ToolResultPolicy``)."""
    calls = previous.get("tool_calls") if isinstance(previous, dict) and previous.get("role") == "assistant" else None
    if not calls:
        return run
    call_ids = [_id_of(call) for call in calls]
    result_ids = [_id_of(result) for result in run]
    if (
        "" in call_ids
        or "" in result_ids
        or len(set(call_ids)) != len(call_ids)
        or len(set(result_ids)) != len(result_ids)
        or not set(result_ids) <= set(call_ids)
    ):
        return run
    position = {call_id: index for index, call_id in enumerate(call_ids)}
    return sorted(run, key=lambda result: position[_id_of(result)])


ORDERS = ("message", "call", "call_when_all_match", "call_when_ids_unique")


@dataclasses.dataclass
class ToolResultPolicy:
    """How tool results are written.

    Args:
        tool_result: One result; contains ``{content}``, and may use
            ``{tool_call_id}`` (the message's ``tool_call_id``; empty when it
            has none), ``{tool_name}`` (the message's ``tool``, else its
            ``name``, else the name of the call at the same position in the
            last assistant turn; a result with none of them raises
            ``ConversationError``) and ``{index}`` (the result's position among
            the tool messages since the last assistant message, from
            ``index_start``).
        index_start: The ``{index}`` of the first result after an assistant
            message (Kimi K3 counts from 1).
        tool_results: The whole tool turn; contains ``{tool_result}``.
        separator: Text between results merged into one turn.
        merge: Consecutive tool messages share one turn. When False every tool
            message is a turn of its own.
        merge_following_user: A user message right after the results joins the
            same turn, after ``separator``.
        content_separator: Text between the parts of one result whose content
            is a list of parts.
        require_content: A tool message must have content: null or an empty
            list raises ``ConversationError`` instead of being written as empty.
            Enforced unless rendered with ``strict=False``.
        order: ``"message"`` keeps the order of the tool messages; ``"call"``
            sorts merged results by the order of the calls they answer (matched
            by ``tool_call_id``; results without a known id keep their place
            at the front, as stable sorting leaves them).
            ``"call_when_all_match"`` (Kimi K3) sorts each run of consecutive
            tool messages, merged or not, by the order of the last assistant
            turn's calls only when every one of them answers a call (by
            ``tool_call_id``, else ``id``); each then takes its call's name as
            ``tool`` (and ``name``, when it has one). A run with any other
            result is left as it is.
            ``"call_when_ids_unique"`` (GLM-5.3) sorts a run of consecutive
            tool messages by the order of the calls of the assistant message
            right before it, only when every call and every result has an id
            (``tool_call_id``, else ``id``; empty values do not count), no id
            repeats on either side, and every result's id is a call's id.
            Otherwise the run is left as it is.
        require_call: A tool message must come after an assistant message with
            tool calls, with no assistant message without them in between
            (MiniMax-M2); otherwise ``ConversationError``.
        string_content_only: A tool message's content must be a string; a
            list of parts or None raises ``ConversationError`` (MiniMax-M2
            writes a list of parts differently, which is not supported yet).
    """

    tool_result: str = "{content}"
    tool_results: str = "{tool_result}"
    separator: str = ""
    merge: bool = True
    merge_following_user: bool = False
    content_separator: str = ""
    order: str = "message"
    require_content: bool = False
    index_start: int = 0
    require_call: bool = False
    string_content_only: bool = False

    def __post_init__(self):
        if "{content}" not in self.tool_result:
            raise ValueError("ToolResultPolicy.tool_result must contain {content}.")
        if "{tool_result}" not in self.tool_results:
            raise ValueError("ToolResultPolicy.tool_results must contain {tool_result}.")
        if self.order not in ORDERS:
            raise ValueError(f"ToolResultPolicy.order must be one of {ORDERS!r}.")
        if self.merge_following_user and not self.merge:
            raise ValueError("merge_following_user needs merge=True.")

    def check(self, messages: List[Dict], template_name: str = "") -> None:
        """Refuse tool messages the policy does not allow (``require_call``,
        ``string_content_only``)."""
        answered = False
        for index, message in enumerate(messages):
            if message.get("role") == "assistant":
                answered = bool(message.get("tool_calls"))
            if message.get("role") != "tool":
                continue
            if self.require_call and not answered:
                raise ConversationError(
                    f"Template '{template_name}': tool message {index} does not follow an "
                    f"assistant message with tool calls."
                )
            if self.string_content_only and not isinstance(message.get("content"), str):
                raise ConversationError(
                    f"Template '{template_name}' takes a tool message's content only as a "
                    f"string (message {index})."
                )

    def reorder(self, messages: List[Dict]) -> List[Dict]:
        """``order="call_when_all_match"`` / ``"call_when_ids_unique"``: the
        conversation with each run of consecutive tool messages in call order,
        when the order's condition holds. The given messages are not changed."""
        if self.order not in ("call_when_all_match", "call_when_ids_unique"):
            return messages
        output: List[Dict] = []
        calls: Dict[str, tuple] = {}
        i = 0
        while i < len(messages):
            message = messages[i]
            if message.get("role") == "assistant":
                calls = _call_positions(message.get("tool_calls") or [])
            if message.get("role") != "tool":
                output.append(message)
                i += 1
                continue
            j = i
            while j < len(messages) and messages[j].get("role") == "tool":
                j += 1
            run = messages[i:j]
            if self.order == "call_when_ids_unique":
                output.extend(_in_call_order_when_ids_unique(run, messages[i - 1] if i else None))
                i = j
                continue
            matched = []
            for result in run:
                call_id = result.get("tool_call_id", result.get("id"))
                matched.append(calls.get(str(call_id)) if call_id is not None else None)
            if all(match is not None for match in matched):
                order = sorted(range(len(run)), key=lambda k: matched[k][0])
                run = [_answered_by(run[k], matched[k][1]) for k in order]
            output.extend(run)
            i = j
        return output

    def sort(self, tool_messages: List[Dict], call_ids: List[str]) -> List[Dict]:
        if self.order != "call" or len(tool_messages) < 2 or not call_ids:
            return tool_messages
        position = {call_id: index for index, call_id in enumerate(call_ids) if call_id}
        return sorted(
            tool_messages, key=lambda m: position.get(m.get("tool_call_id", ""), 0)
        )

    def render(
        self,
        contents: List[str],
        following_user_text: Optional[str] = None,
        call_ids: Optional[List[str]] = None,
        names: Optional[List[str]] = None,
        indices: Optional[List[int]] = None,
    ) -> str:
        """``names`` fill ``{tool_name}`` and ``indices`` (counted from 0)
        fill ``{index}``."""
        call_ids = call_ids or [""] * len(contents)
        names = names or [""] * len(contents)
        indices = indices or [0] * len(contents)
        parts = [
            fill(
                self.tool_result,
                content=content,
                tool_call_id=call_id,
                tool_name=name,
                index=index + self.index_start,
            )
            for content, call_id, name, index in zip(contents, call_ids, names, indices)
        ]
        if following_user_text is not None:
            parts.append(following_user_text)
        return fill(self.tool_results, tool_result=self.separator.join(parts))
