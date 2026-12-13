"""Tools written as a TypeScript-style declaration (Kimi K2.5 and later).

The encoder is a port of ``tool_declaration_ts.py`` from moonshotai/Kimi-K2.5,
Kimi-K2.6 and Kimi-K2.7-Code (identical in all three), used there by the
tokenizer's ``apply_chat_template`` to build ``tools_ts_str``. Its licence, from
moonshotai/Kimi-K2.6 (``LICENSE``):

    Modified MIT License

    Copyright (c) 2026 Moonshot AI

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the “Software”), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

    Our only modification part is that, if the Software (or any derivative works
    thereof) is used for any of your commercial products or services that have
    more than 100 million monthly active users, or more than 20 million US dollars
    (or equivalent in other currencies) in monthly revenue, you shall prominently
    display "Kimi K2.6" on the user interface of such product or service.

Changes from the original: the code is restructured into one module with the
same output, and a schema it cannot encode raises ``ConversationError`` where
the tokenizer prints a message and falls back to JSON.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from ..errors import ConversationError
from .tool_policy import JsonCompactFormatter, ToolFormatter

logger = logging.getLogger(__name__)

_INDENT = "  "
_FIELD_DELIMITER = ",\n"


def deep_sort_dict(obj: Any) -> Any:
    """What the Kimi tokenizers do to the tools before anything else."""
    if isinstance(obj, dict):
        return {k: deep_sort_dict(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [deep_sort_dict(item) for item in obj]
    return obj


class _Registry:
    """``$defs`` definitions, for ``$ref`` resolution."""

    def __init__(self):
        self.definitions: Dict[str, Any] = {}
        self.has_self_ref = False

    def register(self, defs):
        for name, schema in (defs or {}).items():
            self.definitions[name] = schema

    def resolve(self, ref: str) -> Dict[str, Any]:
        if ref == "#":
            self.has_self_ref = True
            return {"$self_ref": True}
        if ref.startswith("#/$defs/"):
            name = ref.split("/")[-1]
            if name not in self.definitions:
                raise ValueError(f"Reference not found: {ref}")
            return self.definitions[name]
        raise ValueError(f"Unsupported reference format: {ref}")


def _description(description: str, indent: str = "") -> str:
    return "\n".join(f"{indent}// {line}" if line else "" for line in description.split("\n"))


class _Type:
    def __init__(self, schema: Dict[str, Any], constraint_keys=()):
        self.description = schema.get("description", "")
        self.constraints = {k: v for k, v in schema.items() if k in constraint_keys}

    def docstring(self, indent: str) -> str:
        lines = []
        if self.description:
            lines.append(_description(self.description, indent))
        if self.constraints:
            text = ", ".join(f"{k}: {v}" for k, v in sorted(self.constraints.items(), key=lambda kv: kv[0]))
            lines.append(f"{indent}// {text}")
        return "".join(line + "\n" for line in lines)

    def ts(self, indent: str = "") -> str:
        raise NotImplementedError


class _Scalar(_Type):
    def __init__(self, type: str, schema: Optional[Dict[str, Any]] = None):
        self.type = type
        keys = {"string": ("maxLength", "minLength", "pattern"), "number": ("maximum", "minimum"),
                "integer": ("maximum", "minimum")}.get(type, ())
        super().__init__(schema or {}, keys)

    def ts(self, indent: str = "") -> str:
        return "number" if self.type == "integer" else self.type


class _Parameter:
    def __init__(self, type: _Type, name: str, optional: bool, default: Any):
        self.type, self.name, self.optional, self.default = type, name, optional, default

    def ts(self, indent: str = "") -> str:
        comments = self.type.docstring(indent)
        if self.default is not None:
            default = (json.dumps(self.default, ensure_ascii=False)
                       if not isinstance(self.default, (int, float, bool)) else repr(self.default))
            comments += f"{indent}// Default: {default}\n"
        return comments + f"{indent}{self.name}{'?' if self.optional else ''}: {self.type.ts(indent=indent)}"


class _Object(_Type):
    def __init__(self, schema: Dict[str, Any], registry: Optional[_Registry] = None):
        super().__init__(schema)
        self.properties: List[_Parameter] = []
        self.additional = None
        if not schema:
            return
        if "$defs" in schema and registry:
            registry.register(schema["$defs"])
        self.additional = schema.get("additionalProperties")
        if isinstance(self.additional, dict):
            self.additional = _parse(self.additional, registry)
        if "properties" not in schema:
            return
        optional = set(schema["properties"].keys()) - set(schema.get("required", []))
        self.properties = [
            _Parameter(_parse(prop, registry), name, name in optional,
                       prop.get("default") if isinstance(prop, dict) else None)
            for name, prop in schema["properties"].items()
        ]

    def ts(self, indent: str = "") -> str:
        # Required parameters first, each group by name
        ordered = sorted((p for p in self.properties if not p.optional), key=lambda p: p.name)
        ordered += sorted((p for p in self.properties if p.optional), key=lambda p: p.name)
        fields = [p.ts(indent=indent + _INDENT) for p in ordered]
        if self.additional is not None:
            if self.additional is True:
                value = "any"
            elif self.additional is False:
                value = "never"
            elif isinstance(self.additional, _Type):
                value = self.additional.ts(indent=indent + _INDENT)
            else:
                raise ValueError(f"Unknown additionalProperties: {self.additional}")
            fields.append(f"{indent + _INDENT}[k: string]: {value}")
        if not fields:
            return "{}"
        return "{\n" + _FIELD_DELIMITER.join(fields) + "\n" + indent + "}"


class _Array(_Type):
    def __init__(self, schema: Dict[str, Any], registry: Optional[_Registry] = None):
        super().__init__(schema, ("minItems", "maxItems"))
        self.item = _parse(schema["items"], registry) if schema.get("items") else _Scalar("any")

    def ts(self, indent: str = "") -> str:
        docstring = self.item.docstring(indent + _INDENT)
        if docstring:
            return ("Array<\n" + docstring + indent + _INDENT + self.item.ts(indent=indent + _INDENT)
                    + "\n" + indent + ">")
        return f"Array<{self.item.ts(indent=indent)}>"


class _Enum(_Type):
    def __init__(self, schema: Dict[str, Any]):
        super().__init__(schema)
        self.enum = schema["enum"]
        if "type" not in schema:
            return
        typ = schema["type"]
        if isinstance(typ, list):
            if len(typ) == 1:
                typ = typ[0]
            elif len(typ) == 2 and "null" in typ:
                typ = typ[0] if typ[0] != "null" else typ[1]
            else:
                raise ValueError(f"Enum type {typ} is not supported")
        checks = {"string": (str, "a string"), "number": ((int, float), "a number"),
                  "integer": (int, "an integer"), "boolean": (bool, "a boolean")}
        for value in self.enum:
            if value is not None and typ in checks and not isinstance(value, checks[typ][0]):
                raise ValueError(f"Enum value {value} is not {checks[typ][1]}")

    def ts(self, indent: str = "") -> str:
        return " | ".join(f'"{e}"' if isinstance(e, str) else str(e) for e in self.enum)


class _AnyOf(_Type):
    def __init__(self, schema: Dict[str, Any], registry: Optional[_Registry] = None):
        super().__init__(schema)
        self.types = [_parse(t, registry) for t in schema["anyOf"]]

    def ts(self, indent: str = "") -> str:
        return " | ".join(t.ts(indent=indent) for t in self.types)


class _Union(_Type):
    NAMES = {"string": "string", "number": "number", "integer": "number", "boolean": "boolean",
             "null": "null", "object": "{}", "array": "Array<any>"}

    def __init__(self, schema: Dict[str, Any]):
        super().__init__(schema)
        self.types = [self.NAMES[t] for t in schema["type"]]

    def ts(self, indent: str = "") -> str:
        return " | ".join(self.types)


class _Ref(_Type):
    def __init__(self, schema: Dict[str, Any], registry: _Registry):
        super().__init__(schema)
        ref = schema["$ref"]
        self.name = "parameters" if registry.resolve(ref).get("$self_ref", False) else ref.split("/")[-1]

    def ts(self, indent: str = "") -> str:
        return self.name


def _parse(schema, registry: Optional[_Registry] = None) -> _Type:
    if isinstance(schema, bool):
        if schema:
            return _Scalar("any")
        logger.warning(f"Warning: Boolean value {schema} is not supported, use null instead.")
        return _Scalar("null")
    if "$ref" in schema and registry:
        return _Ref(schema, registry)
    if "anyOf" in schema:
        return _AnyOf(schema, registry)
    if "enum" in schema:
        return _Enum(schema)
    if "type" in schema:
        typ = schema["type"]
        if isinstance(typ, list):
            return _Union(schema)
        if typ == "object":
            return _Object(schema, registry)
        if typ == "array":
            return _Array(schema, registry)
        return _Scalar(typ, schema)
    if schema == {}:
        return _Scalar("any")
    raise ValueError(f"Invalid JSON Schema object: {schema}")


def _function(function: Dict[str, Any]) -> str:
    registry = _Registry()
    parsed = _Object(function.get("parameters") or {}, registry)
    interfaces = []
    root = None
    if registry.has_self_ref:
        root = "parameters"
        fields = _FIELD_DELIMITER.join(p.ts(indent=_INDENT) for p in parsed.properties)
        fields = f"\n{fields}\n" if fields else ""
        interfaces.append(f"interface {root} {{{fields}}}")
    for name, schema in dict(registry.definitions).items():
        body = _parse(schema, registry).ts()
        description = _description(schema["description"]) + "\n" if schema.get("description", "") else ""
        interfaces.append(f"{description}interface {name} {body}")
    name = function.get("name", "function")
    signature = root if root else parsed.ts()
    description = function.get("description")
    return "\n".join(filter(bool, [
        "\n".join(interfaces),
        (description and _description(description)) or "",
        f"type {name} = (_: {signature}) => any;",
    ]))


def encode_tools_to_typescript_style(tools: List[Dict[str, Any]]) -> str:
    """The tools' TypeScript-style declaration; empty when none is a function."""
    functions = [
        _function(tool.get("function", {}))
        for tool in tools or []
        if tool.get("type") == "function" and tool.get("function", {})
    ]
    if not functions:
        return ""
    return "# Tools\n\n## functions\nnamespace functions {\n" + "\n".join(functions) + "\n}\n"


class TypeScriptFormatter(ToolFormatter):
    """Tools as Kimi's TypeScript-style declaration, as its tokenizer writes them:
    keys sorted first, then encoded; when that gives nothing (no function tools)
    the sorted compact JSON list is written instead, as the official template does.

    A generated chat template cannot run the encoder: it writes the JSON list,
    as the official template does when the tokenizer passes no ``tools_ts_str``.
    Pair it with ``ToolPolicy(text_from="tools_ts_str")`` so the exported
    template takes the text from the tokenizer.
    """

    def __init__(self):
        self.fallback = JsonCompactFormatter(sort_keys=True, ensure_ascii=False)

    def format(self, tools: List[Dict]) -> str:
        tools = deep_sort_dict(tools)
        try:
            text = encode_tools_to_typescript_style(tools)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ConversationError(
                f"These tools cannot be written in TypeScript style ({type(error).__name__}: {error}). "
                f"The official tokenizer would fall back to JSON; fix the tool schemas instead."
            ) from error
        return text or self.fallback.format(tools)

    def jinja(self) -> str:
        return self.fallback.jinja()
