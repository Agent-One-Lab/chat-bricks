"""Regenerate ``rejections.json``: which conversations the official K2-Horizon template accepts or rejects.

Usage::

    python generate_rejections.py            # uses the tokenizer of IFM/K2-Horizon-7B

Each case is a well-formed or malformed conversation, rendered with ``tokenizer.apply_chat_template`` (the call a
training pipeline makes, including the clean-up transformers applies to messages before the template sees them).
The template either renders it (the output is kept) or rejects it by raising; what it raises is recorded. A data
pipeline skips rejected records, so the ``k2-horizon`` builtin should accept and reject the same ones (see
``test_k2_horizon_rejections.py``).
"""

import copy
import json
from pathlib import Path

import jinja2
from transformers import AutoTokenizer

MODEL = "IFM/K2-Horizon-7B"


def tool(parameters="default", **fn):
    function = {"name": "get_weather", "description": "Weather for a city"}
    if parameters == "default":
        parameters = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    if parameters is not None:
        function["parameters"] = parameters
    function.update(fn)
    return {"type": "function", "function": function}


def call(arguments, name="get_weather"):
    function = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    return {"type": "function", "function": function}


U = {"role": "user", "content": "Weather in Paris?"}
A = {"role": "assistant", "think": "Look it up.", "content": "Sunny."}


def sys_tools(*tools):
    return {"role": "system", "content": "Be brief.", "tools": list(tools)}


def with_call(c):
    return [sys_tools(tool()), U, {"role": "assistant", "think": "t", "content": "", "tool_calls": [c]},
            {"role": "tool", "content": "sunny"}, A]


def with_tool_content(content):
    return [sys_tools(tool()), U, {"role": "assistant", "think": "t", "content": "", "tool_calls": [call({"city": "P"})]},
            {"role": "tool", "content": content}, A]


XML, JSON = {"tool_call_format": "xml"}, {"tool_call_format": "json"}

CASES = [
    # --- well-formed
    ("valid_plain", [U, A], {}),
    ("valid_tools_call_xml", with_call(call({"city": "Paris"})), XML),
    ("valid_tools_call_json", with_call(call({"city": "Paris"})), JSON),
    ("valid_think_fast_mid_system", [U, {"role": "assistant", "think_fast": "q", "content": "a"}, {"role": "system", "content": "s"}, U, A], {}),
    ("valid_assistant_text_parts", [U, {"role": "assistant", "think": "t", "content": [{"type": "text", "text": "Sunny."}]}], {}),
    ("valid_empty_think", [U, {"role": "assistant", "think": "", "content": "a"}], {}),
    ("valid_reasoning_content_only", [U, {"role": "assistant", "reasoning_content": "r", "content": "a"}], {}),
    ("valid_tools_list_empty", [{"role": "system", "content": "s", "tools": []}, U, A], {}),
    ("valid_assistant_content_null", [U, {"role": "assistant", "think": "t", "content": None}], {}),
    ("valid_assistant_no_content_key", [U, {"role": "assistant", "think": "t"}], {}),
    ("valid_starts_with_assistant", [A, U, A], {}),
    ("valid_two_system_messages", [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, U, A], {}),
    ("valid_tools_on_first_user_message", [dict(U, tools=[tool()]), A], {}),
    ("valid_call_unknown_tool_name", with_call(call({"x": 1}, name="other")), XML),
    # --- tool definitions
    ("tool_required_null", [sys_tools(tool({"type": "object", "properties": {"city": {"type": "string"}}, "required": None})), U, A], {}),
    ("tool_property_null", [sys_tools(tool({"type": "object", "properties": {"city": None}})), U, A], {}),
    ("tool_no_parameters", [sys_tools(tool(None)), U, A], {}),
    ("tool_parameters_json_string", [sys_tools(tool('{"type": "object"}')), U, A], {}),
    ("tool_arguments_instead_of_parameters", [sys_tools(tool(None, arguments={"type": "object"})), U, A], {}),
    ("tool_required_undefined_property", [sys_tools(tool({"type": "object", "properties": {}, "required": ["city"]})), U, A], {}),
    ("tool_required_not_a_list", [sys_tools(tool({"type": "object", "properties": {"city": {}}, "required": "city"})), U, A], {}),
    ("tool_no_name", [sys_tools({"type": "function", "function": {"description": "d", "parameters": {"type": "object", "properties": {}}}}), U, A], {}),
    # --- tool calls
    ("call_arguments_json_string_xml", with_call(call('{"city": "Paris"}')), XML),
    ("call_arguments_json_string_json", with_call(call('{"city": "Paris"}')), JSON),
    ("call_arguments_null_xml", with_call(call(None)), XML),
    ("call_arguments_null_json", with_call(call(None)), JSON),
    ("call_arguments_list_xml", with_call(call(["Paris"])), XML),
    ("call_arguments_list_json", with_call(call(["Paris"])), JSON),
    ("call_no_name", with_call(call({"city": "Paris"}, name=None)), XML),
    # --- reasoning fields
    ("assistant_no_thinking_field", [U, {"role": "assistant", "content": "a"}], {}),
    ("assistant_think_null", [U, {"role": "assistant", "think": None, "content": "a"}], {}),
    ("assistant_think_number", [U, {"role": "assistant", "think": 3, "content": "a"}], {}),
    # --- content
    ("user_content_null", [{"role": "user", "content": None}, A], {}),
    ("user_no_content_key", [{"role": "user"}, A], {}),
    ("user_content_number", [{"role": "user", "content": 5}, A], {}),
    ("user_image_part", [{"role": "user", "content": [{"type": "image", "image": "x"}]}, A], {}),
    ("tool_content_dict", with_tool_content({"temp": 21}), XML),
    ("tool_content_null", with_tool_content(None), XML),
    ("tool_content_empty_list", with_tool_content([]), XML),
    # --- roles
    ("role_unknown", [{"role": "developer", "content": "d"}, U, A], {}),
]


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=False)
    records = []
    for name, messages, kwargs in CASES:
        record = dict(name=name, messages=messages, kwargs=kwargs)
        try:
            record["output"] = tokenizer.apply_chat_template(
                copy.deepcopy(messages), tokenize=False, add_generation_prompt=False, **kwargs)
            record["official"] = "accepted"
        except (jinja2.exceptions.TemplateError, TypeError, KeyError) as error:
            record["official"] = "rejected"
            record["error"] = f"{type(error).__name__}: {error}"
        records.append(record)
    target = Path(__file__).parent / "rejections.json"
    target.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    accepted = sum(r["official"] == "accepted" for r in records)
    print(f"wrote {len(records)} cases to {target}: {accepted} accepted, {len(records) - accepted} rejected")


if __name__ == "__main__":
    main()
