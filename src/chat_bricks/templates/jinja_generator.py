import itertools
import logging
import re
import string
from typing import TYPE_CHECKING, Dict, List

from ..policies.arguments import By, empty_reasoning_refusal, reasoning_fields
from ..policies.reasoning_policy import REASONING_PLACEHOLDER, TAG_PLACEHOLDER, Drop, Keep
from ..constants import ToolPlacement
from ..policies.tool_call_policy import JsonObject, PerArgument, ToolCallPolicy, ToolResultPolicy
from ..policies.tool_policy import ToolMainContentProcessor, message_tools_refusal, message_tools_roles

if TYPE_CHECKING:
    from .templates import Template

logger = logging.getLogger(__name__)


class JinjaGenerator:
    def __init__(self, template: "Template"):
        self.template = template
        # GlobalPolicy.trim_content: every message's text without whitespace at
        # either end, as the renderer writes it
        self._trim = bool(template.global_policy and template.global_policy.trim_content)
        # The template has a reasoning or tool-call policy: assistant turns and the
        # generation prompt are written from them
        self._policies = template.reasoning is not None or template.tool_call_policy is not None
        global_policy = template.global_policy
        self._user_separator = global_policy.user_separator if global_policy else None
        # Messages are prepared first (users joined, tool results grouped), as
        # Renderer._preprocess_messages does, and the loop runs over that list
        self._work = template.tool_result_policy is not None or self._user_separator is not None
        # Tools attached to a message are written with it (system, developer, ...)
        # Tools attached to a message are read (ToolPolicy.message_tools)
        self._message_tools = template.tool_policy.message_tools is not None
        # Declared arguments other than the reasoning switches (strict,
        # tool_call_format, ...), read as ``_arg_<name>``
        reasoning_switches = {"enable_thinking", "preserve_thinking", "reasoning_effort"}
        self._declared = [
            argument for argument in template.declared_arguments() if argument.name not in reasoning_switches
        ]
        self._strict = any(argument.name == "strict" for argument in self._declared)

    def generate_jinja_template(self) -> str:
        """Return a Hugging-Face style chat-template (Jinja-mini dialect).

        The implementation mirrors the structure of the `render` method in the `renderer.py` file.
        `render()` for easier maintenance:

            1.  _jinja_header_constants      – immutable `set` statements
            2.  _jinja_system_block          – first turn / system handling
            3.  _jinja_loop_messages         – remaining turns & per-role logic
            4.  _jinja_generation_block      – optional generation prefix

        Returns:
            The Jinja template string.
        """

        self._check_supported()
        parts: List[str] = []

        # 1.  Constant header (always first)
        parts.extend(self._jinja_header_constants())

        # 1.05 Chat._detect_labels: the first message must have a role and a content
        parts.append(
            "{% if messages and not ('role' in messages[0] and 'content' in messages[0]) %}"
            "{{ raise_exception('Cannot find role label and content label in the data.') }}{% endif %}"
        )

        # 1.07 Renderer._check_message_tools
        parts.append(self._jinja_message_tools_check())

        # 1.1 Declared arguments (strict, tool_call_format, ...), which the
        #     message preparation may read
        parts.extend(self._jinja_declared_arguments())

        # 1.15 Prepared messages (Renderer._preprocess_messages)
        parts.extend(self._jinja_work_messages())

        # 1.2 Template arguments (enable_thinking, ...), their checks and the
        #     values derived from them
        parts.extend(self._jinja_arguments())

        # 1.5 Global prefix (e.g. a begin-of-text token), before everything else
        parts.extend(self._jinja_global_prefix())

        # 2.  System-message handling (depends on presence of tools etc.)
        parts.extend(self._jinja_system_block())

        # 2.5 Pre-compute insert index for user placement
        parts.extend(self._jinja_compute_insert_idx())

        # 3.  Loop over remaining messages
        parts.extend(self._jinja_loop_messages())

        # 4.  Generation prefix block
        parts.extend(self._jinja_generation_block())

        template_str = "".join(parts)

        # Post-process: Replace __CURRENT_DATE__ placeholder with actual date
        if "__CURRENT_DATE__" in template_str:
            from datetime import datetime

            current_date = datetime.now().strftime("%d %b %Y")
            template_str = template_str.replace("__CURRENT_DATE__", current_date)

        return template_str

    # ------------------------------------------------------------------
    # Private helpers – keep them together for readability
    # ------------------------------------------------------------------

    def _jinja_header_constants(self) -> List[str]:
        """Return Jinja `set` statements for all constant strings."""

        # Compute default system message considering content processor. The
        # ``system_template`` may include ``{tools}`` / ``{skills}`` placeholders
        # (new section-template pattern); pass empty strings so the no-tools
        # default renders cleanly.
        default_system_template = (
            self.template.default_system_template or self.template.system_template
        )
        if self.template.system_policy.content_processor is not None:
            processed_system_message = self.template.system_policy.content_processor(
                self.template.system_message, tools=None
            )
            default_system = default_system_template.format(
                system_message=processed_system_message, tools="", skills="", effort_text=""
            )
        else:
            default_system = default_system_template.format(
                system_message=self.template.system_message, tools="", skills="", effort_text=""
            )

        # Split templates
        try:
            u_pref, u_suff = self.template.user_template.split("{content}")
            a_pref, a_suff = self.template.assistant_template.split("{content}")
        except ValueError as exc:
            raise ValueError(
                "`user_template` / `assistant_template` must contain `{content}` placeholder"
            ) from exc

        if self.template.observations_template:
            if "{observations}" in self.template.observations_template:
                t_pref, t_suff = self.template.observations_template.split("{observations}")
            elif "{observation}" in self.template.observations_template:
                t_pref, t_suff = self.template.observations_template.split("{observation}")
            else:
                raise ValueError(
                    f"Invalid observations template: {self.template.observations_template}"
                )
        else:
            t_pref, t_suff = "", ""

        # Tokens for images / videos
        img_tok = (
            (self.template.vision_start or "")
            + (self.template.image_token or "")
            + (self.template.vision_end or "")
        )
        vid_tok = (
            (self.template.vision_start or "")
            + (self.template.video_token or "")
            + (self.template.vision_end or "")
        )

        # Check if assistant template supports tool calls
        supports_tool_calls_in_template = (
            "{tool_calls}" in self.template.assistant_template
        )

        # Check if observations template uses observations (plural) or observation (singular)
        uses_observations = (
            "{observations}" in self.template.observations_template
            if self.template.observations_template
            else False
        )

        # All templates that flow through the runtime `replace(...)` pipeline
        # (rather than Python's `str.format`) need their `{{` / `}}` literal-
        # brace escapes converted back to single `{` / `}` BEFORE going into a
        # Jinja `set` literal — otherwise the doubled braces survive into the
        # final rendered output. (Previously this was done ad hoc for
        # tools/single_tool/skills; we now do it for every template in this
        # section.)
        def _unesc(s: str) -> str:
            return s.replace("{{", "{").replace("}}", "}") if s else s

        header = [
            f"{{% set _user_pref  = {u_pref!r} %}}",
            f"{{% set _user_suff  = {u_suff!r} %}}",
            f"{{% set _assistant_pref  = {a_pref!r} %}}",
            f"{{% set _assistant_suff  = {a_suff!r} %}}",
            f"{{% set _assistant_template = {_unesc(self.template.assistant_template)!r} %}}",
            f"{{% set _tool_pref  = {t_pref!r} %}}",
            f"{{% set _tool_suff  = {t_suff!r} %}}",
            f"{{% set _image_token = {img_tok!r} %}}",
            f"{{% set _video_token = {vid_tok!r} %}}",
            f"{{% set _default_system = {default_system!r} %}}",
            f"{{% set _system_message = {self.template.system_message!r} %}}",
            f"{{% set _system_template = {_unesc(self.template.system_template)!r} %}}",
            f"{{% set _default_system_template = {_unesc(default_system_template)!r} %}}",
            f"{{% set _tool_placement = {self.template.tool_policy.placement.name!r} %}}",
            f"{{% set _supports_tool_calls = {supports_tool_calls_in_template} %}}",
            f"{{% set _uses_observations = {uses_observations} %}}",
        ]

        if self.template.observations_template:
            header.append(
                f"{{% set _observations_template = {_unesc(self.template.observations_template)!r} %}}"
            )
        else:
            header.append("{% set _observations_template = '' %}")

        # Add single_tool_call_template if it exists
        if self.template.single_tool_call_template:
            header.append(
                f"{{% set _single_tool_call_template = {_unesc(self.template.single_tool_call_template)!r} %}}"
            )

        # Add tool_calls_template if it exists
        if self.template.tool_calls_template:
            header.append(
                f"{{% set _tool_calls_template = {_unesc(self.template.tool_calls_template)!r} %}}"
            )
        else:
            header.append("{% set _tool_calls_template = None %}")

        # Add single_observation_template if it exists
        if self.template.single_observation_template:
            header.append(
                f"{{% set _single_observation_template = {_unesc(self.template.single_observation_template)!r} %}}"
            )

        # Tools / skills section templates (new section-template pattern).
        # ``.format()``-escaped literal braces (``{{`` / ``}}``) are unescaped
        # because the Jinja path uses ``replace()`` rather than ``.format()``.
        if self.template.tools_template:
            tools_tpl_unescaped = self.template.tools_template.replace("{{", "{").replace("}}", "}")
            header.append(
                f"{{% set _tools_template = {tools_tpl_unescaped!r} %}}"
            )
        else:
            header.append("{% set _tools_template = None %}")
        if self.template.single_tool_template:
            single_tool_unescaped = self.template.single_tool_template.replace("{{", "{").replace("}}", "}")
            header.append(
                f"{{% set _single_tool_template = {single_tool_unescaped!r} %}}"
            )
        else:
            header.append("{% set _single_tool_template = None %}")

        # Skills section templates. When set, the generated chat template will
        # honor a ``skills`` Jinja variable (caller passes it via
        # ``tokenizer.apply_chat_template(messages, tools=..., skills=...)`` or
        # vLLM's ``chat_template_kwargs``). When the template doesn't define a
        # ``skills_template``, the ``skills`` variable is ignored.
        if self.template.skills_template:
            skills_tpl_unescaped = self.template.skills_template.replace("{{", "{").replace("}}", "}")
            header.append(
                f"{{% set _skills_template = {skills_tpl_unescaped!r} %}}"
            )
        else:
            header.append("{% set _skills_template = None %}")
        single_skill = (
            self.template.single_skill_template
            or self.template.skill_policy.single_skill_template
        )
        if single_skill:
            single_skill_unescaped = single_skill.replace("{{", "{").replace("}}", "}")
            header.append(
                f"{{% set _single_skill_template = {single_skill_unescaped!r} %}}"
            )
        else:
            header.append("{% set _single_skill_template = None %}")
        skill_separator = self.template.skill_policy.separator
        header.append(f"{{% set _skill_separator = {skill_separator!r} %}}")

        # Add generation_prompt if it exists
        if self.template.generation_prompt:
            header.append(
                f"{{% set _generation_prompt = {self.template.generation_prompt!r} %}}"
            )
        else:
            header.append("{% set _generation_prompt = None %}")

        # Add user template with tools if it exists
        if self.template.user_template_with_tools:
            # Convert double braces to single braces for Jinja compatibility
            processed_template = self.template.user_template_with_tools.replace(
                "{{", "{"
            ).replace("}}", "}")
            header.append(
                f"{{% set _user_template_with_tools = {processed_template!r} %}}"
            )

        # ------------------------------------------------------------------
        #  Formatter macro for tools (only if the template supports tool calls)
        # ------------------------------------------------------------------

        if self.template._supports_tool_call():
            # Build a Jinja macro that reproduces ToolPolicy.format_tools behaviour
            formatter = self.template.tool_policy.formatter
            if isinstance(formatter, By):
                # One branch per choice of the argument (By.resolve)
                formatter_body = "".join(
                    f"{{% {'if' if i == 0 else 'elif'} _arg_{formatter.argument} == {value!r} %}}{choice.jinja()}"
                    for i, (value, choice) in enumerate(formatter.choices.items())
                ) + "{% endif %}"
            else:
                formatter_body = formatter.jinja()
            header.extend(self._definitions())

            processor = self.template.tool_policy.content_processor
            if isinstance(processor, ToolMainContentProcessor):
                # ToolMainContentProcessor: each tool's `function` part.
                message = "Tool must have a function or name and parameters"
                header.extend(
                    [
                        "{% macro _fmt_tools(raw_tools) %}",
                        "{% set _pt = namespace(items=[]) %}{% for t in raw_tools %}",
                        "{% set f = t['function'] if 'function' in t else t %}",
                        "{% if 'name' not in f or 'parameters' not in f %}"
                        f"{{{{ raise_exception({message!r}) }}}}{{% endif %}}",
                        "{% set _pt.items = _pt.items + [f] %}{% endfor %}",
                        "{% set tools = _pt.items %}",
                        f"{formatter_body}",
                        "{% endmacro %}",
                    ]
                )
            else:
                header.extend(
                    [
                        "{% macro _fmt_tools(tools) %}",
                        f"{formatter_body}",
                        "{% endmacro %}",
                    ]
                )
            if self._message_tools:
                # The tool block of the tools attached to one message
                # (Renderer._message_tools_block)
                tools_template = _unesc(self.template.tools_template)
                block = (
                    f"{tools_template!r} | replace('{{tools}}', _fmt_tools(t))"
                    if tools_template
                    else "_fmt_tools(t)"
                )
                if tools_template and "{call_instructions}" in tools_template:
                    # With the instructions the arguments choose
                    block = "_tools_template | replace('{tools}', _fmt_tools(t))"
                header.append(f"{{% macro _msg_tools(t) %}}{{% if t %}}{{{{ {block} }}}}{{% endif %}}{{% endmacro %}}")
        # A message's content as text (Renderer._content_text); system
        # messages always use it
        image = self._no_media_token("image") if self._media_token_missing("image") else f"{{{{ {img_tok!r} }}}}"
        video = self._no_media_token("video") if self._media_token_missing("video") else f"{{{{ {vid_tok!r} }}}}"
        header.append(
            "{% macro _flat(content) %}{% if content is string %}{{ content }}"
            "{% elif content is not none %}{% for item in content %}"
            "{% if item['type'] == 'text' %}{{ item['text'] }}"
            f"{{% elif item['type'] in ['image', 'image_url'] %}}{image}"
            f"{{% elif item['type'] == 'video' %}}{video}"
            "{% else %}{{ raise_exception('Invalid message type: ' ~ item['type']) }}"
            "{% endif %}{% endfor %}{% endif %}{% endmacro %}"
        )

        # ------------------------------------------------------------------
        #  System processor macro (if system policy has a content processor)
        # ------------------------------------------------------------------

        if self.template.system_policy.content_processor is not None:
            # Build a Jinja macro that reproduces the system content processor behaviour
            processor_snippet = self.template.system_policy.content_processor.jinja()

            # The snippet should be a template that expects 'system_message' variable
            # We create a macro that can be called with the system message
            header.extend(
                [
                    "{% macro _process_system_message(system_message) %}",
                    f"{processor_snippet}",
                    "{% endmacro %}",
                ]
            )

        # ------------------------------------------------------------------
        #  Assistant processor macro (if assistant policy has a content processor)
        # ------------------------------------------------------------------

        if self.template.assistant_policy.content_processor is not None:
            # Build a Jinja macro that reproduces the assistant content processor behaviour
            processor_snippet = self.template.assistant_policy.content_processor.jinja()

            # The snippet should be a template that expects 'content' variable
            # We create a macro that can be called with the assistant content
            header.extend(
                [
                    "{% macro _process_assistant_content(content) %}",
                    f"{processor_snippet}",
                    "{% endmacro %}",
                ]
            )

        # ------------------------------------------------------------------
        #  Tool call processor macro (if tool policy has a tool_call_content_processor)
        # ------------------------------------------------------------------

        if self.template.tool_policy.tool_call_content_processor is not None:
            # Build a Jinja macro that reproduces the tool call content processor behaviour
            processor_snippet = (
                self.template.tool_policy.tool_call_content_processor.jinja()
            )

            # The snippet should be a template that expects 'tool' variable
            # We create a macro that can be called with the tool call
            header.extend(
                [
                    "{% macro _process_tool_call(tool) %}",
                    f"{processor_snippet}",
                    "{% endmacro %}",
                ]
            )

        return header

    def _jinja_compute_insert_idx(self) -> List[str]:
        """Return Jinja code that pre-computes the index where tools should
        be injected for FIRST_USER and LAST_USER placements."""

        return [
            "{% set _insert_ns = namespace(idx=-1) %}",
            "{% if _tool_placement in ['FIRST_USER', 'LAST_USER'] %}",
            "{%- for _m in messages -%}",
            "{%- if _m['role'] == 'user' -%}",
            "{%- if _tool_placement == 'FIRST_USER' and _insert_ns.idx == -1 -%}",
            "{% set _insert_ns.idx = loop.index0 %}",
            "{%- elif _tool_placement == 'LAST_USER' -%}",
            "{% set _insert_ns.idx = loop.index0 %}",
            "{%- endif -%}",
            "{%- endif -%}",
            "{%- endfor -%}",
            "{% endif %}",
        ]

    def _jinja_system_block(self) -> List[str]:
        """Return Jinja code that handles the system message logic.

        Section-template pattern: build a ``_tools_block`` and ``_skills_block``,
        then substitute them into ``system_template``'s ``{tools}`` / ``{skills}``
        placeholders. Each block is the empty string when its input is absent.

        Skills are passed in as a Jinja variable named ``skills`` — a list whose
        entries each expose ``name`` and ``description``. From an HF tokenizer
        call: ``tokenizer.apply_chat_template(messages, tools=..., skills=...)``.
        From vLLM's OpenAI-compat server: pass them via
        ``extra_body={"chat_template_kwargs": {"skills": ...}}``.
        """

        # Build the inner tools text + wrap with tools_template (or leave empty).
        # ``_fmt_tools`` is only emitted when the template supports tool calls (see
        # ``_jinja_header``). Guard on it so a template that ignores tools does not crash
        # when a caller still passes ``tools=[...]`` — it just yields an empty block.
        tools_block_setup = [
            "{% if tools and _fmt_tools is defined %}",
            f"{{% set _formatted_tools = {self._conversation_tools()} %}}",
            "{% if _tools_template is not none %}",
            "{% set _tools_block = _tools_template | replace('{tools}', _formatted_tools) %}",
            "{% else %}",
            "{% set _tools_block = _formatted_tools %}",
            "{% endif %}",
            "{% else %}",
            "{% set _tools_block = '' %}",
            "{% endif %}",
        ]

        # Build the inner skills text + wrap with skills_template.
        # ``skills is defined`` guards against callers that omit the variable.
        skills_block_setup = [
            "{% if skills is defined and skills and _skills_template is not none and _single_skill_template is not none %}",
            "{% set _sb_ns = namespace(inner='') %}",
            "{% for skill in skills %}",
            "{% set _row = _single_skill_template | replace('{name}', skill['name']) | replace('{description}', skill['description']) %}",
            "{% if loop.first %}",
            "{% set _sb_ns.inner = _row %}",
            "{% else %}",
            "{% set _sb_ns.inner = _sb_ns.inner + _skill_separator + _row %}",
            "{% endif %}",
            "{% endfor %}",
            "{% set _skills_block = _skills_template | replace('{skills}', _sb_ns.inner) %}",
            "{% else %}",
            "{% set _skills_block = '' %}",
            "{% endif %}",
        ]

        # Substitute system_message + the two section blocks into the system template:
        # ``_system_template`` for a supplied system message, ``_default_system_template``
        # for the default one.
        def render(system_template_var: str, system_message_given: bool) -> List[str]:
            process = [
                "{% if _process_system_message is defined %}",
                "{% set _processed_system = _process_system_message(_resolved_system_message) %}",
                "{% else %}",
                "{% set _processed_system = _resolved_system_message %}",
                "{% endif %}",
            ]
            if self.template.system_policy.separator is not None:
                template = (
                    self.template.system_template
                    if system_message_given
                    else self.template.default_system_template or self.template.system_template
                )
                return process + self._jinja_system_sections(template, system_message_given)
            effort = (
                " | replace('{effort_text}', _effort_text)"
                if "{effort_text}" in self._system_templates()
                else ""
            )
            return process + [
                f"{{% set _rendered_system = {system_template_var} | replace('{{system_message}}', _processed_system) | replace('{{tools}}', _tools_block) | replace('{{skills}}', _skills_block){effort} %}}",
                "{{ _rendered_system }}",
            ]

        return [
            *tools_block_setup,
            *skills_block_setup,
            "{% if messages and messages[0]['role'] == 'system' %}",
            "{% if messages[0]['content'] is string %}",
            "{% set _resolved_system_message = messages[0]['content'] %}",
            "{% else %}",
            "{% set _resolved_system_message = _flat(messages[0]['content']) %}",
            "{% endif %}",
            *self._trimmed("_resolved_system_message"),
            *(
                # Tools attached to the system message stand in when none are passed.
                [
                    "{% if not tools and messages[0].get('tools') %}"
                    "{% set _tools_block = _msg_tools(messages[0]['tools']) %}{% endif %}"
                ]
                if self._message_tools
                else []
            ),
            *render("_system_template", True),
            "{% else %}",
            "{% set _resolved_system_message = _system_message %}",
            *self._without_system_message(render("_default_system_template", False)),
            "{% endif %}",
        ]

    def _without_system_message(self, lines: List[str]) -> List[str]:
        """The default system block, written only when tools are passed if the
        template has ``use_system_without_system_message=False``
        (``Renderer._encode_system_message_default``)."""
        if self.template.system_policy.use_system_without_system_message:
            return lines
        return ["{% if tools %}", *lines, "{% endif %}"]

    def _jinja_system_sections(self, system_template: str, system_message_given: bool) -> List[str]:
        """Jinja for a system block built from sections (``SystemPolicy.separator``):
        the non-empty sections joined with the separator, as ``SystemPolicy.join_sections``."""
        policy = self.template.system_policy
        head, fields, tail = policy._sections(system_template, self.template.name)
        blocks = {
            "system_message": "_processed_system",
            "tools": "_tools_block",
            "skills": "_skills_block",
            "effort_text": "_effort_text",
        }
        unsupported = [field for field in fields if field not in blocks]
        if unsupported:
            raise NotImplementedError(
                f"Jinja export is not available yet for template '{self.template.name}': "
                f"its system sections {unsupported} have no Jinja equivalent."
            )
        empty = policy.empty_system_message if system_message_given else "drop"
        lines = ["{% set _sys = namespace(parts=[]) %}"]
        for field in fields:
            var = blocks[field]
            lines.append(f"{{% if {var} %}}{{% set _sys.parts = _sys.parts + [{var}] %}}")
            if field == "system_message" and empty == "keep":
                lines.append("{% else %}{% set _sys.parts = _sys.parts + [''] %}")
            lines.append("{% endif %}")
        condition = "_sys.parts"
        if empty == "block_only":
            condition += " or not _processed_system"
        lines += [
            f"{{% if {condition} %}}",
            f"{{{{ {head!r} + _sys.parts | join({policy.separator!r}) + {tail!r} }}}}",
            "{% endif %}",
        ]
        return lines

    def _jinja_global_prefix(self) -> List[str]:
        """Jinja for ``GlobalPolicy.prefix``; only a fixed text has an equivalent."""
        policy = self.template.global_policy
        if policy is None or not policy.prefix:
            return []
        fields = {field for _, field, _, _ in string.Formatter().parse(policy.prefix) if field is not None}
        if fields - {"effort_text"} or (fields and self.template.reasoning is None):
            raise NotImplementedError(
                f"Jinja export is not available yet for template '{self.template.name}': "
                f"its global prefix has placeholders."
            )
        if fields:
            # Renderer._fill_slots: the effort text, the rest as it is.
            before, after = policy.prefix.split("{effort_text}", 1)
            return [f"{{{{ {before!r} ~ _effort_text ~ {after!r} }}}}"]
        return [f"{{{{ {policy.prefix!r} }}}}"]

    def _jinja_later_system_message(self) -> List[str]:
        """Jinja branch for a system message after the first message, as the
        renderer writes it: ``system_template`` filled with that message only, or
        an error when the template does not accept one."""
        if not self.template.system_policy.system_message_anywhere:
            message = (
                f"Template '{self.template.name}' only accepts a system message at "
                f"the start of the conversation."
            )
            return [
                "{% elif m['role'] == 'system' %}",
                f"{{{{ raise_exception({message!r}) }}}}",
            ]
        system_template = self.template.system_template
        values = {
            field: ""
            for _, field, _, _ in string.Formatter().parse(system_template)
            if field is not None
        }
        values["system_message"] = "{system_message}"
        if self._message_tools:
            # This message and the tools attached to it only.
            exprs = {field: "''" for field in values}
            exprs.update(system_message="_later_system", tools="_msg_tools(m.get('tools'))")
            return [
                "{% elif m['role'] == 'system' %}",
                "{% if m['content'] is string %}",
                "{% set _later_system = m['content'] %}",
                "{% else %}",
                "{% set _later_system = _flat(m['content']) %}",
                "{% endif %}",
                *self._trimmed("_later_system"),
                f"{{{{ {self._format_expr(system_template, exprs)} }}}}",
            ]
        later = system_template.format(**values)
        return [
            "{% elif m['role'] == 'system' %}",
            "{% if m['content'] is string %}",
            "{% set _later_system = m['content'] %}",
            "{% else %}",
            "{% set _later_system = _flat(m['content']) %}",
            "{% endif %}",
            *self._trimmed("_later_system"),
            f"{{{{ {later!r} | replace('{{system_message}}', _later_system) }}}}",
        ]

    def _trimmed(self, var: str) -> List[str]:
        """Jinja that trims ``var`` when the template trims content."""
        return [f"{{% set {var} = {var} | trim %}}"] if self._trim else []

    def _conversation_tools(self) -> str:
        """A Jinja expression for the conversation's formatted tool list: the
        ``ToolPolicy.text_from`` argument when passed, else ``_fmt_tools``."""
        text_from = self.template.tool_policy.text_from
        if text_from is None:
            return "_fmt_tools(tools)"
        return f"(_arg_{text_from} if _arg_{text_from} else _fmt_tools(tools))"

    def _jinja_message_tools_check(self) -> str:
        """Jinja that refuses ``tools`` on a message where ``ToolPolicy.message_tools``
        does not allow them (Renderer._check_message_tools)."""
        mode = self.template.tool_policy.message_tools
        roles = message_tools_roles(self.template.extra_roles)
        allowed = {
            None: "false",
            "first": "loop.first and m['role'] == 'system'",
            "in_place": f"m['role'] in {list(roles)!r}",
        }[mode]
        head, rest = message_tools_refusal(self.template.name, mode, roles, "\x00", "\x01").split("\x00")
        middle, tail = rest.split("\x01")
        return (
            f"{{% for m in messages %}}{{% if m['tools'] is defined and m['tools'] and not ({allowed}) %}}"
            f"{{{{ raise_exception({head!r} ~ loop.index0 ~ {middle!r} ~ m['role'] ~ {tail!r}) }}}}"
            "{% endif %}{% endfor %}"
        )

    def _media_token_missing(self, item_type: str) -> bool:
        """Whether the template has no token for a media part of this type."""
        if item_type == "video":
            return self.template.video_token is None
        return self.template.image_token is None

    def _no_media_token(self, kind: str) -> str:
        """Jinja that refuses the media part ``item``, which the template has no
        ``kind`` ('image' or 'video') token for (Renderer._vision_placeholder)."""
        name = self.template.name.replace("'", "\\'")
        return (
            f"{{{{ raise_exception('Template \\'{name}\\' has no {kind} token, so it cannot "
            "render \\'' ~ item['type'] ~ '\\' parts.') }}"
        )

    def _content_text(self, text_test: str, media: dict) -> List[str]:
        """Jinja that sets ``ns.txt`` to a message's content as text: text parts as
        they are, media parts as their tokens (``media``: part type to token
        variable).

        When the template trims content, the result is what the renderer's
        ``_trimmed`` gives: the text before the first media part loses its leading
        whitespace and the text after the last one its trailing whitespace (all
        of it, with no media part). ``ns.run`` holds the text since the last media
        part."""
        media_branches = [
            line
            for kind, token in media.items()
            for line in (
                f"{{% elif item['type'] == {kind!r} %}}",
                *(
                    [self._no_media_token("video" if kind == "video" else "image")]
                    if self._media_token_missing(kind)
                    else [
                        "{% set ns.txt = ns.txt + (ns.run if ns.media else ns.run.lstrip()) %}",
                        f"{{% set ns.txt = ns.txt + {token} %}}",
                        "{% set ns.run = '' %}",
                        "{% set ns.media = True %}",
                    ]
                    if self._trim
                    else [f"{{% set ns.txt = ns.txt + {token} %}}"]
                ),
            )
        ]
        if not self._trim:
            return [
                "{% set ns = namespace(txt='') %}",
                "{% if m['content'] is string %}",
                "{% set ns.txt = m['content'] %}",
                "{% else %}",
                "{% for item in m['content'] %}",
                text_test,
                "{% set ns.txt = ns.txt + item['text'] %}",
                *media_branches,
                "{% endif %}",
                "{% endfor %}",
                "{% endif %}",
            ]
        return [
            "{% set ns = namespace(txt='', run='', media=False) %}",
            "{% if m['content'] is string %}",
            "{% set ns.txt = m['content'] | trim %}",
            "{% else %}",
            "{% for item in m['content'] %}",
            text_test,
            "{% set ns.run = ns.run + item['text'] %}",
            *media_branches,
            "{% endif %}",
            "{% endfor %}",
            "{% set ns.txt = ns.txt + (ns.run.rstrip() if ns.media else ns.run | trim) %}",
            "{% endif %}",
        ]

    def _jinja_assistant(self) -> List[str]:
        """Jinja branch for an assistant turn."""
        if self._policies:
            return self._jinja_assistant_with_policies()
        return [
            "{% elif m['role'] == 'assistant' %}",
            "{% set ns = namespace(txt='', tool_calls_str='') %}",
            "{% if m['content'] is string %}",
            "{% set ns.txt = m['content'] %}",
            "{% else %}",
            "{% if m['content'] %}",
            "{% set ns.txt = m['content'][0]['text'] %}",
            "{% else %}",
            "{% set ns.txt = '' %}",
            "{% endif %}",
            "{% endif %}",
            *self._trimmed("ns.txt"),
            "{% if _process_assistant_content is defined %}",
            "{% set ns.txt = _process_assistant_content(ns.txt) %}",
            "{% endif %}",
            "{% if m['tool_calls'] and _single_tool_call_template is defined %}",
            "{% for tool_call in m['tool_calls'] %}",
            "{% if _process_tool_call is defined %}",
            "{% set tool_call_str = _process_tool_call(tool_call) %}",
            "{% else %}",
            "{% set tc = tool_call %}",
            "{% if tool_call['type'] == 'function' %}",
            "{% set tc = tool_call['function'] %}",
            "{% endif %}",
            "{% set tool_call_str = tc | tojson %}",
            "{% endif %}",
            "{% set tool_call_formatted = _single_tool_call_template | replace('{tool_call}', tool_call_str) %}",
            "{% set ns.tool_calls_str = ns.tool_calls_str + tool_call_formatted %}",
            "{% endfor %}",
            "{% if _tool_calls_template is not none %}",
            "{% set ns.tool_calls_str = _tool_calls_template | replace('{tool_calls}', ns.tool_calls_str) %}",
            "{% endif %}",
            "{% endif %}",
            "{% if _supports_tool_calls %}",
            "{% set assistant_msg = _assistant_template | replace('{content}', ns.txt) | replace('{tool_calls}', ns.tool_calls_str) %}",
            "{{ assistant_msg }}",
            "{% else %}",
            "{{ _assistant_pref }}{{ ns.txt }}{{ _assistant_suff }}",
            "{% endif %}",
        ]

    def _jinja_loop_messages(self) -> List[str]:
        """Return Jinja loop that encodes all messages except the first system."""

        source = "_w.items" if self._work else "messages"
        reasoning = self.template.reasoning
        also_drop = (
            list(reasoning.history.also_drop_roles)
            if reasoning is not None and isinstance(reasoning.history, Drop)
            else []
        )
        # Renderer._is_dropped_message
        dropped = (
            [f"{{% if not (m['role'] in {also_drop!r} and _drop and loop.index0 < _r.boundary) %}}"]
            if also_drop
            else []
        )
        return [
            "{% set _tool_ns = namespace(inserted=False, user_count=0, observations=[]) %}",
            # Process remaining messages (skip first if it was system)
            f"{{% for m in {source} %}}",
            "{% if not (loop.first and m['role'] == 'system') %}",
            *dropped,
            "{% if m['role'] == 'user' %}",
            "{% set _tool_ns.user_count = _tool_ns.user_count + 1 %}",
            *self._content_text(
                "{% if item['type'] == 'text'  %}",
                {"image": "_image_token", "image_url": "_image_token", "video": "_video_token"},
            ),
            "{% if tools and ((_tool_placement == 'FIRST_USER' and _tool_ns.user_count == 1) or (_tool_placement == 'LAST_USER' and loop.index0 == _insert_ns.idx)) and not _tool_ns.inserted %}",
            "{% if _user_template_with_tools is defined %}",
            f"{{% set formatted_tools = {self._conversation_tools()} %}}",
            "{{ _user_template_with_tools | replace('{content}', ns.txt) | replace('{tools}', formatted_tools) }}",
            "{% else %}",
            f"{{{{ _user_pref }}}}{{{{ ns.txt }}}}{{{{ _user_suff }}}}\\n{{{{ {self._conversation_tools()} }}}}",
            "{% endif %}",
            "{% set _tool_ns.inserted = True %}",
            "{% else %}",
            "{{ _user_pref }}{{ ns.txt }}{{ _user_suff }}",
            "{% endif %}",
            *self._jinja_assistant(),
            *self._jinja_later_system_message(),
            *self._jinja_extra_roles(),
            *self._jinja_tool_message(also_drop),
        ]

    def _jinja_work_messages(self) -> List[str]:
        """``_w.items``: the messages as ``Renderer._preprocess_messages`` prepares
        them. Consecutive user messages are joined with ``user_separator``; each
        run of tool results becomes one ``tool`` item written by the tool-result
        policy, ordered by call and joined by the user message that follows it
        if the policy says so."""
        if not self._work:
            return []
        lines = ["{% set _w = namespace(items=[], ids=[], group=[], open=False) %}"]
        source = "messages"
        separator = self._user_separator
        if separator is not None:
            # Renderer._merge_consecutive_users
            parts = (
                "(_c if _c is not none and _c is not string "
                "else [{'type': 'text', 'text': _c or ''}])"
            )
            lines += [
                "{% set _u = namespace(items=[]) %}",
                "{% for m in messages %}",
                "{% if m['role'] == 'user' and _u.items and _u.items[-1]['role'] == 'user' %}",
                "{% set _first = _u.items[-1].get('content') %}{% set _second = m.get('content') %}",
                "{% if (_first is not none and _first is not string) or (_second is not none and _second is not string) %}",
                f"{{% set _c = _first %}}{{% set _x = {parts} %}}{{% set _c = _second %}}{{% set _y = {parts} %}}",
                f"{{% set _joined = _x + [{{'type': 'text', 'text': {separator!r}}}] + _y %}}",
                "{% else %}",
                f"{{% set _joined = (_first or '') ~ {separator!r} ~ (_second or '') %}}",
                "{% endif %}",
                "{% set _u.items = _u.items[:-1] + [dict(_u.items[-1], content=_joined)] %}",
                "{% else %}{% set _u.items = _u.items + [m] %}{% endif %}",
                "{% endfor %}",
            ]
            source = "_u.items"
        policy = self.template.tool_result_policy
        if policy is None:
            return lines + [f"{{% set _w.items = {source} %}}"]
        # ToolResultPolicy.sort and render
        result = self._fill_expr(policy.tool_result, {"content": "_x['c']", "tool_call_id": "_x['i']"})
        # The result's tool_call_id, kept only when the policy writes it
        call_id = ", 'i': m.get('tool_call_id', '')" if "{tool_call_id}" in policy.tool_result else ""
        lines.append(
            "{% macro _results(group, following, has_following) %}"
            "{% set _o = namespace(parts=[]) %}"
            + ("{% for _x in group | sort(attribute='k') %}" if policy.order == "call" else "{% for _x in group %}")
            + f"{{% set _o.parts = _o.parts + [{result}] %}}{{% endfor %}}"
            "{% if has_following %}{% set _o.parts = _o.parts + [following] %}{% endif %}"
            f"{{{{ {self._fill_expr(policy.tool_results, {'tool_result': f'_o.parts | join({policy.separator!r})'})} }}}}"
            "{% endmacro %}"
        )
        flush = (
            "{% set _w.items = _w.items + [{'role': 'tool', 'content': _results(_w.group, '', False)}] %}"
            "{% set _w.group = [] %}{% set _w.open = False %}"
        )
        user = ["{% elif m['role'] == 'user' and _w.open %}"]
        if policy.merge_following_user:
            user.append(
                "{% set _w.items = _w.items + [{'role': 'tool', 'content': _results(_w.group, _flat(m.get('content')), True)}] %}"
                "{% set _w.group = [] %}{% set _w.open = False %}"
            )
        else:
            user.append(flush + "{% set _w.items = _w.items + [m] %}")
        # Renderer._tool_result_text
        text = "_flat(m.get('content'))"
        if policy.content_separator:
            text = (
                "(_joined_parts(m['content'], " + repr(policy.content_separator) + ") "
                "if m.get('content') is not none and m.get('content') is not string else " + text + ")"
            )
            lines.append(
                "{% macro _joined_parts(content, separator) %}{% set _j = namespace(parts=[]) %}"
                "{% for item in content %}{% set _j.parts = _j.parts + [_flat([item])] %}{% endfor %}"
                "{{ _j.parts | join(separator) }}{% endmacro %}"
            )
        checks = []
        if policy.require_content:
            message = "Tool message content must not be empty (render with strict=False to write it as empty)."
            strict = "_arg_strict and " if self._strict else ""
            checks.append(
                f"{{% if {strict}(m.get('content') is none or m.get('content') == []) %}}"
                f"{{{{ raise_exception({message!r}) }}}}{{% endif %}}"
            )
        lines += [
            f"{{% for m in {source} %}}",
            "{% if m['role'] == 'tool' %}",
            *checks,
            # A result starts its own group unless the policy merges consecutive ones
            *([] if policy.merge else ["{% if _w.open %}" + flush + "{% endif %}"]),
            # Position of the result's call in the last tool-calling turn
            "{% set _q = namespace(k=0) %}",
            "{% for _id in _w.ids %}{% if _id and _id == m.get('tool_call_id', '') %}"
            "{% set _q.k = loop.index0 %}{% endif %}{% endfor %}",
            f"{{% set _w.group = _w.group + [{{'k': _q.k, 'c': {text}{call_id}}}] %}}{{% set _w.open = True %}}",
            *user,
            "{% else %}",
            "{% if _w.open %}" + flush + "{% endif %}",
            "{% if m['role'] == 'assistant' and m.get('tool_calls') %}",
            "{% set _w.ids = [] %}{% for _tc in m['tool_calls'] %}"
            "{% set _w.ids = _w.ids + [_tc.get('id') or (_tc['function'].get('id', '') if 'function' in _tc else '')] %}"
            "{% endfor %}",
            "{% endif %}",
            "{% set _w.items = _w.items + [m] %}",
            "{% endif %}",
            "{% endfor %}",
            "{% if _w.open %}" + flush + "{% endif %}",
        ]
        return lines

    def _jinja_extra_roles(self) -> List[str]:
        """Branches for the template's extra roles: their brick with the content
        and the tools attached to the message."""
        lines = []
        for role, brick in (self.template.extra_roles or {}).items():
            tools = "_msg_tools(m.get('tools'))" if self._message_tools else "''"
            exprs = {"content": "_flat(m['content'])", "tools": tools}
            lines += [f"{{% elif m['role'] == {role!r} %}}", f"{{{{ {self._format_expr(brick, exprs)} }}}}"]
        return lines

    def _jinja_tool_message(self, also_drop: List[str]) -> List[str]:
        """The tool branch, and the end of the loop."""
        end = [
            # A role the template does not define (Renderer._detect_role)
            "{% else %}{{ raise_exception('Invalid role: ' ~ (m['role'] | string)) }}",
            *["{% endif %}"] * (2 if also_drop else 1),
            "{% endif %}",
            "{% endfor %}",
        ]
        source = "_w.items" if self._work else "messages"
        if self.template.tool_result_policy is not None:
            # Already written by the tool-result policy.
            return ["{% elif m['role'] == 'tool' %}", "{{ m['content'] }}", *end]
        return [
            "{% elif m['role'] == 'tool' %}",
            f"{{% if loop.first or {source}[loop.index0 - 1]['role'] != 'tool' %}}",
            "{% set _tool_ns.observations = [] %}",
            "{% endif %}",
            *self._content_text(
                "{% if item['type'] == 'text' %}",
                {"image": "_image_token", "image_url": "_image_token"},
            ),
            "{% if _single_observation_template is defined %}",
            "{% set observation_formatted = _single_observation_template | replace('{observation}', ns.txt) %}",
            "{% set _tool_ns.observations = _tool_ns.observations + [observation_formatted] %}",
            "{% else %}",
            "{% set _tool_ns.observations = _tool_ns.observations + [ns.txt] %}",
            "{% endif %}",
            f"{{% if loop.last or (loop.index0 < {source}|length - 1 and {source}[loop.index0 + 1]['role'] != 'tool') %}}",
            "{% set observations_combined = _tool_ns.observations | join('') %}",
            "{% if _observations_template and _uses_observations %}",
            "{{ _observations_template | replace('{observations}', observations_combined) }}",
            "{% elif _observations_template %}",
            "{{ _observations_template | replace('{observation}', observations_combined) }}",
            "{% else %}",
            "{{ _tool_pref }}{{ observations_combined }}{{ _tool_suff }}",
            "{% endif %}",
            "{% endif %}",
            *end,
        ]

    def _jinja_generation_block(self) -> List[str]:
        """Return Jinja code that appends the generation prefix when requested."""

        reasoning = self.template.reasoning
        if reasoning is not None:
            # The role header and the prefill the arguments choose, as
            # ``Renderer._encode_generation_prompt``.
            prompt = self.template.generation_prompt or self._assistant_head()
            if "{think_prefill}" not in prompt:
                prompt += "{think_prefill}"
            before, after = prompt.split("{think_prefill}", 1)
            prefill_on = self._tagged(
                reasoning.prefill
                if reasoning.prefill is not None
                else reasoning.think_block.split(REASONING_PLACEHOLDER)[0],
                "_reasoning_effort",
            )
            prefill = (
                prefill_on
                if reasoning.off is None
                else f"({prefill_on} if _enable_thinking else {reasoning.off!r})"
            )
            return [
                "{% if add_generation_prompt %}",
                f"{{{{ {before!r} ~ {prefill} ~ {after!r} }}}}",
                "{% endif %}",
            ]
        return [
            "{% if add_generation_prompt %}",
            "{% if _generation_prompt is not none %}",
            "{{ _generation_prompt }}",
            "{% else %}",
            "{{ _assistant_pref }}",
            "{% endif %}",
            "{% endif %}",
        ]

    # ------------------------------------------------------------------
    # Reasoning and tool-call policies
    # ------------------------------------------------------------------

    def _unsupported(self, what: str) -> NotImplementedError:
        return NotImplementedError(
            f"Jinja export is not available yet for template '{self.template.name}': "
            f"it uses {what}, which the Jinja generator cannot translate. "
            f"Set `chat_template` to supply one."
        )

    def _check_supported(self):
        """Raise ``NotImplementedError`` for an option of the reasoning or tool-call
        policy that has no Jinja translation yet, so that nothing is written that
        would render differently from the renderer."""
        template = self.template
        if template.request_policy is not None:
            raise self._unsupported("a RequestPolicy (tool_choice / response_format)")
        if template.global_policy is not None and template.global_policy.refuse_none_content:
            raise self._unsupported("GlobalPolicy(refuse_none_content=True)")
        if template.system_policy.default_when_empty:
            raise self._unsupported("SystemPolicy(default_when_empty=True)")
        if template.system_policy.message_fields:
            raise self._unsupported("SystemPolicy(message_fields=...)")
        reasoning = template.reasoning
        if reasoning is not None and not reasoning.empty_reasoning_block:
            raise self._unsupported("ReasoningPolicy(empty_reasoning_block=False)")
        if reasoning is not None:
            effort = reasoning.effort
            if effort is not None and effort.text and "{effort_text}" in (template.tools_template or ""):
                raise self._unsupported("effort text outside the system block")
            if template.tool_call_policy is None and (
                template.single_tool_call_template or template.tool_calls_template
            ):
                raise self._unsupported("a reasoning policy with tool-call bricks")
        aliases = template.aliases
        if aliases is not None:
            for native, (shared, _) in aliases.arguments.items():
                # Only the switches the prelude reads have native names here.
                if reasoning is None or shared not in ("enable_thinking", "preserve_thinking"):
                    raise self._unsupported(f"the argument alias '{native}' for '{shared}'")
        processor = template.assistant_policy.content_processor
        if self._policies and processor is not None and not hasattr(processor, "jinja"):
            raise self._unsupported("an assistant content processor without a jinja() form")
        for argument in self._declared:
            if argument.choices is None and argument.type not in (bool, str, int):
                raise self._unsupported(f"the argument '{argument.name}' of type {argument.type}")
        for value in (template.tool_call_policy, template.tool_policy.formatter):
            if isinstance(value, By) and value.argument not in {a.name for a in self._declared}:
                raise self._unsupported(f"By('{value.argument}', ...)")
        if "{call_instructions}" in self._system_templates():
            raise self._unsupported("call instructions in the system template")
        for policy in self._choices(template.tool_call_policy):
            if not isinstance(policy, ToolCallPolicy):
                raise self._unsupported(f"the tool-call policy {type(policy).__name__}")
            if "{tools}" in (policy.instructions or ""):
                raise self._unsupported("call instructions with a {tools} placeholder")
            self._fields(policy.tool_call, {"name", "arguments", "id"}, "tool_call")
            self._fields(policy.tool_calls, {"tool_call"}, "tool_calls")
            arguments = policy.arguments
            if isinstance(arguments, JsonObject):
                if not arguments.raw_strings:
                    raise self._unsupported("JsonObject(raw_strings=False)")
            elif isinstance(arguments, PerArgument):
                if arguments.type_from is not None and not hasattr(arguments.type_from, "jinja"):
                    raise self._unsupported("PerArgument(type_from=...) without a jinja() form")
                # unparsed_string: the generated Jinja refuses every string
                # (it cannot parse JSON), whichever way the renderer writes it.
                self._fields(arguments.argument, {"key", "value", "is_string", "type"}, "argument")
            else:
                raise self._unsupported(f"tool-call arguments {type(arguments).__name__}")

        if template.tool_policy.message_tools == "instead":
            raise self._unsupported("ToolPolicy(message_tools='instead')")
        result_policy = template.tool_result_policy
        if result_policy is not None:
            if not isinstance(result_policy, ToolResultPolicy):
                raise self._unsupported("a tool-result policy chosen by an argument")
            if result_policy.order in ("call_when_all_match", "call_when_ids_unique"):
                raise self._unsupported(f"ToolResultPolicy(order={result_policy.order!r})")
            if result_policy.require_call:
                raise self._unsupported("ToolResultPolicy(require_call=True)")
            if result_policy.string_content_only:
                raise self._unsupported("ToolResultPolicy(string_content_only=True)")
            self._fields(result_policy.tool_result, {"content", "tool_call_id"}, "tool_result")
            self._fields(result_policy.tool_results, {"tool_result"}, "tool_results")
        if self._work:
            if self._trim:
                raise self._unsupported("trimmed content with prepared messages")
            if template.tool_policy.placement != ToolPlacement.SYSTEM:
                raise self._unsupported("tools placed in a user turn with prepared messages")
        processor = template.tool_policy.content_processor
        if processor is not None and not isinstance(processor, ToolMainContentProcessor):
            raise self._unsupported(f"the tool content processor {type(processor).__name__}")
        for role, brick in (template.extra_roles or {}).items():
            if not isinstance(brick, str):
                raise self._unsupported(f"the extra role '{role}' given as {type(brick).__name__}")
            fields = {f for _, f, _, _ in string.Formatter().parse(brick) if f is not None}
            if fields - {"content", "tools"}:
                raise self._unsupported(f"the placeholders {sorted(fields)} in the '{role}' role")

    @staticmethod
    def _choices(value) -> list:
        """The values a field may take: its ``By`` choices, or the value itself."""
        if value is None:
            return []
        return list(value.choices.values()) if isinstance(value, By) else [value]

    def _by(self, value, lines_for) -> List[str]:
        """Lines for a field that may be a ``By``: one branch per choice of the
        argument (``By.resolve``), else the value's own lines."""
        if not isinstance(value, By):
            return lines_for(value)
        lines = []
        for i, (choice, policy) in enumerate(value.choices.items()):
            lines.append(f"{{% {'if' if i == 0 else 'elif'} _arg_{value.argument} == {choice!r} %}}")
            lines += lines_for(policy)
        return lines + ["{% endif %}"]

    def _definitions(self) -> List[str]:
        """Macro definitions the tool formatter or argument types need, once."""
        objects = self._choices(self.template.tool_policy.formatter)
        for policy in self._choices(self.template.tool_call_policy):
            arguments = getattr(policy, "arguments", None)
            if isinstance(arguments, PerArgument) and arguments.type_from is not None:
                objects.append(arguments.type_from)
        seen, lines = set(), []
        for obj in objects:
            definitions = obj.jinja_definitions() if hasattr(obj, "jinja_definitions") else ""
            if definitions and definitions not in seen:
                seen.add(definitions)
                lines.append(definitions)
        return lines

    def _message_levels(self) -> bool:
        """Whether a turn's think block depends on the level it records: an
        effort tag, or native fields that record a level."""
        reasoning = self.template.reasoning
        if reasoning is None or reasoning.effort is None:
            return False
        aliases = self.template.aliases
        return TAG_PLACEHOLDER in reasoning.think_block or bool(aliases is not None and aliases.message_effort)

    def _tagged(self, text: str, level: str) -> str:
        """A Jinja expression for ``text`` with ``{think_tag}`` filled with the
        tag of the effort level ``level`` (``ReasoningPolicy._tag``)."""
        effort = self.template.reasoning.effort
        if TAG_PLACEHOLDER not in text:
            return repr(text)
        tags = dict(effort.tag) if effort is not None and effort.tag else {}
        tag = f"{tags!r}[{level}]" if tags else "''"
        return f" ~ {tag} ~ ".join(repr(piece) for piece in text.split(TAG_PLACEHOLDER))

    def _fields(self, text: str, allowed: set, where: str):
        """``ToolCallPolicy`` strings substitute only their own placeholders (see
        ``fill``); any other ``{name}`` is written as is."""
        names = set(re.findall(r"(?<!\{)\{(\w+)\}(?!\})", text))
        used = names & {"name", "arguments", "id", "index", "tool_call", "key", "value", "is_string", "type", "tool_name"}
        if used - allowed:
            raise self._unsupported(f"the placeholders {sorted(used - allowed)} in {where}")

    def _system_templates(self) -> str:
        return (self.template.system_template or "") + (self.template.default_system_template or "")

    def _assistant_head(self) -> str:
        return self.template.assistant_template.split("{think_block}")[0]

    @staticmethod
    def _fill_expr(text: str, values: Dict[str, str]) -> str:
        """A Jinja expression for ``fill(text, ...)``: ``{name}`` placeholders
        become the given expressions, ``{{``/``}}`` become braces, any other text
        stays as it is."""
        names = "|".join(re.escape(name) for name in values)
        pattern = re.compile(r"\{\{|\}\}" + (r"|\{(" + names + r")\}" if names else ""))
        pieces, literal, last = [], "", 0
        for match in pattern.finditer(text):
            literal += text[last:match.start()]
            last = match.end()
            if match.group(0) in ("{{", "}}"):
                literal += match.group(0)[0]
                continue
            if literal:
                pieces.append(repr(literal))
                literal = ""
            pieces.append(f"({values[match.group(1)]})")
        literal += text[last:]
        if literal:
            pieces.append(repr(literal))
        return " ~ ".join(pieces) if pieces else "''"

    @staticmethod
    def _format_expr(text: str, values: Dict[str, str]) -> str:
        """A Jinja expression for ``text.format(...)`` with the given expressions."""
        pieces = []
        for literal, field, _, _ in string.Formatter().parse(text):
            if literal:
                pieces.append(repr(literal))
            if field is not None:
                pieces.append(f"({values[field]})")
        return " ~ ".join(pieces) if pieces else "''"

    @staticmethod
    def _literal(value) -> str:
        return repr(value)

    def _jinja_declared_arguments(self) -> List[str]:
        """Jinja that reads the declared arguments other than the reasoning
        switches (``strict``, ``tool_call_format``, ...) as ``_arg_<name>``, with
        their defaults, and refuses values ``Argument.validate`` refuses."""
        lines: List[str] = []
        name = self.template.name
        for argument in self._declared:
            # Argument.validate
            var = "_arg_" + argument.name
            lines.append(f"{{% set {var} = {argument.default!r} %}}")
            lines.append(f"{{% if {argument.name} is defined %}}{{% set {var} = {argument.name} %}}{{% endif %}}")
            if argument.choices is not None:
                message = f" is not supported for template '{name}'. Allowed values: {argument.choices!r}."
                test = f"{var} not in {argument.choices!r}"
            else:
                message = f" must be of type {argument.type.__name__} for template '{name}'."
                test = f"{var} is not {({bool: 'boolean', str: 'string', int: 'integer'})[argument.type]}"
                if argument.default is None:
                    # Only a value the caller passes is checked (resolve_arguments)
                    test = f"{argument.name} is defined and {test}"
            lines.append(
                f"{{% if {test} %}}{{{{ raise_exception({argument.name + '='!r} ~ ({var} | string) ~ "
                f"{message!r}) }}}}{{% endif %}}"
            )
        return lines

    def _jinja_arguments(self) -> List[str]:
        """Jinja that reads ``enable_thinking`` and ``preserve_thinking`` (and their
        native names), checks them as the renderer does, and computes the last
        user message and whether earlier reasoning is dropped."""
        lines: List[str] = []
        name = self.template.name
        tools_template = self.template.tools_template or ""
        if "{call_instructions}" in tools_template:
            # ToolCallPolicy.instructions of the chosen policy (Renderer._slots)
            lines += self._by(
                self.template.tool_call_policy,
                lambda policy: [f"{{% set _call_instructions = {policy.instructions!r} %}}"],
            )
            lines.append(
                "{% if _tools_template is not none %}"
                "{% set _tools_template = _tools_template | replace('{call_instructions}', _call_instructions) %}"
                "{% endif %}"
            )
        if any(
            isinstance(getattr(policy, "arguments", None), PerArgument) and policy.arguments.type_from is not None
            for policy in self._choices(self.template.tool_call_policy)
        ):
            # The tools a call's arguments are typed from (Renderer.render)
            lines.append(
                "{% set _all = namespace(tools=tools if tools is defined and tools else none) %}"
                "{% for _m in messages %}{% if _all.tools is none and _m.get('tools') %}"
                "{% set _all.tools = _m['tools'] %}{% endif %}{% endfor %}"
            )
        if "{effort_text}" in self._system_templates() or self.template.reasoning is not None:
            lines.append("{% set _effort_text = '' %}")
        reasoning = self.template.reasoning
        if reasoning is None:
            return lines
        natives: Dict[str, list] = {}
        if self.template.aliases is not None:
            for native, (shared, mapping) in self.template.aliases.arguments.items():
                natives.setdefault(shared, []).append((native, mapping))
        defaults = {
            "enable_thinking": reasoning.default_enable_thinking,
            "preserve_thinking": reasoning.default_preserve_thinking,
        }
        for shared, default in defaults.items():
            var = "_" + shared
            sources = [shared] + [native for native, _ in natives.get(shared, [])]
            for a, b in itertools.combinations(sources, 2):
                message = (
                    f"'{b}' and '{a}' set the same switch ('{shared}') for template "
                    f"'{name}'; pass only one."
                )
                lines.append(
                    f"{{% if {a} is defined and {b} is defined %}}"
                    f"{{{{ raise_exception({message!r}) }}}}{{% endif %}}"
                )
            lines.append(f"{{% set {var} = {self._literal(default)} %}}")
            lines.append(f"{{% if {shared} is defined %}}{{% set {var} = {shared} %}}{{% endif %}}")
            for native, mapping in natives.get(shared, []):
                branches = "".join(
                    f"{{% {'if' if i == 0 else 'elif'} {native} == {self._literal(value)} %}}"
                    f"{{% set {var} = {self._literal(target)} %}}"
                    for i, (value, target) in enumerate(mapping.items())
                )
                message = (
                    f" is not supported for template '{name}'. "
                    f"Allowed values: {list(mapping)!r}."
                )
                lines.append(
                    f"{{% if {native} is defined %}}{branches}{{% else %}}"
                    f"{{{{ raise_exception({native + '='!r} ~ ({native} | string) ~ {message!r}) }}}}"
                    f"{{% endif %}}{{% endif %}}"
                )
            message = f"Argument '{shared}' must be a boolean for template '{name}'."
            lines.append(
                f"{{% if {var} is not boolean %}}{{{{ raise_exception({message!r}) }}}}{{% endif %}}"
            )
        effort = reasoning.effort
        if effort is not None:
            # Argument("reasoning_effort", choices=levels, default=default)
            message = (
                f" is not supported for template '{name}'. "
                f"Allowed values: {effort.levels!r}."
            )
            lines += [
                f"{{% set _reasoning_effort = {effort.default!r} %}}",
                "{% if reasoning_effort is defined %}{% set _reasoning_effort = reasoning_effort %}{% endif %}",
                f"{{% if _reasoning_effort not in {effort.levels!r} %}}"
                f"{{{{ raise_exception('reasoning_effort=' ~ (_reasoning_effort | string) ~ {message!r}) }}}}"
                "{% endif %}",
            ]
            if effort.text:
                # ReasoningPolicy.effort_text
                text = f"{dict(effort.text)!r}.get(_reasoning_effort, '')"
                if effort.needs_thinking:
                    text = f"({text} if _enable_thinking else '')"
                lines.append(f"{{% set _effort_text = {text} %}}")
        if reasoning.off is None:
            message = (
                f"Template '{name}' cannot turn thinking off "
                f"(enable_thinking=False is not supported)."
            )
            lines.append(
                f"{{% if not _enable_thinking %}}{{{{ raise_exception({message!r}) }}}}{{% endif %}}"
            )
        if isinstance(reasoning.history, Keep):
            message = (
                f"Template '{name}' always keeps earlier reasoning "
                f"(preserve_thinking=False is not supported)."
            )
            lines.append(
                f"{{% if not _preserve_thinking %}}{{{{ raise_exception({message!r}) }}}}{{% endif %}}"
            )
        # Renderer._find_history_boundary: the last message of a boundary role;
        # assistant turns before it are earlier turns.
        history = reasoning.history
        roles = list(history.boundary_roles) if isinstance(history, Drop) else ["user"]
        source = "_w.items" if self._work else "messages"
        if isinstance(history, Drop) and history.through_last_answer:
            # The turn after the last assistant message without tool calls
            lines += [
                "{% set _r = namespace(boundary=-1) %}",
                f"{{% for _m in {source} %}}{{% if _m['role'] == 'assistant' and not _m.get('tool_calls') %}}"
                "{% set _r.boundary = loop.index0 + 1 %}{% endif %}{% endfor %}",
            ]
        else:
            test = "== 'user'" if roles == ["user"] else f"in {roles!r}"
            lines += [
                "{% set _r = namespace(boundary=-1) %}",
                f"{{% for _m in {source} %}}{{% if _m['role'] {test} %}}"
                "{% set _r.boundary = loop.index0 %}{% endif %}{% endfor %}",
            ]
        # ReasoningPolicy.drops_history
        drop = "not _preserve_thinking"
        if reasoning.past_thinking_from == "argument":
            drop = f"_enable_thinking and {drop}"
        if not isinstance(history, Drop):
            # Keep: every turn's reasoning is written
            drop = "false"
        if isinstance(history, Drop) and history.unless_tools:
            # Tools passed, or attached to any message (Renderer.render)
            lines.append(
                "{% set _r.tools = tools is defined and tools %}"
                "{% for _m in messages %}{% if _m.get('tools') %}{% set _r.tools = True %}{% endif %}{% endfor %}"
            )
            drop = f"{drop} and not _r.tools"
        lines.append(f"{{% set _drop = {drop} %}}")
        return lines

    def _jinja_assistant_with_policies(self) -> List[str]:
        """Jinja for an assistant turn written from the reasoning and tool-call
        policies, as ``Renderer._encode_assistant_with_reasoning``."""
        reasoning = self.template.reasoning
        if reasoning is not None:
            # Renderer._raw_message_parts: the content flattened to text.
            text = [
                "{% if m['content'] is none %}{% set ns = namespace(txt='') %}{% else %}",
                *self._content_text(
                    "{% if item['type'] == 'text' %}",
                    {"image": "_image_token", "image_url": "_image_token", "video": "_video_token"},
                ),
                "{% endif %}",
            ]
        else:
            # Renderer._encode_assistant_message: a string, or exactly one part
            # (content None counts as "" in a turn with tool calls).
            message = "Assistant message must have exactly one content part"
            text = [
                "{% if m['content'] is string %}"
                f"{{% set ns = namespace(txt=m['content']{' | trim' if self._trim else ''}) %}}",
                "{% elif m['content'] is none and 'tool_calls' in m %}{% set ns = namespace(txt='') %}",
                "{% elif m['content'] is none or m['content'] | length != 1 %}"
                f"{{{{ raise_exception({message!r}) }}}}",
                "{% else %}"
                f"{{% set ns = namespace(txt=m['content'][0]['text']{' | trim' if self._trim else ''}) %}}",
                "{% endif %}",
            ]
        lines = [
            "{% elif m['role'] == 'assistant' %}",
            *text,
            "{% set _a = namespace(txt=ns.txt, reasoning='', think='', calls=''"
            + (", level=none" if self._message_levels() else "")
            + ") %}",
        ]
        if reasoning is not None:
            lines += self._jinja_think_block(reasoning)
        lines.append(
            "{% if _process_assistant_content is defined %}"
            "{% set _a.txt = _process_assistant_content(_a.txt) %}{% endif %}"
        )
        if self.template.tool_call_policy is not None:
            lines += self._by(self.template.tool_call_policy, self._jinja_tool_calls)
        assistant = self._format_expr(
            self.template.assistant_template,
            {"think_block": "_a.think", "content": "_a.txt", "tool_calls": "_a.calls"},
        )
        lines.append(f"{{{{ {assistant} }}}}")
        return lines

    def _jinja_think_block(self, reasoning) -> List[str]:
        """Jinja that sets ``_a.reasoning`` and ``_a.think`` (and strips the text
        after the block), as ``Renderer._message_parts`` and ``ReasoningPolicy.state``."""
        strip = reasoning.strip
        lstrip = f".lstrip({strip!r})" if strip else ""
        rstrip = f".rstrip({strip!r})" if strip else ""
        lines = []
        effort = reasoning.effort
        aliases = self.template.aliases
        message_effort = dict(aliases.message_effort) if aliases is not None else {}
        levels = self._message_levels()
        if effort is not None and not levels:
            # ReasoningPolicy.message_level: a level the message records must be allowed.
            message = f", which is not one of the levels {effort.levels!r}."
            lines.append(
                "{% if m['reasoning_effort'] is defined and m['reasoning_effort'] is not none "
                f"and m['reasoning_effort'] not in {effort.levels!r} %}}"
                "{{ raise_exception('Message records reasoning_effort=' ~ (m['reasoning_effort'] | string) ~ "
                f"{message!r}) }}}}{{% endif %}}"
            )
        if levels and effort.message_field:
            # The level the message records: its reasoning_effort, or the level
            # of the native field its reasoning comes from (Renderer._raw_message_parts)
            lines.append("{% set _a.level = m['reasoning_effort'] if m['reasoning_effort'] is defined else none %}")
        elif levels:
            # Only a native field records a level (Effort.message_field)
            lines.append("{% set _a.level = none %}")
        # The first field holding a string (Aliases.reasoning_fields); a native
        # field also records its level
        fields = list(reasoning_fields(aliases))
        refuse_empty = aliases is not None and aliases.empty_reasoning == "refuse"
        for index, field in enumerate(fields):
            level = message_effort.get(field)
            refusal = ""
            if refuse_empty:
                # Aliases(empty_reasoning="refuse"), as Renderer._raw_message_parts
                for later in fields[index + 1:]:
                    refusal += (
                        f"{{% if m[{field!r}] == '' and m[{later!r}] is string and m[{later!r}] != '' %}}"
                        f"{{{{ raise_exception({empty_reasoning_refusal(field, later)!r}) }}}}{{% endif %}}"
                    )
            lines.append(
                f"{{% {'if' if index == 0 else 'elif'} m[{field!r}] is string %}}"
                + refusal
                + f"{{% set _a.reasoning = m[{field!r}] %}}"
                + (f"{{% set _a.level = {level!r} %}}" if levels and field in message_effort else "")
            )
        if reasoning.inline_tags is not None:
            open_tag, close_tag = reasoning.inline_tags
            inline = f".strip({reasoning.inline_strip!r})" if reasoning.inline_strip else ""
            lines += [
                f"{{% elif {close_tag!r} in _a.txt %}}",
                f"{{% set _a.reasoning = _a.txt.split({close_tag!r})[0]{rstrip}.split({open_tag!r})[-1]{lstrip}{inline} %}}",
                f"{{% set _a.txt = _a.txt.split({close_tag!r})[-1]{lstrip}{inline} %}}",
            ]
        if reasoning.require_reasoning:
            message = (
                f"Assistant message has no reasoning: provide one of {fields} as a string "
                f"(an empty string is allowed), or render with strict=False."
            )
            strict = "_arg_strict" if self._strict else "true"
            lines.append(f"{{% elif {strict} %}}{{{{ raise_exception({message!r}) }}}}")
        lines.append("{% endif %}")
        if levels and not effort.message_field:
            # Renderer._recorded_level: a reasoning_effort beside reasoning that is
            # not in a native field (the level is still none) is refused under strict
            message = effort.message_field_refusal(self.template.name, list(message_effort))
            strict = "_arg_strict" if self._strict else "true"
            lines.append(
                "{% if _a.level is none and m['reasoning_effort'] is defined "
                f"and m['reasoning_effort'] is not none and {strict} %}}"
                f"{{{{ raise_exception({message!r}) }}}}{{% endif %}}"
            )
        if levels:
            # ReasoningPolicy.message_level
            message = f", which is not one of the levels {effort.levels!r}."
            lines.append(
                f"{{% if _a.level is none %}}{{% set _a.level = {effort.message_default!r} %}}{{% endif %}}"
                f"{{% if _a.level not in {effort.levels!r} %}}"
                "{{ raise_exception('Message records reasoning_effort=' ~ (_a.level | string) ~ "
                f"{message!r}) }}}}{{% endif %}}"
            )
        if self._trim:
            lines.append("{% set _a.reasoning = _a.reasoning | trim %}")
        head, tail = reasoning.think_block.split(REASONING_PLACEHOLDER)
        head, tail = self._tagged(head, "_a.level"), self._tagged(tail, "_a.level")
        shown = (
            f"{{% set _a.think = {head} ~ _a.reasoning{f'.strip({strip!r})' if strip else ''} ~ {tail} %}}"
            + (f"{{% set _a.txt = _a.txt{lstrip} %}}" if strip else "")
        )
        dropped = f"{{% set _a.think = {reasoning.leaves()!r} %}}"
        off = (
            f"{{% set _a.think = {reasoning.off!r} %}}"
            + (f"{{% set _a.txt = _a.txt{lstrip} %}}" if strip else "")
        )
        before = "_drop and loop.index0 < _r.boundary"
        if reasoning.past_thinking_from == "message":
            lines += [f"{{% if {before} %}}", dropped, "{% elif _a.reasoning %}", shown]
            if reasoning.empty_think_block == "every_turn":
                lines += ["{% else %}", off]
            else:
                lines += ["{% elif loop.last %}", off, "{% else %}", dropped]
            lines.append("{% endif %}")
        else:
            if reasoning.off is not None:
                # ReasoningPolicy.state; preserve_overrides_off keeps earlier
                # turns as with thinking on
                is_off = "not _enable_thinking"
                if reasoning.preserve_overrides_off:
                    is_off += " and not _preserve_thinking"
                lines += [f"{{% if {is_off} %}}", off, f"{{% elif {before} %}}"]
            else:
                lines.append(f"{{% if {before} %}}")
            lines += [dropped, "{% else %}", shown, "{% endif %}"]
        return lines

    def _jinja_tool_calls(self, policy: ToolCallPolicy) -> List[str]:
        """Jinja that sets ``_a.calls`` from the turn's tool calls, as
        ``ToolCallPolicy.render``."""
        arguments = policy.arguments
        json_options = (
            f"ensure_ascii={arguments.json.ensure_ascii!r}, "
            f"separators={arguments.json.separators!r}, "
            f"sort_keys={arguments.json.sort_keys!r}"
        )
        lines = [
            "{% if m['tool_calls'] %}",
            "{% set _c = namespace(items=[]) %}",
            "{% for _tc in m['tool_calls'] %}",
            "{% set _f = _tc['function'] if 'function' in _tc else _tc %}",
            # ToolCallPolicy._normalize reads function["name"]
            "{% if 'name' not in _f %}{{ raise_exception('A tool call has no name.') }}{% endif %}",
            "{% set _args = _f['arguments'] if 'arguments' in _f else {} %}",
        ]
        if policy.require_object_arguments:
            # ToolCallPolicy._normalize(require_object): a string is refused and
            # null stays null, unless strict=False
            message = "' must be an object, not a JSON string. Parse them first, or render with strict=False."
            refuse = (
                "{% if _args is string %}{{ raise_exception(\"Arguments of tool call '\" ~ _f['name'] ~ "
                f"{message!r}) }}}}{{% endif %}}"
            )
            if self._strict:
                lines += [
                    f"{{% if _arg_strict %}}{refuse}",
                    "{% elif _args is none %}{% set _args = {} %}{% endif %}",
                ]
            else:
                lines.append(refuse)
        else:
            lines.append("{% if _args is none %}{% set _args = {} %}{% endif %}")
        if isinstance(arguments, JsonObject):
            lines.append(
                "{% if _args is string %}{% set _args_text = _args %}"
                f"{{% else %}}{{% set _args_text = _args | tojson({json_options}) %}}{{% endif %}}"
            )
        else:
            not_parsed = (
                "' must be an object to be written one per argument; the generated "
                "chat template cannot parse a JSON string."
            )
            not_object = "' must be an object to be written one per argument."
            if arguments.strings == "verbatim":
                string_value = "_v"
            else:
                string_value = f"_v | tojson({json_options})"
            if arguments.scalars == "python":
                other_value = (
                    f"(_v | tojson({json_options}) if _v is mapping or _v is iterable "
                    f"else _v | string)"
                )
            else:
                other_value = f"_v | tojson({json_options})"
            values = {"key": "_k", "value": "_val", "is_string": "_is"}
            if arguments.type_from is not None:
                # PerArgument.type_from(tools, name, key, value)
                values["type"] = arguments.type_from.jinja("_all.tools", "_f['name']", "_k", "_v")
            argument = self._fill_expr(arguments.argument, values)
            lines += [
                "{% if _args is string %}{{ raise_exception(\"Arguments of tool call '\" ~ _f['name'] ~ "
                f"{not_parsed!r}) }}}}{{% endif %}}",
                "{% if _args is not mapping %}{{ raise_exception(\"Arguments of tool call '\" ~ _f['name'] ~ "
                f"{not_object!r}) }}}}{{% endif %}}",
                "{% set _p = namespace(items=[]) %}",
                "{% for _k, _v in _args.items() %}",
                f"{{% if _v is string %}}{{% set _val = {string_value} %}}{{% set _is = 'true' %}}",
                f"{{% else %}}{{% set _val = {other_value} %}}{{% set _is = 'false' %}}{{% endif %}}",
                f"{{% set _p.items = _p.items + [{argument}] %}}",
                "{% endfor %}",
                f"{{% set _args_text = _p.items | join({arguments.separator!r}) %}}",
            ]
        # ToolCallPolicy._normalize: the call's id, else its function's, else empty
        call_id = "((_tc['id'] if 'id' in _tc else _f.get('id', '')) or '')"
        call = self._fill_expr(policy.tool_call, {"name": "_f['name']", "arguments": "_args_text", "id": call_id})
        block = self._fill_expr(
            policy.tool_calls, {"tool_call": f"_c.items | join({policy.separator!r})"}
        )
        lines += [
            f"{{% set _c.items = _c.items + [{call}] %}}",
            "{% endfor %}",
            f"{{% set _a.calls = ({policy.after_content!r} if _a.txt else '') ~ {block} %}}",
            "{% endif %}",
        ]
        return lines
