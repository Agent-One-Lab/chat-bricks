import dataclasses
import json
import logging
import string
import warnings
from typing import TYPE_CHECKING, Dict, List, Tuple, Union

from ..constants import Role, ToolPlacement
from ..errors import ConversationError, content_part_type
from ..policies.global_policy import GlobalPolicy
from ..policies.arguments import empty_reasoning_refusal, reasoning_fields, resolve_by
from ..policies.reasoning_policy import DROPPED, OFF, SHOWN, Drop
from ..policies.segments import Parts, strip_marks
from ..policies.tool_call_policy import fill
from ..policies.tool_policy import message_tools_refusal, message_tools_roles

if TYPE_CHECKING:
    from .templates import HFTemplate, Template

logger = logging.getLogger(__name__)

# Process-wide cache of the assistant-content glue probe, keyed by template
# identity. The probe is a pure function of the template, so it runs once per
# distinct template for the life of the process -- regardless of how many
# Template copies, Renderer instances, or tokenize_conversations batches are
# created (get_template() copies base templates and rebuilds HFTemplates).
_ASSISTANT_GLUE_CACHE: Dict = {}


class Renderer:
    def __init__(self, template: "Template", arguments: Dict = None):
        self.template = template
        # Resolved template arguments (validated, defaults filled in).
        self.arguments = (
            arguments if arguments is not None else template.resolve_arguments({})
        )
        # Explicit (prefix, content, suffix) splits of assistant elements, keyed
        # by element index. Filled for templates with a reasoning policy, whose
        # masked prefix differs from turn to turn; other templates split by string.
        self._splits: Dict[int, Tuple[str, str, str]] = {}
        # Per-render context for the reasoning policy.
        # One entry per assistant turn, in order: None when the turn's masked
        # prefix is the generation prompt the arguments imply, else a dict
        # describing the mismatch (see Template._prefill_mismatches).
        self._turn_checks: List = []
        self._tools = None
        self._has_tools = False
        self._boundary_idx = -1

    def _render_tool_calls(self, tool_calls: List[Dict], has_content: bool = False) -> str:
        policy = resolve_by(self.template.tool_call_policy, self.arguments)
        if policy is not None:
            return policy.render(
                tool_calls,
                tools=self._tools,
                has_content=has_content,
                strict=self._strict(),
                mark=self._data,
                attribute=self._global_policy.attribute_escape,
            )

        # Legacy fields: tool_calls_template / single_tool_call_template and an
        # optional per-call content processor.
        full_tool_calls_str = []
        for tool_call in tool_calls:
            if self.template.tool_policy.tool_call_content_processor is not None:
                tool_call_str = self.template.tool_policy.tool_call_content_processor(
                    tool_call
                )
            else:
                if "type" in tool_call and tool_call["type"] == "function":
                    tool_call = tool_call["function"]
                tool_call_str = json.dumps(tool_call)
            full_tool_calls_str.append(
                self.template.single_tool_call_template.format(tool_call=tool_call_str)
            )

        if self.template.tool_calls_template is not None:
            return self.template.tool_calls_template.format(
                tool_calls="".join(full_tool_calls_str)
            )
        else:
            return "".join(full_tool_calls_str)

    def _render_tool_observation(
        self, tool_observation_content: Union[str, List[Dict]]
    ) -> str:
        """
        Render parallel tool call observations into a single string. For example, for qwen3 with
        following tool observations: obs1, obs2, obs3, the rendered string should be:
        <tool_response>obs1</tool_response>\n<tool_response>obs2</tool_response>\n<tool_response>obs3</tool_response>
        """

        # If there is no single tool response template, probably model does not support
        # parallel tool calls and don't need to differentiate between single and multiple
        # tool calls, so we just return the content as is.
        if self.template.single_observation_template is None:
            if isinstance(tool_observation_content, str):
                return tool_observation_content
            elif isinstance(tool_observation_content, list):
                return "\n".join([item["text"] for item in tool_observation_content])
            else:
                raise ConversationError(
                    f"Invalid tool observation content type: {type(tool_observation_content)}"
                )

        if isinstance(tool_observation_content, str):
            text = tool_observation_content
        elif isinstance(tool_observation_content, list):
            # assert len(content) == 1, "Tool message must be a single message"
            # text = content[0]["text"]
            text = ""
            for item in tool_observation_content:
                if content_part_type(item) == "text":
                    text += item["text"]
                elif item["type"] == "image":
                    text += self._vision_placeholder(item["type"])
                # This is for openai format, since chat completion API only supports image_url
                elif item["type"] == "image_url":
                    text += self._vision_placeholder(item["type"])
                else:
                    raise ConversationError(f"Invalid message type: {item['type']}")
        else:
            raise ConversationError(
                f"Invalid tool observation content type: {type(tool_observation_content)}"
            )

        return self.template.single_observation_template.format(observation=text)

    def _preprocess_messages(self, messages: List[Dict]) -> List[Dict]:
        """Preprocess the messages to remove nested structures in messages
        e.g. multi (parallel) tool calls, multiple tool observations. We need to insert them into message, however, if there are multiple
        tool calls or observations, we will have to know previous or later messages to insert them correctly. This is not we want for our
        Template class.
        """
        if self._global_policy.user_separator is not None:
            messages = self._merge_consecutive_users(messages)
        result_policy = resolve_by(self.template.tool_result_policy, self.arguments)
        if result_policy is not None:
            return self._preprocess_messages_with_policy(messages, result_policy)

        preprocessed_messages = []
        tool_observations_str = []
        for i, message in enumerate(messages):
            if message["role"] == "assistant" and "tool_calls" in message:
                tool_calls_str = self._render_tool_calls(
                    message["tool_calls"],
                    has_content=bool(self._content_text(message.get("content"))),
                )
                message["tool_calls_str"] = tool_calls_str
                # Tool-call turns commonly omit ``content`` entirely (OpenAI
                # shape) or set it to ``None``; normalize both to "".
                if message.get("content") is None:
                    message["content"] = ""
                preprocessed_messages.append(message)
            elif message["role"] == "tool" and "content" in message:
                tool_observations_str.append(
                    self._render_tool_observation(message["content"])
                )
                if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                    preprocessed_messages.append(
                        {"role": "tool", "content": "".join(tool_observations_str)}
                    )
                    tool_observations_str = []
            else:
                preprocessed_messages.append(message)

        return preprocessed_messages

    @property
    def _global_policy(self) -> GlobalPolicy:
        return self.template.global_policy or GlobalPolicy()

    def _merge_consecutive_users(self, messages: List[Dict]) -> List[Dict]:
        """Consecutive user messages as one, their content joined with
        ``user_separator``. The first message's other fields are kept."""
        separator = self._global_policy.user_separator
        merged: List[Dict] = []
        for message in messages:
            previous = merged[-1] if merged else None
            if message["role"] != "user" or previous is None or previous["role"] != "user":
                merged.append(message)
                continue
            first, second = previous.get("content"), message.get("content")
            if isinstance(first, list) or isinstance(second, list):
                as_parts = lambda c: c if isinstance(c, list) else [{"type": "text", "text": c or ""}]
                content = as_parts(first) + [{"type": "text", "text": separator}] + as_parts(second)
            else:
                content = (first or "") + separator + (second or "")
            merged[-1] = dict(previous, content=content)
        return merged

    def _preprocess_messages_with_policy(self, messages: List[Dict], policy) -> List[Dict]:
        """Render tool calls and group tool results as the tool-result policy says.

        Each group of tool messages becomes one already-rendered ``tool`` work
        message: consecutive results merged (if the policy merges), sorted by call
        order (if it asks for that), and optionally joined by the user message
        that follows them.
        """
        policy.check(messages, self.template.name)
        messages = policy.reorder(messages)
        preprocessed = []
        call_ids: List[str] = []
        # The last assistant turn's calls and the tool messages seen since it
        # ({tool_name} and {index} of a result)
        last_calls: List[Dict] = []
        results_seen = 0
        i = 0
        while i < len(messages):
            message = messages[i]
            role = message["role"]
            if role == "assistant":
                last_calls = message.get("tool_calls") or []
                results_seen = 0
            if role == "assistant" and message.get("tool_calls"):
                message["tool_calls_str"] = self._render_tool_calls(
                    message["tool_calls"],
                    has_content=bool(self._content_text(message.get("content"))),
                )
                if message.get("content") is None:
                    message["content"] = ""
                call_ids = [
                    call.get("id") or call.get("function", {}).get("id", "")
                    for call in message["tool_calls"]
                ]
                preprocessed.append(message)
                i += 1
            elif role == "tool":
                group = [message]
                j = i + 1
                if policy.merge:
                    while j < len(messages) and messages[j]["role"] == "tool":
                        group.append(messages[j])
                        j += 1
                group = policy.sort(group, call_ids)
                following_user_text = None
                if (
                    policy.merge_following_user
                    and j < len(messages)
                    and messages[j]["role"] == "user"
                ):
                    following_user_text = self._data(self._content_text(messages[j].get("content")))
                    j += 1
                if policy.require_content and self._strict():
                    for m in group:
                        if m.get("content") is None or m.get("content") == []:
                            raise ConversationError(
                                "Tool message content must not be empty (render with "
                                "strict=False to write it as empty)."
                            )
                contents = [
                    self._data(self._tool_result_text(m.get("content"), policy.content_separator))
                    for m in group
                ]
                indices = list(range(results_seen, results_seen + len(group)))
                results_seen += len(group)
                names = None
                if "{tool_name}" in policy.tool_result:
                    names = [
                        self._data(self._attribute(self._tool_result_name(m, index, last_calls)))
                        for m, index in zip(group, indices)
                    ]
                preprocessed.append(
                    {
                        "role": "tool",
                        "content": policy.render(
                            contents,
                            following_user_text,
                            [self._data(m.get("tool_call_id", "")) for m in group],
                            names,
                            indices,
                        ),
                        "rendered": True,
                    }
                )
                i = j
            else:
                preprocessed.append(message)
                i += 1
        return preprocessed

    @staticmethod
    def _tool_result_name(message: Dict, position: int, calls: List[Dict]) -> str:
        """``{tool_name}``: the message's ``tool``, else its ``name``, else the
        name of the call at the same position in the last assistant turn."""
        name = message.get("tool", message.get("name"))
        if name is None and position < len(calls):
            call = calls[position]
            name = call.get("function", call).get("name")
        if name is None:
            raise ConversationError(
                f"Tool result {position + 1} after the last assistant message has no tool "
                f"name: give it a 'tool' or 'name' field, or answer the call at the same "
                f"position."
            )
        return name

    def _vision_placeholder(self, item_type: str) -> str:
        """The text a media part becomes. A template without the token refuses the part."""
        kind = "video" if item_type == "video" else "image"
        token = self.template.video_token if kind == "video" else self.template.image_token
        if token is None:
            raise ConversationError(
                f"Template '{self.template.name}' has no {kind} token, so it cannot render "
                f"'{item_type}' parts."
            )
        return (self.template.vision_start or "") + token + (self.template.vision_end or "")

    def _separate_parts(self, message: Dict) -> Dict:
        """``Segments(text_parts="separate_with_reasoning")``: the text parts
        of a message with a non-empty reasoning field, as ``Parts``."""
        content = message.get("content")
        if not isinstance(content, list) or len(content) < 2:
            return message
        if not all(isinstance(part, dict) and part.get("type") == "text" for part in content):
            # Media parts: the template refuses them later
            return message
        if not any(
            isinstance(message.get(field), str) and message[field] != ""
            for field in reasoning_fields(self.template.aliases)
        ):
            return message
        return {**message, "content": [{"type": "text", "text": Parts(part["text"] for part in content)}]}

    def _data(self, value: str) -> str:
        """Message data as it is filled into a brick: marked as its own piece
        for a template with ``segments`` (see ``policies.segments``)."""
        segments = self.template.segments
        return segments.mark(value) if segments is not None else value

    def _content_text(self, content) -> str:
        """Flatten message content (string, None, or typed parts) to text."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if (
            len(content) == 1
            and isinstance(content[0], dict)
            and content[0].get("type") == "text"
            and isinstance(content[0]["text"], str)
        ):
            # Kept as given (a Parts stays Parts)
            return content[0]["text"]
        text = ""
        for item in content:
            if content_part_type(item) == "text":
                text += item["text"]
            elif item["type"] in ("image", "image_url", "video"):
                text += self._vision_placeholder(item["type"])
            else:
                raise ConversationError(f"Invalid message type: {item['type']}")
        return text

    @staticmethod
    def _trimmed(message: Dict) -> Dict:
        """A copy of ``message`` whose content has no whitespace at either end.

        Content given as parts is trimmed as the text it flattens to: leading
        whitespace is removed from the text parts before the first non-empty
        part, trailing whitespace from those after the last one. Image and video
        parts are never whitespace, so they stop the trimming.
        """
        content = message.get("content")
        if isinstance(content, str):
            return {**message, "content": content.strip()}
        if not isinstance(content, list):
            return message
        parts = [dict(part) if isinstance(part, dict) else part for part in content]
        for order, strip in ((range(len(parts)), str.lstrip), (range(len(parts) - 1, -1, -1), str.rstrip)):
            for i in order:
                part = parts[i]
                if not (isinstance(part, dict) and part.get("type") == "text"):
                    break
                part["text"] = strip(part["text"])
                if part["text"]:
                    break
        return {**message, "content": parts}

    def _tool_result_text(self, content, separator: str = "") -> str:
        if isinstance(content, list) and separator:
            return separator.join(self._content_text([item]) for item in content)
        return self._content_text(content)

    def _message_tools_instead(self, message: Dict):
        """``message_tools="instead"``: the text a system message carrying
        tools is written as, or None when it carries none."""
        policy = self.template.tool_policy
        if policy.message_tools != "instead" or not message.get("tools"):
            return None
        return fill(policy.message_tools_template, tools=self._format_tools_raw(message["tools"]))

    def _message_tools_block(self, message: Dict):
        """The tool catalogue attached to one message (``message["tools"]``),
        rendered as the system-side block, or None."""
        if not message.get("tools"):
            return None
        return self._wrap_tools_block(self._format_tools_raw(message["tools"]))

    def render(
        self,
        messages: List[Dict],
        tools=None,
        skills=None,
        add_generation_prompt: bool = False,
    ) -> str:
        """Render the template.

        The heavy lifting is delegated to small, single-purpose helpers so the
        high-level flow is immediately apparent:

            1. _insert_tools              – decide where the tool catalogue lives
            2. _format_skills             – format the optional skill catalogue
            3. _encode_turns              – encode every conversation turn
            4. _maybe_add_generation_prompt – append the generation prefix if requested

        Args:
            messages: The list of messages
            tools: The list of tools
            skills: Optional list of skill objects/dicts. Each entry needs ``name`` and
                ``description`` (either as dict keys or attributes). The template's
                ``skills_template`` + ``single_skill_template`` (or ``skill_policy``)
                control the rendered form. When ``skills_template`` is not set, this
                argument is silently ignored.
            add_generation_prompt: Whether to add the generation prefix

        Returns:
            prompt: The final prompt string
            elements: The list of string *elements* that compose the prompt
            mask_flags: The list of mask flags for the elements. True if the element is a non-assistant message, False if the element is an assistant message.
        """

        # Step 1 – decide tool placement & clone messages
        self._check_message_tools(messages)
        self._check_none_content(messages)
        replaced = self.template.tool_policy.message_tools == "instead"
        self._tools = tools or next(
            (m["tools"] for m in messages if m.get("tools") and not replaced), None
        )
        self._has_tools = bool(self._tools)
        if self._global_policy.trim_content:
            messages = [self._trimmed(message) for message in messages]
        segments = self.template.segments
        if segments is not None and segments.text_parts == "separate_with_reasoning":
            messages = [self._separate_parts(message) for message in messages]
        work_messages = self._preprocess_messages(messages)
        self._boundary_idx = self._find_history_boundary(work_messages)
        work_messages, tools_raw, tools_block, insert_tools_idx = self._insert_tools(
            work_messages, tools
        )

        # Step 1b – build the skills section (system-only; no placement variation)
        skills_str = self._format_skills(skills)

        # Step 2 – encode each conversation turn to text tokens
        elements, roles, element_token_ids = self._encode_turns(
            work_messages, tools_raw, tools_block, skills_str, insert_tools_idx
        )

        # Step 2b – request options (RequestPolicy): after the last message
        request_text = self._request_text()
        if request_text:
            elements.append(request_text)
            roles.append(Role.SYSTEM)
            element_token_ids.append(None)

        # Step 3 – append generation prefix if needed
        if add_generation_prompt:
            self._maybe_add_generation_prompt(elements, roles)
            # Any appended generation-prompt element carries no generated ids.
            element_token_ids += [None] * (len(elements) - len(element_token_ids))

        # Concatenate the prompt (data marks stay in the elements for encoding)
        prompt = strip_marks("".join(elements))

        elements, mask_flags, element_token_ids = self._postprocess_elements(
            elements, roles, element_token_ids
        )
        return prompt, elements, mask_flags, element_token_ids

    def _request_text(self) -> str:
        """The text for this render's ``tool_choice`` / ``response_format``
        (``Template.request_policy``); empty without the policy."""
        policy = self.template.request_policy
        if policy is None:
            return ""
        segments = self.template.segments
        if segments is not None:
            schema = policy.schema_text(self.arguments.get("response_format"), self.template.name)
            if schema is not None:
                segments.check_template_text(schema, "response_format schema", self.template.name)
        return policy.text(self.arguments, self.template.name)

    def _check_none_content(self, messages: List[Dict]) -> None:
        """``GlobalPolicy.refuse_none_content``."""
        if not (self._global_policy and self._global_policy.refuse_none_content):
            return
        for index, message in enumerate(messages):
            if message.get("role") in ("user", "assistant") and "content" in message and message["content"] is None:
                raise ConversationError(
                    f"Template '{self.template.name}': message {index} ({message['role']}) has "
                    f"content None, which the official template writes as the text \"None\". "
                    f"Give \"\" for no content."
                )

    def _check_message_tools(self, messages: List[Dict]) -> None:
        """Refuse ``tools`` on a message where the official format does not read
        them (``ToolPolicy.message_tools``)."""
        mode = self.template.tool_policy.message_tools
        for index, message in enumerate(messages):
            if not message.get("tools"):
                continue
            role = message.get("role")
            if mode == "first" and index == 0 and role == "system":
                continue
            roles = message_tools_roles(self.template.extra_roles)
            if mode == "in_place" and role in roles:
                continue
            if mode == "instead" and role == "system":
                continue
            raise ConversationError(message_tools_refusal(self.template.name, mode, roles, index, role))

    def _insert_tools(self, messages: List[Dict], tools):
        """Clone *messages* and compute where (and how) the tool catalogue
        should be injected.

        Returns:
            work_messages : List[Dict]
                A deepcopy of the original *messages* so we never mutate caller data.
            tools_raw : Optional[str]
                The raw formatted tool catalogue (no section wrapping). Used to
                fill ``{tools}`` placeholders in ``user_template_with_tools`` where
                the template author already wraps the list.
            tools_block : Optional[str]
                The system-side block: ``tools_raw`` wrapped via ``tools_template``
                if the template defines one, else identical to ``tools_raw``. Fills
                the system_template's ``{tools}`` slot.
            insert_tools_idx : int
                Index of the *user* message that receives the catalogue, or -1 when
                no injection is required.
        """

        if tools:
            # ToolPolicy.text_from: text the caller passes in place of the list
            text_from = self.template.tool_policy.text_from
            if text_from is not None and self.arguments.get(text_from):
                tools_raw = self.arguments[text_from]
            else:
                tools_raw = self._format_tools_raw(tools)
            tools_block = self._wrap_tools_block(tools_raw)
            placement = self.template.tool_policy.placement
            insert_tools_idx = self._find_insert_tools_index(messages, placement)
        else:
            tools_raw = None
            tools_block = None
            insert_tools_idx = -1
        return messages, tools_raw, tools_block, insert_tools_idx

    def _format_tools_raw(self, tools) -> str:
        """Render the raw tool catalogue string (the inner list, no wrapping).

        When ``single_tool_template`` is set, wrap each tool individually and join;
        otherwise let the ``ToolPolicy.formatter`` produce the whole list in one shot.
        """
        policy = self.template.tool_policy
        formatter = resolve_by(policy.formatter, self.arguments)
        single = self.template.single_tool_template
        if single:
            items = []
            for tool in tools:
                formatted = policy.format_tools([tool], formatter)
                items.append(single.format(tool=formatted))
            text = "".join(items)
        else:
            text = policy.format_tools(tools, formatter)
        if self.template.segments is not None:
            self.template.segments.check_template_text(text, "tool list", self.template.name)
        return text

    def _wrap_tools_block(self, tools_raw: str) -> str:
        """Wrap the raw tool catalogue via ``tools_template`` for system-side placement.

        When ``tools_template`` is not set, the block is identical to the raw list.
        """
        if not self.template.tools_template:
            return tools_raw
        return self.template.tools_template.format(tools=tools_raw, **self._slots())

    def _format_skills(self, skills) -> str:
        """Render the skill catalogue string that fills the ``{skills}`` placeholder.

        Returns ``""`` when ``skills`` is empty or the template does not declare
        a ``skills_template`` — keeps the format() call total even for templates
        that have no skill awareness.
        """
        if not skills or not self.template.skills_template:
            return ""
        policy = self.template.skill_policy
        # Allow the template to override the policy's per-item template.
        if self.template.single_skill_template is not None:
            policy = dataclasses.replace(
                policy, single_skill_template=self.template.single_skill_template
            )
        inner = policy.format_skills(skills)
        return self.template.skills_template.format(skills=inner)

    def _encode_turns(
        self,
        work_messages: List[Dict],
        tools_raw: str,
        tools_block: str,
        skills_str: str,
        insert_tools_idx: int,
    ) -> Tuple[List[str], List[Role]]:
        """Convert every message dict into its textual representation while
        tracking roles for later masking logic.

        ``tools_block`` (wrapped) fills ``{tools}`` in the system template.
        ``tools_raw`` (unwrapped list) fills ``{tools}`` in ``user_template_with_tools``,
        whose template author handles the wrapping themselves.
        """

        elements: List[str] = []
        roles: List[Role] = []
        # Parallel to ``elements``: the model-generated token ids for an
        # assistant *content* element (splice source), or None for every other
        # element. Kept index-aligned with ``elements`` even when system/global
        # prefixes are inserted, because we append to both lists together.
        element_token_ids: List = []

        # Global prefix comes first (rarely used but must respect ordering)
        if self.template.global_policy and self.template.global_policy.prefix:
            elements.append(self._fill_slots(self.template.global_policy.prefix))
            roles.append(Role.SYSTEM)
            element_token_ids.append(None)

        for i, message in enumerate(work_messages):
            current_role = self._detect_role(message["role"])

            # --------------------------------------------------------------
            # Handle system message insertion on the very first turn
            # --------------------------------------------------------------
            if i == 0 and current_role == Role.SYSTEM and self._message_tools_instead(message) is not None:
                # Written as its tools, after the default system message
                if self.template.system_policy.use_system:
                    elements.append(self._encode_system_message_default(tools=tools_block, skills=skills_str))
                    roles.append(Role.SYSTEM)
                    element_token_ids.append(None)
                elements.append(self._message_tools_instead(message))
                roles.append(Role.SYSTEM)
                element_token_ids.append(None)
                continue
            if i == 0 and current_role == Role.SYSTEM:
                if self.template.system_policy.use_system:
                    # Tools attached to the system message itself stand in when
                    # none were passed for the whole conversation.
                    system_tools = (
                        tools_block
                        if tools_block is not None
                        else self._message_tools_block(message)
                    )
                    system_message = self._encode_system_message(
                        message["content"],
                        tools=system_tools,
                        skills=skills_str,
                        name=self._name(message),
                        message=message,
                    )
                    elements.append(system_message)
                    roles.append(Role.SYSTEM)
                    element_token_ids.append(None)
                # Whether inserted or not, we skip further handling of this
                # message because it's the (optional) system turn itself.
                continue
            elif i == 0 and current_role != Role.SYSTEM:
                if self.template.system_policy.use_system:
                    system_message = self._encode_system_message_default(
                        tools=tools_block, skills=skills_str
                    )
                    elements.append(system_message)
                    roles.append(Role.SYSTEM)
                    element_token_ids.append(None)
                # Do *not* `continue` – we still need to encode this first message.

            # --------------------------------------------------------------
            # Encode regular conversation turns
            # --------------------------------------------------------------
            if self._is_dropped_message(i, message):
                continue

            if current_role == Role.SYSTEM:
                instead = self._message_tools_instead(message)
                elements.append(instead if instead is not None else self._encode_later_system_message(i, message))
                roles.append(Role.SYSTEM)
                element_token_ids.append(None)

            elif current_role == Role.EXTRA:
                elements.append(
                    self.template.extra_roles[message["role"]].format(
                        content=self._data(self._content_text(message.get("content"))),
                        tools=self._message_tools_block(message) or "",
                    )
                )
                roles.append(Role.EXTRA)
                element_token_ids.append(None)

            elif current_role == Role.USER:
                if i == insert_tools_idx:
                    user_message = self._encode_user_message_with_tools(
                        message["content"], tools=tools_raw, name=self._name(message)
                    )
                else:
                    user_message = self._encode_user_message(
                        message["content"], name=self._name(message)
                    )
                elements.append(user_message)
                roles.append(Role.USER)
                element_token_ids.append(None)

            elif current_role == Role.ASSISTANT:
                tool_calls_str = message.get("tool_calls_str")
                token_ids = message.get("token_ids")
                if self.template.reasoning is not None:
                    reasoning = self.template.reasoning
                    history_dropped = i < self._boundary_idx and reasoning.drops_history(
                        self.arguments, self._has_tools
                    )
                    if history_dropped:
                        # The turn is rewritten without its reasoning, so ids
                        # sampled with it no longer match; encode it from text.
                        token_ids = None
                    parts = self._message_parts(message)
                    state = reasoning.state(
                        self.arguments,
                        before_boundary=i < self._boundary_idx,
                        has_tools=self._has_tools,
                        has_reasoning=bool(parts[0]),
                        is_last=i == len(work_messages) - 1,
                    )
                    assistant_message, split = self._encode_assistant_with_reasoning(
                        message, state, tool_calls_str, parts, spliced=token_ids is not None
                    )
                    self._splits[len(elements)] = split
                    self._turn_checks.append(
                        self._check_prefill(
                            i, state, parts, split, token_ids is not None, self._name(message)
                        )
                    )
                else:
                    assistant_message = self._encode_assistant_message(
                        content=message["content"],
                        tool_calls_str=tool_calls_str,
                    )
                    self._turn_checks.append(None)
                elements.append(assistant_message)
                roles.append(Role.ASSISTANT)
                # Carry the generated ids (if any) so _postprocess_elements can
                # attach them to the assistant *content* sub-element after split.
                element_token_ids.append(token_ids)

            elif current_role == Role.TOOL:
                if message.get("rendered"):
                    # Already written out by the tool-result policy.
                    tool_message = message["content"]
                else:
                    tool_message = self._encode_tool_message(message["content"])
                elements.append(tool_message)
                roles.append(Role.TOOL)
                element_token_ids.append(None)
            else:
                raise ConversationError(f"Invalid role: {message['role']}")

        return elements, roles, element_token_ids

    def _maybe_add_generation_prompt(self, elements: List[str], roles: List[Role]):
        """Append the generation prefix so the model knows to continue
        generating an assistant response."""

        generation_prefix, prefix = self._encode_generation_prompt()
        elements.append(generation_prefix)
        roles.append(Role.ASSISTANT_PREFIX)

    def _detect_role(self, role: str) -> Role:
        if role == "system":
            return Role.SYSTEM
        elif role == "user":
            return Role.USER
        elif role == "assistant":
            return Role.ASSISTANT
        elif role == "tool":
            return Role.TOOL
        elif role in (self.template.extra_roles or {}):
            return Role.EXTRA
        else:
            raise ConversationError(f"Invalid role: {role}")

    def _find_insert_tools_index(
        self, work_messages: List[Dict], placement: ToolPlacement
    ) -> int:
        insert_tools_idx = 0  # Default to insert tools at system message
        for i, message in enumerate(work_messages):
            if placement == ToolPlacement.SYSTEM:
                insert_tools_idx = 0
            elif placement == ToolPlacement.FIRST_USER:
                if message.get("role") == "user":
                    insert_tools_idx = i
                    break
            elif placement == ToolPlacement.LAST_USER:
                if message.get("role") == "user":
                    insert_tools_idx = i
            else:
                raise ValueError(f"Unhandled ToolPlacement: {placement}")
        return insert_tools_idx

    def _encode_later_system_message(self, index: int, message) -> str:
        """A system message after the first message: ``system_template`` filled
        with this message and the tools attached to it only, if
        ``system_message_anywhere``; otherwise an error."""
        if not self.template.system_policy.system_message_anywhere:
            raise ConversationError(
                f"Template '{self.template.name}' only accepts a system "
                f"message at the start of the conversation (message {index})."
            )
        # The text names no message, so Python's default filter shows it once per template.
        warnings.warn(
            f"Template '{self.template.name}': a system message that is not the first "
            f"message is written as the official template does, but models are rarely "
            f"trained on this, so its behaviour is undefined.",
            UserWarning,
        )
        system_template = self.template.system_template
        values = {
            field: ""
            for _, field, _, _ in string.Formatter().parse(system_template)
            if field is not None
        }
        values["system_message"] = self._data(self._content_text(message.get("content")))
        if "name" in values:
            values["name"] = self._name(message)
        if "tools" in values:
            # Tools attached to this message itself (never the conversation's).
            values["tools"] = self._message_tools_block(message) or ""
        fields = [f for f in self.template.system_policy.message_fields or {} if message.get(f)]
        if fields:
            raise ConversationError(
                f"Template '{self.template.name}' writes {fields!r} only for the first "
                f"system message (message {index})."
            )
        return system_template.format(**values)

    def _encode_system_message_default(self, tools=None, skills="") -> str:
        logger.debug(
            f"[Template] Encoding system message default for template: {self.template.name}"
        )
        if not self.template.system_policy.use_system_without_system_message:
            if tools is None:
                return ""
            else:
                # If tools are provided, use the system message with tools
                pass

        if self.template.system_policy.content_processor is not None:
            system_message = self.template.system_policy.content_processor(
                self.template.system_message, tools=tools
            )
        else:
            system_message = self.template.system_message

        return self._format_system_template(
            system_message,
            tools=tools,
            skills=skills,
            system_template=self.template.default_system_template,
        )

    def _encode_system_message(self, content, tools=None, skills="", name="", message=None) -> str:
        # Handle both string content and list content formats
        logger.debug(
            f"[Template] Encoding system message for template: {self.template.name}"
        )
        # SystemPolicy.default_when_empty: written like the default message
        default = self.template.system_policy.default_when_empty and not content
        system_message = self.template.system_message if default else self._content_text(content)

        if self.template.system_policy.content_processor is not None:
            system_message = self.template.system_policy.content_processor(
                system_message, tools=tools
            )

        return self._format_system_template(
            (system_message if default else self._data(system_message)) + self._system_fields(message),
            tools=tools,
            skills=skills,
            system_message_given=True,
            name=name,
        )

    def _system_fields(self, message) -> str:
        """The first system message's fields as ``SystemPolicy.message_fields``
        writes them."""
        text = ""
        for field, template in (self.template.system_policy.message_fields or {}).items():
            value = (message or {}).get(field)
            if not value:
                continue
            if not isinstance(value, str):
                raise ConversationError(
                    f"Template '{self.template.name}': the system message's {field!r} "
                    f"must be a string, got {value!r}."
                )
            text += fill(template, value=self._data(value))
        return text

    def _format_system_template(
        self,
        system_message: str,
        tools=None,
        skills: str = "",
        system_template: str = None,
        system_message_given: bool = False,
        name: str = "",
    ) -> str:
        """Apply ``system_template`` (or the given override), passing ``tools=`` /
        ``skills=`` so templates that opt in to the placeholders get them filled.
        ``str.format()`` silently ignores extra kwargs, so templates without those
        placeholders are fine. ``system_message_given``: the conversation starts
        with a system message (rather than using the template's default).
        """
        policy = self.template.system_policy
        system_template = system_template or self.template.system_template
        values = dict(
            system_message=system_message,
            tools=tools if tools is not None else "",
            skills=skills,
            name=name,
            **self._slots(),
        )
        if policy.separator is not None:
            return policy.join_sections(system_template, values, system_message_given)
        with_tools = policy.system_message_with_tools
        if with_tools and tools and system_message:
            values["system_message"] = with_tools.format(system_message=system_message)
        return system_template.format(**values)

    def _encode_user_message_with_tools(self, content, tools: str, name: str = "") -> str:
        # String or list content (list(None) raises, as before)
        text = content if isinstance(content, str) else self._content_text(list(content))

        text = self._data(text)
        if self.template.user_template_with_tools:
            user_message = self.template.user_template_with_tools.format(
                content=text, tools=tools, name=name
            )
        else:
            user_message = self.template.user_template.format(content=text, name=name)
        return user_message

    def _encode_user_message(self, content, name: str = "") -> str:
        # String or list content (list(None) raises, as before)
        text = content if isinstance(content, str) else self._content_text(list(content))
        user_message = self.template.user_template.format(content=self._data(text), name=name)
        return user_message

    # ------------------------------------------------------------------
    # Reasoning policy support
    # ------------------------------------------------------------------
    def _strict(self) -> bool:
        """Whether the template's declared input requirements are enforced."""
        return bool(self.arguments.get("strict", True))

    def _slots(self) -> Dict[str, str]:
        """Argument-driven placeholders and their current text. A slot's value
        depends only on template arguments, never on message content."""
        slots = {}
        if self.template.reasoning is not None:
            # From the reasoning policy's Effort(text=...).
            slots["effort_text"] = self.template.reasoning.effort_text(self.arguments)
        tool_call_policy = resolve_by(self.template.tool_call_policy, self.arguments)
        if tool_call_policy is not None:
            # How to write a call in the format currently selected.
            slots["call_instructions"] = tool_call_policy.instructions
        return slots

    def _fill_slots(self, text: str) -> str:
        for name, value in self._slots().items():
            text = text.replace("{" + name + "}", value)
        return text

    def _is_dropped_message(self, index: int, message: Dict) -> bool:
        """Whether a whole message is removed as dropped history (a ``Drop``
        policy may name roles that go along with the earlier reasoning)."""
        reasoning = self.template.reasoning
        return (
            reasoning is not None
            and isinstance(reasoning.history, Drop)
            and message.get("role") in reasoning.history.also_drop_roles
            and index < self._boundary_idx
            and reasoning.drops_history(self.arguments, self._has_tools)
        )

    def _find_history_boundary(self, work_messages: List[Dict]) -> int:
        """Index of the last message that starts the current turn (normally the
        last user message). Assistant turns before it are "earlier turns" for a
        ``Drop`` history policy. -1 when there is no such policy or message."""
        reasoning = self.template.reasoning
        if reasoning is None or not isinstance(reasoning.history, Drop):
            return -1
        if reasoning.history.through_last_answer:
            # Drop.through_last_answer: the turn after the last plain answer
            for idx in range(len(work_messages) - 1, -1, -1):
                message = work_messages[idx]
                if message.get("role") == "assistant" and not message.get("tool_calls"):
                    return idx + 1
            return -1
        for idx in range(len(work_messages) - 1, -1, -1):
            if work_messages[idx].get("role") in reasoning.history.boundary_roles:
                return idx
        return -1

    def _message_parts(self, message: Dict) -> Tuple[str, object, str]:
        """A message's ``(reasoning, recorded effort level, content text)``,
        with the reasoning trimmed when the template trims content."""
        text, level, content = self._raw_message_parts(message)
        if self._global_policy.trim_content:
            text = text.strip()
        return text, level, content

    def _raw_message_parts(self, message: Dict) -> Tuple[str, object, str]:
        """A message's ``(reasoning, recorded effort level, content text)``.

        The reasoning is the first field in ``reasoning_fields(aliases)`` that
        holds a string: by default ``reasoning_content``, its common alias
        ``reasoning``, then the native fields that also record the effort level
        (``Aliases.message_effort``). Without any field, reasoning written inline
        in the content is taken out of it when the policy names ``inline_tags``.
        """
        content = self._content_text(message.get("content"))
        aliases = self.template.aliases
        fields = list(reasoning_fields(aliases))
        for index, field in enumerate(fields):
            if isinstance(message.get(field), str):
                if message[field] == "" and aliases is not None and aliases.empty_reasoning == "refuse":
                    later = [
                        f for f in fields[index + 1:] if isinstance(message.get(f), str) and message[f] != ""
                    ]
                    if later:
                        raise ConversationError(empty_reasoning_refusal(field, later[0]))
                if aliases is not None and field in aliases.message_effort:
                    return message[field], aliases.message_effort[field], content
                return message[field], self._recorded_level(message, aliases), content
        inline, content = self.template.reasoning.split_inline(content)
        if inline is None and self.template.reasoning.require_reasoning and self._strict():
            raise ConversationError(
                f"Assistant message has no reasoning: provide one of {fields} as a string "
                f"(an empty string is allowed), or render with strict=False."
            )
        return inline or "", self._recorded_level(message, aliases), content

    def _recorded_level(self, message: Dict, aliases) -> object:
        """The level a turn records in its ``reasoning_effort`` field, for a turn
        whose reasoning is not in a native field. A template whose effort sets
        ``message_field=False`` does not read the field: it refuses it, or with
        ``strict=False`` ignores it."""
        level = message.get("reasoning_effort")
        effort = self.template.reasoning.effort
        if level is None or effort is None or effort.message_field:
            return level
        if self._strict():
            native_fields = list(aliases.message_effort) if aliases is not None else []
            raise ConversationError(effort.message_field_refusal(self.template.name, native_fields))
        return None

    def _assistant_head(self, name: str = "") -> str:
        """The assistant brick's text before ``{think_block}`` (the role header),
        with ``name`` (from ``_name``) filling ``{name}``."""
        return self.template.assistant_template.split("{think_block}")[0].replace("{name}", name)

    def _name(self, message: Dict) -> str:
        """``name_template`` filled with the message's name; "" when the message
        has none or the template writes no names."""
        template = self.template.name_template
        name = message.get("name")
        if template is None or not name:
            return ""
        return template.replace("{name}", self._data(self._attribute(name)))

    def _attribute(self, value) -> str:
        """Message data written inside a tag attribute
        (``GlobalPolicy.attribute_escape``)."""
        escape = self._global_policy.attribute_escape
        return escape(value) if escape is not None else str(value)

    def _encode_assistant_with_reasoning(
        self,
        message: Dict,
        state: str,
        tool_calls_str: str = None,
        parts: Tuple[str, object, str] = None,
        spliced: bool = False,
    ) -> Tuple[str, Tuple[str, str, str]]:
        """Encode an assistant turn under the reasoning policy.

        Returns the full text and its ``(prefix, content, suffix)`` split, where
        ``prefix`` is the masked part: the role header plus whatever prefill the
        model would have been handed for a turn in this ``state``.
        """
        reasoning = self.template.reasoning
        text, recorded_level, content = parts or self._message_parts(message)
        level = reasoning.message_level(recorded_level)
        if state == SHOWN:
            think_block = reasoning.block(
                self._data(text.strip(reasoning.strip) if reasoning.strip else text), level
            )
            prefill = reasoning.prefill_on(level)
        elif state == DROPPED:
            think_block = prefill = reasoning.leaves()
        else:
            assert state == OFF
            think_block = prefill = reasoning.off
        if state != DROPPED and reasoning.strip:
            content = content.lstrip(reasoning.strip)
        if self.template.assistant_policy.content_processor is not None:
            content = self.template.assistant_policy.content_processor(content)

        if message.get("tool_calls") and self.template.tool_call_policy is not None:
            # Re-render now that the turn's final content is known (some formats
            # separate the calls from the content only when there is content).
            tool_calls_str = self._render_tool_calls(
                message["tool_calls"], has_content=bool(content)
            )

        name = self._name(message)
        assistant_message = self.template.assistant_template.format(
            think_block=think_block,
            content=self._data(content),
            tool_calls=tool_calls_str if tool_calls_str else "",
            name=name,
        )
        head = self._assistant_head(name)
        trained, suffix = self._split_at_stop_word(assistant_message[len(head + prefill):])
        if spliced:
            # Sampled ids continue the prompt the model was actually given, which
            # the arguments decide (not how the stored message happens to look).
            prefill = (
                reasoning.prefill_on(level)
                if self.arguments["enable_thinking"]
                else reasoning.off
            )
        return assistant_message, (head + prefill, trained, suffix)

    def _check_prefill(self, index, state, parts, split, spliced: bool, name: str = ""):
        """Compare a turn's masked prefill with the one the arguments imply.

        Only turns written with their own think block (or the ``off`` form) are
        compared. A turn whose think block the template leaves out of history is
        skipped: that rewrite is the template's own behaviour, not something a
        different argument would fix. Spliced turns are prefixed by the
        generation prompt by construction.
        """
        if spliced or state == DROPPED:
            return None
        reasoning = self.template.reasoning
        level = reasoning.message_level(parts[1])
        expected = (
            reasoning.prefill_on(level)
            if self.arguments["enable_thinking"]
            else reasoning.off
        )
        actual = split[0][len(self._assistant_head(name)):]
        if expected == actual:
            return None
        return dict(
            message_index=index,
            has_reasoning=state == SHOWN,
            enable_thinking=self.arguments["enable_thinking"],
            expected=expected,
            actual=actual,
        )

    def _split_at_stop_word(self, content_suffix: str) -> Tuple[str, str]:
        """Split text that follows an assistant prefix into the trained content
        (through the first stop word) and the masked remainder."""
        for stop_word in self.template.stop_words:
            if stop_word in content_suffix:
                end = content_suffix.index(stop_word) + len(stop_word)
                return content_suffix[:end], content_suffix[end:]
        return content_suffix, ""

    def _split_element(self, index: int, element: str) -> Tuple[str, str, str]:
        """(prefix, content, suffix) of the assistant element at ``index``."""
        split = getattr(self, "_splits", {}).get(index)
        if split is not None:
            return split
        return self._split_assistant_message(element)

    def _encode_assistant_message(self, content, tool_calls_str=None) -> str:
        if isinstance(content, str):
            text = content
        else:
            if content is None or len(content) != 1:
                raise ConversationError("Assistant message must have exactly one content part")
            text = content[0]["text"]

        if self.template.assistant_policy.content_processor is not None:
            text = self.template.assistant_policy.content_processor(text)
        text = self._data(text)

        if "{tool_calls}" in self.template.assistant_template:
            assistant_message = self.template.assistant_template.format(
                content=text, tool_calls=tool_calls_str if tool_calls_str else ""
            )
        else:
            assistant_message = self.template.assistant_template.format(content=text)

        logger.debug(
            f"[Template] tool_calls_str: {tool_calls_str}, assistant_message: {assistant_message}"
        )

        return assistant_message

    def _encode_tool_message(self, content) -> str:
        """
        Encode the tool message. By default, we use "observations" as placeholder for parallel tool calls and "observation" for single tool call.
        """
        # We have already preprocessed the messages, so content should be a string
        assert isinstance(content, str), (
            f"Content should be a string, but got {type(content)}"
        )

        if "{observations}" in self.template.observations_template:
            tool_message = self.template.observations_template.format(observations=content)
        else:
            tool_message = self.template.observations_template.format(observation=content)
        return tool_message

    def _encode_generation_prompt(self) -> str:
        if self.template.reasoning is not None:
            # Role header + the prefill chosen by the arguments (thinking on/off,
            # effort). ``{think_prefill}`` marks where it goes in an explicit
            # generation prompt; without one it follows the role header.
            prefill = self.template.reasoning.generation_prefill(self.arguments)
            if self.template.generation_prompt:
                generation_prompt = self.template.generation_prompt.replace(
                    "{think_prefill}", prefill
                )
            else:
                generation_prompt = self._assistant_head() + prefill
            return generation_prompt, generation_prompt

        # Use generation prompt if it is set
        if "{content}" in self.template.assistant_template:
            prefix = self.template.assistant_template.split("{content}")[0]
            if self.template.generation_prompt:
                generation_prompt = self.template.generation_prompt
            else:
                generation_prompt = prefix
        else:
            raise ValueError(
                f"Assistant template {self.template.assistant_template} does not contain {{content}}"
            )

        return generation_prompt, prefix

    def _split_assistant_message(self, assistant_message: str) -> List[str]:
        # Split the assistant message into generation prefix, content, and generation suffix
        generation_prefix, prefix = self._encode_generation_prompt()
        assert assistant_message.startswith(prefix), (
            f"Assistant message {assistant_message} does not start with {prefix}"
        )
        content_suffix = assistant_message[len(prefix) :]
        content = content_suffix
        suffix = ""
        for stop_word in self.template.stop_words:
            if stop_word in content_suffix:
                stop_word_index = content_suffix.index(stop_word)
                content = content_suffix[: stop_word_index + len(stop_word)]
                suffix = content_suffix[stop_word_index + len(stop_word) :]
                break
        return prefix, content, suffix

    def _assistant_glue(self):
        """The template's structural glue around assistant-generated content,
        as ``(leading, trailing)`` strings, discovered by a one-time sentinel
        probe -- never from any generated ``token_ids``.

        ``leading`` is text the template places *before* the model output inside
        the trained content span (e.g. the base Qwen template fuses a role
        separator ``"\\n"`` there); ``trailing`` is the content span's tail
        *starting at the turn terminator* (e.g. ``"<|im_end|>"``). The encoder
        prepends ``leading``, uses the generated ids verbatim, and appends
        ``trailing`` minus its leading terminator (matched by id). Cached on the
        template so the (pure string) probe runs once.
        """
        # get_template() hands out a fresh copy() of a base template per call, so
        # an instance attribute would be re-probed every conversation. Key a
        # module-level cache by the fields that determine the glue instead, so
        # every copy (and every render) shares one probe.
        reasoning = self.template.reasoning
        key = (
            self.template.name,
            self.template.assistant_template,
            tuple(self.template.stop_words or ()),
            reasoning.think_block if reasoning is not None else None,
        )
        cached = _ASSISTANT_GLUE_CACHE.get(key)
        if cached is not None:
            return cached
        sentinel = "chatbricks_content_sentinel"
        leading, trailing = "", ""
        try:
            if reasoning is not None:
                # The parts are given directly: this is a probe of the template's
                # glue, not a message, so input requirements do not apply to it.
                _asst, (_prefix, content, _suffix) = self._encode_assistant_with_reasoning(
                    {"content": sentinel}, SHOWN, parts=("", None, sentinel)
                )
            else:
                asst = self._encode_assistant_message(sentinel)
                _prefix, content, _suffix = self._split_assistant_message(asst)
            idx = content.find(sentinel)
            if idx != -1:
                leading = strip_marks(content[:idx])
                trailing = strip_marks(content[idx + len(sentinel):])
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                "[chat-bricks] assistant-glue probe failed for %s (%s); "
                "token_ids splice will add no surrounding glue.",
                self.template.name,
                e,
            )
        _ASSISTANT_GLUE_CACHE[key] = (leading, trailing)
        return leading, trailing

    def _spliced_prefix(self, split_prefix: str) -> str:
        """The masked text that precedes spliced ``token_ids`` for an assistant turn.

        Sampled ids are, by definition, the model's continuation of the generation
        prompt it was given, so the prefix of a spliced turn is that generation
        prompt -- not the assistant-template prefix, which some templates define
        differently (e.g. the base Qwen template fuses the role separator into the
        content slot). Renderers whose ``_split_assistant_message`` already returns a
        generation-aware prefix override this to keep it.
        """
        if self.template.reasoning is not None:
            # The per-turn prefix already is the prompt this turn was sampled from.
            return split_prefix
        generation_prompt, _prefix = self._encode_generation_prompt()
        return generation_prompt

    def _postprocess_elements(
        self, elements: List[str], roles, element_token_ids=None
    ) -> List[str]:
        # ``element_token_ids`` is parallel to ``elements``: the generated ids
        # for an assistant turn (splice source) or None. When absent, behave
        # exactly as before (all None → pure text encoding downstream).
        if element_token_ids is None:
            element_token_ids = [None] * len(elements)

        # Flag non-assistant messages
        new_elements = []
        mask_flags = []
        for i, element in enumerate(elements):
            if roles[i] == Role.ASSISTANT:
                new_elements.append(element)
                mask_flags.append(False)
            else:
                new_elements.append(element)
                mask_flags.append(True)

        # return new_elements, mask_flags

        # merge non-assistant messages and handle the generation prefix and suffixes
        merged_elements = []
        merged_mask_flags = []
        # Parallel to ``merged_elements``: only an assistant *content* sub-element
        # carries the turn's generated ids; every prefix/suffix/merged-context
        # element carries None (deterministic template glue, encoded as text).
        merged_element_token_ids = []

        for i, (element, mask_flag) in enumerate(zip(new_elements, mask_flags)):
            if i == 0:
                prev_element = element
                prev_mask_flag = mask_flag
                continue
            else:
                if prev_mask_flag == mask_flag:
                    # Both previous and current elements are assistant messages
                    if not mask_flag:
                        prefix, content, suffix = self._split_element(i, element)
                        _ids = element_token_ids[i]
                        if _ids is not None:
                            # Spliced turn: the sampled ids continue the generation
                            # prompt the model was given, so that prompt is the masked
                            # prefix and nothing sits between it and the ids.
                            prefix = self._spliced_prefix(prefix)
                        merged_elements.append(prefix)
                        merged_mask_flags.append(True)
                        merged_element_token_ids.append(None)
                        merged_elements.append(content)
                        merged_mask_flags.append(False)
                        _lead, _trail = self._assistant_glue()
                        merged_element_token_ids.append(
                            (_ids, "", _trail) if _ids is not None else None
                        )
                        prev_element = suffix
                        prev_mask_flag = True  # We need to mask the suffix
                    # Both previous and current elements are non-assistant messages
                    else:
                        prev_element += element
                        prev_mask_flag = True
                else:
                    # Previous element is not assistant message, but the current one is
                    if not mask_flag:
                        prefix, content, suffix = self._split_element(i, element)
                        _ids = element_token_ids[i]
                        if _ids is not None:
                            prefix = self._spliced_prefix(prefix)  # see above
                        prev_element += prefix
                        prev_mask_flag = True
                        merged_elements.append(prev_element)
                        merged_mask_flags.append(prev_mask_flag)
                        merged_element_token_ids.append(None)
                        merged_elements.append(content)
                        merged_mask_flags.append(False)
                        _lead, _trail = self._assistant_glue()
                        merged_element_token_ids.append(
                            (_ids, "", _trail) if _ids is not None else None
                        )
                        prev_element = suffix
                        prev_mask_flag = True
                    # Previous element is assistant message, but the current one is not
                    else:
                        prev_element += element
                        prev_mask_flag = True
        if prev_element != "":
            merged_elements.append(prev_element)
            merged_mask_flags.append(prev_mask_flag)
            merged_element_token_ids.append(None)
        return merged_elements, merged_mask_flags, merged_element_token_ids


class HFRenderer(Renderer):
    def __init__(self, template: "HFTemplate"):
        super().__init__(template)
        self._assistant_glue_cache = None
        self._warned_history_rewrite = False

    def _assistant_glue(self):
        """``(leading, trailing)`` structural glue around assistant content for
        this HF chat template, discovered by a one-time sentinel probe.

        Render a throwaway assistant turn with a sentinel body, isolate the
        assistant content element (the diff after the generation prompt, using
        the same prefix-diff HFRenderer uses elsewhere), and read off the text
        before the sentinel (leading) and from the sentinel onward (trailing,
        which starts at the turn terminator). Never references any generated
        token_ids; hardcodes no terminator string. Cached (one per HFTemplate).
        """
        if self._assistant_glue_cache is not None:
            return self._assistant_glue_cache
        # get_template() rebuilds an HFTemplate (and this renderer) per batch;
        # the module-level cache keyed by model name keeps the probe to once
        # per process instead of once per batch.
        key = ("hf", self.template.name)
        cached = _ASSISTANT_GLUE_CACHE.get(key)
        if cached is not None:
            self._assistant_glue_cache = cached
            return cached
        sentinel = "chatbricks_content_sentinel"
        leading, trailing = "", ""
        # Some templates refuse an assistant message without a reasoning field
        # (K2-Horizon raises "Assistant message is missing a thinking field");
        # for those the probe is repeated with an empty ``reasoning_content``.
        # Without it the probe fails, the glue stays empty, and a spliced turn
        # that was cut at the token limit is left without its terminator.
        probes = (
            {"role": "assistant", "content": sentinel},
            {"role": "assistant", "content": sentinel, "reasoning_content": ""},
        )
        error = None
        for assistant in probes:
            try:
                probe = [{"role": "user", "content": "probe"}, assistant]
                with_asst = self.template.tokenizer.apply_chat_template(
                    probe, tokenize=False, add_generation_prompt=False
                )
                gen = self.template.tokenizer.apply_chat_template(
                    probe[:1], tokenize=False, add_generation_prompt=True
                )
            except Exception as e:
                error = e
                continue
            error = None
            content_elem = with_asst[self._find_prefix_length(gen, with_asst):]
            idx = content_elem.find(sentinel)
            if idx != -1:
                leading = content_elem[:idx]
                trailing = content_elem[idx + len(sentinel):]
            break
        if error is not None:
            logger.warning(
                "[chat-bricks] assistant-glue probe failed for %s (%s); "
                "token_ids splice will add no surrounding glue.",
                self.template.name,
                error,
            )
        self._assistant_glue_cache = (leading, trailing)
        _ASSISTANT_GLUE_CACHE[key] = (leading, trailing)
        return leading, trailing


    def _find_prefix_length(self, text1: str, text2: str) -> int:
        """Find the length of the longest common prefix between two strings."""
        min_len = min(len(text1), len(text2))
        for i in range(min_len):
            if text1[i] != text2[i]:
                return i
        return min_len

    def _render_message_turn(
        self,
        messages: List[Dict],
        turn_idx: int,
        prev_prompt: str,
        tools: List[Dict] = None,
        **kwargs,
    ) -> Tuple[str, str, bool]:
        """Render a single message turn and extract new content.

        Args:
            messages: All messages
            turn_idx: Index of current turn to render
            prev_prompt: Previous prompt (may include gen prompt if prev_has_gen_prompt is True)
            prev_has_gen_prompt: Whether prev_prompt ends with a generation prompt
            tools: Tools to include (only used for first turn)
            **kwargs: Additional kwargs for apply_chat_template

        Returns:
            current_prompt: The rendered prompt up to this turn (without gen prompt)
            new_element: The new content added in this turn (empty string if none)
            is_assistant: Whether this turn is an assistant message
        """
        current_messages = messages[: turn_idx + 1]
        current_tools = tools

        # Always render without gen prompt to get clean content
        # When prev_has_gen_prompt is True, prev_prompt includes the gen prompt (assistant prefix),
        # so comparing prev_prompt to current_prompt will correctly extract only the content
        current_prompt = self.template.tokenizer.apply_chat_template(
            current_messages,
            tokenize=False,
            tools=current_tools,
            add_generation_prompt=False,
            **kwargs,
        )

        # Extract new content: difference between prev_prompt and current_prompt
        # If prev_has_gen_prompt, prev_prompt ends with gen prompt, so we get content after it
        # Otherwise, we get the full new turn content
        prefix_len = self._find_prefix_length(prev_prompt, current_prompt)
        is_assistant = messages[turn_idx].get("role") == "assistant"
        if prefix_len < len(prev_prompt) and not is_assistant:
            # The template rewrote history that was already emitted (Qwen3-style
            # templates drop the reasoning of earlier assistant turns once a later
            # user query appears). A plain diff would then re-emit part of the
            # earlier turn inside this element. Isolate this turn's own text
            # instead; the previously emitted elements stay as they were (spliced
            # ids are unaffected; text-path assistant turns keep the reasoning the
            # model actually produced).
            new_element = self._render_turn_delta_by_repeat(
                messages, turn_idx, current_prompt, tools, **kwargs
            )
            if not self._warned_history_rewrite:
                self._warned_history_rewrite = True
                logger.warning(
                    "[chat-bricks] template %s rewrote earlier turns when message %d "
                    "(%s) was appended; rendering that turn by isolation. Earlier "
                    "assistant elements keep their originally rendered text.",
                    self.template.name, turn_idx, messages[turn_idx].get("role"),
                )
        else:
            new_element = current_prompt[prefix_len:]
        return current_prompt, new_element, is_assistant

    def _render_turn_delta_by_repeat(
        self, messages, turn_idx, current_prompt, tools=None, **kwargs
    ) -> str:
        """This turn's rendered text, isolated by rendering the turn twice.

        With the same message appended once more, both renders share the same
        history (the duplicate is what moves any "last query" bookkeeping), so the
        second copy's delta is exactly the turn's own rendering, which must also be
        the tail of ``current_prompt``.
        """
        once = messages[: turn_idx + 1]
        twice = once + [messages[turn_idx]]
        rendered_twice = self.template.tokenizer.apply_chat_template(
            twice, tokenize=False, tools=tools, add_generation_prompt=False, **kwargs
        )
        role = messages[turn_idx].get("role")
        if not rendered_twice.startswith(current_prompt):
            raise ConversationError(
                f"[chat-bricks] cannot isolate turn {turn_idx} ({role}) for template "
                f"{self.template.name}: repeating the message changed the rendering of "
                "earlier turns."
            )
        delta = rendered_twice[len(current_prompt):]
        if not delta or not current_prompt.endswith(delta):
            raise ConversationError(
                f"[chat-bricks] cannot isolate turn {turn_idx} ({role}) for template "
                f"{self.template.name}: the repeated message does not render as a suffix "
                "of the conversation."
            )
        return delta

    def _add_generation_prompt(
        self,
        messages: List[Dict],
        turn_idx: int,
        current_prompt: str,
        tools=None,
        **kwargs,
    ) -> Tuple[str, str]:
        """Add generation prompt after a turn if the next turn is assistant.

        Returns:
            gen_prompt: The prompt with generation prompt added
            gen_element: The generation prompt element to add (empty string if none)
        """
        current_messages = messages[: turn_idx + 1]
        current_tools = tools

        gen_prompt = self.template.tokenizer.apply_chat_template(
            current_messages,
            tokenize=False,
            tools=current_tools,
            add_generation_prompt=True,
            **kwargs,
        )
        prefix_len = self._find_prefix_length(current_prompt, gen_prompt)
        gen_element = gen_prompt[prefix_len:]
        return gen_prompt, gen_element

    def render(
        self,
        messages: List[Dict],
        tools=None,
        add_generation_prompt: bool = False,
        **kwargs,
    ) -> Tuple[str, List[str], List[bool]]:
        """
        Render the HF template by progressively rendering messages to identify
        elements and their mask flags.

        Only renders at key boundaries:
        - Before assistant turns (to get generation prompts)
        - At assistant turns (to get assistant content)
        This handles templates that combine successive messages (e.g., tool messages)
        and reduces computation.

        Returns:
            prompt: The final prompt string
            elements: The list of string *elements* that compose the prompt
            mask_flags: The list of mask flags for the elements. True if the element is a non-assistant message, False if the element is an assistant message.
        """
        if not messages:
            prompt = self.template.tokenizer.apply_chat_template(
                [],
                tokenize=False,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
            return (
                prompt,
                [prompt],
                [True],
                [None],
            )  # Generation prompt or empty prompt is masked

        elements: List[str] = []
        mask_flags: List[bool] = []
        # Parallel to ``elements``: generated ids for an assistant content
        # element (splice source), None for every non-assistant / glue element.
        element_token_ids: List = []
        prev_prompt = ""
        # prev_has_gen_prompt = False

        # Only render at key boundaries:
        # 1. Before assistant turns (to get generation prompts)
        # 2. At assistant turns (to get assistant content)
        # 3. At the last turn (to capture content after last assistant, e.g., tool messages)
        # This handles templates that combine successive messages (e.g., tool messages)
        assistant_indices = [
            i for i, msg in enumerate(messages) if msg.get("role") == "assistant"
        ]
        render_indices = set()

        # Add indices: assistant turns and turns before assistant turns
        for idx in assistant_indices:
            render_indices.add(idx)  # Assistant turn itself
            if idx > 0:
                render_indices.add(idx - 1)  # Turn before assistant

        # Add last turn if not already covered (to capture tool messages after last assistant)
        if messages and len(messages) - 1 not in render_indices:
            render_indices.add(len(messages) - 1)

        # Process only at key boundaries (in order)
        for i in sorted(render_indices):
            # is_assistant = messages[i].get("role") == "assistant"
            next_is_assistant = (
                i + 1 < len(messages) and messages[i + 1].get("role") == "assistant"
            )

            # Render this turn and extract new content
            current_prompt, new_element, turn_is_assistant = self._render_message_turn(
                messages, i, prev_prompt, tools, **kwargs
            )

            # Add new content element
            if new_element:
                elements.append(new_element)
                mask_flags.append(
                    not turn_is_assistant
                )  # True for non-assistant, False for assistant
                # Attach the generated ids only to an assistant content element,
                # paired with the template's structural glue (leading text +
                # trailing tail from the terminator) so the encoder can stitch by
                # token id without inspecting the (possibly re-serialized) text.
                _ids = messages[i].get("token_ids") if turn_is_assistant else None
                if _ids is not None:
                    # The generation prompt was emitted as its own masked element right
                    # before this turn, and the sampled ids continue it verbatim, so no
                    # leading glue may be inserted. (The sentinel probe's ``leading`` is
                    # mode-dependent -- for a thinking template it is the empty-think
                    # closer -- and was wrong for a thinking-on sample.) Only the
                    # post-terminator glue is taken from the probe.
                    _lead, _trail = self._assistant_glue()
                    element_token_ids.append((_ids, "", _trail))
                else:
                    element_token_ids.append(None)

            # If next turn is assistant, add generation prompt
            if next_is_assistant:
                gen_prompt, gen_element = self._add_generation_prompt(
                    messages, i, current_prompt, tools, **kwargs
                )
                if gen_element:
                    elements.append(gen_element)
                    mask_flags.append(True)  # Generation prompt is masked
                    element_token_ids.append(None)
                prev_prompt = gen_prompt
                # prev_has_gen_prompt = True
            else:
                prev_prompt = current_prompt
                # prev_has_gen_prompt = False

        # Handle final generation prompt for inference
        if add_generation_prompt:
            gen_prompt = self.template.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                tools=tools,
                add_generation_prompt=True,
                **kwargs,
            )
            prefix_len = self._find_prefix_length(prev_prompt, gen_prompt)
            gen_element = gen_prompt[prefix_len:]
            if gen_element:
                elements.append(gen_element)
                mask_flags.append(True)
                element_token_ids.append(None)
            final_prompt = gen_prompt
        else:
            # Render final prompt with all messages and tools to ensure tools are included
            final_prompt = self.template.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                tools=tools,
                add_generation_prompt=False,
                **kwargs,
            )

        return final_prompt, elements, mask_flags, element_token_ids
