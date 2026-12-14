# Defer annotation evaluation so the type-only ``PreTrainedTokenizer`` import
# stays under TYPE_CHECKING; ``AutoTokenizer`` is imported lazily where used.
# Both pull transformers -> torch (~5s), which a bare ``import chat_bricks`` must
# not pay for.
from __future__ import annotations

import dataclasses
import logging
from collections import defaultdict
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Union

from ..errors import ConversationError, content_part_type
from ..policies import (Aliases, Argument, AssistantPolicy, By, GlobalPolicy,
                        PrefillMismatchError, ReasoningPolicy, SkillPolicy, SystemPolicy,
                        TemplateArgumentError, ToolCallPolicy, ToolPolicy,
                        ToolResultPolicy, resolve_arguments)
from ..policies.segments import encode_pieces, strip_marks
from .jinja_generator import JinjaGenerator
from .renderer import Renderer

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def _require_torch():
    """Lazy-import torch with a friendly error pointing to the [train] extra."""
    try:
        import torch
        return torch
    except ImportError as e:
        raise ImportError(
            "chat-bricks tensor outputs (return_tensors='pt') require torch. "
            "Install with: pip install 'chat-bricks[train]'"
        ) from e


def _glue_ids(tokenizer, text: str, segments=None):
    """Tokenize a constant template glue string, memoized per tokenizer.

    Glue strings (``leading`` / ``trailing``) are template constants, so their
    ids are the same for every assistant turn of every conversation. Under
    massive encoding, re-tokenizing them per turn is pure waste; memoize on the
    tokenizer object (ties cache lifetime to the tokenizer, so two tokenizers
    can never collide the way an ``id()``-keyed dict could). Falls back to a
    plain encode if the tokenizer refuses attribute assignment.
    """
    if not text:
        return []

    def encode():
        if segments is not None:
            return encode_pieces(tokenizer, segments, text)
        return tokenizer.encode(text, add_special_tokens=False)

    cache = getattr(tokenizer, "_chat_bricks_glue_ids", None)
    if cache is None:
        cache = {}
        try:
            tokenizer._chat_bricks_glue_ids = cache
        except Exception:  # pragma: no cover - exotic tokenizer objects
            return encode()
    key = (text, segments.control_tokens if segments is not None else None)
    ids = cache.get(key)
    if ids is None:
        ids = encode()
        cache[key] = ids
    return ids


def _encode_element_with_token_ids(tokenizer, element: str, entry, segments=None):
    """Token ids for one rendered element, splicing generated ids when present.

    ``entry`` is either None or a ``(token_ids, leading, trailing)`` triple
    produced by the renderer for an assistant *content* element:

    * ``token_ids`` – the exact ids the model generated for this turn (from vLLM
      ``return_token_ids``), used **verbatim**. This eliminates retokenization
      "token drift" (e.g. ``<think>`` sampled as [27, 26865, 29] but canonically
      re-encoded as [13708, 766, 29]) and, crucially, preserves native tool-call
      turns whose structured re-serialization would otherwise differ from what
      was sampled. We never decode ``token_ids`` and never compare it to the
      rendered ``element`` text — so a re-serialized element can't cause drift or
      a fallback.

    * ``leading`` / ``trailing`` – the template's structural glue that surrounds
      the model output inside this content element, discovered by a one-time
      sentinel probe of the template (never from ``token_ids``). ``leading`` is
      any text before the generated content (e.g. a role-separator ``"\\n"`` that
      the base Qwen template fuses into the content span); ``trailing`` is the
      tail *starting at the turn terminator* (e.g. ``"<|im_end|>"`` for the base
      renderer, ``"<|im_end|>\\n"`` for HF). The terminator is stripped by **id**:
      if the generated ids already end with ``trailing``'s first token we append
      only the post-terminator glue, otherwise (a max-length truncation with no
      eos) we append the whole trailing so the turn is still terminated. No
      terminator *string* is ever hardcoded — it is identified purely by id.

    Returns ``(ids, context_tail)``. ``context_tail`` is the number of ids at the
    end that are context even when the element is trained: for a cut-off sample
    it covers the terminator (and glue) appended here, which the model never
    chose to emit and so must not be trained on. It is 0 otherwise.

    When ``entry`` is None (every non-assistant / glue element, and assistant
    turns without generated ids) the ids are exactly
    ``tokenizer.encode(element, add_special_tokens=False)``.
    """
    if entry is None:
        if segments is not None:
            # Template.segments: piece by piece (policies.segments)
            return encode_pieces(tokenizer, segments, element), 0
        return tokenizer.encode(element, add_special_tokens=False), 0

    token_ids, leading, trailing = entry
    token_ids = list(token_ids)
    # Glue ids are memoized per tokenizer (template constants): no tokenizer
    # call per turn. Concatenation below always builds a fresh list, so the
    # cached lists are never mutated.
    cur = _glue_ids(tokenizer, leading, segments) + token_ids
    trailing_ids = _glue_ids(tokenizer, trailing, segments)
    context_tail = 0
    if trailing_ids:
        if token_ids and token_ids[-1] == trailing_ids[0]:
            # Generated ids already carry the terminator -> append glue only.
            cur = cur + trailing_ids[1:]
        else:
            # Truncated generation (no terminator) -> append terminator + glue so
            # the conversation stays well formed, but as context: the model did
            # not choose to stop here.
            cur = cur + trailing_ids
            context_tail = len(trailing_ids)
    return cur, context_tail


def _extend_with_element(input_ids, attention_mask, labels, action_mask, ids, masked, context_tail):
    """Append one element's ids with its labels; the last ``context_tail`` ids of
    a trained element are context."""
    trained = 0 if masked else len(ids) - context_tail
    input_ids.extend(ids)
    attention_mask.extend([1] * len(ids))
    labels.extend(ids[:trained] + [-100] * (len(ids) - trained))
    action_mask.extend([1] * trained + [0] * (len(ids) - trained))


def _is_jinja_template_error(error: Exception) -> bool:
    try:
        from jinja2.exceptions import TemplateError
    except ImportError:  # pragma: no cover - jinja2 is a dependency
        return False
    return isinstance(error, TemplateError)


def _train_on_last_turn_only(mask_flags: List[bool]) -> None:
    """Mask every trained span except the last one, in place."""
    last_trained = -1
    for i in range(len(mask_flags) - 1, -1, -1):
        if not mask_flags[i]:
            last_trained = i
            break
    for i in range(0, last_trained):
        mask_flags[i] = True


def _report_prefill_mismatches(mismatches: List[Dict], mode: str, template_name: str) -> None:
    """Raise, warn or stay silent about trained turns whose prefill is wrong."""
    if mode not in ("raise", "warn", "ignore"):
        raise ValueError("on_prefill_mismatch must be 'raise', 'warn' or 'ignore'.")
    if not mismatches or mode == "ignore":
        return
    first = mismatches[0]
    setting = f"enable_thinking={first['enable_thinking']}"
    if first["has_reasoning"]:
        problem = (
            f"has reasoning, so it is trained after {first['actual']!r}, but with "
            f"{setting} the model is prompted with {first['expected']!r}"
        )
        fix = "pass enable_thinking=True"
    else:
        problem = (
            f"has no reasoning, so it is trained after {first['actual']!r}, but with "
            f"{setting} the model is prompted with {first['expected']!r}"
        )
        fix = "pass enable_thinking=False, or give the message its reasoning"
    message = (
        f"Template '{template_name}': assistant message {first['message_index']} {problem}. "
        f"Training on it would teach a continuation of a prompt the model never sees. "
        f"To fix: {fix}. ({len(mismatches)} such turn(s) in this conversation; pass "
        f"on_prefill_mismatch='warn' or 'ignore' to tokenize anyway.)"
    )
    if mode == "raise":
        raise PrefillMismatchError(message)
    logger.warning(message)


@dataclasses.dataclass
class Template:
    """Class that holds all the components of a chat template. Convert messages to string prompts, tokenize messages to token ids, and generate jinja-based chat templates.

    Args:
        name: The name of this template
        system_template: The system template — may include ``{tools}`` and ``{skills}``
            placeholders which are filled with the rendered section blocks.
        default_system_template: The system template used when no system message is
            supplied (so the default ``system_message`` is rendered). Defaults to
            ``system_template``; set it when the model formats the default system turn
            differently from a user-supplied one.
        system_message: The default system message
        stop_words: The stop words where the model stops generating (usually EOS token)
        observations_template: Wraps the whole tool-response message (renamed from the old ``tool_template``).
        single_observation_template: Wraps one observation inside a parallel response (renamed from the old ``tool_observation_template``).
        tools_template / single_tool_template: Catalogue section + per-tool wrapper.
            Filled into ``system_template``'s ``{tools}`` placeholder.
        skills_template / single_skill_template: Skill catalogue section + per-skill wrapper.
            Filled into ``system_template``'s ``{skills}`` placeholder.
        user_template: The user template component
        user_template_with_tools: The user template with tool usage component
        name_template: Fills ``{name}`` in the system, user and assistant
            templates for a message with a non-empty ``name``, e.g.
            ``' name="{name}"'``; ``{name}`` is empty otherwise. The name is
            escaped with ``GlobalPolicy.attribute_escape``. None: messages'
            names are not written.
        assistant_template: The assistant template component
        global_policy: Settings for the whole conversation: the prompt prefix, trimming
            content, and joining consecutive user messages (see ``GlobalPolicy``)
        system_policy: The system message policy, controls the behavior of forming the system message
        tool_policy: The tool policy for the template, controls the behavior of forming tools.
        skill_policy: The skill policy for the template, controls how skill entries are rendered.
        reasoning: The reasoning policy: how thinking is written, switched off and
            dropped from history. Fills ``{think_block}`` in ``assistant_template`` and
            ``{think_prefill}`` in ``generation_prompt``, and adds the shared arguments
            ``enable_thinking`` / ``preserve_thinking`` / ``reasoning_effort``.
        tool_call_policy: How tool calls are written (wrapper, one call, argument
            style). Replaces ``tool_calls_template`` / ``single_tool_call_template`` and
            a tool-call content processor. May be a ``By`` over a template argument.
        tool_result_policy: How tool results are written, merged and ordered.
            Replaces ``observations_template`` / ``single_observation_template``.
        extra_roles: ``{role: brick}`` for roles beyond system/user/assistant/tool.
            The brick takes ``{content}`` and optionally ``{tools}`` (tools attached
            to that message). Extra-role messages are never trained on.
        arguments: Model-specific arguments this template accepts at render time.
            A template whose policies declare input requirements (``require_reasoning``,
            ``require_object_arguments``, ``require_content``) also accepts ``strict``
            (default True); ``strict=False`` switches those checks off.
        aliases: The model's native names for shared arguments and message fields.
        segments: Tokenize the prompt piece by piece, as Kimi K3 does: control
            tokens as special tokens, each piece of message data on its own as
            plain text (see ``chat_bricks.policies.segments``). None: the
            elements are tokenized whole.
        request_policy: The text written for the request options ``tool_choice``
            and ``response_format`` (see ``RequestPolicy``), after the last message
            and before the generation prompt. None: the template does not accept them.
    """

    # The name of this template
    name: str
    # The template of the system prompt — fills ``{system_message}``, plus optional
    # ``{tools}`` / ``{skills}`` slots filled by the section templates below.
    system_template: str = "{system_message}"
    # The system template for the default system message; ``None`` -> ``system_template``.
    default_system_template: str = None
    # The system message
    system_message: str = ""
    # ----- Tool response (the message a "tool" role contributes) -----
    # ``observations_template`` wraps the whole tool-response message.
    # ``single_observation_template`` wraps a single observation within a parallel
    # response.
    observations_template: str = None
    single_observation_template: str = "{observation}"
    # The user template
    user_template: str = None
    user_template_with_tools: str = None
    # Fills {name} in the system / user / assistant templates
    name_template: str = None
    # The assistant template
    assistant_template: str = None
    # ----- Tool calls (parallel calls in an assistant message) -----
    # ``tool_calls_template`` wraps the parallel block;
    # ``single_tool_call_template`` wraps one call within it.
    tool_calls_template: str = "{tool_calls}"
    single_tool_call_template: str = "{tool_call}"

    # ---- catalogue blocks (system-prompt section templates) ----
    # The renderer fills the ``{tools}`` / ``{skills}`` slots of ``system_template``
    # via a two-pass substitution:
    #   1. each item is wrapped by ``single_tool_template`` / ``single_skill_template``
    #   2. the joined items are wrapped by ``tools_template`` / ``skills_template``
    #   3. the result is substituted into the system template's ``{tools}``/``{skills}``
    # Section templates are None when the template doesn't advertise that block.
    tools_template: str = None
    single_tool_template: str = None
    skills_template: str = None
    single_skill_template: str = None

    # Stop criteria (the default one is EOS token)
    stop_words: Union[str, List[str]] = None
    # Generation prompt
    generation_prompt: str = None
    # Global policy
    global_policy: "GlobalPolicy" = None
    # System message policy
    system_policy: "SystemPolicy" = None
    # Assistant policy
    assistant_policy: "AssistantPolicy" = None
    # Tool policy for this template
    tool_policy: "ToolPolicy" = None
    # Skill policy for this template
    skill_policy: "SkillPolicy" = None
    # Reasoning policy for this template (None: the template has no thinking)
    reasoning: "ReasoningPolicy" = None
    # Tool-call / tool-result policies (None: the legacy template fields apply)
    tool_call_policy: Union["ToolCallPolicy", "By"] = None
    tool_result_policy: Union["ToolResultPolicy", "By"] = None
    # Bricks for roles beyond system / user / assistant / tool
    extra_roles: Dict[str, str] = None
    # Model-specific render-time arguments
    arguments: List["Argument"] = None
    # Native names for shared arguments / message fields
    aliases: "Aliases" = None
    # Piece-by-piece tokenization (Kimi K3)
    segments: "Segments" = None
    # Text for tool_choice / response_format (Kimi K3)
    request_policy: "RequestPolicy" = None

    ## vision part
    vision_start: str = None
    vision_end: str = None
    image_token: str = None
    video_token: str = None

    chat_template: str = None

    def __post_init__(self):
        """Post-initialization to automatically register vision processor if vision tokens are defined"""
        if self.image_token or self.video_token:
            self._register_vision_processor()
        # Initialise default tool policy if none was provided
        if self.tool_policy is None:
            self.tool_policy = ToolPolicy()
        if self.system_policy is None:
            self.system_policy = SystemPolicy()
        if self.assistant_policy is None:
            self.assistant_policy = AssistantPolicy()
        if self.skill_policy is None:
            self.skill_policy = SkillPolicy()
        self._check_reasoning_bricks()
        for system_template in (self.system_template, self.default_system_template):
            self.system_policy.check_sections(system_template, self.name)
        # Fail at definition time on duplicate / clashing argument names, and on
        # a By that names an undeclared argument or misses one of its values.
        declared = {a.name: a for a in self.declared_arguments()}
        for choice in (self.tool_call_policy, self.tool_result_policy, self.tool_policy.formatter):
            if isinstance(choice, By):
                choice.check(declared, self.name)
        self._check_tool_text_argument()
        self._check_name_template()
        if self.segments is not None:
            if self.image_token or self.video_token:
                raise TemplateArgumentError(
                    f"Template '{self.name}': segments does not support image or video tokens yet."
                )
            if self.segments.text_parts == "separate_with_reasoning":
                # Parts are kept apart only while the text is passed on unchanged
                rewrites = [
                    label
                    for label, used in (
                        ("AssistantPolicy.content_processor", self.assistant_policy.content_processor is not None),
                        ("SystemPolicy.content_processor", self.system_policy.content_processor is not None),
                        ("ReasoningPolicy.strip", self.reasoning is not None and bool(self.reasoning.strip)),
                        ("GlobalPolicy.trim_content", bool(self.global_policy and self.global_policy.trim_content)),
                        ("GlobalPolicy.user_separator", bool(self.global_policy and self.global_policy.user_separator is not None)),
                    )
                    if used
                ]
                if rewrites:
                    raise TemplateArgumentError(
                        f"Template '{self.name}': Segments(text_parts='separate_with_reasoning') "
                        f"cannot be combined with {', '.join(rewrites)}."
                    )
            # Data is marked as it is filled into the policies' bricks; the
            # legacy tool fields fill it in elsewhere.
            if self.tool_call_policy is None and "{tool_calls}" in (self.assistant_template or ""):
                raise TemplateArgumentError(
                    f"Template '{self.name}': segments needs a tool_call_policy to write tool calls."
                )
            if self.tool_result_policy is None and self.observations_template is not None:
                raise TemplateArgumentError(
                    f"Template '{self.name}': segments needs a tool_result_policy to write tool results."
                )
        # Argument-driven placeholders need the policy that fills them.
        prompt_bricks = "".join(
            brick or ""
            for brick in (
                self.system_template,
                self.default_system_template,
                self.tools_template,
                self.global_policy.prefix if self.global_policy else None,
            )
        )
        if "{call_instructions}" in prompt_bricks and self.tool_call_policy is None:
            raise TemplateArgumentError(
                f"Template '{self.name}' uses {{call_instructions}}, which is filled "
                f"from ToolCallPolicy(instructions=...), but has no tool_call_policy."
            )
        if "{effort_text}" in prompt_bricks and self.reasoning is None:
            raise TemplateArgumentError(
                f"Template '{self.name}' uses {{effort_text}}, which is filled from "
                f"the reasoning policy's Effort(text=...), but has no reasoning policy."
            )
        for role in self.extra_roles or {}:
            if role in ("system", "user", "assistant", "tool"):
                raise TemplateArgumentError(
                    f"Template '{self.name}': '{role}' is a standard role and cannot "
                    f"be redefined in extra_roles."
                )

    def _check_reasoning_bricks(self):
        """A reasoning policy needs its two placeholders in the right bricks."""
        if self.reasoning is None:
            return
        assistant = self.assistant_template or ""
        if "{think_block}" not in assistant or "{content}" not in assistant:
            raise TemplateArgumentError(
                f"Template '{self.name}' has a reasoning policy, so its "
                f"assistant_template must contain {{think_block}} and {{content}}."
            )
        if assistant.index("{think_block}") > assistant.index("{content}"):
            raise TemplateArgumentError(
                f"Template '{self.name}': {{think_block}} must come before {{content}} "
                f"in assistant_template."
            )
        if self.generation_prompt and "{think_prefill}" not in self.generation_prompt:
            raise TemplateArgumentError(
                f"Template '{self.name}' has a reasoning policy, so its "
                f"generation_prompt must contain {{think_prefill}}."
            )

    def _check_tool_text_argument(self) -> None:
        """``ToolPolicy.text_from`` must name a declared string argument."""
        name = self.tool_policy.text_from
        if name is None:
            return
        declared = {a.name: a for a in self.declared_arguments()}
        if name not in declared or declared[name].type is not str:
            raise TemplateArgumentError(
                f"Template '{self.name}': ToolPolicy.text_from={name!r} must name a declared "
                f"argument of type str."
            )

    def declared_arguments(self) -> List["Argument"]:
        """Every argument this template accepts: the ones its reasoning policy
        implies plus its model-specific ones."""
        declared = list(self.reasoning.arguments()) if self.reasoning is not None else []
        if self._has_requirements():
            # Input checks the template declares can be switched off in one place.
            declared.append(Argument("strict", type=bool, default=True))
        if self.request_policy is not None:
            declared += self.request_policy.arguments()
        declared += list(self.arguments or [])
        names = [a.name for a in declared]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise TemplateArgumentError(
                f"Template '{self.name}' declares argument(s) {duplicates!r} more than once."
            )
        return declared

    def _has_requirements(self) -> bool:
        """Whether any policy declares an input requirement (``require_*``)."""
        def choices(policy):
            return list(policy.choices.values()) if isinstance(policy, By) else [policy]

        return bool(
            (self.reasoning is not None and self.reasoning.require_reasoning)
            or any(getattr(p, "require_object_arguments", False) for p in choices(self.tool_call_policy))
            or any(getattr(p, "require_content", False) for p in choices(self.tool_result_policy))
        )

    def resolve_arguments(self, kwargs: Dict[str, Any] = None) -> Dict[str, Any]:
        """Validate render-time keyword arguments and fill in defaults.

        Raises :class:`TemplateArgumentError` for a name the template does not
        declare or a value it does not allow.
        """
        resolved = resolve_arguments(
            self.declared_arguments(), dict(kwargs or {}), self.aliases, self.name
        )
        if self.reasoning is not None:
            self.reasoning.validate(resolved, self.name)
        return resolved

    def _register_vision_processor(self):
        """Automatically register a vision processor for this template"""
        from ..vision import VisionProcessorConfig, register_processor

        # Determine model type based on template name
        model_type = self._infer_model_type()

        # Create vision config
        config = VisionProcessorConfig(
            model_type=model_type,
            image_token=self.image_token or "",
            video_token=self.video_token or "",
            vision_start=self.vision_start or "",
            vision_end=self.vision_end or "",
            processor_class="AutoProcessor",
            expansion_strategy="patch_based",
        )

        # Register the processor
        register_processor(self.name, config)

    def _infer_model_type(self) -> str:
        """Infer model type from template name"""
        name_lower = self.name.lower()

        if "qwen" in name_lower:
            return "qwen_vl"
        elif "llava" in name_lower:
            return "llava"
        elif "gemma" in name_lower:
            return "gemma3"
        elif "paligemma" in name_lower:
            return "paligemma"
        elif "internvl" in name_lower:
            return "internvl"
        elif "minicpm" in name_lower:
            return "minicpm"
        elif "mllama" in name_lower:
            return "mllama"
        elif "pixtral" in name_lower:
            return "pixtral"
        elif "video" in name_lower:
            return "video_llava"
        else:
            # Default to patch-based for unknown models
            return "patch_based"

    def _supports_tool_call(self) -> bool:
        has_tool_slot = (
            (self.system_template and "{tools}" in self.system_template)
            or self.tools_template
            or self.user_template_with_tools
        )
        return bool(
            has_tool_slot
            and (self.observations_template or self.tool_result_policy is not None)
        )

    def render(
        self,
        messages: List[Dict],
        tools=None,
        skills=None,
        add_generation_prompt: bool = False,
        train_on_last_turn_only: bool = False,
        **kwargs,
    ) -> Tuple[str, List[str], List[bool]]:
        """
        Render the messages to a string prompt by applying the chat template. The render logic is implemented in the `Renderer` class.

        Args:
            messages: The list of messages
            tools: The list of tools
            skills: Optional list of skill objects/dicts to advertise in the system prompt's
                ``{skills}`` placeholder. Each entry needs at least ``name`` and ``description``
                (either as dict keys or attributes). The template's ``skills_template`` and
                ``single_skill_template`` (or ``skill_policy``) control the rendered form.
            add_generation_prompt: Whether to add the generation prompt
            **kwargs: Template arguments (e.g. ``enable_thinking``,
                ``reasoning_effort``). Only arguments the template declares are
                accepted; anything else raises ``TemplateArgumentError``.

        Returns:
            prompt: The final prompt string
            elements: The list of string *elements* that compose the prompt
            mask_flags: The list of mask flags for the elements
        """
        prompt, elements, mask_flags, element_token_ids, _ = self._render_checked(
            messages, tools, skills, add_generation_prompt, train_on_last_turn_only, kwargs
        )
        # Data marks (segments) are only for encoding
        return prompt, [strip_marks(e) for e in elements], mask_flags, element_token_ids

    def _render_checked(
        self, messages, tools, skills, add_generation_prompt, train_on_last_turn_only, kwargs
    ):
        """``render`` plus the prefill mismatches of the turns left trainable."""
        arguments = self.resolve_arguments(kwargs)
        renderer = Renderer(self, arguments)
        prompt, elements, mask_flags, element_token_ids = renderer.render(
            messages, tools, skills, add_generation_prompt
        )
        # Each assistant turn yields exactly one trainable element, in order.
        trained = [i for i, masked in enumerate(mask_flags) if not masked]

        if train_on_last_turn_only:
            _train_on_last_turn_only(mask_flags)

        mismatches = []
        if len(trained) == len(renderer._turn_checks):
            mismatches = [
                check
                for index, check in zip(trained, renderer._turn_checks)
                if check is not None and not mask_flags[index]
            ]
        return prompt, elements, mask_flags, element_token_ids, mismatches

    def encode(
        self,
        messages: List[Dict],
        tokenizer: PreTrainedTokenizer,
        return_tensors: str = None,
        tools=None,
        skills=None,
        add_generation_prompt=False,
        processor=None,
        train_on_last_turn_only=False,
        on_prefill_mismatch: str = "raise",
        **kwargs,
    ) -> str:
        """Encode the messages to token ids.

        Args:
            messages: The list of messages
            tokenizer: The tokenizer
            return_tensors: The return tensors
            tools: The list of tools
            skills: Optional list of skill objects to render into the system prompt.
            add_generation_prompt: Whether to add the generation prefix
            processor: The processor for vision templates. Needed only when a
                message holds an image or video; text-only conversations are
                tokenized without it, even with a vision template.
            on_prefill_mismatch: What to do when a trained assistant turn does not
                start where the generation prompt ends under the arguments in use
                (e.g. a turn without reasoning tokenized with thinking on):
                ``"raise"`` a ``PrefillMismatchError``, ``"warn"``, or ``"ignore"``.

        Returns:
            inputs: The dictionary of input ids, attention mask, labels, and action mask
        """
        use_vision = False
        if self.supports_vision():
            from ..utils import extract_vision_inputs_from_messages

            images, videos = extract_vision_inputs_from_messages(messages)
            use_vision = bool(images or videos)
        if use_vision and processor is None:
            raise ValueError(
                f"Processor is required for conversations with images or videos: {self.name}"
            )

        if use_vision:
            # Use vision-aware encoding with proper alignment
            return self._encode_with_vision_processor(
                messages,
                tokenizer,
                return_tensors,
                tools,
                skills=skills,
                add_generation_prompt=add_generation_prompt,
                processor=processor,
                train_on_last_turn_only=train_on_last_turn_only,
                on_prefill_mismatch=on_prefill_mismatch,
                **kwargs,
            )
        else:
            # Use standard encoding
            return self._encode_standard(
                messages,
                tokenizer,
                return_tensors,
                tools,
                skills=skills,
                add_generation_prompt=add_generation_prompt,
                train_on_last_turn_only=train_on_last_turn_only,
                on_prefill_mismatch=on_prefill_mismatch,
                **kwargs,
            )

    def _encode_standard(
        self,
        messages: List[Dict],
        tokenizer: PreTrainedTokenizer,
        return_tensors: str = None,
        tools=None,
        skills=None,
        add_generation_prompt=False,
        train_on_last_turn_only=False,
        on_prefill_mismatch: str = "raise",
        **kwargs,
    ) -> str:
        logger.debug(f"[Template] Encoding standard for template: {self.name}")
        """Standard encoding without vision support"""
        prompt, elements, mask_flags, element_token_ids, mismatches = self._render_checked(
            messages, tools, skills, add_generation_prompt, train_on_last_turn_only, kwargs
        )
        _report_prefill_mismatches(mismatches, on_prefill_mismatch, self.name)
        input_ids = []
        attention_mask = []
        labels = []
        action_mask = []

        add_bos = self.global_policy.add_bos if self.global_policy is not None else None
        if tokenizer.bos_token:
            # BOS follows GlobalPolicy.add_bos, else the tokenizer's ``add_bos_token``,
            # which we expect to match ``apply_chat_template``: transformers>=5 sets it
            # False when the chat template renders BOS itself. transformers<5 may leave
            # it unset or True for such templates (e.g. Llama-3.x, DeepSeek-R1-Distill),
            # which yields a duplicated BOS here.
            if add_bos if add_bos is not None else getattr(tokenizer, "add_bos_token", True):
                input_ids.append(tokenizer.bos_token_id)
                attention_mask.append(1)
                labels.append(-100)
                action_mask.append(0)

        for element, mask_flag, entry in zip(elements, mask_flags, element_token_ids):
            cur_input_ids, context_tail = _encode_element_with_token_ids(
                tokenizer, element, entry, self.segments
            )
            _extend_with_element(
                input_ids, attention_mask, labels, action_mask, cur_input_ids, mask_flag, context_tail
            )
        inputs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            action_mask=action_mask,
        )
        if return_tensors == "pt":
            torch = _require_torch()
            inputs = {k: torch.tensor([v]) for k, v in inputs.items()}
        return inputs

    def _encode_with_vision_processor(
        self,
        messages: List[Dict],
        tokenizer: PreTrainedTokenizer,
        return_tensors: str = None,
        tools=None,
        skills=None,
        add_generation_prompt=False,
        processor=None,
        train_on_last_turn_only=False,
        on_prefill_mismatch: str = "raise",
        **kwargs,
    ) -> str:
        logger.debug(
            f"[Template] Encoding with vision processor for template: {self.name}"
        )
        """Encode with vision processor handling proper alignment"""
        from ..utils import extract_vision_inputs_from_messages
        from ..vision import get_processor

        # Get vision processor
        vision_processor = get_processor(self.name)
        if vision_processor is None:
            raise ValueError(
                f"No vision processor registered for template: {self.name}"
            )

        # Get base prompt and mask information. The vision alignment path does
        # not splice generated ids (no token_ids source for image turns yet), so
        # the 4th render output is intentionally ignored here.
        prompt, elements, mask_flags, _, mismatches = self._render_checked(
            messages, tools, skills, add_generation_prompt, train_on_last_turn_only, kwargs
        )
        _report_prefill_mismatches(mismatches, on_prefill_mismatch, self.name)

        # Extract vision inputs
        images, videos = extract_vision_inputs_from_messages(messages)

        logger.debug(f"[Template] images: {len(images)}")
        logger.debug(f"[Template] videos: {len(videos)}")

        # Use vision processor with alignment support
        return vision_processor.process_for_llm(
            prompt=prompt,
            elements=elements,
            mask_flags=mask_flags,
            images=images,
            videos=videos,
            processor=processor,
            tokenizer=tokenizer,
            return_tensors=return_tensors,
        )

    def supports_vision(self) -> bool:
        """Check if this template supports vision processing"""
        from ..vision import is_vision_template

        return is_vision_template(self.name)

    def get_vision_inputs(self, messages: List[Dict]):
        """Collect the images referenced by ``messages``.

        Content may be a plain string (or ``None``), which carries no images,
        or a list of typed parts. Text-only messages yield no vision inputs.
        """
        from ..utils.vision import open_image_from_any

        vision_inputs = defaultdict(list)
        for message in messages:
            content = message["content"]
            if content is None or isinstance(content, str):
                continue
            if isinstance(content, list):
                for item in content:
                    if content_part_type(item) == "text":
                        continue
                    elif item["type"] in ["image", "image_url", "image_base64"]:
                        vision_inputs["image"].append(
                            open_image_from_any(item[item["type"]])
                        )
                    elif item["type"] == "video":
                        raise NotImplementedError(
                            "Video is not supported for chat template."
                        )
                    else:
                        raise ValueError(f"Invalid message type: {item['type']}")
            else:
                raise ValueError(
                    f"Invalid message content: {content}, the content should be a string or a list of dicts"
                )
        return vision_inputs

    def jinja_template(self) -> str:
        """Get the Jinja template string for the template. The jinja template is compitable with Hugging Face's tokenizer.apply_chat_template method.

        Example:
        ```python
        tokenizer.chat_template = template.jinja_template()
        tokenizer.apply_chat_template(messages, tokenize=False, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        ```
        Returns:
            The Jinja template for the template.
        """
        if self.chat_template:
            return self.chat_template
        if self.name_template is not None:
            raise NotImplementedError(
                f"Template '{self.name}': the Jinja export does not write name_template yet."
            )
        if self.segments is not None:
            raise NotImplementedError(
                f"Template '{self.name}' is tokenized piece by piece (segments): a chat "
                f"template only produces text, and tokenizing that text gives different "
                f"token ids. Use Template.encode instead."
            )
        return JinjaGenerator(self).generate_jinja_template()

    def render_with_mask(
        self,
        messages: List[Dict],
        add_generation_prompt: bool = False,
        tools=None,
        skills=None,
        **kwargs,
    ):
        from termcolor import colored

        prompt, elements, mask_flags, _ = self.render(
            messages, add_generation_prompt=add_generation_prompt, tools=tools, skills=skills, **kwargs
        )

        prompt = ""
        for element, mask_flag in zip(elements, mask_flags):
            if mask_flag:
                prompt += colored(element, "red", force_color=True)
            else:
                prompt += colored(element, "green", force_color=True)
        return prompt, elements, mask_flags

    def set_system_message(self, system_message: str):
        """Set the system message."""
        self.system_message = system_message

    def _check_name_template(self):
        bricks = dict(
            system_template=self.system_template,
            default_system_template=self.default_system_template,
            user_template=self.user_template,
            user_template_with_tools=self.user_template_with_tools,
            assistant_template=self.assistant_template,
        )
        using = [field for field, text in bricks.items() if text and "{name}" in text]
        if self.name_template is None:
            if using:
                raise TemplateArgumentError(
                    f"Template '{self.name}': {', '.join(using)} use {{name}} but no "
                    f"name_template is set."
                )
            return
        if "{name}" not in self.name_template:
            raise TemplateArgumentError(
                f"Template '{self.name}': name_template must contain {{name}}."
            )
        if "assistant_template" in using and self.reasoning is None:
            raise TemplateArgumentError(
                f"Template '{self.name}': {{name}} in assistant_template needs a reasoning policy."
            )
        if self.system_policy.separator is not None and (
            "system_template" in using or "default_system_template" in using
        ):
            raise TemplateArgumentError(
                f"Template '{self.name}': {{name}} cannot be used in the system template "
                f"with SystemPolicy.separator."
            )

    def copy(self):
        return self.__class__(
            name=self.name,
            system_template=self.system_template,
            default_system_template=self.default_system_template,
            system_message=self.system_message,
            user_template=self.user_template,
            user_template_with_tools=self.user_template_with_tools,
            name_template=self.name_template,
            assistant_template=self.assistant_template,
            tool_calls_template=self.tool_calls_template,
            single_tool_call_template=self.single_tool_call_template,
            observations_template=self.observations_template,
            single_observation_template=self.single_observation_template,
            tools_template=self.tools_template,
            single_tool_template=self.single_tool_template,
            skills_template=self.skills_template,
            single_skill_template=self.single_skill_template,
            stop_words=self.stop_words,
            generation_prompt=self.generation_prompt,
            vision_start=self.vision_start,
            vision_end=self.vision_end,
            image_token=self.image_token,
            video_token=self.video_token,
            global_policy=deepcopy(self.global_policy),
            system_policy=deepcopy(self.system_policy),
            tool_policy=deepcopy(self.tool_policy),
            skill_policy=deepcopy(self.skill_policy),
            assistant_policy=deepcopy(self.assistant_policy),
            reasoning=deepcopy(self.reasoning),
            tool_call_policy=deepcopy(self.tool_call_policy),
            tool_result_policy=deepcopy(self.tool_result_policy),
            extra_roles=deepcopy(self.extra_roles),
            arguments=deepcopy(self.arguments),
            aliases=deepcopy(self.aliases),
            segments=deepcopy(self.segments),
            request_policy=deepcopy(self.request_policy),
            chat_template=self.chat_template,
        )

    def dict(self):
        return {
            "template_name": self.name,
            "system_message": self.system_message,
            "system_template": self.system_template,
            "default_system_template": self.default_system_template,
            "tools_template": self.tools_template,
            "skills_template": self.skills_template,
            "stop_words": self.stop_words,
            "vision_start": self.vision_start,
            "vision_end": self.vision_end,
            "image_token": self.image_token,
            "video_token": self.video_token,
        }


class Qwen3Template(Template):
    """Deprecated: Qwen3's thinking behaviour is now a ``ReasoningPolicy``.

    This class used to hard-code Qwen3's ``<think>`` handling in its own
    renderer. It is kept only so existing imports work; it renders exactly like
    ``Template`` and therefore needs a ``reasoning`` policy. See the ``qwen3``
    builtin for the policy that reproduces the old behaviour.
    """

    def __post_init__(self):
        import warnings

        warnings.warn(
            "Qwen3Template is deprecated; use Template(..., reasoning=ReasoningPolicy(...)).",
            DeprecationWarning,
            stacklevel=3,
        )
        if self.reasoning is None:
            raise TemplateArgumentError(
                f"Qwen3Template '{self.name}' has no reasoning policy. Its built-in "
                f"<think> handling was removed: pass reasoning=ReasoningPolicy(...) and "
                f"put {{think_block}} in assistant_template (see the 'qwen3' builtin)."
            )
        super().__post_init__()


class HFTemplate(Template):
    """
    A general template that uses Hugging Face tokenizer's chat template.
    It aims to work for most HF's tokenizer's chat template and supports masking by applying chat template iteratively to
    increasing turns of messages. This method only works for chat template that directly append elements when geting more
    turns of messages. It does not work for chat template that will modify the previous prompt of content (e.g. Qwen3's
    template which deletes the previous thinking content).
    """

    def __init__(self, name: str, tokenizer=None):
        super().__init__(name=name)

        if not tokenizer:
            from transformers import AutoTokenizer  # lazy: pulls transformers -> torch

            self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        else:
            self.tokenizer = tokenizer
        
        if self.tokenizer.chat_template is None:
            raise ValueError(
                f"Tokenizer from {name} does not have a chat_template. Cannot use HFTemplate."
            )
        # Use HFRenderer for rendering
        from .renderer import HFRenderer

        self._renderer = HFRenderer(self)

    def render(
        self,
        messages: List[Dict],
        tools=None,
        skills=None,
        add_generation_prompt: bool = False,
        train_on_last_turn_only: bool = False,
        **kwargs,
    ) -> Tuple[str, List[str], List[bool]]:
        """Render messages using HF tokenizer's chat template.

        HF tokenizer templates do not surface a ``skills`` concept, so the
        argument is accepted but ignored here. Use a chat-bricks template
        (with ``skills_template``) if you need skills rendering.

        Returns:
            prompt: The final prompt string
            elements: The list of string *elements* that compose the prompt
            mask_flags: The list of mask flags for the elements
        """
        try:
            prompt, elements, mask_flags, element_token_ids = self._renderer.render(
                messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs
            )
        except Exception as error:
            # A chat template rejects a conversation by raising a Jinja
            # TemplateError (its own ``raise_exception`` included).
            if _is_jinja_template_error(error):
                raise ConversationError(
                    f"The chat template of '{self.name}' rejected the conversation: {error}"
                ) from error
            raise
        if train_on_last_turn_only:
            _train_on_last_turn_only(mask_flags)
        return prompt, elements, mask_flags, element_token_ids

    def supports_vision(self) -> bool:
        """Whether the underlying model is a vision-language model, read from its config.

        HF templates are never in the vision-processor registry, so the base
        registry lookup would report ``False`` even for VLMs.
        """
        from ..utils import is_vision_lm

        return is_vision_lm(self.name)

    def encode(
        self,
        messages: List[Dict],
        tokenizer: PreTrainedTokenizer,
        return_tensors: str = None,
        tools=None,
        skills=None,
        add_generation_prompt=False,
        processor=None,
        train_on_last_turn_only: bool = False,
        on_prefill_mismatch: str = "raise",
        **kwargs,
    ) -> Dict[str, Any]:
        """Encode messages by reusing render() to get elements and mask_flags, then tokenizing.

        This method follows the same pattern as Template._encode_standard() by:
        1. Calling render() to get (prompt, elements, mask_flags)
        2. Tokenizing each element separately
        3. Using mask_flags to set labels and action_mask

        Args:
            messages: The list of messages
            tokenizer: The tokenizer (should be the same as self.tokenizer, but kept for compatibility)
            return_tensors: The return tensors format ("pt" for PyTorch)
            tools: The list of tools
            add_generation_prompt: Whether to add the generation prefix
            processor: Not used for HF templates (kept for compatibility)
            train_on_last_turn_only: Train on the last assistant turn only.
            on_prefill_mismatch: Accepted for a uniform signature; the prefill
                check needs a reasoning policy, which HF templates do not have.
            **kwargs: Additional keyword arguments for render()

        Returns:
            inputs: Dictionary with input_ids, attention_mask, labels, and action_mask
        """
        # Use self.tokenizer if provided tokenizer is different (for compatibility)
        tokenizer_to_use = self.tokenizer

        # Reuse render() to get elements, mask_flags and per-element generated
        # ids (same pattern as base Template)
        prompt, elements, mask_flags, element_token_ids = self.render(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            train_on_last_turn_only=train_on_last_turn_only,
            **kwargs,
        )

        input_ids = []
        attention_mask = []
        labels = []
        action_mask = []

        # Handle BOS token if needed (same as base Template)
        if tokenizer_to_use.bos_token:
            # BOS follows the tokenizer's ``add_bos_token``, which we expect to match
            # ``apply_chat_template``: transformers>=5 sets it False when the chat
            # template renders BOS itself. transformers<5 may leave it unset or True
            # for such templates (e.g. Llama-3.x, DeepSeek-R1-Distill), which yields a
            # duplicated BOS here.
            if getattr(tokenizer_to_use, "add_bos_token", True):
                input_ids.append(tokenizer_to_use.bos_token_id)
                attention_mask.append(1)
                labels.append(-100)
                action_mask.append(0)

        # Tokenize each element separately (same as base Template), splicing
        # generated ids for assistant content elements when present.
        for element, mask_flag, entry in zip(elements, mask_flags, element_token_ids):
            cur_input_ids, context_tail = _encode_element_with_token_ids(tokenizer_to_use, element, entry)
            # mask_flag=True means non-assistant, so it is masked
            _extend_with_element(
                input_ids, attention_mask, labels, action_mask, cur_input_ids, mask_flag, context_tail
            )

        inputs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            action_mask=action_mask,
        )

        if return_tensors == "pt":
            torch = _require_torch()
            inputs = {k: torch.tensor([v]) for k, v in inputs.items()}

        return inputs

    def jinja_template(self) -> str:
        return self.tokenizer.chat_template


if __name__ == "__main__":
    pass
