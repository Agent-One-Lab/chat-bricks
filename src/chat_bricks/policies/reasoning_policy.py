"""Reasoning policy: how a template writes, switches and forgets "thinking".

Four fields describe a model:

* ``think_block`` – how a turn's reasoning is written.
* ``off``         – what "thinking off" looks like (``None``: cannot be turned off).
* ``history``     – what happens to the reasoning of earlier turns.
* ``effort``      – the effort levels the model accepts and what each changes.

Two placeholders connect the policy to the template's bricks:

* ``{think_block}``   in ``assistant_template`` – a past turn's reasoning.
* ``{think_prefill}`` in ``generation_prompt``  – what the model is handed when
  it is about to generate.

The "thinking on" prefill is the part of ``think_block`` that precedes
``{reasoning_content}``, so a turn written with reasoning always starts with the
prompt the model was given.
"""

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ..errors import ConversationError
from .arguments import Argument, TemplateArgumentError

REASONING_PLACEHOLDER = "{reasoning_content}"
TAG_PLACEHOLDER = "{think_tag}"

_UNSET = object()


class PrefillMismatchError(ValueError):
    """A trained assistant turn does not start where the generation prompt ends.

    Raised at tokenize time when a turn would be trained after a prefill the
    model would not have been given under the arguments in use (for example a
    turn stored without reasoning, tokenized with thinking on).
    """

# The three ways an assistant turn's think block can be written.
SHOWN = "shown"  # thinking on, this turn's reasoning is written out
DROPPED = "dropped"  # thinking on, but this is an earlier turn whose reasoning is dropped
OFF = "off"  # thinking off


@dataclasses.dataclass
class Keep:
    """Earlier turns keep their reasoning."""


@dataclasses.dataclass
class Drop:
    """Reasoning is dropped from turns before the last user message.

    Args:
        leaves: What a dropped turn has where its think block was (often ``""``;
            DeepSeek-V4 leaves ``</think>``).
        unless_tools: Keep all reasoning whenever tools are defined.
        boundary_roles: The roles that count as "the last user message". Turns
            before the last message with one of these roles are dropped.
        also_drop_roles: Roles whose messages are removed entirely when they
            come before that boundary (DeepSeek-V4 drops earlier ``developer``
            messages along with the reasoning).
        through_last_answer: Drop instead from every turn up to and including
            the last assistant message without tool calls (Kimi): the turns of
            the current tool loop keep their reasoning, the final answer of a
            finished exchange does not. Replaces ``boundary_roles``.
    """

    leaves: str = ""
    unless_tools: bool = False
    boundary_roles: Tuple[str, ...] = ("user",)
    also_drop_roles: Tuple[str, ...] = ()
    through_last_answer: bool = False

    def __post_init__(self):
        if self.through_last_answer and tuple(self.boundary_roles) != ("user",):
            raise TemplateArgumentError("Drop.through_last_answer replaces boundary_roles; leave them unset.")


@dataclasses.dataclass
class Effort:
    """The effort levels a model accepts and what each one changes.

    Args:
        levels: Allowed values of ``reasoning_effort``.
        default: The level used when the caller passes none.
        text: ``{level: text}`` filling the ``{effort_text}`` placeholder (in the
            global prefix or the system template). Levels not listed add nothing.
        tag: ``{level: tag}`` filling ``{think_tag}`` inside ``think_block``, for
            models whose think tag changes with effort.
        needs_thinking: ``text`` only applies while thinking is on.
        message_default: The level assumed for a past turn that records none.
            Defaults to ``default``.
        message_field: Whether a past turn may record its level in a
            ``reasoning_effort`` field. ``False``: only the native fields
            (``Aliases.message_effort``) record a level; a turn whose reasoning
            comes from elsewhere and that has a ``reasoning_effort`` is refused,
            or with ``strict=False`` written at ``message_default``.
    """

    levels: Sequence
    default: Any = None
    text: Optional[Dict[Any, str]] = None
    tag: Optional[Dict[Any, str]] = None
    needs_thinking: bool = False
    message_default: Any = _UNSET
    message_field: bool = True

    def __post_init__(self):
        self.levels = list(self.levels)
        if self.message_default is _UNSET:
            self.message_default = self.default
        for label, value in (("default", self.default), ("message_default", self.message_default)):
            if value not in self.levels:
                raise TemplateArgumentError(
                    f"Effort {label} {value!r} is not one of the levels {self.levels!r}."
                )
        for label, mapping in (("text", self.text), ("tag", self.tag)):
            for level in mapping or {}:
                if level not in self.levels:
                    raise TemplateArgumentError(
                        f"Effort {label} is given for {level!r}, which is not one of "
                        f"the levels {self.levels!r}."
                    )
        if self.tag is not None:
            missing = [level for level in self.levels if level not in self.tag]
            if missing:
                raise TemplateArgumentError(
                    f"Effort tag is missing for level(s) {missing!r}."
                )

    def message_field_refusal(self, template_name: str, native_fields) -> str:
        """The error for a turn recording its level in ``reasoning_effort`` when
        ``message_field`` is False."""
        return (
            f"Template '{template_name}' does not read a message's reasoning_effort: "
            f"put the reasoning under {', '.join(native_fields)} to record its level, or "
            f"render with strict=False to ignore the field (the turn is then written at "
            f"{self.message_default!r})."
        )


@dataclasses.dataclass
class ReasoningPolicy:
    """How a template handles reasoning. See the module docstring.

    Args:
        think_block: A turn's reasoning, with ``{reasoning_content}`` and
            optionally ``{think_tag}``. Example: ``"<think>{reasoning_content}</think>"``.
        off: The text that stands for "thinking off", both as the generation
            prefill and in place of a turn's think block. ``None`` means the
            model cannot turn thinking off.
        history: :class:`Keep` or :class:`Drop`.
        effort: :class:`Effort`, for models with effort levels.
        prefill: Override for the "thinking on" generation prefill. By default it
            is the part of ``think_block`` before ``{reasoning_content}``; models
            that hand the model nothing and let it open the block itself set
            ``prefill=""``.
        default_enable_thinking: Value of ``enable_thinking`` when not passed.
        past_thinking_from: Where a past turn's thinking comes from, that is, what
            decides how its think block is written.
            ``"argument"``: ``enable_thinking`` does (thinking off writes ``off``
            in every turn and ignores stored reasoning). ``"message"``: the
            message does, whatever ``enable_thinking`` says: a turn with
            reasoning gets its block; a turn without gets ``off`` if it is the
            last message of the conversation and nothing otherwise.
            ``enable_thinking`` then only chooses the generation prefill.
        empty_think_block: With ``past_thinking_from="message"``, which turns
            without reasoning get an empty think block (``off``).
            ``"last_turn"``: only the last message of the conversation; the
            others get nothing (Qwen3). ``"every_turn"``: every turn whose
            reasoning ``history`` keeps (Qwen3.5 and later). Must be left
            unset with ``past_thinking_from="argument"``.
        inline_tags: ``(open, close)`` tags to look for in a message's content
            when it has no reasoning field; the text between them is taken as
            its reasoning and removed from the content.
        strip: Characters stripped from both ends of the reasoning, and from the
            start of the content that follows a think block (Qwen: ``"\n"``).
        empty_reasoning_block: With ``past_thinking_from="argument"`` and
            thinking on, whether a turn without reasoning (none, or empty) gets a
            think block with empty reasoning. ``False``: it is written as a
            dropped turn is (``Drop.leaves``; nothing with ``Keep``), as
            MiniMax-M2 does.
        inline_strip: Characters stripped from both ends of reasoning found
            between ``inline_tags``, and of the content left after them, on top
            of ``strip``. Reasoning and content given in their own fields are
            not touched (MiniMax: ``"\n"``). Needs ``inline_tags``.
        require_reasoning: Every assistant message must carry its reasoning as a
            string field (an empty string counts). A message without one raises
            ``ConversationError`` instead of being written with an empty think
            block. Enforced unless the template is rendered with ``strict=False``.
        default_preserve_thinking: Value of ``preserve_thinking`` when not
            passed. By default it follows ``history`` (``Keep``: True, ``Drop``:
            False). A ``Drop`` history may default to True for models that keep
            reasoning unless told otherwise (Qwen3.8).
        preserve_overrides_off: With thinking off and ``preserve_thinking=True``,
            earlier turns keep their think blocks as with thinking on; only the
            generation prefill is ``off`` (Kimi K2.6). Needs
            ``past_thinking_from="argument"`` and an ``off`` form.
    """

    think_block: str
    off: Optional[str] = None
    history: Union[Keep, Drop] = dataclasses.field(default_factory=Keep)
    effort: Optional[Effort] = None
    prefill: Optional[str] = None
    default_enable_thinking: bool = True
    past_thinking_from: str = "argument"
    empty_think_block: Optional[str] = None
    inline_tags: Optional[Tuple[str, str]] = None
    strip: str = ""
    inline_strip: str = ""
    empty_reasoning_block: bool = True
    require_reasoning: bool = False
    default_preserve_thinking: Optional[bool] = None
    preserve_overrides_off: bool = False

    def __post_init__(self):
        if not self.empty_reasoning_block and self.past_thinking_from != "argument":
            raise TemplateArgumentError(
                "empty_reasoning_block=False applies only with past_thinking_from='argument' "
                "(use empty_think_block with 'message')."
            )
        if self.inline_strip and self.inline_tags is None:
            raise TemplateArgumentError("inline_strip needs inline_tags.")
        if self.preserve_overrides_off and (self.past_thinking_from != "argument" or self.off is None):
            raise TemplateArgumentError(
                "preserve_overrides_off needs past_thinking_from='argument' and an `off` form."
            )
        if self.default_preserve_thinking is None:
            self.default_preserve_thinking = isinstance(self.history, Keep)
        elif isinstance(self.history, Keep) and not self.default_preserve_thinking:
            raise TemplateArgumentError(
                "default_preserve_thinking=False needs a Drop history."
            )
        if self.past_thinking_from not in ("argument", "message"):
            raise TemplateArgumentError("past_thinking_from must be 'argument' or 'message'.")
        if self.past_thinking_from == "message" and self.off is None:
            raise TemplateArgumentError("past_thinking_from='message' needs an `off` form.")
        if self.past_thinking_from == "argument":
            if self.empty_think_block is not None:
                raise TemplateArgumentError(
                    "empty_think_block applies only with past_thinking_from='message'."
                )
        elif self.empty_think_block is None:
            self.empty_think_block = "last_turn"
        elif self.empty_think_block not in ("last_turn", "every_turn"):
            raise TemplateArgumentError(
                "empty_think_block must be 'last_turn' or 'every_turn'."
            )
        if self.think_block.count(REASONING_PLACEHOLDER) != 1:
            raise TemplateArgumentError(
                f"think_block must contain {REASONING_PLACEHOLDER} exactly once: "
                f"{self.think_block!r}"
            )
        uses_tag = TAG_PLACEHOLDER in self.think_block
        has_tag = self.effort is not None and self.effort.tag is not None
        if uses_tag and not has_tag:
            raise TemplateArgumentError(
                f"think_block uses {TAG_PLACEHOLDER} but no Effort(tag=...) is given."
            )
        if self.off is None and not self.default_enable_thinking:
            raise TemplateArgumentError(
                "default_enable_thinking=False needs an `off` form."
            )
        if self.prefill is not None:
            head = self.think_block.split(REASONING_PLACEHOLDER)[0]
            if not head.startswith(self.prefill):
                raise TemplateArgumentError(
                    f"prefill {self.prefill!r} must be a prefix of the think block's "
                    f"opening {head!r}, so a turn starts with the prompt the model saw."
                )

    # ------------------------------------------------------------------
    # Arguments this policy implies
    # ------------------------------------------------------------------
    def arguments(self) -> List[Argument]:
        declared = [
            Argument("enable_thinking", type=bool, default=self.default_enable_thinking),
            Argument("preserve_thinking", type=bool, default=self.default_preserve_thinking),
        ]
        if self.effort is not None:
            declared.append(
                Argument(
                    "reasoning_effort",
                    choices=self.effort.levels,
                    default=self.effort.default,
                )
            )
        return declared

    def validate(self, arguments: Dict[str, Any], template_name: str = ""):
        if self.off is None and arguments["enable_thinking"] is False:
            raise TemplateArgumentError(
                f"Template '{template_name}' cannot turn thinking off "
                f"(enable_thinking=False is not supported)."
            )
        if isinstance(self.history, Keep) and arguments["preserve_thinking"] is False:
            raise TemplateArgumentError(
                f"Template '{template_name}' always keeps earlier reasoning "
                f"(preserve_thinking=False is not supported)."
            )

    # ------------------------------------------------------------------
    # Text pieces
    # ------------------------------------------------------------------
    def _tag(self, level) -> str:
        if self.effort is None or self.effort.tag is None:
            return ""
        return self.effort.tag[level]

    def block(self, reasoning: str, level=None) -> str:
        """The think block of a turn whose reasoning is written out."""
        text = self.think_block.replace(TAG_PLACEHOLDER, self._tag(level))
        return text.replace(REASONING_PLACEHOLDER, reasoning)

    def prefill_on(self, level=None) -> str:
        """The "thinking on" generation prefill."""
        if self.prefill is not None:
            return self.prefill.replace(TAG_PLACEHOLDER, self._tag(level))
        head = self.think_block.split(REASONING_PLACEHOLDER)[0]
        return head.replace(TAG_PLACEHOLDER, self._tag(level))

    def generation_prefill(self, arguments: Dict[str, Any]) -> str:
        """What follows the assistant header when the model is about to generate."""
        if not arguments["enable_thinking"]:
            return self.off
        return self.prefill_on(arguments.get("reasoning_effort"))

    def effort_text(self, arguments: Dict[str, Any]) -> str:
        """The text filling ``{effort_text}`` under the given arguments."""
        if self.effort is None or not self.effort.text:
            return ""
        if self.effort.needs_thinking and not arguments["enable_thinking"]:
            return ""
        return self.effort.text.get(arguments.get("reasoning_effort"), "")

    def message_level(self, recorded_level):
        """The effort level of a past turn: what it records, else the default."""
        if self.effort is None:
            return None
        level = self.effort.message_default if recorded_level is None else recorded_level
        if level not in self.effort.levels:
            raise ConversationError(
                f"Message records reasoning_effort={level!r}, which is not one of "
                f"the levels {self.effort.levels!r}."
            )
        return level

    def drops_history(self, arguments: Dict[str, Any], has_tools: bool) -> bool:
        """Whether earlier turns lose their reasoning under these arguments."""
        return (
            (arguments["enable_thinking"] or self.past_thinking_from == "message")
            and isinstance(self.history, Drop)
            and not arguments["preserve_thinking"]
            and not (self.history.unless_tools and has_tools)
        )

    def state(
        self,
        arguments: Dict[str, Any],
        before_boundary: bool,
        has_tools: bool,
        has_reasoning: bool = True,
        is_last: bool = False,
    ) -> str:
        """Which of the three forms an assistant turn's think block takes."""
        if self.past_thinking_from == "message":
            if self.drops_history(arguments, has_tools) and before_boundary:
                return DROPPED
            if has_reasoning:
                return SHOWN
            if is_last or self.empty_think_block == "every_turn":
                return OFF
            return DROPPED
        if not arguments["enable_thinking"] and not (
            self.preserve_overrides_off and arguments["preserve_thinking"]
        ):
            return OFF
        if self.drops_history(arguments, has_tools) and before_boundary:
            return DROPPED
        if not has_reasoning and not self.empty_reasoning_block:
            return DROPPED
        return SHOWN

    def leaves(self) -> str:
        """What stands where a think block is left out."""
        return self.history.leaves if isinstance(self.history, Drop) else ""

    def split_inline(self, content: str):
        """``(reasoning, content)`` if ``content`` carries its reasoning inline
        between ``inline_tags``; otherwise ``(None, content)``."""
        if self.inline_tags is None or not isinstance(content, str):
            return None, content
        open_tag, close_tag = self.inline_tags
        if close_tag not in content:
            return None, content
        before, after = content.split(close_tag)[0], content.split(close_tag)[-1]
        if self.strip:
            before = before.rstrip(self.strip)
        reasoning = before.split(open_tag)[-1]
        if self.strip:
            reasoning, after = reasoning.lstrip(self.strip), after.lstrip(self.strip)
        if self.inline_strip:
            reasoning, after = reasoning.strip(self.inline_strip), after.strip(self.inline_strip)
        return reasoning, after
