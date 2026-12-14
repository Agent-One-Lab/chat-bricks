# Defer annotation evaluation so the type-only ``PreTrainedTokenizer`` import
# (which pulls transformers -> torch, ~5s) stays under TYPE_CHECKING and never
# loads on a bare ``import chat_bricks``.
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Union

from .errors import ConversationError, content_part_type
from .registry import get_template
from .templates import HFTemplate, Template

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


class Chat:
    def __init__(
        self,
        template: str | Template | HFTemplate,
        messages: List[Dict] = None,
        tools=None,
        skills=None,
        tokenizer: PreTrainedTokenizer = None,
        ignore_tool_calls: bool = False,
        use_token_ids: bool = True,
    ):
        """
        Args:
            template: The name of the template to use.
            messages: The messages to use for the chat.
            tools: The tools to use for the chat.
            skills: Optional list of skill objects/dicts to advertise via the template's
                ``{skills}`` placeholder (requires ``skills_template`` on the template).
            tokenizer: The tokenizer to use for the chat.
            ignore_tool_calls: Drop ``tool_calls`` from the messages.
            use_token_ids: Splice an assistant message's ``token_ids`` (the ids the model
                generated) into tokenization instead of re-encoding its text. When False,
                ``token_ids`` are dropped and every turn is re-encoded from text.
        """
        if isinstance(template, str):
            self.template = get_template(template, tokenizer=tokenizer)
        else:
            self.template = template

        # Message content format: a list of typed parts, or a plain string.
        # chat-bricks templates always take list content. HF templates take list
        # content only for vision-language models; text-only models keep strings.
        if isinstance(self.template, HFTemplate):
            self.use_list_content = self.template.supports_vision()
        else:
            self.use_list_content = True

        self.ignore_tool_calls = ignore_tool_calls
        self.use_token_ids = use_token_ids
        self.messages = self.preprocess_messages(messages)
        self.tokenizer = tokenizer
        self.tools = tools
        self.skills = skills
        self.flags = {}

    def _detect_labels(self, messages):
        if not messages:
            raise ConversationError("The conversation has no messages.")
        message = messages[0]
        if "role" in message and "content" in message:
            return "role", "content"
        elif "from" in message and "value" in message:
            return "from", "value"
        else:
            raise ConversationError("Cannot find role label and content label in the data.")

    def preprocess_messages(self, messages: List[Dict]) -> List[Dict]:
        """
        Preprocess the messages for the chat. Since we don't change message content, we don't copy it here.
        """
        processed_messages = []

        for message in messages:
            processed_message = {}
            for k, v in message.items():
                if k == "tool_calls" and self.ignore_tool_calls:
                    continue
                processed_message[k] = v
            processed_messages.append(processed_message)

        processed_messages = self.convert_to_hf_format_messages(processed_messages)

        return processed_messages

    def _convert_single_message_to_hf_format(self, message: Dict) -> Dict:
        if isinstance(message["content"], str):
            # chat-bricks templates take string content as it is (some write a
            # string differently from a list of parts); HF vision templates
            # expect a list of parts.
            if self.use_list_content and isinstance(self.template, HFTemplate):
                message["content"] = [{"type": "text", "text": message["content"]}]
        elif isinstance(message["content"], list):
            if self.use_list_content:
                for item in message["content"]:
                    if content_part_type(item) == "text":
                        continue
                    elif item["type"] in ["image", "image_url"]:
                        pass
                    else:
                        raise ConversationError(f"Invalid message type: {item['type']}")
            else:
                if (
                    len(message["content"]) == 1
                    and content_part_type(message["content"][0]) == "text"
                ):
                    message["content"] = message["content"][0]["text"]

    def convert_to_hf_format_messages(
        self, messages: Union[List[Dict], Dict[str, List[Dict]]]
    ) -> List[Dict]:
        hf_messages = []

        if messages is None:
            return None

        role_label, content_label = self._detect_labels(messages)
        for message in messages:
            hf_message = {
                "role": message[role_label],
                # Tool-call assistant turns often omit content entirely; treat a
                # missing content field the same as an empty one.
                "content": message.get(content_label, ""),
            }
            if "tool_calls" in message:
                hf_message["tool_calls"] = message["tool_calls"]
            # ``tool_call_id`` ties a tool result to its call (templates that
            # order or label results need it); ``tools`` is a catalogue attached
            # to one message rather than to the whole conversation.
            for key in ("tool_call_id", "tools"):
                if key in message:
                    hf_message[key] = message[key]
            # A message's name, for templates that write it (name_template)
            if "name" in message and getattr(self.template, "name_template", None) is not None:
                hf_message["name"] = message["name"]
            # The tool a result came from, for templates that label results
            # with it ({tool_name}), and the id of the call it answers when it
            # is given as ``id`` (order="call_when_all_match")
            # Fields the template writes for a system message (current_date, ...)
            system_policy = getattr(self.template, "system_policy", None)
            if hf_message["role"] == "system" and system_policy is not None:
                for key in system_policy.message_fields or {}:
                    if key in message:
                        hf_message[key] = message[key]
            if hf_message["role"] == "tool":
                for key in ("tool", "name", "id"):
                    if key in message:
                        hf_message[key] = message[key]
            # Reasoning must survive normalization: HF chat templates (e.g.
            # Qwen3) read ``reasoning_content`` to render <think> blocks, and
            # dropping it here silently trains empty thinking.
            if "reasoning_content" in message:
                hf_message["reasoning_content"] = message["reasoning_content"]
            # ``reasoning`` is the common alias of ``reasoning_content``, and
            # ``reasoning_effort`` records the effort level a turn was sampled
            # at (templates whose think tag depends on effort read it back).
            # Templates may also declare native reasoning fields of their own.
            for key in self._reasoning_fields():
                if key in message:
                    hf_message[key] = message[key]
            # Generated token ids must survive normalization too: tokenization
            # splices them for assistant turns to avoid retokenization drift.
            # Dropping them here falls back to re-encoding text, which is what
            # ``use_token_ids=False`` asks for.
            if self.use_token_ids and "token_ids" in message:
                hf_message["token_ids"] = message["token_ids"]
            hf_messages.append(hf_message)

        for message in hf_messages:
            self._convert_single_message_to_hf_format(message)

        return hf_messages

    def _reasoning_fields(self) -> List[str]:
        fields = ["reasoning", "reasoning_effort"]
        aliases = getattr(self.template, "aliases", None)
        if aliases is not None:
            fields += list(aliases.message_effort)
        return fields

    def set_messages(self, messages: List[Dict]):
        """Set the messages for the chat."""
        self.messages = self.convert_to_hf_format_messages(messages)

    def prompt(self, add_generation_prompt=False, tools=None, skills=None, **kwargs) -> str:
        """Get the prompt for the chat.

        Args:
            add_generation_prompt: Whether to add the generation prompt.
            tools: The tools to use for the chat.
            skills: Optional list of skill objects/dicts (see ``Chat.__init__``).
            **kwargs: Additional keyword arguments to pass to the template render method.

        Returns:
            The string formatted prompt for the messages after applying the chat template.
        """
        self.flags["add_generation_prompt"] = add_generation_prompt
        tools = tools or self.tools
        skills = skills if skills is not None else self.skills
        prompt, _, _, _ = self.template.render(
            messages=self.messages,
            tools=tools,
            skills=skills,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        return prompt

    def prompt_with_mask(
        self, add_generation_prompt=False, tools=None, skills=None, **kwargs
    ) -> str:
        """Get the prompt for the chat with highlight on the masked parts.

        Args:
            add_generation_prompt: Whether to add the generation prompt.
            tools: The tools to use for the chat.
            skills: Optional list of skill objects/dicts (see ``Chat.__init__``).
            **kwargs: Additional keyword arguments to pass to the template render method.

        Returns:
            The string formatted prompt for the messages after applying the chat template with highlight on the masked parts.
        """
        tools = tools or self.tools
        skills = skills if skills is not None else self.skills
        prompt_with_mask, _, _ = self.template.render_with_mask(
            messages=self.messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            skills=skills,
            **kwargs,
        )
        return prompt_with_mask

    def vision_inputs(self) -> List[Any]:
        return self.template.get_vision_inputs(self.messages)

    def tokenize(
        self,
        tokenizer: PreTrainedTokenizer = None,
        add_generation_prompt=False,
        tools=None,
        skills=None,
        processor=None,
        train_on_last_turn_only=False,
        return_tensors: str = "pt",
        **kwargs,
    ) -> List[int]:
        """Tokenize the messages.

        Args:
            tokenizer: The tokenizer to use for the chat.
            add_generation_prompt: Whether to add the generation prompt.
            tools: The tools to use for the chat.
            skills: Optional list of skill objects/dicts (see ``Chat.__init__``).
            processor: The processor to use for the chat.
            return_tensors: ``"pt"`` (default) returns torch tensors of shape
                ``(1, n)``; ``None`` returns plain lists of length ``n``.

        Returns:
            inputs (dict): Inputs for helping training.
                - input_ids
                - attention_mask
                - labels
                - action_mask
                - multi_modal_inputs
        """
        if tokenizer is None:
            tokenizer = self.tokenizer
        if tokenizer is None:
            # HF templates load their own tokenizer, and HFTemplate.encode uses
            # it regardless of what is passed here; expose it rather than raising
            # when the caller supplied none. Base templates carry no tokenizer,
            # so for them this stays None and we raise below as before.
            tokenizer = getattr(self.template, "tokenizer", None)
        if tokenizer is None:
            raise ValueError(
                "Tokenizer is not set. Set it when initializing the chat or pass it as an argument."
            )

        if tools is None:
            tools = self.tools
        if skills is None:
            skills = self.skills

        return self.template.encode(
            messages=self.messages,
            tokenizer=tokenizer,
            return_tensors=return_tensors,
            tools=tools,
            skills=skills,
            add_generation_prompt=add_generation_prompt,
            processor=processor,
            train_on_last_turn_only=train_on_last_turn_only,
            **kwargs,
        )

    def append(self, message: Union[Dict]):
        self._convert_single_message_to_hf_format(message)
        self.messages.append(message)
