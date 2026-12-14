from ..constants import ToolPlacement
from ..policies import (Aliases, Argument, AssistantPolicy, By, Drop, Effort, FunctionJsonFormatter,
                        GlobalPolicy, Json, JsonCompactFormatter, JsonFormatter,
                        JsonFormatterNoBreakLine, JsonIndentedFormatter,
                        JsonObject, JsonQwenFormatter, JsonType, Keep,
                        Llama32DateProcessor, PerArgument,
                        Qwen25AssistantContentProcessor, ReasoningPolicy, RequestPolicy,
                        Segments, SystemPolicy, ToolCallPolicy, ToolMainContentProcessor,
                        ToolPolicy, ToolResultPolicy, TypeScriptFormatter,
                        xml_attribute)
from ..policies.assistant_policy import AssistantContentProcessor
from ..policies.k2 import K2ArgumentType, K2ToolPresentation
from ..policies.k2 import official_template as k2_official_template
from ..templates import Template
from . import register_template
from .deepseek_templates import DEEPSEEK_V4_1_CHAT_TEMPLATE
from .glm_templates import GLM_4_5_CHAT_TEMPLATE
from .qwen_templates import (QWEN3_5_CHAT_TEMPLATE, QWEN3_6_CHAT_TEMPLATE,
                             QWEN3_8_CHAT_TEMPLATE)

register_template(
    Template(
        name="qwen2.5-no-system-tool",
        system_template="<|im_start|>system\n{system_message}<|im_end|>\n",
        system_message="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant\n{content}<|im_end|>\n",
        observations_template="<|im_start|>user\n<tool_response>\n{observation}\n</tool_response><|im_end|>\n",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(system_message_anywhere=True),
    )
)

register_template(
    Template(
        name="qwen2.5-vl",
        system_template="<|im_start|>system\n{system_message}<|im_end|>\n",
        system_message="You are a helpful assistant.",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant\n{content}<|im_end|>\n",
        observations_template="<|im_start|>tool\n{observation}<|im_end|>\n",
        vision_start="<|vision_start|>",
        vision_end="<|vision_end|>",
        image_token="<|image_pad|>",
        video_token="<|video_pad|>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(system_message_anywhere=True),
    )
)

register_template(
    Template(
        name="qwen2.5-vl-system-tool",
        system_template="<|im_start|>system\n{system_message}{tools}<|im_end|>\n",
        system_message="You are a helpful assistant.",
        tools_template="""# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>""",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant\n{content}<|im_end|>\n",
        observations_template="<|im_start|>tool\n{observation}<|im_end|>\n",
        vision_start="<|vision_start|>",
        vision_end="<|vision_end|>",
        image_token="<|image_pad|>",
        video_token="<|video_pad|>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(
            separator="\n\n", empty_system_message="keep", system_message_anywhere=True
        ),
    )
)

register_template(
    Template(
        name="qwen3-vl-instruct",
        system_template="<|im_start|>system\n{system_message}{tools}<|im_end|>\n",
        tools_template="""# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>""",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant{content}{tool_calls}<|im_end|>\n",
        generation_prompt="<|im_start|>assistant\n",
        single_tool_call_template="\n<tool_call>\n{tool_call}\n</tool_call>",
        observations_template="<|im_start|>user{observations}<|im_end|>\n",
        single_observation_template="\n<tool_response>\n{observation}\n</tool_response>",
        vision_start="<|vision_start|>",
        vision_end="<|vision_end|>",
        image_token="<|image_pad|>",
        video_token="<|video_pad|>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(separator="\n\n", empty_system_message="keep"),
        assistant_policy=AssistantPolicy(
            content_processor=Qwen25AssistantContentProcessor(),
        ),
        chat_template="{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {%- if messages[0].content is string %}\n            {{- messages[0].content }}\n        {%- else %}\n            {%- for content in messages[0].content %}\n                {%- if 'text' in content %}\n                    {{- content.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {{- '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' }}\n        {%- if messages[0].content is string %}\n            {{- messages[0].content }}\n        {%- else %}\n            {%- for content in messages[0].content %}\n                {%- if 'text' in content %}\n                    {{- content.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set image_count = namespace(value=0) %}\n{%- set video_count = namespace(value=0) %}\n{%- for message in messages %}\n    {%- if message.role == \"user\" %}\n        {{- '<|im_start|>' + message.role + '\\n' }}\n        {%- if message.content is string %}\n            {{- message.content }}\n        {%- else %}\n            {%- for content in message.content %}\n                {%- if content.type == 'image' or 'image' in content or 'image_url' in content %}\n                    {%- set image_count.value = image_count.value + 1 %}\n                    {%- if add_vision_id %}Picture {{ image_count.value }}: {% endif -%}\n                    <|vision_start|><|image_pad|><|vision_end|>\n                {%- elif content.type == 'video' or 'video' in content %}\n                    {%- set video_count.value = video_count.value + 1 %}\n                    {%- if add_vision_id %}Video {{ video_count.value }}: {% endif -%}\n                    <|vision_start|><|video_pad|><|vision_end|>\n                {%- elif 'text' in content %}\n                    {{- content.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {{- '<|im_start|>' + message.role + '\\n' }}\n        {%- if message.content is string %}\n            {{- message.content }}\n        {%- else %}\n            {%- for content_item in message.content %}\n                {%- if 'text' in content_item %}\n                    {{- content_item.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and message.content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {%- if message.content is string %}\n            {{- message.content }}\n        {%- else %}\n            {%- for content in message.content %}\n                {%- if content.type == 'image' or 'image' in content or 'image_url' in content %}\n                    {%- set image_count.value = image_count.value + 1 %}\n                    {%- if add_vision_id %}Picture {{ image_count.value }}: {% endif -%}\n                    <|vision_start|><|image_pad|><|vision_end|>\n                {%- elif content.type == 'video' or 'video' in content %}\n                    {%- set video_count.value = video_count.value + 1 %}\n                    {%- if add_vision_id %}Video {{ video_count.value }}: {% endif -%}\n                    <|vision_start|><|video_pad|><|vision_end|>\n                {%- elif 'text' in content %}\n                    {{- content.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n{%- endif %}\n",
    )
)

register_template(
    Template(
        name="qwen2.5",
        system_template="<|im_start|>system\n{system_message}{tools}<|im_end|>\n",
        system_message="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        tools_template="""# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>""",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant{content}{tool_calls}<|im_end|>\n",
        generation_prompt="<|im_start|>assistant\n",
        single_tool_call_template="\n<tool_call>\n{tool_call}\n</tool_call>",
        observations_template="<|im_start|>user{observations}<|im_end|>\n",
        single_observation_template="\n<tool_response>\n{observation}\n</tool_response>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(
            separator="\n\n", empty_system_message="keep", system_message_anywhere=True
        ),
        assistant_policy=AssistantPolicy(
            content_processor=Qwen25AssistantContentProcessor(),
        ),
    )
)


register_template(
    Template(
        name="qwen2.5-think",
        system_template="<|im_start|>system\n{system_message}{tools}<|im_end|>\n",
        system_message="You are a helpful assistant. To answer the user's question, you first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.",
        # NOTE: the legacy ``system_template_with_tools`` for this template
        # entirely replaced ``system_message`` with a tool-aware preamble (and
        # used an unusual ``<|im_start|>`` without the ``system`` role label).
        # The new section-template pattern instead appends a tools block to the
        # normal system message, which is the cleaner behaviour. Tests that
        # asserted byte-for-byte on the legacy preamble will need updating.
        tools_template="""# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<think> [reasoning process here] </think>\n<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>\nYou must think first before calling any tool.""",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant\n<think>{content}<|im_end|>\n",
        observations_template="<|im_start|>user\n<tool_response>\n{observation}\n</tool_response><|im_end|>\n",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(separator="\n\n", empty_system_message="keep"),
        vision_start="<|vision_start|>",
        vision_end="<|vision_end|>",
        image_token="<|image_pad|>",
        video_token="<|video_pad|>",
    )
)

register_template(
    Template(
        name="qwen3",
        system_template="<|im_start|>system\n{system_message}{tools}<|im_end|>\n",
        tools_template="""# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>""",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant\n{think_block}{content}{tool_calls}<|im_end|>\n",
        generation_prompt="<|im_start|>assistant\n{think_prefill}",
        # A turn's think block follows the message, not `enable_thinking`: a turn
        # with reasoning (the `reasoning_content` field, or `<think>...</think>`
        # inline in its content) gets its block, the last message gets an empty
        # block when it has none, and turns before the last user message lose
        # theirs. `enable_thinking=False` only prefills an empty block for the
        # next generation; with thinking on the model opens the block itself.
        reasoning=ReasoningPolicy(
            think_block="<think>\n{reasoning_content}\n</think>\n\n",
            off="<think>\n\n</think>\n\n",
            prefill="",
            history=Drop(),
            past_thinking_from="message",
            inline_tags=("<think>", "</think>"),
            strip="\n",
        ),
        # Non-ASCII text in tool definitions is written as is, like `tojson`.
        tool_policy=ToolPolicy(formatter=JsonQwenFormatter(ensure_ascii=False)),
        tool_call_policy=ToolCallPolicy(
            tool_call='<tool_call>\n{{"name": "{name}", "arguments": {arguments}}}\n</tool_call>',
            separator="\n",
            after_content="\n",
            arguments=JsonObject(),
        ),
        observations_template="<|im_start|>user{observations}<|im_end|>\n",
        single_observation_template="\n<tool_response>\n{observation}\n</tool_response>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(
            separator="\n\n", empty_system_message="keep", system_message_anywhere=True
        ),
        chat_template="{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if message.content is string %}\n        {%- set content = message.content %}\n    {%- else %}\n        {%- set content = '' %}\n    {%- endif %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in content %}\n                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if loop.index0 > ns.last_query_index %}\n            {%- if loop.last or (not loop.last and reasoning_content) %}\n                {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n            {%- else %}\n                {{- '<|im_start|>' + message.role + '\\n' + content }}\n            {%- endif %}\n        {%- else %}\n            {{- '<|im_start|>' + message.role + '\\n' + content }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}",
    )
)

# The Qwen3.5 family (3.5, 3.6, 3.8): tools listed before the system text, calls
# written as `<function=name>` with one `<parameter=key>` per argument, every
# message's content trimmed. Non-string argument values are written with Python
# `str()` in 3.5 (e.g. `True`) and as JSON from 3.6 (e.g. `true`).
_QWEN3_5_CALL_INSTRUCTIONS = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
    "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
    "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> "
    "block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be "
    "specified\n- You may provide optional reasoning for your function call in natural language "
    "BEFORE the function call, but NOT after\n- If there is no function call available, answer the "
    "question like normal with your current knowledge and do not tell the user about function "
    "calls\n</IMPORTANT>"
)


def _qwen3_5_family(
    name: str, scalars: str, chat_template: str, empty_system_message: str, **reasoning
) -> Template:
    """A Qwen3.5-family template. ``empty_system_message``: see ``SystemPolicy``;
    ``reasoning``: the model's own ``ReasoningPolicy`` fields."""
    return Template(
        name=name,
        system_template="<|im_start|>system\n{effort_text}{tools}{system_message}<|im_end|>\n",
        tools_template=(
            "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{tools}\n</tools>"
            + _QWEN3_5_CALL_INSTRUCTIONS
        ),
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant\n{think_block}{content}{tool_calls}<|im_end|>\n",
        generation_prompt="<|im_start|>assistant\n{think_prefill}",
        global_policy=GlobalPolicy(trim_content=True),
        reasoning=ReasoningPolicy(
            think_block="<think>\n{reasoning_content}\n</think>\n\n",
            off="<think>\n\n</think>\n\n",
            history=Drop(),
            past_thinking_from="message",
            empty_think_block="every_turn",
            strip="\n",
            **reasoning,
        ),
        tool_policy=ToolPolicy(formatter=JsonQwenFormatter(ensure_ascii=False)),
        tool_call_policy=ToolCallPolicy(
            tool_call="<tool_call>\n<function={name}>\n{arguments}</function>\n</tool_call>",
            separator="\n",
            after_content="\n\n",
            arguments=PerArgument(
                argument="<parameter={key}>\n{value}\n</parameter>\n", scalars=scalars
            ),
        ),
        observations_template="<|im_start|>user{observations}<|im_end|>\n",
        single_observation_template="\n<tool_response>\n{observation}\n</tool_response>",
        vision_start="<|vision_start|>",
        vision_end="<|vision_end|>",
        image_token="<|image_pad|>",
        video_token="<|video_pad|>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(separator="\n\n", empty_system_message=empty_system_message),
        chat_template=chat_template,
    )


# Qwen3.5 and 3.6 write an empty system block for an empty system message, and
# read reasoning from <think> tags in the content too.
register_template(
    _qwen3_5_family(
        "qwen3.5",
        "python",
        QWEN3_5_CHAT_TEMPLATE,
        empty_system_message="block_only",
        inline_tags=("<think>", "</think>"),
    )
)
register_template(
    _qwen3_5_family(
        "qwen3.6",
        "json",
        QWEN3_6_CHAT_TEMPLATE,
        empty_system_message="block_only",
        inline_tags=("<think>", "</think>"),
    )
)

# Qwen3.8 has an effort sentence as the first system section (xhigh, the
# default, and low; none for medium or with thinking off), drops an empty system
# message, and keeps reasoning on every turn unless preserve_thinking=False.
register_template(
    _qwen3_5_family(
        "qwen3.8",
        "json",
        QWEN3_8_CHAT_TEMPLATE,
        empty_system_message="drop",
        default_preserve_thinking=True,
        effort=Effort(
            levels=["xhigh", "medium", "low"],
            default="xhigh",
            text={
                "xhigh": (
                    "Reasoning effort is set to xhigh. Please think carefully through the "
                    "task, validate key assumptions, consider plausible alternatives, and "
                    "prioritize correctness, consistency, and clarity in the final answer."
                ),
                "low": (
                    "Reasoning effort is set to low. Keep your thinking brief and focused, "
                    "moving directly to the conclusion without unnecessary elaboration."
                ),
            },
            needs_thinking=True,
        ),
    )
)

register_template(
    Template(
        name="qwen3-instruct",
        system_template="<|im_start|>system\n{system_message}{tools}<|im_end|>\n",
        tools_template="""# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>""",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant{content}{tool_calls}<|im_end|>\n",
        generation_prompt="<|im_start|>assistant\n",
        single_tool_call_template="\n<tool_call>\n{tool_call}\n</tool_call>",
        observations_template="<|im_start|>user{observations}<|im_end|>\n",
        single_observation_template="\n<tool_response>\n{observation}\n</tool_response>",
        vision_start="<|vision_start|>",
        vision_end="<|vision_end|>",
        image_token="<|image_pad|>",
        video_token="<|video_pad|>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(
            separator="\n\n", empty_system_message="keep", system_message_anywhere=True
        ),
        assistant_policy=AssistantPolicy(
            content_processor=Qwen25AssistantContentProcessor(),
        ),
        chat_template="{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {%- if messages[0].content is string %}\n            {{- messages[0].content }}\n        {%- else %}\n            {%- for content in messages[0].content %}\n                {%- if 'text' in content %}\n                    {{- content.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {{- '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' }}\n        {%- if messages[0].content is string %}\n            {{- messages[0].content }}\n        {%- else %}\n            {%- for content in messages[0].content %}\n                {%- if 'text' in content %}\n                    {{- content.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set image_count = namespace(value=0) %}\n{%- set video_count = namespace(value=0) %}\n{%- for message in messages %}\n    {%- if message.role == \"user\" %}\n        {{- '<|im_start|>' + message.role + '\\n' }}\n        {%- if message.content is string %}\n            {{- message.content }}\n        {%- else %}\n            {%- for content in message.content %}\n                {%- if content.type == 'image' or 'image' in content or 'image_url' in content %}\n                    {%- set image_count.value = image_count.value + 1 %}\n                    {%- if add_vision_id %}Picture {{ image_count.value }}: {% endif -%}\n                    <|vision_start|><|image_pad|><|vision_end|>\n                {%- elif content.type == 'video' or 'video' in content %}\n                    {%- set video_count.value = video_count.value + 1 %}\n                    {%- if add_vision_id %}Video {{ video_count.value }}: {% endif -%}\n                    <|vision_start|><|video_pad|><|vision_end|>\n                {%- elif 'text' in content %}\n                    {{- content.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {{- '<|im_start|>' + message.role + '\\n' }}\n        {%- if message.content is string %}\n            {{- message.content }}\n        {%- else %}\n            {%- for content_item in message.content %}\n                {%- if 'text' in content_item %}\n                    {{- content_item.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and message.content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {%- if message.content is string %}\n            {{- message.content }}\n        {%- else %}\n            {%- for content in message.content %}\n                {%- if content.type == 'image' or 'image' in content or 'image_url' in content %}\n                    {%- set image_count.value = image_count.value + 1 %}\n                    {%- if add_vision_id %}Picture {{ image_count.value }}: {% endif -%}\n                    <|vision_start|><|image_pad|><|vision_end|>\n                {%- elif content.type == 'video' or 'video' in content %}\n                    {%- set video_count.value = video_count.value + 1 %}\n                    {%- if add_vision_id %}Video {{ video_count.value }}: {% endif -%}\n                    <|vision_start|><|video_pad|><|vision_end|>\n                {%- elif 'text' in content %}\n                    {{- content.text }}\n                {%- endif %}\n            {%- endfor %}\n        {%- endif %}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n{%- endif %}\n",
    )
)

register_template(
    Template(
        name="deepseek-prover",
        system_template="{system_message}\n",
        system_message="You are an AI programming assistant, utilizing the Deepseek Coder model, developed by Deepseek Company, and you only answer questions related to computer science. For politically sensitive questions, security and privacy issues, and other non-computer science questions, you will refuse to answer.",
        user_template="### Instruction:\n{content}\n",
        assistant_template="### Response:\n{content}\n<|EOT|>\n",
        stop_words=["<|EOT|>"],
    )
)


# TODO: mistral template has many cornor cases, leave it for now
# register_template(
#     Template(
#         name="mistral",
#         system_template="{system_message}",
#         user_template="[INST] {content}[/INST] ",
#         user_template_with_tools="[AVAILABLE TOOLS] {tools} [/AVAILABLE TOOLS] [INST] {content}[/INST] ",
#         assistant_template="{content}</s>",
#         observations_template="{observation}",
#         stop_words=["</s>"],
#         system_policy=SystemPolicy(
#             use_system=False,
#         ),
#         tool_policy=ToolPolicy(
#             placement=ToolPlacement.LAST_USER,
#             formatter=JsonCompactFormatter()
#         )
#     )
# )

# TODO: system template includes current date
register_template(
    Template(
        name="llama-3.2",
        # Tools placement is FIRST_USER, so the catalogue lives in the user
        # message via ``user_template_with_tools``. The ``{tools}`` slot in the
        # system_template only carries the ``Environment: ipython`` flag header
        # that legacy ``system_template_with_tools`` injected when tools exist.
        global_policy=GlobalPolicy(prefix="<|begin_of_text|>"),
        system_template="<|start_header_id|>system<|end_header_id|>\n\n{tools}{system_message}<|eot_id|>",
        tools_template="Environment: ipython\n",
        user_template="<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>",
        user_template_with_tools="""<|start_header_id|>user<|end_header_id|>\n\nGiven the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {{"name": function name, "parameters": dictionary of argument name and its value}}.Do not use variables.\n\n{tools}\n\n{content}<|eot_id|>""",
        assistant_template="<|start_header_id|>assistant<|end_header_id|>\n\n{content}{tool_calls}<|eot_id|>",
        single_tool_call_template="{tool_call}",
        observations_template="""<|start_header_id|>ipython<|end_header_id|>\n\n"{observation}"<|eot_id|>""",
        stop_words=["<|eot_id|>"],
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            content_processor=Llama32DateProcessor(),
        ),
        tool_policy=ToolPolicy(
            placement=ToolPlacement.FIRST_USER, formatter=JsonIndentedFormatter()
        ),
    )
)

register_template(
    Template(
        name="glm-4",
        system_template="<|system|>\n{system_message}",
        user_template="<|user|>\n{content}",
        assistant_template="<|assistant|>\n{content}",
        stop_words=[""],
        global_policy=GlobalPolicy(prefix="[gMASK]<sop>"),
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            use_system_without_system_message=False,
        ),
    )
)

class _GLMReplyText(AssistantContentProcessor):
    """GLM writes a reply's text stripped, after ``prefix``, and nothing for an
    empty reply (GLM-4.5: ``prefix="\\n"``)."""

    def __init__(self, prefix: str = ""):
        self.prefix = prefix

    def __call__(self, text: str) -> str:
        text = (text or "").strip()
        return self.prefix + text if text else ""

    def jinja(self) -> str:
        return f"{{% if content | trim %}}{{{{ {self.prefix!r} ~ (content | trim) }}}}{{% endif %}}"


# GLM-4.5 (also GLM-4.5-Air and GLM-4.6, which ship the same chat template),
# checked against its official chat template:
#   - The tool catalogue is its own `<|system|>` block, before the system message;
#     without a system message, only that block is written.
#   - Every reply has a think block: its reasoning after the last user message,
#     `<think></think>` before it. Reasoning may also come inside the reply text.
#   - Tool calls are XML: the name, then one `<arg_key>`/`<arg_value>` pair per
#     argument. Tool results share one `<|observation|>` turn.
#   - Thinking cannot be turned off: the official thinking-off mode also appends
#     `/nothink` to every user message, which chat-bricks does not write.
register_template(
    Template(
        name="glm-4.5",
        global_policy=GlobalPolicy(prefix="[gMASK]<sop>"),
        system_template="{tools}<|system|>\n{system_message}",
        default_system_template="{tools}",
        tools_template=(
            "<|system|>\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n{tools}\n</tools>\n\n"
            "For each function call, output the function name and arguments within "
            "the following XML format:\n"
            "<tool_call>{{function-name}}\n"
            "<arg_key>{{arg-key-1}}</arg_key>\n<arg_value>{{arg-value-1}}</arg_value>\n"
            "<arg_key>{{arg-key-2}}</arg_key>\n<arg_value>{{arg-value-2}}</arg_value>\n"
            "...\n</tool_call>"
        ),
        user_template="<|user|>\n{content}",
        assistant_template="<|assistant|>{think_block}{content}{tool_calls}",
        generation_prompt="<|assistant|>{think_prefill}",
        assistant_policy=AssistantPolicy(content_processor=_GLMReplyText("\n")),
        reasoning=ReasoningPolicy(
            think_block="\n<think>{reasoning_content}</think>",
            # Thinking on: the prompt ends at `<|assistant|>`.
            prefill="",
            history=Drop(leaves="\n<think></think>"),
            inline_tags=("<think>", "</think>"),
            strip=" \t\r\n",
        ),
        tool_call_policy=ToolCallPolicy(
            tool_calls="{tool_call}",
            tool_call="\n<tool_call>{name}\n{arguments}</tool_call>",
            arguments=PerArgument("<arg_key>{key}</arg_key>\n<arg_value>{value}</arg_value>\n"),
        ),
        observations_template="<|observation|>{observations}",
        single_observation_template="\n<tool_response>\n{observation}\n</tool_response>",
        stop_words=["<|user|>", "<|observation|>", "<|endoftext|>"],
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            use_system_without_system_message=True,
        ),
        chat_template=GLM_4_5_CHAT_TEMPLATE,
    )
)

# GLM-4.7 (also GLM-4.7-Flash) and GLM-5 ship chat templates that differ only
# in Jinja whitespace control and render the same; both names follow them,
# checked against each. Compared with GLM-4.5, nothing is separated by newlines,
# a call's arguments are on one line, a reply without reasoning (or whose
# reasoning is dropped) has `</think>`, thinking on prefills `<think>` and off
# `</think>`, and `clear_thinking=False` keeps earlier reasoning. There is no
# `chat_template`: Jinja export is generated.
def _glm_4_7_family(name: str) -> Template:
    return Template(
        name=name,
        global_policy=GlobalPolicy(prefix="[gMASK]<sop>"),
        system_template="{tools}<|system|>{system_message}",
        default_system_template="{tools}",
        tools_template=(
            "<|system|>\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n{tools}\n</tools>\n\n"
            "For each function call, output the function name and arguments within "
            "the following XML format:\n"
            "<tool_call>{{function-name}}<arg_key>{{arg-key-1}}</arg_key><arg_value>{{arg-value-1}}</arg_value>"
            "<arg_key>{{arg-key-2}}</arg_key><arg_value>{{arg-value-2}}</arg_value>...</tool_call>"
        ),
        user_template="<|user|>{content}",
        assistant_template="<|assistant|>{think_block}{content}{tool_calls}",
        generation_prompt="<|assistant|>{think_prefill}",
        assistant_policy=AssistantPolicy(content_processor=_GLMReplyText()),
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="</think>",
            # A past turn's block follows the message, whatever enable_thinking says.
            past_thinking_from="message",
            empty_think_block="every_turn",
            history=Drop(leaves="</think>"),
            inline_tags=("<think>", "</think>"),
            strip=" \t\r\n",
        ),
        aliases=Aliases(
            arguments={"clear_thinking": ("preserve_thinking", {True: False, False: True})}
        ),
        tool_call_policy=ToolCallPolicy(
            tool_call="<tool_call>{name}{arguments}</tool_call>",
            arguments=PerArgument("<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"),
        ),
        observations_template="<|observation|>{observations}",
        single_observation_template="<tool_response>{observation}</tool_response>",
        stop_words=["<|user|>", "<|observation|>", "<|endoftext|>"],
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            use_system_without_system_message=True,
        ),
    )


register_template(_glm_4_7_family("glm-4.7"))
register_template(_glm_4_7_family("glm-5"))

# GLM-5.3 (also GLM-5.3-Flash, whose template differs only for media parts),
# checked against its official chat template. Compared with GLM-5:
#   - `<|system|>Reasoning Effort: Max` comes first (`low`/`high` give Low/High;
#     None is written as Max, as the official template does; other levels such as
#     "medium", which it silently writes as Max, are refused).
#   - Thinking cannot be turned off (the official template ignores
#     enable_thinking; chat-bricks refuses enable_thinking=False).
#   - Earlier reasoning is kept by default (clear_thinking=False); a turn without
#     reasoning, or whose reasoning is dropped, has `<think></think>`; reasoning is
#     written as given, not stripped.
#   - The tool list holds each tool's function object without `strict` and
#     `defer_loading`; tools with `defer_loading` are left out (tool search).
#   - Tool results follow the call order when the ids allow it.
# Tool search results (`tool_reference` items) and tool messages carrying several
# `output` entries are not supported yet, nor are media parts. The official
# template is not shipped as `chat_template` (its licence is not MIT), and the
# Jinja export is refused.
_GLM_5_3_EFFORT = {None: "Max", "low": "Low", "high": "High", "max": "Max"}

register_template(
    Template(
        name="glm-5.3",
        global_policy=GlobalPolicy(prefix="[gMASK]<sop>"),
        system_template="{effort_text}{tools}<|system|>{system_message}",
        default_system_template="{effort_text}{tools}",
        tools_template=(
            "<|system|>\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n{tools}</tools>\n\n"
            "For each function call, output the function name and arguments within "
            "the following XML format:\n"
            "<tool_call>{{function-name}}<arg_key>{{arg-key-1}}</arg_key><arg_value>{{arg-value-1}}</arg_value>"
            "<arg_key>{{arg-key-2}}</arg_key><arg_value>{{arg-value-2}}</arg_value>...</tool_call>"
        ),
        user_template="<|user|>{content}",
        assistant_template="<|assistant|>{think_block}{content}{tool_calls}",
        generation_prompt="<|assistant|>{think_prefill}",
        assistant_policy=AssistantPolicy(content_processor=_GLMReplyText()),
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            history=Drop(leaves="<think></think>"),
            default_preserve_thinking=True,
            inline_tags=("<think>", "</think>"),
            effort=Effort(
                levels=list(_GLM_5_3_EFFORT),
                default="max",
                text={level: f"<|system|>Reasoning Effort: {text}" for level, text in _GLM_5_3_EFFORT.items()},
            ),
        ),
        aliases=Aliases(
            arguments={"clear_thinking": ("preserve_thinking", {True: False, False: True})}
        ),
        tool_policy=ToolPolicy(formatter=FunctionJsonFormatter()),
        tool_call_policy=ToolCallPolicy(
            tool_call="<tool_call>{name}{arguments}</tool_call>",
            arguments=PerArgument("<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"),
        ),
        tool_result_policy=ToolResultPolicy(
            tool_result="<tool_response>{content}</tool_response>",
            tool_results="<|observation|>{tool_result}",
            order="call_when_ids_unique",
        ),
        stop_words=["<|user|>", "<|observation|>", "<|endoftext|>"],
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            use_system_without_system_message=True,
        ),
    )
)

# MiniMax-M2 and MiniMax-M2.5, checked against their official chat templates,
# which differ only in the default system text and in content given as None
# (M2 writes nothing, M2.5 the text "None", which chat-bricks refuses).
#   - One system turn: the system message (the default one when there is none or
#     its content is empty), its current_date / current_location fields, then the
#     tools. A system message that is not first is refused (the official
#     templates drop it).
#   - Reasoning is written only for turns after the last user message, and not
#     when empty; the generation prompt always opens a think block. Inline
#     <think> reasoning and the content after it lose their newlines at both ends.
#   - Tool calls are XML; tool results share one `]~b]tool` turn.
# Refused where the official templates fail or write something else: tools not
# given as {"function": ...}, a tool message not after an assistant message
# with tool calls, and tool content that is not a string. The official
# templates are not shipped (not MIT licensed); the Jinja export is refused.
def _minimax_m2(name: str, identity: str, refuse_none_content: bool) -> Template:
    return Template(
        name=name,
        global_policy=GlobalPolicy(prefix="]~!b[", refuse_none_content=refuse_none_content),
        system_template="]~b]system\n{system_message}{tools}[e~[\n",
        system_message=identity,
        tools_template=(
            "\n\n# Tools\nYou may call one or more tools to assist with the user query.\n"
            "Here are the tools available in JSONSchema format:\n\n<tools>\n{tools}</tools>\n\n"
            "When making tool calls, use XML format to invoke tools and pass parameters:\n\n"
            "<minimax:tool_call>\n<invoke name=\"tool-name-1\">\n"
            "<parameter name=\"param-key-1\">param-value-1</parameter>\n"
            "<parameter name=\"param-key-2\">param-value-2</parameter>\n...\n</invoke>\n"
            "</minimax:tool_call>"
        ),
        single_tool_template="<tool>{tool}</tool>\n",
        user_template="]~b]user\n{content}[e~[\n",
        assistant_template="]~b]ai\n{think_block}{content}{tool_calls}[e~[\n",
        generation_prompt="]~b]ai\n{think_prefill}",
        stop_words=["[e~["],
        reasoning=ReasoningPolicy(
            think_block="<think>\n{reasoning_content}\n</think>\n\n",
            history=Drop(leaves=""),
            empty_reasoning_block=False,
            inline_tags=("<think>", "</think>"),
            inline_strip="\n",
        ),
        tool_policy=ToolPolicy(
            formatter=FunctionJsonFormatter(drop_keys=(), skip_deferred=False, tool_suffix="", require_function=True)
        ),
        tool_call_policy=ToolCallPolicy(
            tool_calls="\n<minimax:tool_call>\n{tool_call}</minimax:tool_call>",
            tool_call='<invoke name="{name}">\n{arguments}</invoke>\n',
            arguments=PerArgument('<parameter name="{key}">{value}</parameter>\n'),
        ),
        tool_result_policy=ToolResultPolicy(
            tool_result="\n<response>{content}</response>",
            tool_results="]~b]tool{tool_result}[e~[\n",
            require_call=True,
            string_content_only=True,
        ),
        system_policy=SystemPolicy(
            default_when_empty=True,
            message_fields={
                "current_date": "\nCurrent date: {value}",
                "current_location": "\nCurrent location: {value}",
            },
        ),
    )


register_template(
    _minimax_m2(
        "minimax-m2",
        "You are MiniMax-M2, a helpful AI assistant built by MiniMax. Knowledge cutoff: 2025-06.",
        refuse_none_content=False,
    )
)
register_template(
    _minimax_m2(
        "minimax-m2.5",
        "You are a helpful assistant. Your name is MiniMax-M2.5 and is built by MiniMax.",
        refuse_none_content=True,
    )
)

register_template(
    Template(
        name="phi-4",
        system_template="<|im_start|>system<|im_sep|>{system_message}<|im_end|>",
        user_template="<|im_start|>user<|im_sep|>{content}<|im_end|>",
        assistant_template="<|im_start|>assistant<|im_sep|>{content}<|im_end|>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(system_message_anywhere=True),
    )
)

# Note: Partial align, some minor new-line problems.
register_template(
    Template(
        name="nemotron",
        system_template="<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{system_message}{tools}<|eot_id|>",
        tools_template="<AVAILABLE_TOOLS>{tools}</AVAILABLE_TOOLS>",
        user_template="<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>",
        assistant_template="<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>",
        observations_template="<|start_header_id|>user<|end_header_id|>\n\n<TOOL_RESPONSE>[{observation}]</TOOL_RESPONSE><|eot_id|>",
        stop_words=["<|eot_id|>"],
        system_policy=SystemPolicy(
            use_system=True,
            content_processor=lambda system_message, tools: f"\n{system_message}",
        ),
        tool_policy=ToolPolicy(
            placement=ToolPlacement.SYSTEM,
            content_processor=ToolMainContentProcessor(),
            formatter=JsonCompactFormatter(),
        ),
    )
)

# DeepSeek-R1-Distill-Qwen — intended for single-turn use. Unlike the official
# chat template, which strips everything up to ``</think>`` from every assistant
# message, this template keeps assistant content verbatim, so the reasoning in the
# (single) sampled response stays in the rendered/trained sequence. For multi-turn
# conversations it also keeps the reasoning of earlier assistant turns, which the
# model never sees at inference; don't use it for multi-turn reasoning data.
register_template(
    Template(
        name="deepseek-r1-distill-qwen",
        system_template="{system_message}",
        user_template="<｜User｜>{content}",
        assistant_template="<｜Assistant｜>{content}<｜end▁of▁sentence｜>",
        stop_words=["<｜end▁of▁sentence｜>"],
        generation_prompt="<｜Assistant｜><think>\n",
        global_policy=GlobalPolicy(prefix="<｜begin▁of▁sentence｜>"),
        system_policy=SystemPolicy(
            use_system=True,
            use_system_without_system_message=False,
        ),
        chat_template="{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls']%}{%- if not ns.is_first %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'\\n<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜><think>\\n'}}{% endif %}",
    )
)

# DeepSeek-V3.1 — full tool-call support, matches the chat_template shipped
# with `deepseek-ai/DeepSeek-V3.1`. Differences vs `deepseek-r1-distill-qwen`:
#   - No `<think>` opener in generation_prompt — V3.1 uses `</think>` to
#     end an empty thinking block (non-thinking mode by default)
#   - Tool catalogue lives in the system prompt
#   - Each call is `{name}<｜tool▁sep｜>{args_body}` inside a
#     `<｜tool▁call▁begin｜>...<｜tool▁call▁end｜>` wrapper; multiple calls
#     are grouped by `<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>`
#   - Tool responses live in their own `<｜tool▁output▁begin｜>...<｜tool▁output▁end｜>`
#     pair grouped by `<｜tool▁outputs▁begin｜>...<｜tool▁outputs▁end｜>`
#
# Body convention: `body_carries_name=False` — the function name lives
# in the marker via `<｜tool▁sep｜>`; the body following it is just args.
register_template(
    Template(
        name="deepseek-v3.1",
        system_template="{system_message}{tools}",
        tools_template=(
            "\n\n## Tools\nYou have access to the following tools:\n\n"
            "{tools}\n\n"
            "## Tool Use Rules\n"
            "When you need to call a tool, output it in the following format:\n"
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>NAME<｜tool▁sep｜>ARGUMENTS<｜tool▁call▁end｜><｜tool▁calls▁end｜>\n"
            "where NAME is the function name and ARGUMENTS is a JSON object "
            "with the function arguments."
        ),
        user_template="<｜User｜>{content}",
        assistant_template="<｜Assistant｜></think>{content}{tool_calls}<｜end▁of▁sentence｜>",
        generation_prompt="<｜Assistant｜></think>",
        tool_calls_template="<｜tool▁calls▁begin｜>{tool_calls}<｜tool▁calls▁end｜>",
        single_tool_call_template="<｜tool▁call▁begin｜>{tool_call}<｜tool▁call▁end｜>",
        observations_template="<｜tool▁outputs▁begin｜>{observations}<｜tool▁outputs▁end｜>",
        single_observation_template="<｜tool▁output▁begin｜>{observation}<｜tool▁output▁end｜>",
        stop_words=["<｜end▁of▁sentence｜>"],
        global_policy=GlobalPolicy(prefix="<｜begin▁of▁sentence｜>"),
        system_policy=SystemPolicy(
            use_system=True,
            use_system_without_system_message=False,
        ),
    )
)

# DeepSeek-V4 (`deepseek-ai/DeepSeek-V4-Pro` / `-Flash`) — DSML tool calling +
# a skills section. DeepSeek-V4 ships a *Python* encoder (`encoding/encoding_dsv4.py`)
# rather than a Jinja `chat_template`, so this brick is verified against that
# reference encoder and the fixture files shipped next to it:
#   - BOS prefix `<｜begin▁of▁sentence｜>`; system content sits at the very front.
#   - Tool catalogue lands in the system block as `\n\n## Tools\n\n...`, with each
#     tool's `function` dict dumped to one-line JSON (one per line). Extraction of
#     the `function` field is `ToolMainContentProcessor`; the spaced one-line JSON
#     is the default `JsonFormatter`.
#   - Tool CALLS use DSML: a `<｜DSML｜tool_calls>` block wrapping one
#     `<｜DSML｜invoke name="...">` per call, each argument its own
#     `<｜DSML｜parameter name="..." string="true|false">` element (args are NOT a
#     single JSON blob). Calls and parameters are each separated by a newline.
#   - Tool results merge into a user turn as `<｜User｜><tool_result>...</tool_result>`,
#     a blank line between parallel results, sorted by the order of their calls.
#     User text right after the results joins the same turn, and consecutive
#     user messages are one turn, a blank line apart.
#   - Extra roles: `developer` (a user turn that can carry the tool catalogue)
#     and `latest_reminder`.
#   - Thinking is on by default (`enable_thinking`, native `thinking_mode`): the
#     generation prompt ends with `<think>` and a turn is written
#     `<think>{reasoning}</think>{content}`. With thinking off both carry a lone
#     `</think>`, exactly like `deepseek-v3.1`.
#   - Without tools, reasoning before the last user turn is dropped, leaving
#     `</think>` (`preserve_thinking`, native `drop_thinking`).
#   - `reasoning_effort="max"` puts a fixed instruction right after BOS, in
#     thinking mode only. `"high"` and `None` add nothing.
# The `## Skills` section is a chat-bricks addition in V4's own markdown style
# (V4 has no native skills concept); it mirrors the tools section so a `load_skill`
# tool catalogue can be advertised alongside the function tools.
# DSML tag names: (calls, invoke, parameter). V4.1 puts a space after `｜DSML｜`.
_DSML_V4 = ("｜DSML｜tool_calls", "｜DSML｜invoke", "｜DSML｜parameter")
_DSML_V4_1 = ("｜DSML｜ calls", "｜DSML｜ invoke", "｜DSML｜ parameter")


def _deepseek_tools_template(calls: str, invoke: str, parameter: str) -> str:
    """The `## Tools` section of DeepSeek-V4 and V4.1, with their DSML tag names."""
    return (
        "\n\n## Tools\n\n"
        "You have access to a set of tools to help answer the user's question. "
        f'You can invoke tools by writing a "<{calls}>" block like the following:\n\n'
        f"<{calls}>\n"
        f'<{invoke} name="$TOOL_NAME">\n'
        f'<{parameter} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{parameter}>\n'
        "...\n"
        f"</{invoke}>\n"
        f'<{invoke} name="$TOOL_NAME2">\n'
        "...\n"
        f"</{invoke}>\n"
        f"</{calls}>\n\n"
        "String parameters should be specified as is and set `string=\"true\"`. "
        "For all other types (numbers, booleans, arrays, objects), pass the value "
        'in JSON format and set `string="false"`.\n\n'
        "If thinking_mode is enabled (triggered by <think>), you MUST output your "
        "complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        "### Available Tool Schemas\n\n"
        "{tools}\n\n"
        "You MUST strictly follow the above defined tool name and parameter schemas "
        "to invoke tool calls.\n"
    )


def _deepseek_tool_call_policy(calls: str, invoke: str, parameter: str) -> ToolCallPolicy:
    """One `invoke` per call, one `parameter` per argument: strings verbatim with
    string="true", everything else as JSON with string="false"."""
    return ToolCallPolicy(
        tool_calls=f"\n\n<{calls}>\n{{tool_call}}\n</{calls}>",
        tool_call=f'<{invoke} name="{{name}}">\n{{arguments}}\n</{invoke}>',
        separator="\n",
        arguments=PerArgument(
            f'<{parameter} name="{{key}}" string="{{is_string}}">{{value}}</{parameter}>',
            separator="\n",
            # Arguments that are not a JSON object become one `arguments`
            # parameter, as the reference encoders write them.
            unparsed_string="as_argument",
        ),
    )


def _deepseek_tool_result_policy() -> ToolResultPolicy:
    """Tool results are a user turn: consecutive results (and user text that
    follows them) share it, a blank line apart, in the order of the calls."""
    return ToolResultPolicy(
        tool_results="<｜User｜>{tool_result}",
        tool_result="<tool_result>{content}</tool_result>",
        separator="\n\n",
        merge=True,
        merge_following_user=True,
        order="call",
    )


DEEPSEEK_V4_EFFORT_MAX = (
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the "
    "problem to resolve the root cause, rigorously stress-testing your logic against "
    "all potential paths, edge cases, and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every "
    "intermediate step, considered alternative, and rejected hypothesis to ensure "
    "absolutely no assumption is left unchecked.\n\n"
)

register_template(
    Template(
        name="deepseek-v4",
        system_template="{system_message}{tools}{skills}",
        tools_template=_deepseek_tools_template(*_DSML_V4),
        skills_template=(
            "\n\n## Skills\n\n"
            "You may also load one of the following skills via the load_skill tool. "
            "Each skill bundles task-specific instructions and (optionally) scripts or "
            "references that become available only after the skill is loaded.\n\n"
            "### Available Skills\n\n"
            "{skills}\n\n"
            "Load a skill before relying on its capabilities.\n"
        ),
        single_skill_template="- {name}: {description}",
        user_template="<｜User｜>{content}",
        assistant_template="<｜Assistant｜>{think_block}{content}{tool_calls}<｜end▁of▁sentence｜>",
        generation_prompt="<｜Assistant｜>{think_prefill}",
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="</think>",
            # Reasoning before the last user turn is dropped, leaving `</think>`,
            # unless tools are defined (then every turn keeps its reasoning).
            # Tool results and developer messages are user turns in V4, so they
            # count as the boundary; earlier developer messages are dropped too.
            history=Drop(
                leaves="</think>",
                unless_tools=True,
                boundary_roles=("user", "tool", "developer"),
                also_drop_roles=("developer",),
            ),
            effort=Effort(
                levels=[None, "high", "max"],
                text={"max": DEEPSEEK_V4_EFFORT_MAX},
                needs_thinking=True,
            ),
        ),
        aliases=Aliases(
            arguments={
                "thinking_mode": ("enable_thinking", {"thinking": True, "chat": False}),
                "drop_thinking": ("preserve_thinking", {True: False, False: True}),
            }
        ),
        tool_call_policy=_deepseek_tool_call_policy(*_DSML_V4),
        tool_result_policy=_deepseek_tool_result_policy(),
        # `developer` behaves as a user turn that may carry the tool catalogue;
        # `latest_reminder` is a context note with its own marker.
        extra_roles={
            "developer": "<｜User｜>{content}{tools}",
            "latest_reminder": "<｜latest_reminder｜>{content}",
        },
        stop_words=["<｜end▁of▁sentence｜>"],
        global_policy=GlobalPolicy(prefix="<｜begin▁of▁sentence｜>{effort_text}", user_separator="\n\n"),
        system_policy=SystemPolicy(
            use_system=True,
            use_system_without_system_message=False,
        ),
        tool_policy=ToolPolicy(
            placement=ToolPlacement.SYSTEM,
            content_processor=ToolMainContentProcessor(),
            formatter=JsonFormatter(ensure_ascii=False),
            # Tools on a system or developer message are written in that message
            message_tools="in_place",
        ),
    )
)

# DeepSeek-V4.1 (`deepseek-ai/DeepSeek-V4.1-Flash`) — V4 with three changes (see
# the model's `encoding/README.md`), checked against its official chat template:
#   - DSML tag names have a space after `｜DSML｜`, and calls are `<｜DSML｜ calls>`.
#   - Reasoning effort is a budget from 1 to 100 ("low" 50, "medium" 62, "high"
#     75, the default, "max" 100), written in thinking mode at the start of the
#     system block, which is then written even without a system message.
#   - The system block starts with `<｜System｜>`, and a system message may come
#     later in the conversation; it counts as a user turn.
# There is no `developer` role. Tool-call arguments given as a JSON string are
# parsed, as the reference encoder (`encoding/encoding.py`) does; the official
# chat template would write the string as one `arguments` parameter.
DEEPSEEK_V4_1_EFFORT = (
    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more "
    "thorough the reasoning)\n\n"
)
_DEEPSEEK_V4_1_BUDGETS = {
    "low": 50,
    "medium": 62,
    "high": 75,
    "max": 100,
    **{budget: budget for budget in range(1, 101)},
}

register_template(
    Template(
        name="deepseek-v4.1",
        global_policy=GlobalPolicy(prefix="<｜begin▁of▁sentence｜>", user_separator="\n\n"),
        system_template="<｜System｜>{effort_text}{system_message}{tools}",
        tools_template=_deepseek_tools_template(*_DSML_V4_1),
        user_template="<｜User｜>{content}",
        assistant_template="<｜Assistant｜>{think_block}{content}{tool_calls}<｜end▁of▁sentence｜>",
        generation_prompt="<｜Assistant｜>{think_prefill}",
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="</think>",
            # As V4, with a later system message also counting as a user turn.
            history=Drop(
                leaves="</think>",
                unless_tools=True,
                boundary_roles=("user", "tool", "system"),
            ),
            effort=Effort(
                levels=list(_DEEPSEEK_V4_1_BUDGETS),
                default="high",
                text={
                    level: DEEPSEEK_V4_1_EFFORT.format(budget=budget)
                    for level, budget in _DEEPSEEK_V4_1_BUDGETS.items()
                },
                needs_thinking=True,
            ),
        ),
        aliases=Aliases(
            arguments={
                "thinking_mode": ("enable_thinking", {"thinking": True, "chat": False}),
                "drop_thinking": ("preserve_thinking", {True: False, False: True}),
            }
        ),
        tool_call_policy=_deepseek_tool_call_policy(*_DSML_V4_1),
        tool_result_policy=_deepseek_tool_result_policy(),
        extra_roles={"latest_reminder": "<｜latest_reminder｜>{content}"},
        stop_words=["<｜end▁of▁sentence｜>"],
        # The effort text and the tools section bring their own blank lines; an
        # empty system message still writes `<｜System｜>`.
        system_policy=SystemPolicy(
            separator="", empty_system_message="block_only", system_message_anywhere=True
        ),
        tool_policy=ToolPolicy(
            placement=ToolPlacement.SYSTEM,
            content_processor=ToolMainContentProcessor(),
            formatter=JsonFormatter(ensure_ascii=False),
            # Tools on a system or developer message are written in that message
            message_tools="in_place",
        ),
        chat_template=DEEPSEEK_V4_1_CHAT_TEMPLATE,
    )
)

register_template(
    Template(
        name="llemma",
        system_template="{system_message}",
        user_template="Input:{content}\n\n",
        assistant_template="Response:{content}</s>",
        stop_words=["</s>"],
    )
)

# Kimi K2.x (moonshotai/Kimi-K2-Instruct, -Instruct-0905). Known differences
# from the official template: a message's ``name`` field is not written (the
# role label always is), image parts are refused, and a call without a name is
# refused (the official template writes only the call id).
KIMI_K2_SYSTEM = "You are Kimi, an AI assistant created by Moonshot AI."
KIMI_K2_TOOL_CALLS = ToolCallPolicy(
    tool_call="<|tool_call_begin|>{id}<|tool_call_argument_begin|>{arguments}<|tool_call_end|>",
    tool_calls="<|tool_calls_section_begin|>{tool_call}<|tool_calls_section_end|>",
)
KIMI_K2_TOOL_RESULTS = ToolResultPolicy(
    tool_result="<|im_system|>tool<|im_middle|>## Return of {tool_call_id}\n{content}<|im_end|>",
    merge=False,
)


KIMI_GLOBAL = GlobalPolicy(add_bos=False)


def _kimi_k2_instruct(name):
    return Template(
        name=name,
        # The official encoding has no BOS, though the tokenizer defines one
        global_policy=KIMI_GLOBAL,
        # The tool declaration comes before the system turn. Only the default
        # system turn is followed by a newline.
        system_template="{tools}<|im_system|>system<|im_middle|>{system_message}<|im_end|>",
        default_system_template="{tools}<|im_system|>system<|im_middle|>{system_message}<|im_end|>\n",
        tools_template="<|im_system|>tool_declare<|im_middle|>{tools}<|im_end|>",
        system_message=KIMI_K2_SYSTEM,
        user_template="<|im_user|>user<|im_middle|>{content}<|im_end|>",
        assistant_template="<|im_assistant|>assistant<|im_middle|>{content}{tool_calls}<|im_end|>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            use_system_without_system_message=True,
        ),
        # The tokenizer sorts the tools' keys (deep_sort_dict) before the template
        tool_policy=ToolPolicy(formatter=JsonCompactFormatter(sort_keys=True, ensure_ascii=False)),
        tool_call_policy=KIMI_K2_TOOL_CALLS,
        tool_result_policy=KIMI_K2_TOOL_RESULTS,
    )


register_template(_kimi_k2_instruct("kimi-k2-instruct"))
register_template(_kimi_k2_instruct("kimi-k2-instruct-0905"))


# moonshotai/Kimi-K2-Thinking: every assistant turn has a think block, empty up
# to and including the last answer without tool calls; no prefill; the default
# system turn is not followed by a newline.
register_template(
    Template(
        name="kimi-k2-thinking",
        global_policy=KIMI_GLOBAL,
        system_template="{tools}<|im_system|>system<|im_middle|>{system_message}<|im_end|>",
        tools_template="<|im_system|>tool_declare<|im_middle|>{tools}<|im_end|>",
        system_message=KIMI_K2_SYSTEM,
        user_template="<|im_user|>user<|im_middle|>{content}<|im_end|>",
        assistant_template="<|im_assistant|>assistant<|im_middle|>{think_block}{content}{tool_calls}<|im_end|>",
        generation_prompt="<|im_assistant|>assistant<|im_middle|>{think_prefill}",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            use_system_without_system_message=True,
        ),
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            prefill="",
            history=Drop(leaves="<think></think>", through_last_answer=True),
        ),
        tool_policy=ToolPolicy(formatter=JsonCompactFormatter(sort_keys=True, ensure_ascii=False)),
        tool_call_policy=KIMI_K2_TOOL_CALLS,
        tool_result_policy=KIMI_K2_TOOL_RESULTS,
    )
)

# moonshotai/Kimi-K2.5 and later: no default system turn; tools written as the
# TypeScript-style declaration the tokenizer builds (tools_ts_str), which the
# generated template reads as the official one does; thinking=False writes an
# empty think block everywhere, including the generation prompt.
def _kimi_k25(name, reasoning, reasoning_fields=None, thinking_switch=True):
    return Template(
        name=name,
        # The official encoding has no BOS, though the tokenizer defines one
        global_policy=KIMI_GLOBAL,
        system_template="{tools}<|im_system|>system<|im_middle|>{system_message}<|im_end|>",
        default_system_template="{tools}",
        tools_template="<|im_system|>tool_declare<|im_middle|>{tools}<|im_end|>",
        user_template="<|im_user|>user<|im_middle|>{content}<|im_end|>",
        assistant_template="<|im_assistant|>assistant<|im_middle|>{think_block}{content}{tool_calls}<|im_end|>",
        generation_prompt="<|im_assistant|>assistant<|im_middle|>{think_prefill}",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            use_system_without_system_message=True,
        ),
        reasoning=reasoning,
        aliases=Aliases(
            arguments={"thinking": ("enable_thinking", {True: True, False: False})} if thinking_switch else {},
            reasoning_fields=reasoning_fields,
        ),
        arguments=[Argument("tools_ts_str", type=str)],
        tool_policy=ToolPolicy(formatter=TypeScriptFormatter(), text_from="tools_ts_str"),
        tool_call_policy=KIMI_K2_TOOL_CALLS,
        tool_result_policy=KIMI_K2_TOOL_RESULTS,
    )


register_template(
    _kimi_k25(
        "kimi-k2.5",
        ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="<think></think>",
            history=Drop(leaves="<think></think>", through_last_answer=True),
        ),
    )
)

# moonshotai/Kimi-K2.6: K2.5 plus preserve_thinking, which keeps every turn's
# reasoning, even with thinking off (only the generation prompt is then off);
# reasoning is read before reasoning_content.
register_template(
    _kimi_k25(
        "kimi-k2.6",
        ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="<think></think>",
            history=Drop(leaves="<think></think>", through_last_answer=True),
            preserve_overrides_off=True,
        ),
        reasoning_fields=("reasoning", "reasoning_content"),
    )
)

# moonshotai/Kimi-K2.7-Code: always thinks and keeps every turn's reasoning;
# no switches (its tokenizer does not pass thinking or preserve_thinking on).
register_template(
    _kimi_k25(
        "kimi-k2.7-code",
        ReasoningPolicy(think_block="<think>{reasoning_content}</think>", history=Keep()),
        reasoning_fields=("reasoning", "reasoning_content"),
        thinking_switch=False,
    )
)

# moonshotai/Kimi-K3: no Jinja template; its tokenizer builds the prompt in
# Python (encoding_k3.py) and tokenizes it piece by piece: the control tokens
# as special tokens, each piece of message data on its own (Segments). Every
# turn is <|open|>message attrs<|sep|>...<|close|>message<|sep|><|end_of_msg|>;
# names and other attribute values are escaped. Before the messages: the tool
# declaration (tools=...), then the thinking-effort turn (thinking on and an
# effort other than None; "max" by default, "medium" refused as the official
# encoder does). Assistant turns always have a think channel when thinking is
# on and never when it is off. Tool-call arguments keep each value's text from
# the arguments string (one that json.dumps cannot reproduce is refused); a
# string that is not a JSON object is written as a json block. A system
# message carrying tools is written as "New Tools Available". After the last
# message: the tool_choice ("required" / "none") and response_format
# ("json_object" / "json_schema") turns, per render (RequestPolicy).
_K3_CONTROL = ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>")
_K3_EFFORT_LEVELS = ["low", "high", "max"]
_K3_EFFORT = (
    "`thinking_effort` guides on how much to think in your thinking channel (not including the "
    "response channel), supported values include `low`, `medium`, `high`, and `max`.\n"
    "Now the system is invoked with `thinking_effort={level}`."
)
_K3_TOOLS = "# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n{tools}\n```"
_K3_NEW_TOOLS = (
    "## New Tools Available\nThe system dynamically extends the toolset via lazy-loading.\n"
    "You have access to all existing and extended tools.\nHere are the specs for the extended tools.\n\n"
    "```json\n{tools}\n```"
)

_K3_JSON_ONLY = (
    "Your response must be raw JSON data without markdown code blocks (```json) or any additional "
    "formatting."
)


def _k3_system_turn(kind, body):
    return f'<|open|>message role="system" type="{kind}"<|sep|>{body}<|close|>message<|sep|><|end_of_msg|>'


def _kimi_k3(name, text_parts):
    """``text_parts``: how a message's text parts are tokenized
    (``Segments.text_parts``)."""
    return Template(
        name=name,
        system_template=(
            '{tools}{effort_text}<|open|>message role="system"{name}<|sep|>{system_message}'
            "<|close|>message<|sep|><|end_of_msg|>"
        ),
        default_system_template="{tools}{effort_text}",
        tools_template=_k3_system_turn("tool-declare", _K3_TOOLS),
        user_template='<|open|>message role="user"{name}<|sep|>{content}<|close|>message<|sep|><|end_of_msg|>',
        assistant_template=(
            '<|open|>message role="assistant"{name}<|sep|>{think_block}{content}<|close|>response<|sep|>'
            "{tool_calls}<|close|>message<|sep|><|end_of_msg|>"
        ),
        generation_prompt='<|open|>message role="assistant"<|sep|>{think_prefill}',
        stop_words=["<|end_of_msg|>"],
        name_template=' name="{name}"',
        # The official encoding has no BOS, though the tokenizer defines one
        global_policy=GlobalPolicy(attribute_escape=xml_attribute, add_bos=False),
        system_policy=SystemPolicy(
            system_message_anywhere=True,
            use_system=True,
            use_system_without_system_message=True,
        ),
        reasoning=ReasoningPolicy(
            think_block="<|open|>think<|sep|>{reasoning_content}<|close|>think<|sep|><|open|>response<|sep|>",
            off="<|open|>response<|sep|>",
            history=Keep(),
            effort=Effort(
                levels=[None] + _K3_EFFORT_LEVELS,
                default="max",
                text={
                    level: _k3_system_turn("thinking-effort", _K3_EFFORT.format(level=level))
                    for level in _K3_EFFORT_LEVELS
                },
                needs_thinking=True,
            ),
        ),
        aliases=Aliases(
            arguments={
                "thinking": ("enable_thinking", {True: True, False: False}),
                "thinking_effort": (
                    "reasoning_effort",
                    {level: level for level in [None] + _K3_EFFORT_LEVELS},
                ),
            },
            empty_reasoning="refuse",
        ),
        segments=Segments(_K3_CONTROL, text_parts=text_parts),
        request_policy=RequestPolicy(
            tool_choice={
                "required": _k3_system_turn(
                    "tool-choice",
                    "The system is invoked with `tool_choice=required`.\n"
                    "You MUST call tools in the next message.",
                ),
                "none": _k3_system_turn(
                    "tool-choice",
                    "The system is invoked with `tool_choice=none`.\n"
                    "You MUST NOT call any tools in the next message.",
                ),
            },
            response_format={
                "json_object": _k3_system_turn(
                    "response-format",
                    f"The system is invoked with `response_format=json_object`.\n{_K3_JSON_ONLY}",
                ),
                "json_schema": _k3_system_turn(
                    "response-format",
                    f"The system is invoked with `response_format=json_schema`.\n{_K3_JSON_ONLY}\n"
                    "The JSON data must match the following schema:\n```json\n{schema}\n```",
                ),
            },
            schema_json=Json(ensure_ascii=False, separators=(",", ":"), sort_keys=True),
        ),
        tool_policy=ToolPolicy(
            formatter=JsonCompactFormatter(ensure_ascii=False, sort_keys=True),
            message_tools="instead",
            message_tools_template=_k3_system_turn("tool-declare", _K3_NEW_TOOLS),
        ),
        tool_call_policy=ToolCallPolicy(
            tool_calls="<|open|>tools<|sep|>{tool_call}<|close|>tools<|sep|>",
            tool_call='<|open|>call tool="{name}" index="{index}"<|sep|>{arguments}<|close|>call<|sep|>',
            arguments=PerArgument(
                '<|open|>argument key="{key}" type="{type}"<|sep|>{value}<|close|>argument<|sep|>',
                json=Json(ensure_ascii=False),
                type_from=JsonType(),
                raw_values="keep",
                unparsed_string="block",
                block='<|open|>json type="object"<|sep|>{value}<|close|>json<|sep|>',
            ),
            index_start=1,
        ),
        tool_result_policy=ToolResultPolicy(
            tool_result=(
                '<|open|>message role="tool" tool="{tool_name}" index="{index}"<|sep|>{content}'
                "<|close|>message<|sep|><|end_of_msg|>"
            ),
            merge=False,
            order="call_when_all_match",
            index_start=1,
        ),
    )


register_template(_kimi_k3("kimi-k3", "join"))

# moonshotai/Kimi-K3.1-Pro: K3, but a message with non-empty reasoning has
# each of its text parts tokenized on its own (empty parts skipped).
register_template(_kimi_k3("kimi-k3.1", "separate_with_reasoning"))

# Skills-aware Qwen template demonstrating the new section-template pattern.
# Matches Qwen 3.5's stock chat-template structure verbatim for the tools
# section, plus an additional ``# Skills`` block in the same style.
# Reference: https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/chat_template.jinja
# Key facts that drove the design:
# - Section order: ``{tools}{skills}{system_message}`` — Qwen 3.5 appends the
#   user's system content AFTER the tools block (not before).
# - The format instruction + ``<IMPORTANT>`` reminder is REQUIRED. Without it,
#   Qwen 3.5 improvises a different tool-call format that vLLM's parser can't
#   recognize (e.g. ``<tool_code>foo(a=1)</tool_code>``).
# - The default ``ToolPolicy.formatter`` joins per-tool JSON with ``\n``, so the
#   ``{tools}`` placeholder lands as ``json1\njson2\n...`` inside ``<tools>``.
# - ``tools_template`` and ``skills_template`` end with ``\n\n`` so they slot
#   together cleanly when both are present, leaving exactly one blank line
#   before the user's system message.
register_template(
    Template(
        name="qwen-skills",
        system_template="<|im_start|>system\n{tools}{skills}{system_message}<|im_end|>\n",
        tools_template="""# Tools\n\nYou have access to the following functions:\n\n<tools>\n{tools}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\n""",
        skills_template="# Skills\n\nYou may also load one of the following skills via the load_skill tool. Each skill bundles instructions and (optionally) scripts/references that activate only after load_skill is called.\n\n<skills>\n{skills}\n</skills>\n\n",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant\n<think>{content}<|im_end|>\n",
        generation_prompt="<|im_start|>assistant\n<think>",
        observations_template="<|im_start|>user\n<tool_response>\n{observation}\n</tool_response><|im_end|>\n",
        stop_words=["<|im_end|>"],
    )
)


register_template(
    Template(
        name="toolgen-qwen2.5",
        system_template="<|im_start|>system\n{system_message}{tools}<|im_end|>\n",
        system_message="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        tools_template="""# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>""",
        user_template="<|im_start|>user\n{content}<|im_end|>\n",
        assistant_template="<|im_start|>assistant{content}{tool_calls}<|im_end|>\n",
        generation_prompt="<|im_start|>assistant\n",
        single_tool_call_template="\n<tool_call>\n{tool_call}\n</tool_call>",
        observations_template="<|im_start|>user{observations}<|im_end|>\n",
        single_observation_template="\n<tool_response>\n{observation}\n</tool_response>",
        stop_words=["<|im_end|>"],
        system_policy=SystemPolicy(separator="\n\n", empty_system_message="keep"),
        tool_policy=ToolPolicy(
            formatter=JsonFormatterNoBreakLine(),
        ),
        assistant_policy=AssistantPolicy(
            content_processor=Qwen25AssistantContentProcessor(),
        ),
    )
)


# K2-Horizon (`IFM/K2-Horizon-375B-A23B`, `-7B`, `-MoVA-36B-A4B`; one shared chat
# template). Verified against the official Jinja template rendered over the cases
# in `tests/test_builtin_templates/fixtures/k2_horizon`.
#   - Every assistant turn has a think block; thinking cannot be turned off.
#     `reasoning_effort` (high / medium / low) selects the think tag, and a past
#     turn keeps the tag of the level it was sampled at (`reasoning_effort` on the
#     message, or the native `think` / `think_fast` / `think_faster` fields).
#   - The tool catalogue comes first in the system block, then the call-format
#     instructions, then the system message (a blank line apart when both exist).
#   - `tool_presentation_format` (markdown / xml / json) picks how tool definitions
#     are shown; `tool_call_format` (xml / xml_typed / json) picks how calls are
#     written. Each call format carries its own instructions for the model, which
#     fill `{call_instructions}` after the catalogue.
#   - Each tool result is a `tool` turn of its own. System messages may also
#     appear mid-conversation.
#   - Like the official template, it rejects (ConversationError) an assistant
#     message without a reasoning field, tool-call arguments that are not an
#     object, and a tool message without content. `strict=False` accepts them
#     instead: an empty think block, parsed JSON-string arguments, empty content.
# The Markdown/XML tool presentations and the `xml_typed` argument types walk
# JSON schemas; they are produced by the official template's own macros (see
# `policies/k2.py`). The official template is also this template's Jinja export.
_K2_CALL_WRAP = "Wrap all tool calls in a single <ifm|tool_calls></ifm|tool_calls> block. "
_K2_VALUES = (
    "String and scalar parameters should be written as plain text. "
    "Array and object parameters should be written as JSON literals."
)
K2_CALL_INSTRUCTIONS = {
    "json": (
        _K2_CALL_WRAP
        + "For each call, emit one JSON object with the function name and arguments "
        "on the same line inside <ifm|tool_call></ifm|tool_call> tags:\n\n"
        "<ifm|tool_calls>\n"
        '<ifm|tool_call>{"name": <function-name>, "arguments": <args-json-object>}</ifm|tool_call>\n'
        "</ifm|tool_calls>"
    ),
    "xml": (
        _K2_CALL_WRAP
        + "For each call, write the function name at the start of <ifm|tool_call>, "
        "followed by paired <ifm|arg_key> and <ifm|arg_value> tags for each argument:\n\n"
        "<ifm|tool_calls>\n"
        "<ifm|tool_call>$FUNCTION_NAME\n"
        "<ifm|arg_key>$PARAMETER_NAME</ifm|arg_key>\n"
        "<ifm|arg_value>$PARAMETER_VALUE</ifm|arg_value>\n"
        "...\n"
        "</ifm|tool_call>\n"
        "</ifm|tool_calls>\n\n" + _K2_VALUES
    ),
    "xml_typed": (
        _K2_CALL_WRAP
        + "For each call, write the function name at the start of <ifm|tool_call>, "
        "followed by <ifm|arg_key>, <ifm|arg_type>, and <ifm|arg_value> tags for each argument:\n\n"
        "<ifm|tool_calls>\n"
        "<ifm|tool_call>$FUNCTION_NAME\n"
        "<ifm|arg_key>$PARAMETER_NAME</ifm|arg_key>\n"
        "<ifm|arg_type>$ARGUMENT_TYPE</ifm|arg_type>\n"
        "<ifm|arg_value>$PARAMETER_VALUE</ifm|arg_value>\n"
        "...\n"
        "</ifm|tool_call>\n"
        "</ifm|tool_calls>\n\n"
        "Use the parameter type shown in the tool definition. If that type contains "
        "anyOf or oneOf, use the actual argument value type instead. " + _K2_VALUES
    ),
}

_K2_TOOL_CALLS = "<ifm|tool_calls>{tool_call}\n</ifm|tool_calls>"
_K2_XML_CALL = "\n<ifm|tool_call>{name}\n{arguments}</ifm|tool_call>"

register_template(
    Template(
        name="k2-horizon",
        global_policy=GlobalPolicy(prefix="<|ifm|begin_of_text|>"),
        system_template="<|ifm|im_start|>system\n{tools}{system_message}<|ifm|im_end|>",
        tools_template=(
            "# Tools\nYou may call one or more tools to assist with the user query.\n\n"
            "Available tools are:\n\n{tools}\n\n"
            "When calling tools, you MUST follow the tool-call format below:\n\n"
            "{call_instructions}"
        ),
        user_template="<|ifm|im_start|>user\n{content}<|ifm|im_end|>",
        assistant_template=(
            "<|ifm|im_start|>assistant\n{think_block}{content}{tool_calls}<|ifm|im_end|>"
        ),
        generation_prompt="<|ifm|im_start|>assistant\n{think_prefill}",
        stop_words=["<|ifm|im_end|>"],
        arguments=[
            Argument("tool_presentation_format", ["markdown", "xml", "json"], default="markdown"),
            Argument("tool_call_format", ["xml", "xml_typed", "json"], default="xml"),
        ],
        reasoning=ReasoningPolicy(
            think_block="<{think_tag}>\n{reasoning_content}</{think_tag}>",
            off=None,
            history=Keep(),
            require_reasoning=True,
            effort=Effort(
                levels=["high", "medium", "low"],
                default="high",
                tag={
                    "high": "ifm|think",
                    "medium": "ifm|think_fast",
                    "low": "ifm|think_faster",
                },
                # The official template takes a turn's level only from the field
                # its reasoning is in (think, think_fast, think_faster)
                message_field=False,
            ),
        ),
        aliases=Aliases(
            message_effort={"think": "high", "think_fast": "medium", "think_faster": "low"},
            # The official template's order: native fields first
            reasoning_fields=("think", "think_fast", "think_faster", "reasoning_content", "reasoning"),
        ),
        system_policy=SystemPolicy(
            separator="\n\n", empty_system_message="block_only", system_message_anywhere=True
        ),
        tool_policy=ToolPolicy(
            placement=ToolPlacement.SYSTEM,
            # The official template reads a leading system message's tools
            message_tools="first",
            formatter=By(
                "tool_presentation_format",
                {
                    "markdown": K2ToolPresentation("markdown"),
                    "xml": K2ToolPresentation("xml"),
                    "json": K2ToolPresentation("json"),
                },
            ),
        ),
        tool_call_policy=By(
            "tool_call_format",
            {
                "xml": ToolCallPolicy(
                    tool_calls=_K2_TOOL_CALLS,
                    tool_call=_K2_XML_CALL,
                    arguments=PerArgument(
                        "<ifm|arg_key>{key}</ifm|arg_key>\n"
                        "<ifm|arg_value>{value}</ifm|arg_value>\n"
                    ),
                    instructions=K2_CALL_INSTRUCTIONS["xml"],
                    require_object_arguments=True,
                ),
                "xml_typed": ToolCallPolicy(
                    tool_calls=_K2_TOOL_CALLS,
                    tool_call=_K2_XML_CALL,
                    arguments=PerArgument(
                        "<ifm|arg_key>{key}</ifm|arg_key>\n"
                        "<ifm|arg_type>{type}</ifm|arg_type>\n"
                        "<ifm|arg_value>{value}</ifm|arg_value>\n",
                        type_from=K2ArgumentType(),
                    ),
                    instructions=K2_CALL_INSTRUCTIONS["xml_typed"],
                    require_object_arguments=True,
                ),
                "json": ToolCallPolicy(
                    tool_calls=_K2_TOOL_CALLS,
                    tool_call='\n<ifm|tool_call>{{"name": "{name}", "arguments": {arguments}}}</ifm|tool_call>',
                    arguments=JsonObject(),
                    instructions=K2_CALL_INSTRUCTIONS["json"],
                    require_object_arguments=True,
                ),
            },
        ),
        tool_result_policy=ToolResultPolicy(
            tool_result="<|ifm|im_start|>tool\n{content}<|ifm|im_end|>",
            merge=False,
            content_separator="\n",
            require_content=True,
        ),
        chat_template=k2_official_template(),
    )
)
