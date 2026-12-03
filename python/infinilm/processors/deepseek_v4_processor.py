from .basic_llm_processor import BasicLLMProcessor
from .processor import register_processor


@register_processor("deepseek_v4")
class DeepSeekV4Processor(BasicLLMProcessor):
    """DeepSeek V4 processor using the tokenizer chat template.

    The public W4A8 checkpoint does not include encoding/encoding_dsv4.py.
    Restore the template contract here so bring-up can proceed without
    modifying checkpoint files.
    """

    def __init__(self, model_dir_path: str):
        super().__init__(model_dir_path)
        self._fix_missing_chat_template()

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        result = super().apply_chat_template(
            conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )
        if tokenize and hasattr(result, "input_ids"):
            return list(result.input_ids)
        if tokenize and hasattr(result, "ids"):
            return list(result.ids)
        return result

    def _fix_missing_chat_template(self):
        if getattr(self.tokenizer, "chat_template", None):
            return

        user_token = self.tokenizer.convert_ids_to_tokens(128803)
        assistant_token = self.tokenizer.convert_ids_to_tokens(128804)
        thinking_end_token = "</think>"
        self.tokenizer.chat_template = (
            "{{ bos_token }}"
            "{%- for message in messages -%}"
            "{%- if message['role'] == 'system' -%}"
            "{{ message['content'] }}"
            "{%- elif message['role'] == 'developer' -%}"
            f"{user_token}{{{{ message['content'] }}}}"
            "{%- if loop.last and add_generation_prompt -%}"
            f"{assistant_token}{thinking_end_token}"
            "{%- endif -%}"
            "{%- elif message['role'] == 'user' -%}"
            f"{user_token}{{{{ message['content'] }}}}"
            "{%- if (not loop.last and messages[loop.index0 + 1]['role'] == 'assistant') "
            "or (loop.last and add_generation_prompt) -%}"
            f"{assistant_token}{thinking_end_token}"
            "{%- endif -%}"
            "{%- elif message['role'] == 'assistant' -%}"
            "{{ message['content'] }}{{ eos_token }}"
            "{%- endif -%}"
            "{%- endfor -%}"
        )
