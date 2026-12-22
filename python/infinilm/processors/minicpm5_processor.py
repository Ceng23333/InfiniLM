"""Preserve the checkpoint's byte-level decoder with Transformers 5."""
import json
from pathlib import Path

from .basic_llm_processor import BasicLLMProcessor


class MiniCPM5Processor(BasicLLMProcessor):
    def __init__(self, model_dir_path):
        from transformers import TokenizersBackend

        root = Path(model_dir_path)
        config = json.loads((root / "tokenizer_config.json").read_text())
        self.tokenizer = TokenizersBackend(
            tokenizer_file=str(root / "tokenizer.json"),
            chat_template=(root / "chat_template.jinja").read_text(),
            bos_token=config["bos_token"],
            eos_token=config["eos_token"],
            pad_token=config["pad_token"],
        )
