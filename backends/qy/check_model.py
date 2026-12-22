import sys
import time

from infinilm.config.engine_config import EngineConfig
from infinilm.llm.model_runner.qy_minicpm import QyMiniCPM

if __name__ == "__main__":
    from infinilm.processors.minicpm5_processor import MiniCPM5Processor

    t = MiniCPM5Processor("/model").tokenizer
    probe = "中国\n</think>\n\n"
    assert t.decode(t.encode(probe, add_special_tokens=False)) == probe
    engine = QyMiniCPM(
        EngineConfig(
            model_path="/model",
            device="qy",
            cache_type="static",
            max_cache_len=2048,
            dtype="bfloat16",
            tensor_parallel_size=2,
            master_port=29864,
            enable_graph="graph" in sys.argv,
        )
    )
    try:
        previous = {}
        for prompt in [
            "What is 2 + 2? Reply with just the answer.",
            "中国的首都是哪里？",
            "中国的首都是哪里？",
        ]:
            ids = t.encode(
                t.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
                add_special_tokens=False,
            )
            start = time.monotonic()
            y = engine.predict(ids, 0)
            out = [y]
            print("first token", y, time.monotonic() - start, flush=True)
            for i in range(20):
                if y in engine.eos_token_id:
                    break
                y = engine.predict([y], len(ids) + i)
                out.append(y)
            if prompt in previous:
                assert out == previous[prompt]
            previous[prompt] = out
            if prompt.startswith("中国"):
                assert "北京" in t.decode(out)
            print(prompt, out, t.decode(out), time.monotonic() - start, flush=True)
    finally:
        engine.close()
