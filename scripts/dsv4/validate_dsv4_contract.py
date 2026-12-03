#!/usr/bin/env python3
"""Validate DeepSeek-V4 config, geometry, and W4A8 checkpoint contract."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open


def validate_config(config: dict, result: dict) -> None:
    expected = {
        "model_type": "deepseek_v4",
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "index_topk": 512,
        "sliding_window": 128,
        "num_hidden_layers": 43,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2048,
    }
    checks = {}
    for key, value in expected.items():
        checks[key] = config.get(key) == value
    ratios = config.get("compress_ratios", [])
    checks["compress_ratios_length_46"] = len(ratios) == 46
    checks["compress_ratios_values"] = set(ratios).issubset({0, 4, 128})
    checks["first_two_layers_uncompressed"] = ratios[:2] == [0, 0]
    result["config_checks"] = checks
    result["compress_ratios"] = ratios


def validate_checkpoint(root: Path, config: dict, result: dict) -> None:
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    files = sorted(set(weight_map.values()))
    present_files = sorted(path.name for path in root.glob("model-layers-*.safetensors"))
    result["indexed_files"] = len(files)
    result["present_layer_files"] = len(present_files)

    required = [
        "layers.0.attn.wq_a.weight",
        "layers.0.attn.wq_a.weight_scale",
        "layers.0.attn.wq_b.weight",
        "layers.0.attn.wq_b.weight_scale",
        "layers.0.attn.wkv.weight",
        "layers.0.attn.wkv.weight_scale",
        "layers.0.attn.wo_a.weight",
        "layers.0.attn.wo_b.weight",
        "layers.0.attn.wo_b.weight_scale",
        "layers.0.attn.q_norm.weight",
        "layers.0.attn.kv_norm.weight",
        "layers.0.attn.attn_sink",
        "layers.0.ffn.gate.weight",
        "layers.0.ffn.experts.0.w1.weight_packed",
        "layers.0.ffn.experts.0.w1.weight_scale",
        "layers.0.ffn.experts.0.w2.weight_packed",
        "layers.0.ffn.experts.0.w2.weight_scale",
        "layers.0.ffn.experts.0.w3.weight_packed",
        "layers.0.ffn.experts.0.w3.weight_scale",
        "head.weight",
    ]
    missing = [name for name in required if name not in weight_map]
    result["required_tensors_missing"] = missing

    shapes = {}
    dtypes = {}
    checked = []
    opened = {}
    try:
        for name in required:
            if name not in weight_map:
                continue
            filename = weight_map[name]
            handle = opened.setdefault(filename, safe_open(root / filename, framework="pt"))
            tensor = handle.get_slice(name)
            shapes[name] = tensor.get_shape()
            dtypes[name] = tensor.get_dtype()
            checked.append(name)
    finally:
        for handle in opened.values():
            handle.__del__ if False else None

    scale_checks = {}
    for weight, scale in [
        ("layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.weight_scale"),
        ("layers.0.attn.wo_b.weight", "layers.0.attn.wo_b.weight_scale"),
        ("layers.0.ffn.experts.0.w1.weight_packed", "layers.0.ffn.experts.0.w1.weight_scale"),
        ("layers.0.ffn.experts.0.w2.weight_packed", "layers.0.ffn.experts.0.w2.weight_scale"),
        ("layers.0.ffn.experts.0.w3.weight_packed", "layers.0.ffn.experts.0.w3.weight_scale"),
    ]:
        if weight in shapes and scale in shapes:
            scale_checks[weight] = shapes[scale] == [shapes[weight][0], 1]
    result["scale_shape_checks"] = scale_checks
    result["ignored_wo_a_has_no_scale"] = (
        "layers.0.attn.wo_a.weight" in weight_map
        and "layers.0.attn.wo_a.weight_scale" not in weight_map
    )
    result["tensor_shapes"] = shapes
    result["tensor_dtypes"] = dtypes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    result = {"checkpoint": str(args.checkpoint)}
    validate_config(config, result)
    validate_checkpoint(args.checkpoint, config, result)

    checks = []
    checks.extend(result["config_checks"].values())
    checks.append(not result["required_tensors_missing"])
    checks.extend(result["scale_shape_checks"].values())
    checks.append(result["ignored_wo_a_has_no_scale"])
    result["passed"] = all(checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"passed={result['passed']} required_missing={len(result['required_tensors_missing'])}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
