#!/usr/bin/env python3
"""Inventory DeepSeek-V4 ops and their Mars bring-up strategy."""

import argparse
import json
import re
from pathlib import Path


STRATEGIES = {
    "deepseek_v4_biased_topk": "decompose_noaux_tc_topk",
    "deepseek_v4_c4_paged_mqa_logits": "aten_reference_fallback",
    "deepseek_v4_c4_paged_mqa_with_topk_transform_512": "decompose_topk_transform",
    "deepseek_v4_compress_norm_rope_store": "decompose_norm_rope_cache_store",
    "deepseek_v4_compress_sglang_stateful": "aten_reference_fallback",
    "deepseek_v4_dynamic_scaled_int8_quant": "dequant_bf16_no_quant",
    "deepseek_v4_embedding_and_hc_expand": "decompose_embedding_expand",
    "deepseek_v4_flashmla_cache": "decompose_mla_cache_store",
    "deepseek_v4_flashmla_compute": "dense_mla_reference_fallback",
    "deepseek_v4_fused_experts_impl_int8_marlin": "dequant_bf16_expert_gemm",
    "deepseek_v4_fused_k_norm_rope_flashmla": "decompose_norm_rope_cache_store",
    "deepseek_v4_fused_norm_rope_inplace": "decompose_norm_rope",
    "deepseek_v4_fused_q_indexer_rope_hadamard_quant": "decompose_rope_hadamard_no_quant",
    "deepseek_v4_fused_q_indexer_rope_hadamard_quant_sglang": "decompose_rope_hadamard_no_quant",
    "deepseek_v4_fused_q_norm_rope": "decompose_norm_rope",
    "deepseek_v4_fused_rope": "decompose_rope",
    "deepseek_v4_hash_topk": "decompose_hash_topk",
    "deepseek_v4_hc_head": "decompose_hyper_connector",
    "deepseek_v4_indexer_compress_norm_rope_store": "decompose_indexer_cache_store",
    "deepseek_v4_lightop_moe_marlin": "dequant_bf16_expert_gemm",
    "deepseek_v4_linear_bf16_fp32": "existing_mars_linear",
    "deepseek_v4_mhc_fused_post_pre": "decompose_mhc_pre_post",
    "deepseek_v4_mhc_post": "decompose_mhc_post",
    "deepseek_v4_mhc_pre": "decompose_mhc_pre",
    "deepseek_v4_moe_align_block_size": "decompose_moe_alignment",
    "deepseek_v4_moe_marlin_repack": "skip_no_native_w4a8_kernel",
    "deepseek_v4_moe_marlin_w8a8": "dequant_bf16_expert_gemm",
    "deepseek_v4_moe_sum": "existing_mars_reduce",
    "deepseek_v4_moe_w8a8": "dequant_bf16_expert_gemm",
    "deepseek_v4_rmsnorm_self": "existing_mars_rmsnorm",
    "deepseek_v4_shared_experts_impl_int8_marlin": "dequant_bf16_shared_expert",
    "deepseek_v4_silu_and_mul": "existing_mars_silu_and_mul",
    "deepseek_v4_sparse_attn_indexer": "aten_reference_fallback",
    "deepseek_v4_topk_transform_512": "decompose_topk_transform",
    "flash_mla_dense_decode_fwd": "dense_mla_reference_fallback",
    "flash_mla_sparse_decode_fwd": "dense_mla_reference_fallback",
    "add": "existing_mars_add",
    "distributed/allreduce": "existing_mars_allreduce",
    "mul_scalar": "existing_mars_mul_scalar",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    include_pattern = re.compile(r'infinicore/ops/([a-z0-9_/]+)\.hpp')
    found = set()
    for suffix in ("*.cpp", "*.hpp"):
      for path in args.model_dir.rglob(suffix):
        for match in include_pattern.finditer(path.read_text(encoding="utf-8")):
            name = match.group(1).removeprefix("deepseek_v4_")
            name = name.replace("flash_mla/", "flash_mla_")
            found.add(name)

    rows = []
    for name in sorted(found):
        strategy = STRATEGIES.get(name)
        if strategy is None and not name.startswith("deepseek_v4_"):
            strategy = STRATEGIES.get("deepseek_v4_" + name)
        rows.append({
            "op": name,
            "strategy": strategy,
            "mars_compatible": strategy is not None,
        })

    result = {
        "schema_version": "dsv4-mars-op-inventory-v1",
        "model_dir": str(args.model_dir),
        "op_count": len(rows),
        "ops": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    unknown = [row["op"] for row in rows if not row["mars_compatible"]]
    print(f"inventory={len(rows)} unknown={len(unknown)}")
    for name in unknown:
        print(f"unknown: {name}")
    return 1 if unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
