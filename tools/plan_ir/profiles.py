"""Device-aware lowering profiles (M17-IR-M5, W0 draft).

Pure data + tiny helpers. Torch-free. NEW file — nothing in plan_ir.py imports
this yet (W1 wires ``lower(plan, device_profile=...)``).

Sources (2026-12-22):
- vendored InfiniOps:  third_party/InfiniCore/submodules/InfiniOps/src/native/
  cpu surface  = src/native/cpu/ops/* (dirs)
  mars surface = src/native/cuda/mars/ops/* (dirs; thin re-exports of the
                 shared src/native/cuda/ops/* kernels)
- runtime vocabulary = `infini::ops::X` submissions in infinilm csrc/layers +
  csrc/models (grep 2026-12-22), symbol-verified against
  $W3/prefix-mars/lib/libinfiniops.so (`strings` shows AddRmsNormKernel +
  add_rms_norm_detail::SumSquared on the mars lib).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

PROFILES_SCHEMA = "infinilm-lowering-profiles-1"

# ---------------------------------------------------------------------------
# Inventories — generated from the vendored ops directories, sorted.
# ---------------------------------------------------------------------------

CPU_OPS: List[str] = sorted([
    "add", "argmax", "cast", "cat", "causal_conv1d", "causal_softmax",
    "causal_softmax_infinilm", "convolution", "copy", "deepseek_moe",
    "embedding", "fill", "flash_attn_varlen_func", "flash_attn_with_kvcache",
    "fused_add_rms_norm", "fused_gated_delta_net_gating", "fused_qk_norm",
    "fused_qk_rms_norm", "gelu", "gemm", "i8_gemm", "layer_norm", "linear",
    "matmul", "matmul_weight_nz", "moe_align_block_size", "moe_fused_dense",
    "moe_fused_gate", "mrope", "mul", "pad",
    "per_channel_quant_i8", "per_tensor_dequant_i8", "per_tensor_quant_i8",
    "quick_gelu", "relu", "reshape_and_cache_flash", "rms_norm",
    "rotary_embedding", "row_l2_normalize", "separate_table_rope", "sigmoid",
    "silu", "silu_and_mul", "softmax", "sum", "swiglu", "take",
    "top_k_top_p_sample_infinilm", "top_k_top_p_sampler",
    "top_k_top_p_sampling_from_logits", "topk_sigmoid", "topk_softmax",
    "trans_matmul_weight_nz", "tril", "triu", "upsample_bicubic2d",
    "upsample_bilinear2d", "w4_marlin_gemm", "w4_marlin_parameters",
    "w4_marlin_repack",
])

MARS_OPS: List[str] = sorted([
    "add", "add_rms_norm", "argmax", "cat", "causal_conv1d",
    "causal_softmax", "causal_softmax_infinilm", "conv1d", "conv2d",
    "conv3d", "conv_infinilm", "convolution", "copy", "deepseek_moe",
    "embedding", "fill", "flash_attn_varlen_func", "flash_attn_with_kvcache",
    "fused_add_rms_norm", "fused_gated_delta_net_gating", "fused_qk_norm",
    "fused_qk_rms_norm", "gelu", "gelu_infinilm", "gelutanh_infinilm",
    "gemm", "kv_caching_infinilm", "layer_norm", "linear", "matmul",
    "moe_align_block_size", "moe_fused_dense", "mrope", "mul",
    "paged_attention_infinilm", "paged_attention_prefill_infinilm",
    "paged_caching_infinilm", "per_tensor_i8", "random_sample_infinilm",
    "rearrange_infinilm", "relu", "relu_infinilm", "reshape_and_cache_flash",
    "rms_norm", "rotary_embedding", "rotary_embedding_infinilm", "sigmoid",
    "sigmoid_infinilm", "silu", "silu_and_mul", "silu_and_mul_infinilm",
    "softmax", "softmax_infinilm", "sum", "swiglu", "take", "topk_softmax",
    "topksoftmax_infinilm", "tril", "triu", "zeros_infinilm",
])

# Vendored mars-native-only ops (infinilm ports, absent from the shared cuda
# root): kv_caching_infinilm, paged_attention(_prefill)_infinilm,
# paged_caching_infinilm, *_infinilm elementwise ports, random_sample_infinilm.

# ---------------------------------------------------------------------------
# Fusion decision points.
#
# Each entry names a lowering-table decision point (a split pattern the
# device-agnostic lower() emits today) and the device's best native op.
# ``emit`` is the lowered-op ``kind`` W1 writes into the variant; ``native``
# is the InfiniOps op name the runtime dispatcher binds it to.
#
# ``coverage`` flags:
#   "vendored+runtime" — op dir exists AND csrc already submits infini::ops::X
#   "vendored-only"    — kernel exists in the vendored tree but csrc has no
#                        submit site yet -> runtime-coverage check REQUIRED
#                        before the profile may enable the fusion.
# ---------------------------------------------------------------------------

CPU_PROFILE: Dict[str, Any] = {
    "device": "cpu",
    "fusions": {
        # cpu ships fused_add_rms_norm (Operator<FusedAddRmsNorm, kCpu>,
        # computes add + rms in one pass, optional weight, in-place).
        # csrc/layers/normalization/rmsnorm.cpp already submits
        # infini::ops::FusedAddRmsNorm -> vendored+runtime.
        "add_rms_norm": {
            "enabled": True,
            "emit": "fused_add_rms_norm",
            "native": "fused_add_rms_norm",
            "split_today": ["add", "rms_norm"],
            "coverage": "vendored+runtime",
            "numerics": "verify-bitwise vs split pair",
        },
        # cpu ships fused_qk_norm (single qkv tensor + per-head q/k weights).
        # The Qwen3 lowering emits q_norm + k_norm as two rms_norm ops on
        # slices of the qkv narrow; replacing them needs the fused op's
        # single-buffer layout — enable only after the runtime submit exists.
        "qk_norm": {
            "enabled": False,
            "emit": "fused_qk_norm",
            "native": "fused_qk_norm",
            "split_today": ["rms_norm(q slice)", "rms_norm(k slice)"],
            "coverage": "vendored-only",
            "numerics": "verify-bitwise vs split pair",
        },
        "gate_up": {
            "enabled": True,          # fuse_gateup=True already: fused GEMM
            "emit": "silu_and_mul",   # + silu_and_mul — matches cpu surface
            "native": "silu_and_mul",
            "split_today": ["silu", "mul"],
            "coverage": "vendored+runtime",
            "numerics": "already the shipped form",
        },
        "rope": {
            "enabled": True,          # face.rope already a fused face
            "emit": "face.rope",
            "native": "rotary_embedding | mrope | separate_table_rope",
            "coverage": "vendored+runtime",
        },
    },
    "kernel_variants": {
        # lowered kind -> native op the cpu dispatcher binds
        "matmul": "gemm",
        "rms_norm": "rms_norm",
        "add": "add",
        "mul": "mul",
        "embedding": "embedding",
        "silu_and_mul": "silu_and_mul",
        "copy": "copy",
        "cast": "cast",
        "cat": "cat",
        "fill": "fill",
        "face.attn_kv": "flash_attn_varlen_func",
        "face.kv_write": "reshape_and_cache_flash",
        "face.rope": "rotary_embedding",
        "face.moe": "moe_fused_gate + moe_fused_dense",
    },
}

MARS_PROFILE: Dict[str, Any] = {
    "device": "mars",
    "fusions": {
        # mars ships add_rms_norm (AddRmsNormKernel verified in
        # prefix-mars/lib/libinfiniops.so) — but the vendored base header
        # marks AddRmsNorm [[deprecated]] in favor of FusedAddRmsNorm, which
        # mars ALSO ships (cuda/mars/ops/fused_add_rms_norm, re-export of the
        # shared cuda kernel) and which csrc already submits.  The profile
        # therefore targets FusedAddRmsNorm, not the legacy AddRmsNorm.
        "add_rms_norm": {
            "enabled": True,
            "emit": "fused_add_rms_norm",
            "native": "fused_add_rms_norm",
            "split_today": ["add", "rms_norm"],
            "coverage": "vendored+runtime",
            "numerics": ("verify-bitwise vs split pair — the fused kernel "
                         "reduces sum-of-squares in one pass "
                         "(add_rms_norm_detail::SumSquared, BLOCK 128..2048); "
                         "its reduction order may differ from the split "
                         "rms_norm kernel. Gate per the M2 recorded-class "
                         "precedent, never silently accept."),
        },
        # mars ships fused_qk_norm AND fused_qk_rms_norm (shared cuda
        # kernels). The current lowering emits q_norm/k_norm as two rms_norm
        # ops. fused_qk_norm takes ONE qkv buffer + head counts; wiring it
        # needs the runtime submit site and the qkv-buffer shape contract ->
        # W1+ follow-up, disabled in this draft.
        "qk_norm": {
            "enabled": False,
            "emit": "fused_qk_norm",
            "native": "fused_qk_norm",
            "split_today": ["rms_norm(q slice)", "rms_norm(k slice)"],
            "coverage": "vendored-only",
            "numerics": "verify-bitwise vs split pair",
        },
        # fused_qk_rms_norm takes separate q and kv buffers — the natural
        # fit for the GQA lowering (q narrow + kv narrow). Still needs the
        # runtime submit; disabled until then.
        "qk_rms_norm": {
            "enabled": False,
            "emit": "fused_qk_rms_norm",
            "native": "fused_qk_rms_norm",
            "split_today": ["rms_norm(q)", "rms_norm(k)"],
            "coverage": "vendored-only",
            "numerics": "verify-bitwise vs split pair",
        },
        "gate_up": {
            "enabled": True,
            "emit": "silu_and_mul",
            "native": "silu_and_mul",
            "split_today": ["silu", "mul"],
            "coverage": "vendored+runtime",
            "numerics": "already the shipped form",
        },
        "rope": {
            "enabled": True,
            "emit": "face.rope",
            "native": "rotary_embedding | mrope | rotary_embedding_infinilm",
            "coverage": "vendored+runtime",
        },
    },
    "kernel_variants": {
        "matmul": "gemm",
        "rms_norm": "rms_norm",
        "add": "add",
        "mul": "mul",
        "embedding": "embedding",
        "silu_and_mul": "silu_and_mul",
        "copy": "copy",
        "cast": "cast",
        "cat": "cat",
        "fill": "fill",
        # mars prefers its own paged-attention ports; flash_attn_* remain
        # the shared fallback. Exact face.attn_kv mapping is an IrModel
        # dispatcher decision today — pinned here as the profile contract.
        "face.attn_kv": "paged_attention_infinilm | flash_attn_varlen_func",
        "face.kv_write": ("paged_caching_infinilm | kv_caching_infinilm | "
                          "reshape_and_cache_flash"),
        "face.rope": "rotary_embedding",
        "face.moe": "moe_fused_gate + moe_fused_dense",
    },
}

PROFILE: Dict[str, Dict[str, Any]] = {
    "cpu": CPU_PROFILE,
    "mars": MARS_PROFILE,
}

# ---------------------------------------------------------------------------
# Helpers (tiny, torch-free).
# ---------------------------------------------------------------------------

def get_profile(device: str) -> Dict[str, Any]:
    """Return a deep copy of the profile for ``device`` ("cpu"|"mars")."""
    try:
        return copy.deepcopy(PROFILE[device])
    except KeyError:
        raise KeyError(
            f"unknown device profile {device!r}; known: {sorted(PROFILE)}")


def enabled_fusions(device: str) -> List[str]:
    """Names of fusion decision points the profile enables."""
    return sorted(name for name, f in PROFILE[device]["fusions"].items()
                  if f.get("enabled"))


def coverage_gaps(device: str) -> List[Dict[str, str]]:
    """Fusion/native entries that still need a runtime-coverage check
    (kernel vendored but no csrc submit site found on 2026-12-22)."""
    gaps = []
    for name, f in PROFILE[device]["fusions"].items():
        if f.get("coverage") == "vendored-only":
            gaps.append({"pattern": name, "native": f["native"],
                         "reason": "no infini::ops submit site in csrc"})
    return gaps


def inventory(device: str) -> List[str]:
    """Sorted vendored op inventory for ``device``."""
    return list(CPU_OPS if device == "cpu" else MARS_OPS)


def check_inventory(native: str, device: str) -> bool:
    """True iff ``native`` (first alternative of a 'a | b' string) is in the
    vendored inventory — the W3 preflight's per-op check."""
    return native.split("|")[0].strip() in set(
        CPU_OPS if device == "cpu" else MARS_OPS)


__all__ = [
    "PROFILES_SCHEMA", "PROFILE", "CPU_OPS", "MARS_OPS",
    "get_profile", "enabled_fusions", "coverage_gaps", "inventory",
    "check_inventory",
]
