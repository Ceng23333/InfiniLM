#pragma once

#include "../device.hpp"
#include "../graph/graph.hpp"
#include "common/op.hpp"

#include <optional>

namespace infinicore::op {

// TAKENOVER 2026-12-02 (L1 "align with the vLLM path"): DSV4 W8A8 routed experts on Mars via vLLM-mars 0.30's
// registered op `vllm::hpcc_outplace_fused_experts` (Triton int8 fused MoE: per-channel int8 weights, per-token
// dynamic activation quant, moe_align_block_size, silu, moe_sum). Same signature/semantics as
// deepseek_v4_python_fused_experts_impl_int8_marlin_, but targets the vLLM op and keeps raw int8 weights
// (w1 = w13 [E, 2I, H], w2 [E, H, I]; w1_scale/w2_scale per-channel [E, N] or [E, N, 1]).
// routed_scaling_factor is applied to topk_weights inside (InfiniLM's gate does not pre-scale).
void deepseek_v4_vllm_fused_experts_impl_int8_(Tensor output,
                                               const Tensor &hidden_states,
                                               const Tensor &w1,
                                               const Tensor &w2,
                                               const Tensor &topk_weights,
                                               const Tensor &topk_ids,
                                               const Tensor &w1_scale,
                                               const Tensor &w2_scale,
                                               int64_t global_num_experts,
                                               double routed_scaling_factor = 1.0,
                                               bool inplace = false);

// NATIVE MoE (2026-12-04): the same int8 W8A8 pipeline as deepseek_v4_vllm_fused_experts_impl_int8_, executed in C++
// (_C::dynamic_scaled_int8_quant, _moe_C::moe_align_block_size, hctlassEx grouped GEMM, _C::silu_and_mul,
// _moe_C::moe_sum) so that no rank thread needs the interpreter lock for the MoE.
void deepseek_v4_native_fused_experts_impl_int8_(
Tensor output,
                                               const Tensor &hidden_states,
                                               const Tensor &w1,
                                               const Tensor &w2,
                                               const Tensor &topk_weights,
                                               const Tensor &topk_ids,
                                               const Tensor &w1_scale,
                                               const Tensor &w2_scale,
                                               int64_t global_num_experts,
                                               double routed_scaling_factor = 1.0,
                                               bool inplace = false);
} // namespace infinicore::op
