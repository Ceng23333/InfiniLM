// deepseek_v4_vllm_fused_experts_impl_int8.cc — L1 "align with the vLLM path" (takeover 2026-12-02)
//
// Routed-expert MoE for DSV4 W8A8 on Mars by calling vLLM-mars 0.30's registered experts op
//   vllm::hpcc_outplace_fused_experts(hidden, w1, w2, topk_weights, topk_ids, "silu", ..., use_int8_w8a8=true,
//                                     per_channel_quant=true, global_num_experts, ..., w1_scale, w2_scale, ...)
// (registered by `import vllm_mars.model_executor.layers.fused_moe.fused_moe` — the server must import it before
// the first forward). Weights stay RAW per-channel int8 ([E,2I,H] / [E,H,I]) + bf16 scales — no marlin repack.
// Modelled on deepseek_v4_python_fused_experts_impl_int8_marlin.cc (same transfer idiom: adaptor::to_aten_tensor,
// CUDAStreamGuard on the InfiniCore stream). Verify Device::Type::kMars spelling against infinicore/device.hpp.
#include "infinicore/ops/deepseek_v4_fused_experts_impl_int8_marlin.hpp"

#include "infinicore/device.hpp"
#include "infinicore/utils/rank_sync.hpp"

#ifdef ENABLE_ATEN
#include "infinicore/adaptor/aten_adaptor.hpp"
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/function_schema.h>
#include <ATen/core/ivalue.h>
#include <optional>
#if defined(ENABLE_NVIDIA_API) || defined(ENABLE_MARS_API)
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAGuard.h>
#endif
#endif

#include <stdexcept>
#include <string>

namespace infinicore::op {

namespace {

#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)
// vllm::hpcc_outplace_fused_experts (vllm_mars 0.30, fused_moe.py L1965). Mirrors the python signature exactly.
using HpccOutplaceFusedExpertsSchema = at::Tensor(
    const at::Tensor &,       // hidden_states [T, H] bf16
    const at::Tensor &,       // w1 (w13) [E, 2I, H] int8
    const at::Tensor &,       // w2      [E, H, I]  int8
    const at::Tensor &,       // topk_weights [T, topk] (float)
    const at::Tensor &,       // topk_ids     [T, topk] int32
    c10::string_view,         // activation ("silu")
    bool,                     // apply_router_weight_on_input
    bool,                     // use_fp8_w8a8
    bool,                     // use_int8_w8a8
    bool,                     // use_int8_w8a16
    bool,                     // use_int4_w4a8
    bool,                     // use_int4_w4a16
    bool,                     // use_mxfp4_w4a16
    std::optional<c10::string_view>, // ocp_mx_scheme
    bool,                     // per_channel_quant
    c10::SymInt,              // global_num_experts
    const std::optional<at::Tensor> &, // expert_map
    const std::optional<at::Tensor> &, // w1_scale  [E, 2I] (or [E, 2I, 1]) bf16/fp32
    const std::optional<at::Tensor> &, // w2_scale  [E, H]
    const std::optional<at::Tensor> &, // w1_zp
    const std::optional<at::Tensor> &, // w2_zp
    const std::optional<at::Tensor> &, // a1_scale (static; None => dynamic per-token)
    const std::optional<at::Tensor> &, // a2_scale
    at::OptionalSymIntArrayRef,      // block_shape
    const std::optional<at::Tensor> &, // w1_bias
    const std::optional<at::Tensor> &  // w2_bias
);

const c10::TypedOperatorHandle<HpccOutplaceFusedExpertsSchema> &hpcc_outplace_fused_experts_op() {
    static const auto op = c10::Dispatcher::singleton()
                               .findSchemaOrThrow("vllm::hpcc_outplace_fused_experts", "")
                               .typed<HpccOutplaceFusedExpertsSchema>();
    return op;
}
#endif

} // namespace

void deepseek_v4_vllm_fused_experts_impl_int8_(Tensor output,
                                               const Tensor &hidden_states,
                                               const Tensor &w1,
                                               const Tensor &w2,
                                               const Tensor &topk_weights,
                                               const Tensor &topk_ids,
                                               const Tensor &w1_scale,
                                               const Tensor &w2_scale,
                                               int64_t global_num_experts,
                                               double routed_scaling_factor,
                                               bool inplace)
{
#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)
    if (hidden_states->device().type() != Device::Type::kMars || output->device().type() != Device::Type::kMars) {
        throw std::runtime_error("deepseek_v4_vllm_fused_experts_impl_int8_ expects Mars tensors in this build.");
    }
    auto hidden_at = infinicore::adaptor::to_aten_tensor(hidden_states);
    // Triton kernels launch on the *current* device/stream of the calling thread: pin both to the tensor's.
    c10::DeviceGuard device_guard(hidden_at.device());
    c10::cuda::CUDAStreamGuard guard(infinicore::adaptor::get_cuda_stream());

    auto w1_at = infinicore::adaptor::to_aten_tensor(w1);
    auto w2_at = infinicore::adaptor::to_aten_tensor(w2);
    auto topk_weights_at = infinicore::adaptor::to_aten_tensor(topk_weights);
    auto topk_ids_at = infinicore::adaptor::to_aten_tensor(topk_ids);
    auto w1_scale_at = infinicore::adaptor::to_aten_tensor(w1_scale);
    auto w2_scale_at = infinicore::adaptor::to_aten_tensor(w2_scale);

    // vLLM contract: topk_ids int32, topk_weights float; per-channel scales 2-D [E, N] (squeeze trailing 1).
    if (topk_ids_at.scalar_type() != at::kInt) {
        topk_ids_at = topk_ids_at.to(at::kInt);
    }
    if (topk_weights_at.scalar_type() != at::kFloat) {
        topk_weights_at = topk_weights_at.to(at::kFloat);
    }
    while (w1_scale_at.dim() > 2) w1_scale_at = w1_scale_at.squeeze(-1);
    while (w2_scale_at.dim() > 2) w2_scale_at = w2_scale_at.squeeze(-1);

    const std::optional<at::Tensor> none_tensor = std::nullopt;
    const at::OptionalSymIntArrayRef block_shape = std::nullopt;
    // vLLM's hpcc_outplace_fused_experts applies topk_weights but NOT routed_scaling_factor: pre-scale.
    if (routed_scaling_factor != 1.0) {
        topk_weights_at = topk_weights_at * static_cast<float>(routed_scaling_factor);
    }

    /* ranksync (2026-12-04): all rank threads rendezvous before this Python-kernel (GIL) section; the torch
     * dispatcher takes the interpreter lock inside the call. See infinicore/utils/rank_sync.hpp. */
    infinicore::rank_sync::before_python_section();
    at::Tensor result;
    {
        infinicore::rank_sync::TurnGuard turn(infinicore::rank_sync::python_turn());
        result = hpcc_outplace_fused_experts_op().call(
        hidden_at,
        w1_at,
        w2_at,
        topk_weights_at,
        topk_ids_at,
        c10::string_view("silu"),
        false,       // apply_router_weight_on_input
        false,       // use_fp8_w8a8
        true,        // use_int8_w8a8
        false,       // use_int8_w8a16
        false,       // use_int4_w4a8
        false,       // use_int4_w4a16
        false,       // use_mxfp4_w4a16
        std::nullopt, // ocp_mx_scheme
        true,        // per_channel_quant
        c10::SymInt(global_num_experts),
        none_tensor, // expert_map
        w1_scale_at,
        w2_scale_at,
        none_tensor, // w1_zp
        none_tensor, // w2_zp
        none_tensor, // a1_scale (dynamic per-token)
        none_tensor, // a2_scale
        block_shape,
        none_tensor, // w1_bias
        none_tensor  // w2_bias
        );
    } /* ranksync v2: python turn released */

    auto output_at = infinicore::adaptor::to_aten_tensor(output);
    (void)inplace; // vLLM's op is outplace; we always copy into the caller's output
    if (output_at.data_ptr() != result.data_ptr()) {
        output_at.copy_(result);
    }
#else
    (void)output; (void)hidden_states; (void)w1; (void)w2; (void)topk_weights; (void)topk_ids;
    (void)w1_scale; (void)w2_scale; (void)global_num_experts; (void)routed_scaling_factor; (void)inplace;
    throw std::runtime_error("deepseek_v4_vllm_fused_experts_impl_int8_ requires an ATen-enabled Mars build (ENABLE_MARS_API).");
#endif
}

} // namespace infinicore::op
