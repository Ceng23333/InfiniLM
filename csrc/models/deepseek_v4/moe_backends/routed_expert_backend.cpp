#include "routed_expert_backend.hpp"

#include "../deepseek_v4_profile.hpp"
#include "../deepseek_v4_utils.hpp"
#include "infinicore/ops/add.hpp"
#include "infinicore/ops/deepseek_v4_dynamic_scaled_int8_quant.hpp"
#include "infinicore/ops/deepseek_v4_fused_experts_impl_int8_marlin.hpp"
#include "infinicore/ops/deepseek_v4_lightop_moe_marlin.hpp"
#include "infinicore/ops/deepseek_v4_moe_align_block_size.hpp"
#include "infinicore/ops/deepseek_v4_moe_marlin_w8a8.hpp"
// #include "infinicore/ops/deepseek_v4_moe_sum.hpp"
#include "infinicore/ops/deepseek_v4_moe_w8a8.hpp"
#include "infinicore/ops/deepseek_v4_silu_and_mul.hpp"
#include "infinicore/ops/deepseek_v4_vllm_fused_experts_impl_int8.hpp"
#include "infinicore/ops/mul_scalar.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace infinilm::models::deepseek_v4::moe_backends {

namespace {

RoutedExpertBackend parse_backend(const std::string &text) {
    if (text == "reference" || text == "naive") {
        return RoutedExpertBackend::Naive;
    }
    if (text == "fused_experts_int8_marlin" || text == "int8_marlin" || text == "sglang_int8_marlin") {
        return RoutedExpertBackend::FusedExpertsInt8Marlin;
    }
    if (text == "aiter" || text == "aiter_split") {
        return RoutedExpertBackend::AiterSplit;
    }
    if (text == "lightop" || text == "lightop_split" || text == "split_lightop") {
        return RoutedExpertBackend::LightopSplit;
    }
    if (text == "vllm" || text == "vllm_int8" || text == "hpcc_fused_experts") {
        return RoutedExpertBackend::VllmInt8;
    }
    if (text == "native" || text == "native_int8") {
        return RoutedExpertBackend::NativeInt8;
    }
    throw std::runtime_error("INFINILM_DSV4_ROUTED_EXPERT_BACKEND must be one of: naive, fused_experts_int8_marlin, aiter_split, lightop_split, vllm_int8, native_int8");
}

infinicore::Tensor forward_naive(const RoutedExpertContext &ctx,
                                 DeepseekV4RoutedExpertScratch &scratch,
                                 const infinicore::Tensor &hidden_states,
                                 const infinicore::Tensor &topk_weights,
                                 const infinicore::Tensor &topk_indices) {
    if (!ctx.w13_weight || !ctx.w2_weight) {
        throw std::runtime_error("DeepseekV4 routed expert naive backend requires original packed weights, but they were released after Marlin repack");
    }
    auto output = scratch.get_output(
        {hidden_states->size(0), ctx.hidden_size},
        hidden_states->dtype(),
        hidden_states->device());
    infinicore::op::deepseek_v4_moe_w8a8_(
        output,
        hidden_states,
        topk_weights,
        topk_indices,
        ctx.w13_weight,
        ctx.w13_weight_scale,
        ctx.w2_weight,
        ctx.w2_weight_scale,
        10.0);

    // sglang代码中，当检测到hip硬件时，会跳过下面的代码。
    // if (ctx.routed_scaling_factor != 1.0) {
    //     output = infinicore::op::mul_scalar(output, ctx.routed_scaling_factor);
    // }

    return output;
}

// TAKENOVER 2026-12-02 (L1 "align with the vLLM path"): routed experts via vLLM-mars 0.30's registered op
// vllm::hpcc_outplace_fused_experts (the same Triton int8 W8A8 path the vLLM baseline serves with:
// per-channel int8 weights + per-token dynamic activations). Raw int8 weights are kept (no Marlin repack).
// InfiniLM's gate does not pre-scale topk_weights, so routed_scaling_factor is applied inside the op; the
// shared-experts output is added here (the Marlin backend fuses it inside its own final sum).
infinicore::Tensor forward_vllm(const RoutedExpertContext &ctx,
                                DeepseekV4RoutedExpertScratch &scratch,
                                const infinicore::Tensor &hidden_states,
                                const infinicore::Tensor &topk_weights,
                                const infinicore::Tensor &topk_indices,
                                const std::optional<infinicore::Tensor> &shared_output) {
    if (!ctx.w13_weight || !ctx.w2_weight) {
        throw std::runtime_error("DeepseekV4 routed expert backend vllm_int8 requires original packed weights, but they were released after Marlin repack");
    }
    auto output = scratch.get_output(
        {hidden_states->size(0), ctx.hidden_size},
        hidden_states->dtype(),
        hidden_states->device());
    infinicore::op::deepseek_v4_vllm_fused_experts_impl_int8_(
        output,
        hidden_states,
        ctx.w13_weight,
        ctx.w2_weight,
        topk_weights,
        topk_indices,
        ctx.w13_weight_scale,
        ctx.w2_weight_scale,
        static_cast<int64_t>(ctx.num_experts),
        ctx.routed_scaling_factor,
        false);
    if (shared_output.has_value() && static_cast<bool>(*shared_output)) {
        infinicore::op::add_(output, output, *shared_output);
    }
    return output;
}

// NATIVE MoE (2026-12-04): the vllm_int8 pipeline (per-channel int8 weights + per-token dynamic activation quant, HCTLASS
// grouped GEMM) executed in C++ -- no Python, no interpreter lock on the rank hot path. The `vllm` backend remains
// the parity oracle. The server must import vllm_mars' fused_moe before the first forward (stage ops + hctlassEx).
infinicore::Tensor forward_native(const RoutedExpertContext &ctx,
                                 DeepseekV4RoutedExpertScratch &scratch,
                                 const infinicore::Tensor &hidden_states,
                                 const infinicore::Tensor &topk_weights,
                                 const infinicore::Tensor &topk_indices,
                                 const std::optional<infinicore::Tensor> &shared_output) {
    if (!ctx.w13_weight || !ctx.w2_weight) {
        throw std::runtime_error("DeepseekV4 routed expert backend native_int8 requires original packed weights, but they were released after Marlin repack");
    }
    auto output = scratch.get_output(
        {hidden_states->size(0), ctx.hidden_size},
        hidden_states->dtype(),
        hidden_states->device());
    infinicore::op::deepseek_v4_native_fused_experts_impl_int8_(
        output,
        hidden_states,
        ctx.w13_weight,
        ctx.w2_weight,
        topk_weights,
        topk_indices,
        ctx.w13_weight_scale,
        ctx.w2_weight_scale,
        static_cast<int64_t>(ctx.num_experts),
        ctx.routed_scaling_factor,
        false);
    if (shared_output.has_value() && static_cast<bool>(*shared_output)) {
        infinicore::op::add_(output, output, *shared_output);
    }
    return output;
}

void require_marlin_weights(RoutedExpertBackend backend, const RoutedExpertContext &ctx) {
    if (!ctx.w13_weight_marlin || !ctx.w2_weight_marlin) {
        throw std::runtime_error(std::string("DeepseekV4 routed expert backend ") + to_string(backend) + " requires process_weights_after_loading() to prepare Marlin weights");
    }
}

struct MarlinPreparedInputs {
    size_t num_tokens{0};
    size_t top_k{0};
    size_t flat_topk{0};
    size_t gate_up_size{0};
    MarlinGemmConfig config;
    infinicore::Tensor sorted_token_ids;
    infinicore::Tensor expert_ids;
    infinicore::Tensor num_tokens_post_pad;
    infinicore::Tensor q_hidden;
    infinicore::Tensor hidden_scale;
};

MarlinPreparedInputs prepare_marlin_inputs(RoutedExpertBackendChoice choice,
                                           const RoutedExpertContext &ctx,
                                           const infinicore::Tensor &hidden_states,
                                           const infinicore::Tensor &topk_indices) {
    const size_t profile_tokens = hidden_states->ndim() > 0 ? hidden_states->size(0) : 0;
    profile::ScopedTimer prepare_timer(profile::Event::MoeExpertsPrepare, profile_tokens);
    if (hidden_states->ndim() != 2 || topk_indices->ndim() != 2) {
        throw std::runtime_error("DeepseekV4 routed expert Marlin backend expects hidden [tokens, hidden] and topk [tokens, topk]");
    }
    MarlinPreparedInputs prep;
    prep.num_tokens = hidden_states->size(0);
    prep.top_k = topk_indices->size(1);
    prep.flat_topk = prep.num_tokens * prep.top_k;
    prep.gate_up_size = ctx.intermediate_size_per_partition * 2;
    prep.config = select_marlin_gemm_config(
        prep.num_tokens,
        ctx.hidden_size,
        ctx.intermediate_size_per_partition,
        prep.top_k,
        ctx.marlin_block_size,
        ctx.marlin_mode,
        ctx.marlin_delta,
        ctx.marlin_override);
    if (!prep.config.supported) {
        if (choice.explicit_backend) {
            throw std::runtime_error(std::string("DeepseekV4 routed expert backend ") + to_string(choice.backend) + " does not support this token/shape combination");
        }
        return prep;
    }

    require_marlin_weights(choice.backend, ctx);
    const int op_num_experts = static_cast<int>(ctx.num_experts);
    const int block_size = prep.config.block_size;
    size_t max_num_tokens_padded = prep.flat_topk + static_cast<size_t>(op_num_experts) * static_cast<size_t>(block_size - 1);
    max_num_tokens_padded = ((max_num_tokens_padded + static_cast<size_t>(block_size - 1)) / static_cast<size_t>(block_size)) * static_cast<size_t>(block_size);
    if (prep.flat_topk < static_cast<size_t>(op_num_experts)) {
        max_num_tokens_padded = std::min(prep.flat_topk * static_cast<size_t>(block_size), max_num_tokens_padded);
    }

    prep.sorted_token_ids = infinicore::Tensor::empty(
        {max_num_tokens_padded}, infinicore::DataType::kInt32, hidden_states->device());
    prep.expert_ids = infinicore::Tensor::empty(
        {(max_num_tokens_padded + static_cast<size_t>(block_size - 1)) / static_cast<size_t>(block_size)},
        infinicore::DataType::kInt32,
        hidden_states->device());
    prep.num_tokens_post_pad = infinicore::Tensor::empty({1}, infinicore::DataType::kInt32, hidden_states->device());
    auto cumsum_buffer = infinicore::Tensor::empty(
        {static_cast<size_t>(op_num_experts + 1)}, infinicore::DataType::kInt32, hidden_states->device());
    {
        profile::ScopedTimer timer(profile::Event::MoeExpertsPrepareAlign, prep.num_tokens);
        infinicore::op::deepseek_v4_moe_align_block_size_(
            topk_indices,
            op_num_experts,
            block_size,
            prep.sorted_token_ids,
            prep.expert_ids,
            prep.num_tokens_post_pad,
            cumsum_buffer,
            true);
    }

    prep.q_hidden = infinicore::Tensor::empty(hidden_states->shape(), infinicore::DataType::kInt8, hidden_states->device());
    prep.hidden_scale = infinicore::Tensor::empty({prep.num_tokens, 1}, infinicore::DataType::kFloat32, hidden_states->device());
    {
        profile::ScopedTimer timer(profile::Event::MoeExpertsPrepareQuant, prep.num_tokens);
        infinicore::op::deepseek_v4_dynamic_scaled_int8_quant_(prep.q_hidden, hidden_states, prep.hidden_scale, std::nullopt);
    }
    return prep;
}

infinicore::Tensor forward_fused_experts_int8_marlin(const RoutedExpertContext &ctx,
                                                     DeepseekV4RoutedExpertScratch &scratch,
                                                     const infinicore::Tensor &hidden_states,
                                                     const infinicore::Tensor &topk_weights,
                                                     const infinicore::Tensor &topk_indices,
                                                     const std::optional<infinicore::Tensor> &shared_output) {
    require_marlin_weights(RoutedExpertBackend::FusedExpertsInt8Marlin, ctx);
    infinicore::Tensor fused_output;
    {
        profile::ScopedTimer timer(profile::Event::MoeExpertsContiguous, hidden_states->size(0));
        fused_output = scratch.get_fused_output(
            {hidden_states->size(0), ctx.hidden_size},
            hidden_states->dtype(),
            hidden_states->device());
    }
    {
        profile::ScopedTimer timer(profile::Event::MoeExpertsFusedCall, hidden_states->size(0));

        const int repeats = 1;
        for (int i = 0; i < repeats; ++i) {
            {
                // total_ms = 194.807
                infinicore::op::deepseek_v4_fused_experts_impl_int8_marlin_(
                    fused_output,
                    hidden_states,
                    ctx.w13_weight_marlin,
                    ctx.w2_weight_marlin,
                    topk_weights,
                    topk_indices,
                    ctx.w13_weight_scale,
                    ctx.w2_weight_scale,
                    static_cast<int64_t>(ctx.num_experts),
                    ctx.routed_scaling_factor,
                    false, // 不修改 hidden_states, 直接存到fused_output中
                    shared_output);
            }
            {
                //   forward_ms=325.504
                // infinicore::op::deepseek_v4_fused_experts_impl_int8_marlin_(
                //     fused_output,
                //     hidden_states,
                //     ctx.w13_weight_marlin,
                //     ctx.w2_weight_marlin,
                //     topk_weights,
                //     topk_indices,
                //     ctx.w13_weight_scale,
                //     ctx.w2_weight_scale,
                //     static_cast<int64_t>(ctx.num_experts),
                //     ctx.routed_scaling_factor,
                //     true,
                //     std::nullopt);
                // if (shared_output.has_value()) {
                //     infinicore::op::add_(fused_output, fused_output, *shared_output);
                // }
            }
        }
    }
    return fused_output;
}

infinicore::Tensor forward_aiter_split(const RoutedExpertContext &ctx,
                                       const MarlinPreparedInputs &prep,
                                       const infinicore::Tensor &hidden_states,
                                       const infinicore::Tensor &topk_weights) {
    auto gate_up = infinicore::Tensor::empty(
        {prep.num_tokens, prep.top_k, prep.gate_up_size}, hidden_states->dtype(), hidden_states->device());
    infinicore::op::deepseek_v4_moe_marlin_w8a8_(
        prep.q_hidden,
        ctx.w13_weight_marlin,
        gate_up,
        prep.hidden_scale,
        ctx.w13_weight_scale,
        std::nullopt,
        prep.sorted_token_ids,
        prep.expert_ids,
        prep.num_tokens_post_pad,
        static_cast<int>(prep.top_k),
        prep.config.gemm1_mode,
        prep.config.delta);

    auto q_activated = infinicore::Tensor::empty(
        {prep.flat_topk, ctx.intermediate_size_per_partition}, infinicore::DataType::kInt8, hidden_states->device());
    auto activated_scale = infinicore::Tensor::empty({prep.flat_topk, 1}, infinicore::DataType::kFloat32, hidden_states->device());
    auto activated = infinicore::op::deepseek_v4_silu_and_mul(
        gate_up->view({prep.flat_topk, prep.gate_up_size}));
    infinicore::op::deepseek_v4_dynamic_scaled_int8_quant_(
        q_activated,
        activated,
        activated_scale,
        std::nullopt);

    auto down = infinicore::Tensor::empty(
        {prep.num_tokens, prep.top_k, ctx.hidden_size}, hidden_states->dtype(), hidden_states->device());
    infinicore::op::deepseek_v4_moe_marlin_w8a8_(
        q_activated,
        ctx.w2_weight_marlin,
        down,
        activated_scale,
        ctx.w2_weight_scale,
        topk_weights,
        prep.sorted_token_ids,
        prep.expert_ids,
        prep.num_tokens_post_pad,
        1,
        prep.config.gemm2_mode,
        prep.config.delta);

    auto output = infinicore::Tensor::empty(hidden_states->shape(), hidden_states->dtype(), hidden_states->device());
    // infinicore::op::deepseek_v4_moe_sum_(output, down);
    if (ctx.routed_scaling_factor != 1.0) {
        output = infinicore::op::mul_scalar(output, ctx.routed_scaling_factor);
    }
    return output;
}

infinicore::Tensor forward_lightop_split(const RoutedExpertContext &ctx,
                                         const MarlinPreparedInputs &prep,
                                         const infinicore::Tensor &hidden_states,
                                         const infinicore::Tensor &topk_weights) {
    auto gate_up = infinicore::Tensor::empty(
        {prep.num_tokens, prep.top_k, prep.gate_up_size}, hidden_states->dtype(), hidden_states->device());
    infinicore::op::deepseek_v4_lightop_moe_gemm_marlin_w8a8_(
        prep.q_hidden,
        ctx.w13_weight_marlin,
        gate_up,
        prep.hidden_scale,
        ctx.w13_weight_scale,
        std::nullopt,
        prep.sorted_token_ids,
        prep.expert_ids,
        prep.num_tokens_post_pad,
        static_cast<int>(prep.top_k),
        prep.config.gemm1_mode,
        prep.config.delta);

    auto q_activated = infinicore::Tensor::empty(
        {prep.flat_topk, ctx.intermediate_size_per_partition}, infinicore::DataType::kInt8, hidden_states->device());
    auto activated_scale = infinicore::Tensor::empty({prep.flat_topk, 1}, infinicore::DataType::kFloat32, hidden_states->device());
    infinicore::op::deepseek_v4_lightop_fuse_silu_mul_quant_(
        q_activated,
        activated_scale,
        gate_up->view({prep.flat_topk, prep.gate_up_size}),
        std::nullopt,
        1,
        -1,
        std::nullopt);

    auto down = infinicore::Tensor::empty(
        {prep.num_tokens, prep.top_k, ctx.hidden_size}, hidden_states->dtype(), hidden_states->device());
    infinicore::op::deepseek_v4_lightop_moe_gemm_marlin_w8a8_(
        q_activated,
        ctx.w2_weight_marlin,
        down,
        activated_scale,
        ctx.w2_weight_scale,
        topk_weights,
        prep.sorted_token_ids,
        prep.expert_ids,
        prep.num_tokens_post_pad,
        1,
        prep.config.gemm2_mode,
        prep.config.delta);

    auto output = infinicore::Tensor::empty(hidden_states->shape(), hidden_states->dtype(), hidden_states->device());
    infinicore::op::deepseek_v4_lightop_moe_sum_(
        output,
        down,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        static_cast<float>(ctx.routed_scaling_factor),
        -1);
    return output;
}

} // namespace

RoutedExpertBackendChoice select_routed_expert_backend() {
    const char *backend_value = utils::env_value("INFINILM_DSV4_ROUTED_EXPERT_BACKEND");
    if (backend_value != nullptr && backend_value[0] != '\0') {
        return {parse_backend(backend_value), true};
    }
    return {RoutedExpertBackend::FusedExpertsInt8Marlin, false};
}

const char *to_string(RoutedExpertBackend backend) {
    switch (backend) {
    case RoutedExpertBackend::Naive:
        return "naive";
    case RoutedExpertBackend::FusedExpertsInt8Marlin:
        return "fused_experts_int8_marlin";
    case RoutedExpertBackend::AiterSplit:
        return "aiter_split";
    case RoutedExpertBackend::LightopSplit:
        return "lightop_split";
    case RoutedExpertBackend::VllmInt8:
        return "vllm_int8";
    case RoutedExpertBackend::NativeInt8:
        return "native_int8";
    }
    return "unknown";
}

bool requires_marlin_repack(RoutedExpertBackend backend) {
    return backend != RoutedExpertBackend::Naive && backend != RoutedExpertBackend::VllmInt8 &&
           backend != RoutedExpertBackend::NativeInt8;
}

MarlinGemmOverride read_marlin_gemm_override_from_env() {
    return {
        utils::env_int_or("INFINILM_DSV4_MOE_MARLIN_BLOCK_SIZE", 0),
        utils::env_int_or("INFINILM_DSV4_MOE_MARLIN_MODE", -1),
        utils::env_int_or("INFINILM_DSV4_MOE_MARLIN_MODE1", -1),
        utils::env_int_or("INFINILM_DSV4_MOE_MARLIN_MODE2", -1),
        utils::env_int_or("INFINILM_DSV4_MOE_MARLIN_DELTA", -1),
    };
}

MarlinGemmConfig select_marlin_gemm_config(size_t num_tokens,
                                           size_t hidden_size,
                                           size_t intermediate_size,
                                           size_t top_k,
                                           int fallback_block_size,
                                           int fallback_mode,
                                           int fallback_delta,
                                           const MarlinGemmOverride &override_config) {
    MarlinGemmConfig config{fallback_block_size, fallback_mode, fallback_mode, fallback_delta, false};

    if (hidden_size == 7168 && intermediate_size == 256 && top_k == 8) {
        config.block_size = 16;
        config.delta = 1;
        config.supported = true;
        if (num_tokens <= 1) {
            config.gemm1_mode = 21;
            config.gemm2_mode = 25;
        } else if (num_tokens <= 7) {
            config.gemm1_mode = 78;
            config.gemm2_mode = 73;
        } else if (num_tokens <= 16) {
            config.gemm1_mode = 29;
            config.gemm2_mode = 12;
        } else if (num_tokens <= 75) {
            config.gemm1_mode = 55;
            config.gemm2_mode = 54;
        }
    }
    if (hidden_size == 4096 && intermediate_size == 256 && top_k == 6) {
        config.block_size = 16;
        config.delta = 1;
        config.supported = true;
        if (num_tokens <= 1) {
            config.gemm1_mode = 58;
            config.gemm2_mode = 16;
        } else if (num_tokens <= 7) {
            config.gemm1_mode = 29;
            config.gemm2_mode = 9;
        } else if (num_tokens <= 16) {
            config.gemm1_mode = 29;
            config.gemm2_mode = 4;
        } else if (num_tokens <= 75) {
            config.gemm1_mode = 29;
            config.gemm2_mode = 12;
        } else {
            config.gemm1_mode = 37;
            config.gemm2_mode = 54;
        }
    }

    if (override_config.block_size > 0) {
        config.block_size = override_config.block_size;
    }
    if (override_config.mode >= 0) {
        config.gemm1_mode = override_config.mode;
        config.gemm2_mode = override_config.mode;
        config.supported = true;
    }
    if (override_config.gemm1_mode >= 0) {
        config.gemm1_mode = override_config.gemm1_mode;
        config.supported = true;
    }
    if (override_config.gemm2_mode >= 0) {
        config.gemm2_mode = override_config.gemm2_mode;
        config.supported = true;
    }
    if (override_config.delta >= 0) {
        config.delta = override_config.delta;
    }
    return config;
}

infinicore::Tensor forward_routed_experts(RoutedExpertBackendChoice choice,
                                          const RoutedExpertContext &ctx,
                                          DeepseekV4RoutedExpertScratch &scratch,
                                          const infinicore::Tensor &hidden_states,
                                          const infinicore::Tensor &topk_weights,
                                          const infinicore::Tensor &topk_indices,
                                          const std::optional<infinicore::Tensor> &shared_output) {
    if (choice.backend == RoutedExpertBackend::Naive) {
        return forward_naive(ctx, scratch, hidden_states, topk_weights, topk_indices);
    }
    if (choice.backend == RoutedExpertBackend::VllmInt8) {
        return forward_vllm(ctx, scratch, hidden_states, topk_weights, topk_indices, shared_output);
    }
    if (choice.backend == RoutedExpertBackend::NativeInt8) {
        return forward_native(ctx, scratch, hidden_states, topk_weights, topk_indices, shared_output);
    }

    const auto config = select_marlin_gemm_config(
        hidden_states->size(0),
        ctx.hidden_size,
        ctx.intermediate_size_per_partition,
        topk_indices->size(1),
        ctx.marlin_block_size,
        ctx.marlin_mode,
        ctx.marlin_delta,
        ctx.marlin_override);
    if (!config.supported) {
        if (ctx.raw_weights_released) {
            throw std::runtime_error(std::string("DeepseekV4 routed expert backend ") + to_string(choice.backend) + " does not support this token shape after original weights were released");
        }
        return forward_naive(ctx, scratch, hidden_states, topk_weights, topk_indices);
    }

    switch (choice.backend) {
    case RoutedExpertBackend::FusedExpertsInt8Marlin:
        return forward_fused_experts_int8_marlin(ctx, scratch, hidden_states, topk_weights, topk_indices, shared_output);
    case RoutedExpertBackend::AiterSplit: {
        auto prep = prepare_marlin_inputs(choice, ctx, hidden_states, topk_indices);
        return forward_aiter_split(ctx, prep, hidden_states, topk_weights);
    }
    case RoutedExpertBackend::LightopSplit: {
        auto prep = prepare_marlin_inputs(choice, ctx, hidden_states, topk_indices);
        return forward_lightop_split(ctx, prep, hidden_states, topk_weights);
    }
    case RoutedExpertBackend::Naive:
        return forward_naive(ctx, scratch, hidden_states, topk_weights, topk_indices);
    case RoutedExpertBackend::VllmInt8:
        return forward_vllm(ctx, scratch, hidden_states, topk_weights, topk_indices, shared_output);
    case RoutedExpertBackend::NativeInt8:
        return forward_native(ctx, scratch, hidden_states, topk_weights, topk_indices, shared_output);
    }
    return forward_naive(ctx, scratch, hidden_states, topk_weights, topk_indices);
}

} // namespace infinilm::models::deepseek_v4::moe_backends
