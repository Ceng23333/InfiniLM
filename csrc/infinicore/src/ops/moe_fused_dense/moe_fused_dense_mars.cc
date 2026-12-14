#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)

#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/graph/graph.hpp"
#include "infinicore/ops/moe_fused_dense.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/core/ivalue.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DispatchKeySet.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace infinicore::op::moe_fused_dense_impl::mars_vllm {
namespace {

struct PlannedMeta {
    graph::GraphTensor output;
    graph::GraphTensor hidden_states;
    graph::GraphTensor w13;
    graph::GraphTensor w2;
    graph::GraphTensor topk_weights;
    graph::GraphTensor topk_ids;
    graph::GraphTensor sorted_token_ids;
    graph::GraphTensor expert_ids;
    graph::GraphTensor num_tokens_post_padded;
};

const c10::OperatorHandle &mars_fused_experts_op() {
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow(
        "vllm::hpcc_outplace_fused_experts", "");
    return op;
}

bool mars_fused_experts_available() {
    try {
        mars_fused_experts_op();
        return true;
    } catch (...) {
        return false;
    }
}

void require_contiguous(const at::Tensor &tensor, const char *name) {
    if (!tensor.is_contiguous()) {
        throw std::runtime_error(std::string("Mars fused MoE requires contiguous ") + name);
    }
}

} // namespace

void *plan(Tensor output,
           const Tensor &hidden_states,
           const Tensor &w13,
           const Tensor &w2,
           const Tensor &topk_weights,
           const Tensor &topk_ids,
           const Tensor &sorted_token_ids,
           const Tensor &expert_ids,
           const Tensor &num_tokens_post_padded) {
    if (!mars_fused_experts_available()) {
        throw std::runtime_error(
            "Mars moe_fused_dense requires torch.ops.vllm.hpcc_outplace_fused_experts; "
            "import vllm_mars.model_executor.layers.fused_moe.fused_moe first");
    }
    return new PlannedMeta{
        graph::GraphTensor(output),
        graph::GraphTensor(hidden_states),
        graph::GraphTensor(w13),
        graph::GraphTensor(w2),
        graph::GraphTensor(topk_weights),
        graph::GraphTensor(topk_ids),
        graph::GraphTensor(sorted_token_ids),
        graph::GraphTensor(expert_ids),
        graph::GraphTensor(num_tokens_post_padded)};
}

void run(void *planned_meta) {
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);
    const auto device = p->hidden_states->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    adaptor::set_aten_stream_to_infinicore();
    adaptor::trace_mars_aten("moe_fused_dense", "begin");

    auto hidden = adaptor::to_aten_tensor(p->hidden_states);
    auto w13 = adaptor::to_aten_tensor(p->w13);
    auto w2 = adaptor::to_aten_tensor(p->w2);
    auto topk_weights = adaptor::to_aten_tensor(p->topk_weights);
    auto topk_ids = adaptor::to_aten_tensor(p->topk_ids);
    auto output = adaptor::to_aten_tensor(p->output);

    require_contiguous(hidden, "hidden_states");
    require_contiguous(w13, "w13");
    require_contiguous(w2, "w2");
    require_contiguous(topk_weights, "topk_weights");
    require_contiguous(topk_ids, "topk_ids");
    require_contiguous(output, "output");

    c10::Stack stack;
    stack.reserve(26);
    stack.emplace_back(hidden);
    stack.emplace_back(w13);
    stack.emplace_back(w2);
    stack.emplace_back(topk_weights);
    stack.emplace_back(topk_ids);
    stack.emplace_back(std::string("silu"));
    stack.emplace_back(false); // apply_router_weight_on_input
    stack.emplace_back(false); // use_fp8_w8a8
    stack.emplace_back(false); // use_int8_w8a8
    stack.emplace_back(false); // use_int8_w8a16
    stack.emplace_back(false); // use_int4_w4a8
    stack.emplace_back(false); // use_int4_w4a16
    stack.emplace_back(false); // use_mxfp4_w4a16
    stack.emplace_back(); // ocp_mx_scheme
    stack.emplace_back(false); // per_channel_quant
    stack.emplace_back(static_cast<int64_t>(w13.size(0)));
    stack.emplace_back(); // expert_map
    stack.emplace_back(); // w1_scale
    stack.emplace_back(); // w2_scale
    stack.emplace_back(); // w1_zp
    stack.emplace_back(); // w2_zp
    stack.emplace_back(); // a1_scale
    stack.emplace_back(); // a2_scale
    stack.emplace_back(); // block_shape
    stack.emplace_back(); // w1_bias
    stack.emplace_back(); // w2_bias

    mars_fused_experts_op().callBoxed(stack);
    adaptor::trace_mars_aten("moe_fused_dense", "end");
    if (stack.empty() || !stack[0].isTensor()) {
        throw std::runtime_error("Mars fused MoE op did not return a tensor");
    }
    auto result = stack[0].toTensor();
    if (result.scalar_type() != output.scalar_type()
        || result.sizes() != output.sizes()
        || !result.is_contiguous() || !output.is_contiguous()) {
        throw std::runtime_error("Mars fused MoE result is not directly copyable");
    }
    const size_t nbytes = result.numel() * result.element_size();
    const cudaError_t copy_status = cudaMemcpy(
        output.data_ptr(),
        result.data_ptr(),
        nbytes,
        cudaMemcpyDeviceToDevice);
    if (copy_status != cudaSuccess) {
        throw std::runtime_error(
            std::string("Mars fused MoE result copy failed: ")
            + cudaGetErrorString(copy_status));
    }
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

static bool registered = []() {
    MoeFusedDense::plan_dispatcher().registerDevice(Device::Type::kMars, &plan, true);
    MoeFusedDense::run_dispatcher().registerDevice(Device::Type::kMars, &run, true);
    MoeFusedDense::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup, true);
    return true;
}();

} // namespace infinicore::op::moe_fused_dense_impl::mars_vllm

#endif
