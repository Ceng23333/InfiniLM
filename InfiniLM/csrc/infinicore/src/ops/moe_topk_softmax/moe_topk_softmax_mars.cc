#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)

#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/graph/graph.hpp"
#include "infinicore/ops/moe_topk_softmax.hpp"

#include <ATen/core/ivalue.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceGuard.h>

#include <stdexcept>
#include <optional>
#include <string>
#include <vector>

namespace infinicore::op::moe_topk_softmax_impl::mars_vllm {
namespace {

struct PlannedMeta {
    graph::GraphTensor topk_weights;
    graph::GraphTensor topk_indices;
    graph::GraphTensor gating_output;
    std::optional<graph::GraphTensor> correction_bias;
    bool renormalize;
    infinicore::Tensor token_expert_indices_owner;
};

const c10::OperatorHandle &mars_topk_softmax_op() {
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow(
        "_moe_C::topk_softmax", "");
    return op;
}

bool mars_topk_softmax_available() {
    try {
        mars_topk_softmax_op();
        return true;
    } catch (...) {
        return false;
    }
}

void require_contiguous(const at::Tensor &tensor, const char *name) {
    if (!tensor.is_contiguous()) {
        throw std::runtime_error(
            std::string("Mars MoeTopkSoftmax requires contiguous ") + name);
    }
}

} // namespace

void *plan(Tensor topk_weights,
           Tensor topk_indices,
           const Tensor &gating_output,
           const Tensor &correction_bias,
           const bool renormalize,
           const float moe_softcapping) {
    if (moe_softcapping != 0.0f) {
        throw std::runtime_error("Mars MoeTopkSoftmax does not support softcapping");
    }
    if (!mars_topk_softmax_available()) {
        throw std::runtime_error(
            "Mars MoeTopkSoftmax requires torch.ops._moe_C.topk_softmax; "
            "import vllm._custom_ops first");
    }

    auto token_expert_indices_owner = Tensor::empty(
        topk_indices->shape(), DataType::kInt32, topk_indices->device());
    return new PlannedMeta{
        graph::GraphTensor(topk_weights),
        graph::GraphTensor(topk_indices),
        graph::GraphTensor(gating_output),
        correction_bias ? std::optional<graph::GraphTensor>(graph::GraphTensor(correction_bias))
                        : std::nullopt,
        renormalize,
        token_expert_indices_owner};
}

void run(void *planned_meta) {
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);
    const auto device = p->topk_weights->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    adaptor::set_aten_stream_to_infinicore();
    adaptor::trace_mars_aten("moe_topk_softmax", "begin");

    auto topk_weights = adaptor::to_aten_tensor(p->topk_weights);
    auto topk_indices = adaptor::to_aten_tensor(p->topk_indices);
    auto token_expert_indices =
        adaptor::to_aten_tensor(p->token_expert_indices_owner);
    auto gating_output = adaptor::to_aten_tensor(p->gating_output);
    require_contiguous(topk_weights, "topk_weights");
    require_contiguous(topk_indices, "topk_indices");
    require_contiguous(token_expert_indices, "token_expert_indices");
    require_contiguous(gating_output, "gating_output");
    std::optional<at::Tensor> correction_bias;
    if (p->correction_bias) {
        correction_bias = adaptor::to_aten_tensor(*p->correction_bias);
        require_contiguous(*correction_bias, "correction_bias");
    }

    c10::Stack stack;
    stack.reserve(7);
    stack.emplace_back(topk_weights);
    stack.emplace_back(topk_indices);
    stack.emplace_back(token_expert_indices);
    stack.emplace_back(gating_output);
    stack.emplace_back(p->renormalize);
    if (correction_bias) {
        stack.emplace_back(*correction_bias);
    } else {
        stack.emplace_back();
    }
    stack.emplace_back(); // is_padding

    mars_topk_softmax_op().callBoxed(stack);
    adaptor::trace_mars_aten("moe_topk_softmax", "end");
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

static bool registered = []() {
    MoeTopkSoftmax::plan_dispatcher().registerDevice(Device::Type::kMars, &plan, true);
    MoeTopkSoftmax::run_dispatcher().registerDevice(Device::Type::kMars, &run, true);
    MoeTopkSoftmax::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup, true);
    return true;
}();

} // namespace infinicore::op::moe_topk_softmax_impl::mars_vllm

#endif
