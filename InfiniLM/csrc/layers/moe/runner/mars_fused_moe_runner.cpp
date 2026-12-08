#include "mars_fused_moe_runner.hpp"

#include "infinicore/ops/moe_fused_dense.hpp"

#include <stdexcept>
#include <string>

namespace infinilm::layers::moe {
namespace {

void ensure_tensor(infinicore::Tensor &tensor,
                   const infinicore::Shape &shape,
                   const infinicore::DataType dtype,
                   const infinicore::Device &device) {
    if (!tensor || tensor->dtype() != dtype || tensor->shape() != shape) {
        if (infinicore::context::isGraphRecording()) {
            throw std::runtime_error("Mars MoE workspace tensor was not initialized before graph capture");
        }
        tensor = infinicore::Tensor::empty(shape, dtype, device);
    }
}

std::string shape_to_string(const infinicore::Shape &shape) {
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            result += ", ";
        }
        result += std::to_string(shape[i]);
    }
    result += "]";
    return result;
}

void check_packed_weight(const infinicore::Tensor &tensor,
                         const std::string &name,
                         const infinicore::Device &device,
                         const infinicore::DataType dtype,
                         const infinicore::Shape &shape) {
    if (!tensor) {
        throw std::runtime_error("Mars MoE fused dense requires " + name);
    }
    if (tensor->device() != device || tensor->dtype() != dtype || tensor->shape() != shape) {
        throw std::runtime_error(
            "Mars MoE fused dense weight mismatch for " + name
            + ": expected " + shape_to_string(shape));
    }
}

} // namespace

MarsFusedMoeRunner::MarsFusedMoeRunner(size_t num_local_experts,
                                       size_t hidden_size,
                                       size_t intermediate_size_per_partition)
    : num_local_experts_(num_local_experts),
      hidden_size_(hidden_size),
      intermediate_size_per_partition_(intermediate_size_per_partition) {}

CombineInput MarsFusedMoeRunner::run(const DispatchOutput &dispatch_output,
                                     const MoeWeights &weights,
                                     MoeWorkspace &workspace) const {
    const auto &hidden_states = dispatch_output.hidden_states;
    const auto &topk_ids = dispatch_output.topk_output.topk_ids;
    if (!hidden_states || hidden_states->ndim() != 2) {
        throw std::runtime_error("Mars MoE requires a 2D hidden-state tensor");
    }
    if (!topk_ids || topk_ids->ndim() != 2) {
        throw std::runtime_error("Mars MoE requires a 2D top-k id tensor");
    }

    const auto device = hidden_states->device();
    const auto dtype = hidden_states->dtype();
    const size_t num_tokens = hidden_states->shape()[0];
    const size_t top_k = topk_ids->shape()[1];

    check_packed_weight(
        weights.packed_w13, "w13", device, dtype,
        {num_local_experts_, intermediate_size_per_partition_ * 2, hidden_size_});
    check_packed_weight(
        weights.packed_w2, "w2", device, dtype,
        {num_local_experts_, hidden_size_, intermediate_size_per_partition_});

    ensure_tensor(workspace.fused_moe_output,
                  {num_tokens, hidden_size_}, dtype, device);
    workspace.fused_moe_output_tokens_capacity = num_tokens;

    // vLLM Mars fused_experts performs its own routing alignment. These
    // placeholders satisfy the shared MoeFusedDense graph-op interface.
    ensure_tensor(workspace.sorted_token_ids, {1}, infinicore::DataType::kInt32, device);
    ensure_tensor(workspace.expert_ids, {1}, infinicore::DataType::kInt32, device);
    ensure_tensor(workspace.num_tokens_post_padded, {1}, infinicore::DataType::kInt32, device);

    infinicore::op::moe_fused_dense_(
        workspace.fused_moe_output,
        hidden_states,
        weights.packed_w13,
        weights.packed_w2,
        dispatch_output.topk_output.topk_weights,
        topk_ids,
        workspace.sorted_token_ids,
        workspace.expert_ids,
        workspace.num_tokens_post_padded);

    MoeRoutingMetadata routing_metadata;
    routing_metadata.sorted_token_ids = workspace.sorted_token_ids;
    routing_metadata.expert_ids = workspace.expert_ids;
    routing_metadata.num_tokens_post_padded = workspace.num_tokens_post_padded;

    CombineInput combine_input;
    combine_input.format = CombineInputFormat::Standard;
    combine_input.hidden_states = workspace.fused_moe_output;
    combine_input.topk_output = dispatch_output.topk_output;
    combine_input.routing_metadata = routing_metadata;
    return combine_input;
}

} // namespace infinilm::layers::moe
