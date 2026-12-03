#pragma once

#include "../../device.hpp"
#include "../../graph/graph.hpp"
#include "../common/op.hpp"

#include <optional>
#include <tuple>

namespace infinicore::op {

namespace flash_mla {

// Prefill-shaped sparse attention (prefill fork).
// Results: out [b, s_q, h, head_dim_v], lse [b, s_q, h] (float32, natural log),
//          max_logits [b, s_q, h] (float32).
INFINICORE_GRAPH_OP_CLASS(SparsePrefillFwd,
                          Tensor,
                          Tensor,
                          Tensor,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          std::optional<Tensor>,
                          std::optional<Tensor>,
                          int64_t,
                          double);

std::tuple<Tensor, Tensor, Tensor> sparse_prefill_fwd(
    const Tensor &q,
    const Tensor &k_cache,
    const Tensor &indices,
    std::optional<Tensor> topk_length,
    std::optional<Tensor> attn_sink,
    int64_t head_dim_v,
    double softmax_scale);

void sparse_prefill_fwd_(
    Tensor &out,
    Tensor &lse,
    Tensor &max_logits,
    const Tensor &q,
    const Tensor &k_cache,
    const Tensor &indices,
    std::optional<Tensor> topk_length,
    std::optional<Tensor> attn_sink,
    int64_t head_dim_v,
    double softmax_scale);

} // namespace flash_mla

} // namespace infinicore::op
