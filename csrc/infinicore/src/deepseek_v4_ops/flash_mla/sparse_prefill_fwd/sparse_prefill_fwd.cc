#include "infinicore/ops/flash_mla/sparse_prefill_fwd.hpp"

#include "infinicore/dtype.hpp"

#include "../../../utils.hpp"

#include <stdexcept>
#include <string>

namespace infinicore::op {

namespace {

void check_sparse_prefill_common(const Tensor &out,
                                 const Tensor &lse,
                                 const Tensor &max_logits,
                                 const Tensor &q,
                                 const Tensor &k_cache,
                                 const Tensor &indices,
                                 const char *op_name) {
    if (!out || !lse || !max_logits || !q || !k_cache || !indices) {
        throw std::runtime_error(std::string(op_name) + " expects non-empty out/lse/max_logits/q/k_cache/indices tensors.");
    }
    if (q->ndim() != 4) {
        throw std::runtime_error(std::string(op_name) + " expects q shape [batch, seq_q, heads, head_dim].");
    }
    if (out->ndim() != 4 || out->size(0) != q->size(0) || out->size(1) != q->size(1) || out->size(2) != q->size(2)) {
        throw std::runtime_error(std::string(op_name) + " output shape mismatch.");
    }
    if (lse->ndim() != 3 || lse->size(0) != q->size(0) || lse->size(1) != q->size(1) || lse->size(2) != q->size(2)) {
        throw std::runtime_error(std::string(op_name) + " softmax_lse shape mismatch ([batch, seq_q, heads] expected).");
    }
    if (max_logits->ndim() != 3 || max_logits->size(0) != q->size(0) || max_logits->size(1) != q->size(1) || max_logits->size(2) != q->size(2)) {
        throw std::runtime_error(std::string(op_name) + " max_logits shape mismatch ([batch, seq_q, heads] expected).");
    }
    if (out->dtype() != q->dtype()) {
        throw std::runtime_error(std::string(op_name) + " output dtype must match q dtype.");
    }
    if (lse->dtype() != DataType::kFloat32 || max_logits->dtype() != DataType::kFloat32) {
        throw std::runtime_error(std::string(op_name) + " softmax_lse/max_logits dtype must be float32.");
    }
    if (!out->is_contiguous() || !lse->is_contiguous() || !max_logits->is_contiguous()) {
        throw std::runtime_error(std::string(op_name) + " output tensors must be contiguous.");
    }
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, lse, max_logits, q, k_cache, indices);
}

} // namespace

namespace flash_mla {

INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(SparsePrefillFwd);

SparsePrefillFwd::SparsePrefillFwd(
    Tensor out,
    Tensor lse,
    Tensor max_logits,
    const Tensor &q,
    const Tensor &k_cache,
    const Tensor &indices,
    std::optional<Tensor> topk_length,
    std::optional<Tensor> attn_sink,
    int64_t head_dim_v,
    double softmax_scale) {
    check_sparse_prefill_common(out, lse, max_logits, q, k_cache, indices, "sparse_prefill_fwd");
    INFINICORE_GRAPH_OP_DISPATCH(q->device().type(),
                                 out,
                                 lse,
                                 max_logits,
                                 q,
                                 k_cache,
                                 indices,
                                 topk_length,
                                 attn_sink,
                                 head_dim_v,
                                 softmax_scale);
}

void SparsePrefillFwd::execute(
    Tensor out,
    Tensor lse,
    Tensor max_logits,
    const Tensor &q,
    const Tensor &k_cache,
    const Tensor &indices,
    std::optional<Tensor> topk_length,
    std::optional<Tensor> attn_sink,
    int64_t head_dim_v,
    double softmax_scale) {
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(SparsePrefillFwd,
                                      out,
                                      lse,
                                      max_logits,
                                      q,
                                      k_cache,
                                      indices,
                                      topk_length,
                                      attn_sink,
                                      head_dim_v,
                                      softmax_scale);
}

std::tuple<Tensor, Tensor, Tensor> sparse_prefill_fwd(
    const Tensor &q,
    const Tensor &k_cache,
    const Tensor &indices,
    std::optional<Tensor> topk_length,
    std::optional<Tensor> attn_sink,
    int64_t head_dim_v,
    double softmax_scale) {
    if (head_dim_v <= 0) {
        throw std::runtime_error("sparse_prefill_fwd expects positive head_dim_v.");
    }
    if (q->size(2) % 8 != 0) {
        throw std::runtime_error("sparse_prefill_fwd expects head count divisible by 8 (TP head-tiling contract).");
    }
    Tensor out = Tensor::empty({q->size(0), q->size(1), q->size(2), static_cast<size_t>(head_dim_v)},
                               q->dtype(),
                               q->device());
    Tensor lse = Tensor::empty({q->size(0), q->size(1), q->size(2)},
                               DataType::kFloat32,
                               q->device());
    Tensor max_logits = Tensor::empty({q->size(0), q->size(1), q->size(2)},
                                      DataType::kFloat32,
                                      q->device());
    sparse_prefill_fwd_(out,
                        lse,
                        max_logits,
                        q,
                        k_cache,
                        indices,
                        topk_length,
                        attn_sink,
                        head_dim_v,
                        softmax_scale);
    return {out, lse, max_logits};
}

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
    double softmax_scale) {
    SparsePrefillFwd(out,
                     lse,
                     max_logits,
                     q,
                     k_cache,
                     indices,
                     topk_length,
                     attn_sink,
                     head_dim_v,
                     softmax_scale);
}

} // namespace flash_mla

} // namespace infinicore::op
