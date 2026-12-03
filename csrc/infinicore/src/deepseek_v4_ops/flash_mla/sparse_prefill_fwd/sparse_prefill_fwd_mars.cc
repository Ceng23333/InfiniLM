#include "infinicore/ops/flash_mla/sparse_prefill_fwd.hpp"

#ifdef ENABLE_ATEN
#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/context/context.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace infinicore::op::flash_mla::sparse_prefill_fwd_mars {
namespace {

namespace py = pybind11;

std::optional<at::Tensor> to_aten_optional(const std::optional<Tensor> &tensor) {
    if (!tensor.has_value() || !tensor.value()) {
        return std::nullopt;
    }
    return infinicore::adaptor::to_aten_tensor(tensor.value());
}

// Same math as the decode bridge's dequantize_dsv4_fp8_cache (self-contained copy
// so the prefill fork does not reach into the decode translation unit):
// packed row layout [.., >=584]: [0:448] fp8 nope (7 groups x 64),
// [448:576] bf16 rope, [576:583] exponent-scale bytes, remainder padding.
at::Tensor dequantize_dsv4_fp8_cache(const Tensor &tensor) {
    auto cache = infinicore::adaptor::to_aten_tensor(tensor);
    if (cache.dim() == 4) {
        if (cache.size(2) != 1 || cache.size(3) < 584) {
            throw std::runtime_error("DeepSeek-V4 FP8 cache view expects [blocks, page, 1, >=584].");
        }
    } else if (cache.dim() != 2 || cache.size(1) < 584) {
        throw std::runtime_error("DeepSeek-V4 FP8 cache expects [blocks, page_bytes >= 584].");
    }

    auto flat = cache.reshape({-1, cache.size(-1)});
    auto nope_fp8 = flat.slice(1, 0, 448).view(at::ScalarType::Float8_e4m3fn).to(at::kFloat).reshape({flat.size(0), 7, 64});
    /* scalefix: page-tail scale table (see writer .cu L222): exponents live at page_base + 576*page + offset*8. */
    const int64_t page_bytes = cache.size(-1);
    int64_t page_size = -1;
    for (int64_t candidate : {2, 64, 256}) {
        const int64_t content = candidate * 576;
        const int64_t pb = ((content + 575) / 576) * 576;
        if (pb == page_bytes) { page_size = candidate; break; }
    }
    if (page_size < 0 || page_bytes < 576 * page_size + 8 * page_size) {
        throw std::runtime_error("DeepSeek-V4 FP8 cache: cannot locate page-tail scale table");
    }
    const int64_t nblocks = flat.size(0) / page_size;
    auto page_u8 = cache.reshape({nblocks * page_size, page_bytes});
    auto scale_table = page_u8.as_strided({nblocks, page_size, 7}, {page_size * page_bytes, 8, 1}, 576 * page_size);
    auto scale_exponent = scale_table.reshape({flat.size(0), 7}).to(at::kFloat);
    auto scales = at::exp2(scale_exponent - 127.0).unsqueeze(-1);
    auto nope_bf16 = (nope_fp8 * scales).to(at::kBFloat16).reshape({flat.size(0), 448});
    auto rope_bf16 = flat.slice(1, 448, 576).view(at::kBFloat16);
    auto key512 = at::cat({nope_bf16, rope_bf16}, 1);
    auto padding = at::zeros({flat.size(0), 64}, key512.options());
    auto key576 = at::cat({key512, padding}, 1);

    std::vector<int64_t> lead(cache.dim() - 1);
    for (int64_t i = 0; i < static_cast<int64_t>(cache.dim() - 1); ++i) {
        lead[i] = cache.size(i);
    }
    lead.push_back(576);
    return key576.reshape(lead);
}

struct PlannedMeta {
    graph::GraphTensor out;
    graph::GraphTensor lse;
    graph::GraphTensor max_logits;
    graph::GraphTensor q;
    graph::GraphTensor k_cache;
    graph::GraphTensor indices;
    std::optional<graph::GraphTensor> topk_length;
    std::optional<graph::GraphTensor> attn_sink;
    int64_t head_dim_v;
    double softmax_scale;
};

std::optional<graph::GraphTensor> optional_graph_tensor(const std::optional<Tensor> &tensor) {
    if (!tensor.has_value() || !tensor.value()) {
        return std::nullopt;
    }
    return graph::GraphTensor(tensor.value());
}

void *plan(Tensor out,
           Tensor lse,
           Tensor max_logits,
           const Tensor &q,
           const Tensor &k_cache,
           const Tensor &indices,
           std::optional<Tensor> topk_length,
           std::optional<Tensor> attn_sink,
           int64_t head_dim_v,
           double softmax_scale) {
    if (q->device().type() != Device::Type::kMars) {
        throw std::runtime_error("FlashMLA sparse prefill Mars implementation expects Mars tensors.");
    }
    return new PlannedMeta{
        graph::GraphTensor(out),
        graph::GraphTensor(lse),
        graph::GraphTensor(max_logits),
        graph::GraphTensor(q),
        graph::GraphTensor(k_cache),
        graph::GraphTensor(indices),
        optional_graph_tensor(topk_length),
        optional_graph_tensor(attn_sink),
        head_dim_v,
        softmax_scale};
}

void run(void *planned_meta) {
    auto *meta = reinterpret_cast<PlannedMeta *>(planned_meta);
    py::gil_scoped_acquire guard;

    c10::cuda::CUDAStreamGuard stream_guard(infinicore::adaptor::get_cuda_stream());
    auto q_at = infinicore::adaptor::to_aten_tensor(meta->q);
    auto sink_at = to_aten_optional(meta->attn_sink);

    // TP head-tiling contract: duplicate 8 query heads to 64 (exact copies),
    // discard one member of each duplicate group on return (mirrors decode).
    bool duplicate_query_heads = q_at.size(2) == 8;
    if (duplicate_query_heads) {
        q_at = q_at.repeat_interleave(8, 2);
        if (sink_at.has_value()) {
            sink_at = sink_at.value().repeat_interleave(8, 0);
        }
    }

    const int64_t b = q_at.size(0);
    const int64_t s_q = q_at.size(1);
    const int64_t n = b * s_q;

    // Prefill kernel contract (0.30 wrapper): q [s_q, h_q, d_qk] bf16,
    // kv [s_kv, h_kv, d_qk] bf16, indices [s_q, h_kv, topk] int32,
    // topk_length [s_q] int32, indices_all_valid_per_q [s_q, 1] bool.
    auto q_flat = q_at.reshape({n, q_at.size(2), q_at.size(3)});
    auto kv = dequantize_dsv4_fp8_cache(meta->k_cache);
    auto kv_flat = kv.reshape({-1, kv.size(-2), kv.size(-1)});
    const int64_t kv_rows = kv_flat.size(0);

    auto idx_at = infinicore::adaptor::to_aten_tensor(meta->indices);
    auto idx_flat = idx_at.reshape({n, idx_at.size(-2), idx_at.size(-1)}).to(at::kInt);

    std::optional<at::Tensor> topk_len_flat = std::nullopt;
    auto topk_len_src = to_aten_optional(meta->topk_length);
    if (topk_len_src.has_value()) {
        topk_len_flat = topk_len_src.value().reshape({n}).to(at::kInt);
    }

    auto invalid = (idx_flat == -1) | (idx_flat >= kv_rows);
    auto all_valid = invalid.amax(-1, true).logical_not();

    auto module = py::module_::import("flash_mla_cuda");
    auto result = module.attr("sparse_prefill_fwd")(
        q_flat,
        kv_flat,
        idx_flat,
        static_cast<double>(meta->softmax_scale),
        static_cast<int>(meta->head_dim_v),
        sink_at,
        topk_len_flat,
        all_valid,
        std::nullopt);

    auto result_tuple = py::reinterpret_steal<py::tuple>(result.ptr());
    if (!result_tuple || py::len(result_tuple) < 3) {
        throw std::runtime_error("flash_mla_cuda.sparse_prefill_fwd returned fewer than three values.");
    }

    auto flash_out = py::cast<at::Tensor>(result_tuple[0]).contiguous();
    auto flash_max_logits = py::cast<at::Tensor>(result_tuple[1]).contiguous();
    auto flash_lse = py::cast<at::Tensor>(result_tuple[2]).contiguous();

    if (duplicate_query_heads) {
        auto original_heads = at::arange(0, flash_out.size(1), 8,
                                         at::TensorOptions().dtype(at::kLong).device(flash_out.device()));
        flash_out = flash_out.index_select(1, original_heads);
        flash_max_logits = flash_max_logits.index_select(1, original_heads);
        flash_lse = flash_lse.index_select(1, original_heads);
    }

    // Kernel layout [s_q, h_q, ...] -> infinicore layout [b, s_q, h_q, ...].
    flash_out = flash_out.reshape({b, s_q, flash_out.size(1), flash_out.size(2)});
    flash_max_logits = flash_max_logits.reshape({b, s_q, flash_max_logits.size(1)});
    flash_lse = flash_lse.reshape({b, s_q, flash_lse.size(1)});

    auto out_at = infinicore::adaptor::to_aten_tensor(meta->out);
    auto lse_at = infinicore::adaptor::to_aten_tensor(meta->lse);
    auto max_logits_at = infinicore::adaptor::to_aten_tensor(meta->max_logits);
    out_at.copy_(flash_out);
    lse_at.copy_(flash_lse);
    max_logits_at.copy_(flash_max_logits);
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

bool registered = []() {
    SparsePrefillFwd::plan_dispatcher().registerDevice(Device::Type::kMars, &plan, true);
    SparsePrefillFwd::run_dispatcher().registerDevice(Device::Type::kMars, &run, true);
    SparsePrefillFwd::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup, true);
    return true;
}();

} // namespace
} // namespace infinicore::op::flash_mla::sparse_prefill_fwd_mars
#endif
