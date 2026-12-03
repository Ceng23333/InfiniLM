#include "infinicore/ops/flash_mla/sparse_decode_fwd.hpp"

#ifdef ENABLE_ATEN
#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/context/context.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace infinicore::op::flash_mla::sparse_decode_fwd_mars {
namespace {

namespace py = pybind11;

at::Tensor to_fp8_cache_if_needed(const Tensor &tensor) {
    if (tensor->dtype() != DataType::kUInt8) {
        return infinicore::adaptor::to_aten_tensor(tensor);
    }

    std::vector<int64_t> sizes(tensor->shape().begin(), tensor->shape().end());
    std::vector<int64_t> strides(tensor->strides().begin(), tensor->strides().end());
    auto options = at::TensorOptions()
                       .dtype(at::ScalarType::Float8_e4m3fn)
                       .device(infinicore::adaptor::to_at_device(tensor->device()))
                       .requires_grad(false);
    auto *data = const_cast<std::byte *>(tensor->data());
    return at::from_blob(data, sizes, strides, [](void *) {}, options);
}

std::optional<at::Tensor> to_aten_optional(const std::optional<Tensor> &tensor) {
    if (!tensor.has_value() || !tensor.value()) {
        return std::nullopt;
    }
    return infinicore::adaptor::to_aten_tensor(tensor.value());
}

at::Tensor dequantize_dsv4_fp8_cache(const Tensor &tensor) {
    auto cache = infinicore::adaptor::to_aten_tensor(tensor);
    if (cache.dim() == 4) {
        if (cache.size(2) != 1 || cache.size(3) < 584) {
            throw std::runtime_error("DeepSeek-V4 FP8 cache view expects [blocks, page, 1, >=584].");
        }
    } else if (cache.dim() != 2 || cache.size(1) < 584) {
        throw std::runtime_error("DeepSeek-V4 FP8 cache expects [blocks, page_bytes >= 584].");
    }

    constexpr int64_t token_data_size = 576;
    constexpr int64_t fp8_dim = 448;
    constexpr int64_t bf16_dim = 64;
    constexpr int64_t scale_dim = 8;
    constexpr int64_t output_dim = 512;
    constexpr int64_t quant_block = 64;

    int64_t page_size;
    if (cache.dim() == 4) {
        page_size = cache.size(1);
    } else {
        page_size = -1;
        for (int64_t candidate : {2, 64, 256}) {
            const int64_t content = candidate * token_data_size;
            const int64_t page_bytes = ((content + token_data_size - 1) / token_data_size) * token_data_size;
            if (cache.size(1) == page_bytes) {
                page_size = candidate;
                break;
            }
        }
        if (page_size < 0) {
            throw std::runtime_error("Unable to infer DeepSeek-V4 FP8 cache page size.");
        }
    }

    const int64_t token_rows = cache.size(0) * cache.size(1);
    const int64_t blocks = token_rows / page_size;
    if (blocks * page_size != token_rows) {
        throw std::runtime_error("DeepSeek-V4 FP8 cache block/page geometry mismatch.");
    }
    auto cache_rows = cache.reshape({token_rows, cache.size(cache.dim() - 1)});
    auto token_data = cache_rows.slice(1, 0, token_data_size);
    auto scales = cache_rows.slice(1, token_data_size, token_data_size + scale_dim);

    auto nope_fp8 = token_data.slice(1, 0, fp8_dim)
                        .view(at::ScalarType::Float8_e4m3fn)
                        .to(at::kFloat);
    auto rope = token_data.slice(1, fp8_dim, fp8_dim + bf16_dim * 2)
                    .view(at::kBFloat16)
                    .to(at::kFloat);

    auto exponents = scales.slice(1, 0, 7).to(at::kFloat) - 127.0f;
    auto block_scales = at::pow(2.0f, exponents)
                            .repeat_interleave(quant_block, 1);
    auto nope = (nope_fp8 * block_scales).to(at::kBFloat16);

    return at::cat({nope, rope.to(at::kBFloat16)}, 1)
        .contiguous()
        .view({blocks, page_size, 1, output_dim});
}

struct PlannedMeta {
    graph::GraphTensor out;
    graph::GraphTensor lse;
    graph::GraphTensor q;
    graph::GraphTensor k_cache;
    graph::GraphTensor indices;
    std::optional<graph::GraphTensor> topk_length;
    std::optional<graph::GraphTensor> attn_sink;
    std::optional<graph::GraphTensor> extra_k_cache;
    std::optional<graph::GraphTensor> extra_indices;
    std::optional<graph::GraphTensor> extra_topk_length;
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
           const Tensor &q,
           const Tensor &k_cache,
           const Tensor &indices,
           std::optional<Tensor> topk_length,
           std::optional<Tensor> attn_sink,
           std::optional<Tensor> extra_k_cache,
           std::optional<Tensor> extra_indices,
           std::optional<Tensor> extra_topk_length,
           int64_t head_dim_v,
           double softmax_scale) {
    if (q->device().type() != Device::Type::kMars) {
        throw std::runtime_error("FlashMLA sparse decode Mars implementation expects Mars tensors.");
    }
    return new PlannedMeta{
        graph::GraphTensor(out),
        graph::GraphTensor(lse),
        graph::GraphTensor(q),
        graph::GraphTensor(k_cache),
        graph::GraphTensor(indices),
        optional_graph_tensor(topk_length),
        optional_graph_tensor(attn_sink),
        optional_graph_tensor(extra_k_cache),
        optional_graph_tensor(extra_indices),
        optional_graph_tensor(extra_topk_length),
        head_dim_v,
        softmax_scale};
}

void run(void *planned_meta) {
    auto *meta = reinterpret_cast<PlannedMeta *>(planned_meta);
    py::gil_scoped_acquire guard;

    c10::cuda::CUDAStreamGuard stream_guard(infinicore::adaptor::get_cuda_stream());
    auto q_at = infinicore::adaptor::to_aten_tensor(meta->q);
    auto sink_at = to_aten_optional(meta->attn_sink);
    // TP8 leaves eight query heads. Some Mars FlashMLA BF16 kernels only
    // dispatch at wider head-count tiles; duplicated query heads are exact
    // copies, so we discard one member of each duplicate pair on return.
    bool duplicate_query_heads = q_at.size(2) == 8;
    if (duplicate_query_heads) {
        q_at = q_at.repeat_interleave(8, 2);
        if (sink_at.has_value()) {
            sink_at = sink_at.value().repeat_interleave(8, 0);
        }
    }

    auto module = py::module_::import("flash_mla_cuda");

    // bf16-dequant path first (tj-234 design). htcore1600 kernels may reject the
    // bf16 cache for some call configurations ("Only support fp8 kvcache in
    // htcore1600") — on that error retry with the packed fp8 cache view
    // (is_fp8_kvcache=true) so the kernel dequantizes internally.
    auto call_kernel = [&](bool fp8_mode) -> py::tuple {
        at::Tensor kv_arg = fp8_mode ? to_fp8_cache_if_needed(meta->k_cache)
                                     : dequantize_dsv4_fp8_cache(meta->k_cache);
        at::Tensor extra_arg;
        bool have_extra = meta->extra_k_cache.has_value() && meta->extra_k_cache.value();
        if (have_extra) {
            extra_arg = fp8_mode ? to_fp8_cache_if_needed(meta->extra_k_cache.value())
                                 : dequantize_dsv4_fp8_cache(meta->extra_k_cache.value());
        }
        auto result = module.attr("sparse_decode_fwd")(
            q_at,
            kv_arg,
            infinicore::adaptor::to_aten_tensor(meta->indices),
            to_aten_optional(meta->topk_length),
            sink_at,
            std::nullopt,
            std::nullopt,
            have_extra ? std::optional<at::Tensor>(extra_arg) : std::optional<at::Tensor>(),
            to_aten_optional(meta->extra_indices),
            to_aten_optional(meta->extra_topk_length),
            static_cast<int>(meta->head_dim_v),
            static_cast<float>(meta->softmax_scale),
            std::nullopt,
            duplicate_query_heads ? std::optional<at::Tensor>() : std::optional<at::Tensor>(infinicore::adaptor::to_aten_tensor(meta->out)),
            fp8_mode);

        auto rt = py::reinterpret_steal<py::tuple>(result.ptr());
        if (!rt || py::len(rt) < 4) {
            throw std::runtime_error("flash_mla_cuda.sparse_decode_fwd returned fewer than four values.");
        }
        return rt;
    };

    py::tuple result_tuple;
    try {
        result_tuple = call_kernel(false);
    } catch (const py::error_already_set &e) {
        std::string msg = e.what();
        if (msg.find("fp8 kvcache") == std::string::npos) {
            throw;
        }
        std::fprintf(stderr, "[MARS_FLASHMLA_BRIDGE] bf16 cache rejected by kernel; retrying with packed fp8 cache\n");
        result_tuple = call_kernel(true);
    }
    if (py::len(result_tuple) < 4) {
        throw std::runtime_error("flash_mla_cuda.sparse_decode_fwd returned fewer than four values.");
    }

    auto flash_out = py::cast<at::Tensor>(result_tuple[0]);
    auto flash_lse = py::cast<at::Tensor>(result_tuple[1]);
    flash_out = flash_out.contiguous();
    flash_lse = flash_lse.contiguous();
    if (duplicate_query_heads) {
        auto original_heads = at::arange(0, flash_out.size(2), 8,
                                        at::TensorOptions().dtype(at::kLong).device(flash_out.device()));
        flash_out = flash_out.index_select(2, original_heads);
        flash_lse = flash_lse.index_select(1, original_heads);
    }

    auto out_at = infinicore::adaptor::to_aten_tensor(meta->out);
    auto lse_at = infinicore::adaptor::to_aten_tensor(meta->lse);
    out_at.copy_(flash_out);
    lse_at.copy_(flash_lse);
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

bool registered = []() {
    SparseDecodeFwd::plan_dispatcher().registerDevice(Device::Type::kMars, &plan, true);
    SparseDecodeFwd::run_dispatcher().registerDevice(Device::Type::kMars, &run, true);
    SparseDecodeFwd::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup, true);
    return true;
}();

} // namespace
} // namespace infinicore::op::flash_mla::sparse_decode_fwd_mars
#endif
