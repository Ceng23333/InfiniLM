#include "infinicore/ops/flash_mla/sparse_decode_fwd.hpp"

#include "sparse_decode_symbol.hpp"

#include "infinicore/device.hpp"
#include "infinicore/dtype.hpp"
#include "infinicore/utils/rank_sync.hpp"

#ifdef ENABLE_ATEN
#include "infinicore/adaptor/aten_adaptor.hpp"
#include <ATen/ATen.h>
#if defined(ENABLE_HYGON_API)
#include <c10/hip/HIPGuard.h>
#elif defined(ENABLE_NVIDIA_API)
#include <c10/cuda/CUDAGuard.h>
#elif defined(ENABLE_MARS_API)
#include <c10/cuda/CUDAGuard.h>
#include <torch/python.h>
#endif
#endif

#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinicore::op {

#if defined(ENABLE_ATEN) && (defined(ENABLE_HYGON_API) || defined(ENABLE_NVIDIA_API) || defined(ENABLE_MARS_API))
namespace {

void check_device(const Tensor &tensor, const char *op_name) {
#if defined(ENABLE_HYGON_API)
    if (tensor->device().type() != Device::Type::kHygon) {
        throw std::runtime_error(std::string(op_name) + " expects HYGON tensors in this build.");
    }
#elif defined(ENABLE_MARS_API)
    if (tensor->device().type() != Device::Type::kMars) {
        throw std::runtime_error(std::string(op_name) + " expects MARS tensors in this build.");
    }
#else
    if (tensor->device().type() != Device::Type::kNvidia) {
        throw std::runtime_error(std::string(op_name) + " expects NVIDIA tensors in this build.");
    }
#endif
}

void check_optional_device(const std::optional<Tensor> &tensor, const char *op_name) {
    if (tensor.has_value() && tensor.value()) {
        check_device(*tensor, op_name);
    }
}

DataType from_at_scalar_type_for_sparse_decode(at::ScalarType dtype) {
    switch (dtype) {
    case at::kFloat:
        return DataType::kFloat32;
    case at::kHalf:
        return DataType::kFloat16;
    case at::kBFloat16:
        return DataType::kBFloat16;
    case at::kChar:
        return DataType::kInt8;
    case at::kInt:
        return DataType::kInt32;
    case at::kLong:
        return DataType::kInt64;
    case at::kByte:
        return DataType::kUInt8;
#if defined(ENABLE_HYGON_API)
    case at::kFloat8_e4m3fnuz:
        return DataType::kUInt8;
#else
    case at::kFloat8_e4m3fn:
        return DataType::kUInt8;
#endif
    default:
        throw std::runtime_error("sparse_decode_fwd_impl: unsupported FlashMLA return dtype.");
    }
}

Device from_at_device_for_sparse_decode(const at::Device &device) {
    if (device.is_cpu()) {
        return Device(Device::Type::kCpu, 0);
    }
    if (!device.is_cuda()) {
        throw std::runtime_error("sparse_decode_fwd_impl: unsupported FlashMLA return device.");
    }
#if defined(ENABLE_HYGON_API)
    return Device(Device::Type::kHygon, static_cast<int>(device.index()));
#elif defined(ENABLE_MARS_API)
    return Device(Device::Type::kMars, static_cast<int>(device.index()));
#else
    return Device(Device::Type::kNvidia, static_cast<int>(device.index()));
#endif
}

Shape shape_from_at_tensor_for_sparse_decode(const at::Tensor &tensor) {
    Shape shape;
    shape.reserve(static_cast<size_t>(tensor.dim()));
    for (const auto dim : tensor.sizes()) {
        shape.push_back(static_cast<size_t>(dim));
    }
    return shape;
}

/* ranksync diagnostics (2026-12-04): INFINILM_BRIDGE_TRACE=1 adds markers around the GIL hand-off. */
bool bridge_trace() {
    static const bool on = [] {
        const char *e = std::getenv("INFINILM_BRIDGE_TRACE");
        return e != nullptr && *e != '\0' && e[0] != '0';
    }();
    return on;
}

void copy_flashmla_return_tensor_exact(Tensor &dst, at::Tensor src, const char *name) {
    if (!src.defined()) {
        throw std::runtime_error(std::string("sparse_decode_fwd_impl: FlashMLA returned undefined ") + name + ".");
    }
    src = src.contiguous();
    const auto expected_shape = shape_from_at_tensor_for_sparse_decode(src);
    const auto expected_dtype = from_at_scalar_type_for_sparse_decode(src.scalar_type());
    const auto expected_device = from_at_device_for_sparse_decode(src.device());
    if (!dst) {
        dst = Tensor::empty(expected_shape, expected_dtype, expected_device);
    }
    if (dst->shape() != expected_shape) {
        throw std::runtime_error(std::string("sparse_decode_fwd_impl: ") + name + " shape mismatch.");
    }
    if (dst->dtype() != expected_dtype) {
        throw std::runtime_error(std::string("sparse_decode_fwd_impl: ") + name + " dtype mismatch.");
    }
    if (dst->device() != expected_device) {
        throw std::runtime_error(std::string("sparse_decode_fwd_impl: ") + name + " device mismatch.");
    }
    if (!dst->is_contiguous()) {
        throw std::runtime_error(std::string("sparse_decode_fwd_impl: ") + name + " must be contiguous.");
    }
    auto dst_at = infinicore::adaptor::to_aten_tensor(dst);
    dst_at.copy_(src);
}

#if defined(ENABLE_HYGON_API) || defined(ENABLE_MARS_API)

at::Tensor to_aten_tensor_for_flashmla(const Tensor &tensor) {
    if (tensor->dtype() == DataType::kUInt8) {
        std::vector<int64_t> sizes(tensor->shape().begin(), tensor->shape().end());
        std::vector<int64_t> strides(tensor->strides().begin(), tensor->strides().end());
        auto options = at::TensorOptions()
                           .dtype(at::ScalarType::Float8_e4m3fn)
                           .device(infinicore::adaptor::to_at_device(tensor->device()))
                           .requires_grad(false);
        auto *data = const_cast<std::byte *>(tensor->data());
        return at::from_blob(
            data,
            sizes,
            strides,
            [](void *) {},
            options);
    }
    return infinicore::adaptor::to_aten_tensor(tensor);
}

std::optional<at::Tensor> to_optional_aten_for_flashmla(const std::optional<Tensor> &tensor) {
    if (!tensor.has_value() || !tensor.value()) {
        return std::nullopt;
    }
    return to_aten_tensor_for_flashmla(*tensor);
}

#endif

#if defined(ENABLE_MARS_API)

at::Tensor dequantize_flashmla_cache_for_mars(const Tensor &tensor) {
    if (tensor->dtype() != DataType::kUInt8) {
        throw std::runtime_error(
            "MARS FlashMLA bridge expects a UINT8 FlashMLA raw cache.");
    }
    /* scalefix: keep the strided VIEW (no .contiguous()): its stride(0) is the true page_bytes,
     * which is the only way to reach the page-tail scale table. */
    auto raw = infinicore::adaptor::to_aten_tensor(tensor);
    const auto blocks = static_cast<int64_t>(raw.size(0));
    const auto page_size = static_cast<int64_t>(raw.size(1));
    const auto heads = static_cast<int64_t>(raw.size(2));
    const auto bytes_per_state = static_cast<int64_t>(raw.size(3));
    if (bytes_per_state < 583) {
        throw std::runtime_error(
            "MARS FlashMLA bridge requires at least 583 raw bytes per state.");
    }

    /* datafix (2026-12-04, pod-219 NaN hunt): the writer stores each token's 576 value bytes at
     * page_base + offset*576 (writer .cu: value_ptr = page_ptr + offset*kValueBytesPerToken) and keeps the
     * 8-byte scale slots in the page tail. Reading the data through the [.., 584] view shifted every key at
     * page offset >= 1 by 8*offset bytes (only token 0 was correct) -> inf/NaN scores -> NaN hidden states.
     * Read the data through a 576-stride view of the same storage; the page-tail scale read below is unchanged. */
    const int64_t block_stride = raw.stride(0); /* bytes per block = page_bytes */
    if (block_stride < 576 * page_size + 8 * page_size) {
        throw std::runtime_error("MARS FlashMLA bridge: block stride too small for page-tail scale table");
    }
    auto data576 = raw.as_strided({blocks, page_size, heads, 576}, {block_stride, 576, 576, 1}, raw.storage_offset());
    auto flat = data576.reshape({blocks * page_size * heads, 576});
    auto nope_fp8 = flat.slice(1, 0, 448)
                        .view(at::ScalarType::Float8_e4m3fn)
                        .to(at::kFloat)
                        .reshape({flat.size(0), 7, 64});
    /* scalefix: page-tail scale table. The writer (.cu L222) stores the 7 per-64-group exponent
     * bytes at page_base + 576*page_size + offset*8 — NOT inline after each token (the inline
     * [576:583] slice is just the next slot's fp8 bytes). `raw` arrives as a [nb, page, 1, 584]
     * strided VIEW whose block stride is the true page_bytes, so read the table via as_strided
     * on the shared storage (never through the 584-wide reshape, which cannot see the tail). */
    if (heads != 1 || raw.dim() != 4) {
        throw std::runtime_error("MARS FlashMLA bridge: unexpected raw cache geometry for scale table");
    }
    auto scale_table = raw.as_strided({blocks, page_size, 7}, {block_stride, 8, 1}, 576 * page_size);
    auto scale_exponent = scale_table.reshape({blocks * page_size, 7}).to(at::kFloat); /* [N,7] */
    auto scales = at::exp2(scale_exponent - 127.0).unsqueeze(-1); /* [N,7,1] -> per 64-group */
    auto nope_bf16 = (nope_fp8 * scales)
                         .to(at::kBFloat16)
                         .reshape({flat.size(0), 448});

    auto rope_bytes = flat.slice(1, 448, 576);
    auto rope_bf16 = rope_bytes.view(at::kBFloat16);
    /* htcore1600 sparse_decode_fwd: nope = [..., :512], rope = [..., 512:576), v = kv[..., :512].
     * DSV4 v carries the rope dims, so k' = [nope448 | rope64 | rope64]: the score reads
     * nope/rope from the kernel's slots and v = k'[:512] = k. (q' = [nope448 | 0^64 | rope64].) */
    auto key576 = at::cat({nope_bf16, rope_bf16, rope_bf16}, 1);
    return key576.contiguous()
        .view({blocks, page_size, heads, 576});
}

#endif

#if defined(ENABLE_HYGON_API)

at::Tensor to_aten_tensor_for_flashmla(const Tensor &tensor) {
#endif

} // namespace
#endif

#if defined(ENABLE_ATEN) && (defined(ENABLE_HYGON_API) || defined(ENABLE_MARS_API))
namespace flash_mla::sparse_decode_fwd_hygon {

void sparse_decode_fwd_impl(
    Tensor &out,
    Tensor &lse,
    Tensor &new_tile_scheduler_metadata_tensor,
    Tensor &new_num_splits_tensor,
    const Tensor &q,
    const Tensor &k_cache,
    const Tensor &indices,
    std::optional<Tensor> topk_length,
    std::optional<Tensor> attn_sink,
    std::optional<Tensor> tile_scheduler_metadata,
    std::optional<Tensor> num_splits,
    std::optional<Tensor> extra_k_cache,
    std::optional<Tensor> extra_indices_in_kvcache,
    std::optional<Tensor> extra_topk_length,
    int64_t head_dim_v,
    double softmax_scale);

struct PlannedMeta {
    graph::GraphTensor out;
    graph::GraphTensor lse;
    graph::GraphTensor q;
    graph::GraphTensor k_cache;
    graph::GraphTensor indices;
    std::optional<graph::GraphTensor> topk_length;
    std::optional<graph::GraphTensor> attn_sink;
    std::optional<graph::GraphTensor> extra_k_cache;
    std::optional<graph::GraphTensor> extra_indices_in_kvcache;
    std::optional<graph::GraphTensor> extra_topk_length;
    int64_t head_dim_v;
    double softmax_scale;
};

std::optional<graph::GraphTensor> make_optional_graph_tensor(std::optional<Tensor> tensor) {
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
           std::optional<Tensor> extra_indices_in_kvcache,
           std::optional<Tensor> extra_topk_length,
           int64_t head_dim_v,
           double softmax_scale) {
    return new PlannedMeta{
        graph::GraphTensor(out),
        graph::GraphTensor(lse),
        graph::GraphTensor(q),
        graph::GraphTensor(k_cache),
        graph::GraphTensor(indices),
        make_optional_graph_tensor(topk_length),
        make_optional_graph_tensor(attn_sink),
        make_optional_graph_tensor(extra_k_cache),
        make_optional_graph_tensor(extra_indices_in_kvcache),
        make_optional_graph_tensor(extra_topk_length),
        head_dim_v,
        softmax_scale};
}

void run(void *planned_meta) {
    auto *planned = reinterpret_cast<PlannedMeta *>(planned_meta);
    Tensor new_tile_scheduler_metadata;
    Tensor new_num_splits;
    sparse_decode_fwd_impl(planned->out,
                           planned->lse,
                           new_tile_scheduler_metadata,
                           new_num_splits,
                           planned->q,
                           planned->k_cache,
                           planned->indices,
                           planned->topk_length,
                           planned->attn_sink,
                           std::nullopt,
                           std::nullopt,
                           planned->extra_k_cache,
                           planned->extra_indices_in_kvcache,
                           planned->extra_topk_length,
                           planned->head_dim_v,
                           planned->softmax_scale);
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

static bool registered = []() {
    const auto device_type =
#if defined(ENABLE_HYGON_API)
        Device::Type::kHygon;
#elif defined(ENABLE_MARS_API)
        Device::Type::kMars;
#else
        Device::Type::kCpu;
#endif
    ::infinicore::op::flash_mla::SparseDecodeFwd::plan_dispatcher().registerDevice(device_type, &plan);
    ::infinicore::op::flash_mla::SparseDecodeFwd::run_dispatcher().registerDevice(device_type, &run);
    ::infinicore::op::flash_mla::SparseDecodeFwd::cleanup_dispatcher().registerDevice(device_type, &cleanup);
    return true;
}();

void sparse_decode_fwd_impl(
    Tensor &out,
    Tensor &lse,
    Tensor &new_tile_scheduler_metadata_tensor,
    Tensor &new_num_splits_tensor,
    const Tensor &q,
    const Tensor &k_cache,
    const Tensor &indices,
    std::optional<Tensor> topk_length,
    std::optional<Tensor> attn_sink,
    std::optional<Tensor> tile_scheduler_metadata,
    std::optional<Tensor> num_splits,
    std::optional<Tensor> extra_k_cache,
    std::optional<Tensor> extra_indices_in_kvcache,
    std::optional<Tensor> extra_topk_length,
    int64_t head_dim_v,
    double softmax_scale) {
#if defined(ENABLE_ATEN) && (defined(ENABLE_HYGON_API) || defined(ENABLE_NVIDIA_API) || defined(ENABLE_MARS_API))
    constexpr const char *op_name = "sparse_decode_fwd_impl";
    check_device(q, op_name);
    check_device(k_cache, op_name);
    check_device(indices, op_name);
    check_optional_device(tile_scheduler_metadata, op_name);
    check_optional_device(num_splits, op_name);
    check_optional_device(attn_sink, op_name);
    check_optional_device(extra_k_cache, op_name);
    check_optional_device(extra_indices_in_kvcache, op_name);
    check_optional_device(topk_length, op_name);
    check_optional_device(extra_topk_length, op_name);

#if defined(ENABLE_HYGON_API)
    c10::hip::HIPStreamGuard guard(infinicore::adaptor::get_hip_stream());
#elif defined(ENABLE_MARS_API)
    c10::cuda::CUDAStreamGuard guard(infinicore::adaptor::get_cuda_stream());
#endif

#if defined(ENABLE_HYGON_API)
    auto q_flash_at = to_aten_tensor_for_flashmla(q);
    auto indices_flash_at = to_aten_tensor_for_flashmla(indices);
    auto attn_sink_flash_at = to_optional_aten_for_flashmla(attn_sink);
    auto extra_indices_flash_at = to_optional_aten_for_flashmla(extra_indices_in_kvcache);
    auto topk_length_flash_at = to_optional_aten_for_flashmla(topk_length);
    auto extra_topk_length_flash_at = to_optional_aten_for_flashmla(extra_topk_length);

    std::optional<at::Tensor> tile_scheduler_metadata_flash_at = to_optional_aten_for_flashmla(tile_scheduler_metadata);
    std::optional<at::Tensor> num_splits_flash_at = to_optional_aten_for_flashmla(num_splits);
    auto [flash_out_at, flash_lse_at, new_tile_scheduler_metadata, new_num_splits] = flashmla_sparse_decode_fn(op_name)(q_flash_at,
                                                                                                                        k_cache_flash_at,
                                                                                                                        indices_flash_at,
                                                                                                                        topk_length_flash_at,
                                                                                                                        attn_sink_flash_at,
                                                                                                                        tile_scheduler_metadata_flash_at,
                                                                                                                        num_splits_flash_at,
                                                                                                                        extra_k_cache_flash_at,
                                                                                                                        extra_indices_flash_at,
                                                                                                                        extra_topk_length_flash_at,
                                                                                                                        static_cast<int>(head_dim_v),
                                                                                                                        static_cast<float>(softmax_scale));
    copy_flashmla_return_tensor_exact(out, flash_out_at, "out");
    copy_flashmla_return_tensor_exact(lse, flash_lse_at, "softmax_lse");
    (void)new_tile_scheduler_metadata_tensor;
    (void)new_num_splits_tensor;
    (void)new_tile_scheduler_metadata;
    (void)new_num_splits;
    return;
#elif defined(ENABLE_MARS_API)
    auto q_flash_at = to_aten_tensor_for_flashmla(q);
    auto indices_flash_at = to_aten_tensor_for_flashmla(indices);
    auto attn_sink_flash_at = to_optional_aten_for_flashmla(attn_sink);
    auto extra_indices_flash_at = to_optional_aten_for_flashmla(extra_indices_in_kvcache);
    auto topk_length_flash_at = to_optional_aten_for_flashmla(topk_length);
    auto extra_topk_length_flash_at = to_optional_aten_for_flashmla(extra_topk_length);
    std::optional<at::Tensor> tile_scheduler_metadata_flash_at =
        to_optional_aten_for_flashmla(tile_scheduler_metadata);
    std::optional<at::Tensor> num_splits_flash_at =
        to_optional_aten_for_flashmla(num_splits);
    auto k_cache_flash_at = dequantize_flashmla_cache_for_mars(k_cache);
    /* kvfix2: extra KV forwarded. extra_topk_length flat int32; extra_indices int32 contiguous. */
    if (extra_topk_length_flash_at.has_value()) {
        extra_topk_length_flash_at = std::optional<at::Tensor>(extra_topk_length_flash_at->reshape({-1}).to(at::kInt).contiguous());
    }
    if (extra_indices_flash_at.has_value()) {
        extra_indices_flash_at = std::optional<at::Tensor>(extra_indices_flash_at->to(at::kInt).contiguous());
    }
    std::optional<at::Tensor> extra_k_cache_flash_at =
        extra_k_cache.has_value() && extra_k_cache.value()
            ? std::optional<at::Tensor>(
                  dequantize_flashmla_cache_for_mars(extra_k_cache.value()))
            : std::nullopt;

    /* --- DSV4 -> htcore1600 packing (contract probed 2026-12-03 on this SO) ---
     * q [B,1,h in {64,128},576] bf16 contiguous; kv [nb,64,1,576] bf16 contiguous; head_dim_v==512;
     * nope=[..:512], rope=[..512:576), v=kv[..:512]; scale=softmax_scale; NON-SCHEDULED only (the
     * scheduled path validates kv against the runtime page-256 block table and rejects the repaged cache).
     * q' = [nope448 | 0^64 | rope64] (zero block in the nope slot contributes 0); heads zero-padded
     * to 64 (TP8 -> 8 local heads; per-head softmax is independent -> output heads sliced back, bit-exact). */
    constexpr int64_t kRope = 64;         /* qk_rope_head_dim */
    constexpr int64_t kKernelPage = 64;   /* SO: page_block_size must be 64 */
    constexpr int64_t kKernelHeads = 64;  /* SO: num_heads_q in {64, 128} only */
    const int64_t qb = q_flash_at.size(0), sq = q_flash_at.size(1);
    const int64_t heads = q_flash_at.size(2), dq = q_flash_at.size(3);
    if (dq != 512) throw std::runtime_error("MARS FlashMLA bridge: expected DSV4 head_dim 512, got " + std::to_string(dq));
    if (head_dim_v != 512) throw std::runtime_error("MARS FlashMLA bridge: SO supports head_dim_v 512 only, got " + std::to_string(head_dim_v));
    if (heads > kKernelHeads) throw std::runtime_error("MARS FlashMLA bridge: expected <=64 local heads, got " + std::to_string(heads));
    if (sq != 1) throw std::runtime_error("MARS FlashMLA bridge: sparse_decode_fwd is decode-only (q_seq must be 1), got " + std::to_string(sq));
    const int64_t nope = dq - kRope; /* 448 */
    auto q576 = at::cat({q_flash_at.narrow(3, 0, nope),
                         at::zeros({qb, sq, heads, kRope}, q_flash_at.options()),
                         q_flash_at.narrow(3, nope, kRope)}, 3); /* [qb, sq, heads, 576] */
    at::Tensor q_kernel;
    if (heads < kKernelHeads) {
        q_kernel = at::cat({q576, at::zeros({qb, sq, kKernelHeads - heads, 576}, q_flash_at.options())}, 2).contiguous();
    } else {
        q_kernel = q576.contiguous();
    }
    if (k_cache_flash_at.size(1) % kKernelPage != 0) throw std::runtime_error("MARS FlashMLA bridge: runtime page size not a multiple of 64");
    if (k_cache_flash_at.size(3) != 576) throw std::runtime_error("MARS FlashMLA bridge: dequantized cache must be 576-wide");
    auto kv_kernel = k_cache_flash_at.view({k_cache_flash_at.size(0) * k_cache_flash_at.size(1) / kKernelPage,
                                            kKernelPage, k_cache_flash_at.size(2), 576}).contiguous(); /* [nb', 64, 1, 576] */
    /* kvfix2: extra KV forwarded. Compressed c4/c128 cache -> bf16 [nb, page, 1, 576], repaged to 64 so
     * the kernel can gather from it (probed: extra_kv bf16 is accepted and attended; page 64 or 2). */
    std::optional<at::Tensor> extra_kv_kernel = std::nullopt;
    std::optional<at::Tensor> extra_indices_kernel = std::nullopt;
    std::optional<at::Tensor> extra_topk_len_kernel = std::nullopt;
    if (extra_k_cache_flash_at.has_value()) {
        const auto &ex = extra_k_cache_flash_at.value();
        /* Repage by view over the flat token space: needs (nb*page) % 64 == 0, NOT page % 64 == 0
         * (c128 pages are 2 tokens; num_blocks=512 -> fine). Probed: extra page 2 accepted. */
        if ((ex.size(0) * ex.size(1)) % kKernelPage != 0) throw std::runtime_error("MARS FlashMLA bridge: extra cache token count not a multiple of 64");
        extra_kv_kernel = ex.view({ex.size(0) * ex.size(1) / kKernelPage, kKernelPage, ex.size(2), 576}).contiguous();
    }
    std::optional<at::Tensor> sink_kernel = std::nullopt;
    if (attn_sink_flash_at.has_value()) {
        sink_kernel = (heads < kKernelHeads)
            ? at::constant_pad_nd(attn_sink_flash_at.value(), {0, kKernelHeads - heads}, 0).contiguous()
            : attn_sink_flash_at.value().contiguous();
    }
    (void)tile_scheduler_metadata_flash_at; (void)num_splits_flash_at;
    std::fprintf(stderr, "[MARS_FLASHMLA_BRIDGE] pack heads=%lld->%lld kv=[%lld,64,%lld,576] layout=[nope448|0/rope64|rope64]\n",
                 static_cast<long long>(heads), static_cast<long long>(std::max(heads, kKernelHeads)),
                 static_cast<long long>(kv_kernel.size(0)), static_cast<long long>(kv_kernel.size(2)));
    std::fflush(stderr);
    /* ranksync (2026-12-04, pod-219 first-request deadlock): all rank threads rendezvous BEFORE this Python
     * section. With TP collectives between the GIL points, a rank that holds the GIL while waiting on GPU
     * progress can depend on a rank that is itself waiting for the GIL -> permanent deadlock. After the
     * rendezvous every rank has enqueued all earlier collectives, so a wait inside the section is bounded by
     * GPU time. No-op unless INFINILM_RANK_BARRIER=<TP size> is set (see infinicore/utils/rank_sync.hpp). */
    infinicore::rank_sync::before_python_section();
    at::Tensor flash_out_at; /* [qb, sq, 64, 512] */
    at::Tensor flash_lse_at; /* [qb, 64, sq] */
    {
        /* ranksync v2: FIFO turn BEFORE the GIL -> exactly one rank thread competes for the interpreter lock. */
        infinicore::rank_sync::TurnGuard turn(infinicore::rank_sync::python_turn());
        py::gil_scoped_acquire gil;
        std::fprintf(stderr,
                     "[MARS_FLASHMLA_BRIDGE] enter tokens=%lld heads=%lld blocks=%lld page=%lld extra=%d\n",
                     static_cast<long long>(q_flash_at.size(1)),
                     static_cast<long long>(q_flash_at.size(2)),
                     static_cast<long long>(k_cache_flash_at.size(0)),
                     static_cast<long long>(k_cache_flash_at.size(1)),
                     extra_k_cache_flash_at.has_value() ? 1 : 0);
        std::fflush(stderr);
        py::module_ flash_mla = py::module_::import("flash_mla_cuda");
        auto as_object = [](const at::Tensor &tensor) -> py::object {
            return py::cast(tensor);
        };
        auto as_optional_object = [](const std::optional<at::Tensor> &tensor) -> py::object {
            return tensor.has_value() ? py::cast(tensor.value()) : py::object(py::none());
        };
        py::object result;
        try {
            result = flash_mla.attr("sparse_decode_fwd")(
                as_object(q_kernel),
                as_object(kv_kernel),
                as_object(indices_flash_at),
                as_optional_object(topk_length_flash_at),
                as_optional_object(sink_kernel),
                py::none(), /* tile_scheduler_metadata: non-scheduled path (see contract note) */
                py::none(), /* num_splits */
                (extra_kv_kernel.has_value() && extra_indices_flash_at.has_value() && extra_topk_length_flash_at.has_value())
                    ? as_object(extra_kv_kernel.value()) : py::none(), /* kvfix2: compressed KV */
                (extra_kv_kernel.has_value() && extra_indices_flash_at.has_value() && extra_topk_length_flash_at.has_value())
                    ? as_object(extra_indices_flash_at.value()) : py::none(),
                (extra_kv_kernel.has_value() && extra_indices_flash_at.has_value() && extra_topk_length_flash_at.has_value())
                    ? as_optional_object(extra_topk_length_flash_at) : py::none(),
                static_cast<int>(head_dim_v),
                static_cast<float>(softmax_scale),
                py::none(),
                py::none(),
                false); /* bf16 dequantized cache, is_fp8=false */
        } catch (const py::error_already_set &e) {
            std::fprintf(stderr, "[MARS_FLASHMLA_BRIDGE] sparse_decode_fwd rejected (%s)\n", e.what());
            std::fflush(stderr);
            if (std::getenv("INFINICORE_FLASHMLA_DUMP")) {
                try {
                    auto torch_mod = py::module_::import("torch");
                    auto os_mod = py::module_::import("os");
                    os_mod.attr("makedirs")("/workspace/logs/prefill-fork/dump", true);
                    auto save = [&](const at::Tensor &t, const char *name) {
                        torch_mod.attr("save")(t, std::string("/workspace/logs/prefill-fork/dump/") + name + ".pt");
                    };
                    save(q_kernel, "q_kernel");
                    save(kv_kernel, "kv_kernel");
                    save(indices_flash_at, "indices");
                    if (topk_length_flash_at) save(*topk_length_flash_at, "topk_len");
                } catch (...) {
                }
            }
            throw;
        }
        if (!py::isinstance<py::tuple>(result) || py::len(result) < 2) {
            throw std::runtime_error("MARS FlashMLA sparse decode returned an invalid result.");
        }
        py::tuple result_tuple = result.cast<py::tuple>();
        flash_out_at = result_tuple[0].cast<at::Tensor>(); /* [qb, sq, 64, 512] */
        flash_lse_at = result_tuple[1].cast<at::Tensor>(); /* [qb, 64, sq] */
        if (bridge_trace()) {
            std::fprintf(stderr, "[MARS_FLASHMLA_BRIDGE] pyret (python call returned, GIL still held)\n");
            std::fflush(stderr);
        }
    } /* gilscope (ranksync): the GIL is released here -- result handling below is plain ATen work, so this
      * rank never waits on the GPU while holding the interpreter lock. */
    auto out_real = flash_out_at.narrow(2, 0, heads).contiguous(); /* drop padded heads */
    auto lse_real = flash_lse_at.narrow(1, 0, heads).contiguous();
    copy_flashmla_return_tensor_exact(out, out_real, "out");
    try {
        copy_flashmla_return_tensor_exact(lse, lse_real, "softmax_lse");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[MARS_FLASHMLA_BRIDGE] lse not copied (%s)\n", e.what());
        std::fflush(stderr);
    }
    if (bridge_trace()) {
        std::fprintf(stderr, "[MARS_FLASHMLA_BRIDGE] copied (no GIL held)\n");
        std::fflush(stderr);
    }
    std::fprintf(stderr, "[MARS_FLASHMLA_BRIDGE] exit\n");
    std::fflush(stderr);
    return;
#else
    throw std::runtime_error(
        "sparse_decode_fwd_impl only supports HYGON or MARS FlashMLA sparse decode.");
#endif
#endif
    (void)out;
    (void)lse;
    (void)new_tile_scheduler_metadata_tensor;
    (void)new_num_splits_tensor;
    (void)q;
    (void)k_cache;
    (void)indices;
    (void)topk_length;
    (void)attn_sink;
    (void)tile_scheduler_metadata;
    (void)num_splits;
    (void)extra_k_cache;
    (void)extra_indices_in_kvcache;
    (void)extra_topk_length;
    (void)head_dim_v;
    (void)softmax_scale;
    throw std::runtime_error("sparse_decode_fwd_impl requires an ATen-enabled HYGON/NVIDIA build.");
}

} // namespace flash_mla::sparse_decode_fwd_hygon
#endif

} // namespace infinicore::op
