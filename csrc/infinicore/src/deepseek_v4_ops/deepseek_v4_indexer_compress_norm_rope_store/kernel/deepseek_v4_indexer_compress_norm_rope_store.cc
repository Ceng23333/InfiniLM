#include "infinicore/ops/deepseek_v4_indexer_compress_norm_rope_store.hpp"

#include "deepseek_v4_indexer_compress_norm_rope_store_kernel.hpp"

#include "infinicore/context/context.hpp"
#include "infinicore/device.hpp"
#include "infinicore/dtype.hpp"

#include <stdexcept>
#include <string>

namespace infinicore::op {

namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kRopeDim = 64;
constexpr int64_t kValueBytesPerToken = 128;
constexpr int64_t kScaleBytesPerToken = 4;
constexpr int kDsv4BF16 = 0;
constexpr int kDsv4F32 = 2;

int64_t indexer_page_bytes(int page_size) {
    return (kValueBytesPerToken + kScaleBytesPerToken) * static_cast<int64_t>(page_size);
}

void check_accel_tensor(const Tensor &tensor, const char *op_name) {
#if defined(ENABLE_HYGON_API)
    if (tensor->device().type() != Device::Type::kHygon) {
        throw std::runtime_error(std::string(op_name) + " expects HYGON tensors in this build.");
    }
#elif defined(ENABLE_NVIDIA_API)
    if (tensor->device().type() != Device::Type::kNvidia) {
        throw std::runtime_error(std::string(op_name) + " expects NVIDIA tensors in this build.");
    }
#else
    (void)tensor;
    (void)op_name;
#endif
}

int norm_weight_dtype_for_kernel(const Tensor &norm_weight, const char *op_name) {
    if (norm_weight->dtype() == DataType::kBFloat16) {
        return kDsv4BF16;
    }
    if (norm_weight->dtype() == DataType::kFloat32) {
        return kDsv4F32;
    }
    throw std::runtime_error(std::string(op_name) + " supports bf16/fp32 norm_weight only.");
}

void check_indexer_compress_norm_rope_store_shapes(const Tensor &kv,
                                                   const Tensor &norm_weight,
                                                   const Tensor &freqs_cis,
                                                   const Tensor &positions,
                                                   const Tensor &out_loc,
                                                   const Tensor &kvcache,
                                                   int page_size,
                                                   const char *op_name) {
    check_accel_tensor(kv, op_name);
    check_accel_tensor(norm_weight, op_name);
    check_accel_tensor(freqs_cis, op_name);
    check_accel_tensor(positions, op_name);
    check_accel_tensor(out_loc, op_name);
    check_accel_tensor(kvcache, op_name);

    if (kv->ndim() != 2 || kv->size(1) != static_cast<size_t>(kHeadDim)) {
        throw std::runtime_error(std::string(op_name) + " expects kv [tokens, 128].");
    }
    if (kv->dtype() != DataType::kBFloat16) {
        throw std::runtime_error(std::string(op_name) + " supports bf16 kv only.");
    }
    if (kv->stride(1) != 1) {
        throw std::runtime_error(std::string(op_name) + " expects contiguous head dimension in kv.");
    }
    if (norm_weight->ndim() != 1 || norm_weight->size(0) != static_cast<size_t>(kHeadDim) ||
        !norm_weight->is_contiguous()) {
        throw std::runtime_error(std::string(op_name) + " expects contiguous norm_weight [128].");
    }
    norm_weight_dtype_for_kernel(norm_weight, op_name);
    if (freqs_cis->ndim() != 2 || freqs_cis->size(1) != static_cast<size_t>(kRopeDim) ||
        freqs_cis->dtype() != DataType::kFloat32 || !freqs_cis->is_contiguous()) {
        throw std::runtime_error(std::string(op_name) + " expects contiguous freqs_cis [max_pos, 64] float32.");
    }
    if (positions->ndim() != 1 || positions->size(0) != kv->size(0) ||
        (positions->dtype() != DataType::kInt32 && positions->dtype() != DataType::kInt64) || !positions->is_contiguous()) {
        throw std::runtime_error(std::string(op_name) + " expects contiguous positions [tokens] int32/int64.");
    }
    if (out_loc->ndim() != 1 || out_loc->size(0) != kv->size(0) ||
        (out_loc->dtype() != DataType::kInt32 && out_loc->dtype() != DataType::kInt64) || !out_loc->is_contiguous()) {
        throw std::runtime_error(std::string(op_name) + " expects contiguous out_loc [tokens] int32/int64.");
    }
    if (kvcache->ndim() != 2 || kvcache->dtype() != DataType::kUInt8 || !kvcache->is_contiguous()) {
        throw std::runtime_error(std::string(op_name) + " expects contiguous uint8 kvcache [pages, page_bytes].");
    }
    if (page_size <= 0 || (page_size & (page_size - 1)) != 0) {
        throw std::runtime_error(std::string(op_name) + " expects page_size to be a positive power of two.");
    }
    if (kvcache->size(1) != static_cast<size_t>(indexer_page_bytes(page_size))) {
        throw std::runtime_error(std::string(op_name) + " kvcache page_bytes mismatch.");
    }
}

} // namespace

namespace deepseek_v4 {

INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(DeepseekV4IndexerCompressNormRopeStoreKernel);

DeepseekV4IndexerCompressNormRopeStoreKernel::DeepseekV4IndexerCompressNormRopeStoreKernel(
    const Tensor &kv,
    const Tensor &norm_weight,
    float epsilon,
    const Tensor &freqs_cis,
    const Tensor &positions,
    const Tensor &out_loc,
    Tensor kvcache,
    int page_size) {
    INFINICORE_GRAPH_OP_DISPATCH(kv->device().type(),
                                 kv,
                                 norm_weight,
                                 epsilon,
                                 freqs_cis,
                                 positions,
                                 out_loc,
                                 kvcache,
                                 page_size);
    return;
}

void DeepseekV4IndexerCompressNormRopeStoreKernel::execute(const Tensor &kv,
                                                           const Tensor &norm_weight,
                                                           float epsilon,
                                                           const Tensor &freqs_cis,
                                                           const Tensor &positions,
                                                           const Tensor &out_loc,
                                                           Tensor kvcache,
                                                           int page_size) {
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(DeepseekV4IndexerCompressNormRopeStoreKernel,
                                      kv,
                                      norm_weight,
                                      epsilon,
                                      freqs_cis,
                                      positions,
                                      out_loc,
                                      kvcache,
                                      page_size);
    return;
}

namespace deepseek_v4_indexer_compress_norm_rope_store_impl {

struct PlannedMeta {
    graph::GraphTensor kv;
    graph::GraphTensor norm_weight;
    graph::GraphTensor freqs_cis;
    graph::GraphTensor positions;
    graph::GraphTensor out_loc;
    graph::GraphTensor kvcache;
    int norm_weight_dtype;
    bool positions_i64;
    bool out_loc_i64;
    int64_t tokens;
    int64_t kv_stride_batch;
    int page_size;
    int64_t page_bytes;
    float epsilon;
};

void *plan(const Tensor &kv,
           const Tensor &norm_weight,
           float epsilon,
           const Tensor &freqs_cis,
           const Tensor &positions,
           const Tensor &out_loc,
           Tensor kvcache,
           int page_size) {
    check_indexer_compress_norm_rope_store_shapes(kv,
                                                  norm_weight,
                                                  freqs_cis,
                                                  positions,
                                                  out_loc,
                                                  kvcache,
                                                  page_size,
                                                  "deepseek_v4_indexer_compress_norm_rope_store_kernel_");
    return new PlannedMeta{graph::GraphTensor(kv),
                           graph::GraphTensor(norm_weight),
                           graph::GraphTensor(freqs_cis),
                           graph::GraphTensor(positions),
                           graph::GraphTensor(out_loc),
                           graph::GraphTensor(kvcache),
                           norm_weight_dtype_for_kernel(norm_weight, "deepseek_v4_indexer_compress_norm_rope_store_kernel_"),
                           positions->dtype() == DataType::kInt64,
                           out_loc->dtype() == DataType::kInt64,
                           static_cast<int64_t>(kv->size(0)),
                           static_cast<int64_t>(kv->stride(0)),
                           page_size,
                           indexer_page_bytes(page_size),
                           epsilon};
}

void run(void *planned_meta) {
#if defined(ENABLE_HYGON_API) || defined(ENABLE_NVIDIA_API) || defined(ENABLE_MARS_API)
    auto *planned = reinterpret_cast<PlannedMeta *>(planned_meta);
    ::infinicore::op::deepseek_v4_indexer_compress_norm_rope_store::launch_indexer_compress_norm_rope_store(
        planned->kv->data(),
        planned->norm_weight->data(),
        planned->norm_weight_dtype,
        reinterpret_cast<const float *>(planned->freqs_cis->data()),
        planned->positions->data(),
        planned->positions_i64,
        planned->out_loc->data(),
        planned->out_loc_i64,
        reinterpret_cast<uint8_t *>(planned->kvcache->data()),
        planned->tokens,
        planned->kv_stride_batch,
        planned->page_size,
        planned->page_bytes,
        planned->epsilon,
        context::getStream());
    return;
#else
    (void)planned_meta;
    throw std::runtime_error("deepseek_v4_indexer_compress_norm_rope_store_kernel_ requires a HYGON/NVIDIA build.");
#endif
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
    return;
}

} // namespace deepseek_v4_indexer_compress_norm_rope_store_impl

namespace deepseek_v4_indexer_compress_norm_rope_store_register {
INFINICORE_GRAPH_OP_REGISTER_ALLDEVICE(
    DeepseekV4IndexerCompressNormRopeStoreKernel,
    &deepseek_v4_indexer_compress_norm_rope_store_impl::plan,
    &deepseek_v4_indexer_compress_norm_rope_store_impl::run,
    &deepseek_v4_indexer_compress_norm_rope_store_impl::cleanup);
} // namespace deepseek_v4_indexer_compress_norm_rope_store_register

} // namespace deepseek_v4

void deepseek_v4_indexer_compress_norm_rope_store_kernel_(const Tensor &kv,
                                                          const Tensor &norm_weight,
                                                          float epsilon,
                                                          const Tensor &freqs_cis,
                                                          const Tensor &positions,
                                                          const Tensor &out_loc,
                                                          Tensor kvcache,
                                                          int page_size) {
#if defined(ENABLE_HYGON_API) || defined(ENABLE_NVIDIA_API) || defined(ENABLE_MARS_API)
    check_indexer_compress_norm_rope_store_shapes(kv,
                                                  norm_weight,
                                                  freqs_cis,
                                                  positions,
                                                  out_loc,
                                                  kvcache,
                                                  page_size,
                                                  "deepseek_v4_indexer_compress_norm_rope_store_kernel_");
    deepseek_v4::DeepseekV4IndexerCompressNormRopeStoreKernel::execute(kv,
                                                                       norm_weight,
                                                                       epsilon,
                                                                       freqs_cis,
                                                                       positions,
                                                                       out_loc,
                                                                       kvcache,
                                                                       page_size);
    return;
#else
    (void)kv;
    (void)norm_weight;
    (void)epsilon;
    (void)freqs_cis;
    (void)positions;
    (void)out_loc;
    (void)kvcache;
    (void)page_size;
    throw std::runtime_error("deepseek_v4_indexer_compress_norm_rope_store_kernel_ requires a HYGON/NVIDIA build.");
#endif
}

} // namespace infinicore::op
