#include "infinicore/ops/paged_caching.hpp"

#include "../../utils.hpp"
#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/context/context.hpp"

#ifdef ENABLE_ATEN

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infinicore::op::paged_caching_impl::mars_aten {
namespace {

bool trace_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("INFINILM_MARS_PAGED_CACHE_TRACE");
        return value != nullptr && value[0] != '\0' &&
               std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void trace_tensor(
    const char *name,
    const Tensor &tensor,
    const char *separator) {
    std::fprintf(
        stderr,
        "%s=%p shape=[", name,
        static_cast<const void *>(tensor->data()));
    const auto &shape = tensor->shape();
    for (size_t i = 0; i < shape.size(); ++i) {
        std::fprintf(stderr, "%s%zu", i == 0 ? "" : ",", static_cast<size_t>(shape[i]));
    }
    std::fprintf(stderr, "] strides=[");
    const auto &strides = tensor->strides();
    for (size_t i = 0; i < strides.size(); ++i) {
        std::fprintf(stderr, "%s%td", i == 0 ? "" : ",", static_cast<ptrdiff_t>(strides[i]));
    }
    std::fprintf(stderr, "]%s", separator);
}

at::Tensor to_aten_logged(
    const char *name,
    const Tensor &tensor) {
    if (trace_enabled()) {
        std::fprintf(
            stderr,
            "[MARS_PAGED_CACHE_ATEN] converting %s ptr=%p\n",
            name,
            static_cast<const void *>(tensor->data()));
        std::fflush(stderr);
    }
    return adaptor::to_aten_tensor(tensor);
}

bool is_device_pointer(const void *pointer) {
    cudaPointerAttributes attributes;
    const cudaError_t error = cudaPointerGetAttributes(&attributes, pointer);
    return error == cudaSuccess && attributes.type == cudaMemoryTypeDevice;
}

at::Tensor to_contiguous_aten_copy(const char *name, const Tensor &tensor) {
    if (trace_enabled()) {
        std::fprintf(
            stderr,
            "[MARS_PAGED_CACHE_ATEN] copying %s ptr=%p bytes=%zu\n",
            name,
            static_cast<const void *>(tensor->data()),
            static_cast<size_t>(tensor->nbytes()));
        std::fflush(stderr);
    }

    std::vector<int64_t> sizes;
    sizes.reserve(tensor->ndim());
    for (const auto size : tensor->shape()) {
        sizes.push_back(static_cast<int64_t>(size));
    }

    auto output = at::empty(
        sizes,
        at::TensorOptions()
            .dtype(adaptor::to_at_dtype(tensor->dtype()))
            .device(adaptor::to_at_device(tensor->device()))
            .memory_format(at::MemoryFormat::Contiguous));
    const cudaError_t error = cudaMemcpy(
        output.data_ptr(),
        tensor->data(),
        tensor->nbytes(),
        cudaMemcpyDefault);
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string("Mars paged-cache copy failed for ") + name + ": " +
            cudaGetErrorString(error));
    }
    return output;
}

void trace(
    const char *stage,
    const Tensor &k_cache,
    const Tensor &v_cache,
    const Tensor &key,
    const Tensor &value,
    const Tensor &slot_mapping) {
    if (!trace_enabled()) {
        return;
    }

    std::fprintf(
        stderr,
        "[MARS_PAGED_CACHE_ATEN] device=%d stage=%s ",
        k_cache->device().index(),
        stage);
    trace_tensor("k_cache", k_cache, " ");
    trace_tensor("v_cache", v_cache, " ");
    trace_tensor("key", key, " ");
    trace_tensor("value", value, " ");
    trace_tensor("slots", slot_mapping, "\n");

    if (slot_mapping->device().type() == Device::Type::kMars) {
        std::vector<int64_t> slots(slot_mapping->numel());
        infinicore::context::memcpyD2H(
            slots.data(),
            slot_mapping->data(),
            slots.size() * sizeof(int64_t));
        infinicore::context::syncStream();
        std::fprintf(stderr, "[MARS_PAGED_CACHE_ATEN] slot_values=");
        const size_t shown = std::min<size_t>(slots.size(), 16);
        for (size_t i = 0; i < shown; ++i) {
            std::fprintf(stderr, "%s%ld", i == 0 ? "" : ",", static_cast<long>(slots[i]));
        }
        if (slots.size() > shown) {
            std::fprintf(stderr, ",...");
        }
        std::fprintf(stderr, "\n");
    }
    std::fflush(stderr);
}

void run_impl(
    Tensor k_cache,
    Tensor v_cache,
    const Tensor &key,
    const Tensor &value,
    const Tensor &slot_mapping) {
    const auto device = k_cache->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    trace(
        "begin",
        k_cache,
        v_cache,
        key,
        value,
        slot_mapping);

    // Cache slices have already proven safe for from_blob. Do not ask Mars to
    // classify their pointers here; cudaPointerGetAttributes can reject valid
    // device allocations on this runtime stack.
    auto k_cache_aten = to_aten_logged("k_cache", k_cache);
    auto v_cache_aten = to_aten_logged("v_cache", v_cache);

    // InfiniCore may legally fall back to host allocations under TP8 memory
    // pressure. from_blob rejects such pointers, so copy by inferred pointer
    // kind rather than assuming every Mars-tagged tensor is device resident.
    auto key_aten = to_contiguous_aten_copy("key", key);
    auto value_aten = to_contiguous_aten_copy("value", value);
    auto slots = to_contiguous_aten_copy("slot_mapping", slot_mapping)
                     .to(at::kLong);

    const int64_t num_heads = k_cache_aten.size(2);
    const int64_t head_dim = k_cache_aten.size(3);
    auto flat_k_cache = k_cache_aten.view({-1, num_heads, head_dim});
    auto flat_v_cache = v_cache_aten.view({-1, num_heads, head_dim});

    if (key_aten.size(1) != num_heads || key_aten.size(2) != head_dim ||
        value_aten.size(1) != num_heads || value_aten.size(2) != head_dim ||
        key_aten.size(0) != slots.size(0) || value_aten.size(0) != slots.size(0)) {
        throw std::runtime_error("Mars ATen paged caching shape mismatch");
    }

    flat_k_cache.index_copy_(0, slots, key_aten);
    flat_v_cache.index_copy_(0, slots, value_aten);
    at::cuda::getCurrentCUDAStream().synchronize();
    trace(
        "end",
        k_cache,
        v_cache,
        key,
        value,
        slot_mapping);
}

} // namespace

void run_direct(
    Tensor k_cache,
    Tensor v_cache,
    const Tensor &key,
    const Tensor &value,
    const Tensor &slot_mapping) {
    run_impl(k_cache, v_cache, key, value, slot_mapping);
}

} // namespace infinicore::op::paged_caching_impl::mars_aten

#endif
