#include "infinicore/ops/per_channel_quant_i8.hpp"

#ifdef ENABLE_ATEN
#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/context/context.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <stdexcept>

namespace infinicore::op::per_channel_quant_i8_impl::aten {
namespace {

struct PlannedMeta {
    Tensor x_packed;
    Tensor x_scale;
    Tensor x;
};

void *plan(const Tensor &x, Tensor x_packed, Tensor x_scale) {
    if (x->device().type() != Device::Type::kMars
        || x_packed->device().type() != Device::Type::kMars
        || x_scale->device().type() != Device::Type::kMars) {
        throw std::runtime_error("PerChannelQuantI8 ATen implementation expects Mars tensors.");
    }
    return new PlannedMeta{x_packed, x_scale, x};
}

void run(void *planned_meta) {
    auto *meta = reinterpret_cast<PlannedMeta *>(planned_meta);
    c10::cuda::CUDAStreamGuard guard(infinicore::adaptor::get_cuda_stream());

    auto x_at = infinicore::adaptor::to_aten_tensor(meta->x).to(at::kFloat);
    auto packed_at = infinicore::adaptor::to_aten_tensor(meta->x_packed);
    auto scale_at = infinicore::adaptor::to_aten_tensor(meta->x_scale);

    if (x_at.dim() != 2 || packed_at.dim() != 2 || x_at.sizes() != packed_at.sizes()
        || scale_at.dim() != 2 || scale_at.size(0) != x_at.size(0) || scale_at.size(1) != 1) {
        throw std::runtime_error("PerChannelQuantI8 expects x [rows, columns], packed int8 [rows, columns], and scale fp32 [rows, 1].");
    }

    auto absmax = x_at.abs().amax({1}, true).clamp_min(1.0e-6f);
    auto scales = absmax / 127.0f;
    auto quantized = (x_at / scales).round().clamp(-127.0f, 127.0f).to(at::kChar);
    packed_at.copy_(quantized);
    scale_at.copy_(scales);
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

bool registered = []() {
    PerChannelQuantI8::plan_dispatcher().registerDevice(Device::Type::kMars, &plan, true);
    PerChannelQuantI8::run_dispatcher().registerDevice(Device::Type::kMars, &run, true);
    PerChannelQuantI8::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup, true);
    return true;
}();

} // namespace
} // namespace infinicore::op::per_channel_quant_i8_impl::aten
#endif
