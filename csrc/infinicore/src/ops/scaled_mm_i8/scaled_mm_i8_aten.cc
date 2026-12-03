#include "infinicore/ops/scaled_mm_i8.hpp"

#ifdef ENABLE_ATEN
#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/context/context.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <stdexcept>

namespace infinicore::op::scaled_mm_i8_impl::aten {
namespace {

struct PlannedMeta {
    Tensor c;
    Tensor a_p;
    Tensor a_s;
    Tensor b_p;
    Tensor b_s;
    std::optional<Tensor> bias;
};

void *plan(Tensor c,
           const Tensor &a_p,
           const Tensor &a_s,
           const Tensor &b_p,
           const Tensor &b_s,
           std::optional<Tensor> bias) {
    if (c->device().type() != Device::Type::kMars
        || a_p->device().type() != Device::Type::kMars
        || a_s->device().type() != Device::Type::kMars
        || b_p->device().type() != Device::Type::kMars
        || b_s->device().type() != Device::Type::kMars
        || (bias.has_value() && bias.value()->device().type() != Device::Type::kMars)) {
        throw std::runtime_error("I8Gemm ATen implementation expects Mars tensors.");
    }
    return new PlannedMeta{c, a_p, a_s, b_p, b_s, bias};
}

void run(void *planned_meta) {
    auto *meta = reinterpret_cast<PlannedMeta *>(planned_meta);
    c10::cuda::CUDAStreamGuard guard(infinicore::adaptor::get_cuda_stream());

    auto a_p = infinicore::adaptor::to_aten_tensor(meta->a_p);
    auto a_s = infinicore::adaptor::to_aten_tensor(meta->a_s);
    auto b_p = infinicore::adaptor::to_aten_tensor(meta->b_p);
    auto b_s = infinicore::adaptor::to_aten_tensor(meta->b_s);
    auto out = infinicore::adaptor::to_aten_tensor(meta->c);

    if (a_p.dim() != 2 || a_s.numel() != a_p.size(0) || b_p.dim() != 2
        || b_s.numel() != out.size(1) || a_p.size(1) != b_p.size(0)
        || out.dim() != 2 || out.size(0) != a_p.size(0)) {
        throw std::runtime_error("I8Gemm expects activations [M,K], one scale per activation row, weights [K,N] or [N,K], one scale per output channel, and output [M,N].");
    }

    auto a_s_values = a_s.to(at::kFloat).reshape({-1}).unsqueeze(1);
    auto dequant_a = a_p.to(at::kFloat) * a_s_values;

    at::Tensor dequant_b;
    if (b_p.size(0) == a_p.size(1) && b_p.size(1) == out.size(1)) {
        // Caller-provided layout after weight_packed->permute({1,0}): [K,N].
        auto b_s_values = b_s.to(at::kFloat).reshape({-1}).unsqueeze(0);
        dequant_b = b_p.to(at::kFloat) * b_s_values;
    } else if (b_p.size(0) == out.size(1) && b_p.size(1) == a_p.size(1)) {
        // Logical weight layout: [N,K].
        auto b_s_values = b_s.to(at::kFloat).reshape({-1}).unsqueeze(1);
        dequant_b = b_p.to(at::kFloat) * b_s_values;
    } else {
        throw std::runtime_error("I8Gemm weight layout does not match activation/output dimensions.");
    }

    auto result = at::matmul(dequant_a, dequant_b);
    if (meta->bias.has_value()) {
        result += infinicore::adaptor::to_aten_tensor(meta->bias.value()).to(at::kFloat);
    }
    out.copy_(result.to(out.dtype()));
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

bool registered = []() {
    I8Gemm::plan_dispatcher().registerDevice(Device::Type::kMars, &plan, true);
    I8Gemm::run_dispatcher().registerDevice(Device::Type::kMars, &run, true);
    I8Gemm::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup, true);
    return true;
}();

} // namespace
} // namespace infinicore::op::scaled_mm_i8_impl::aten
#endif
