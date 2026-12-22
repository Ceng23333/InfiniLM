// QY stream-preserving bridge for the MiniCPM5 inference runner.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <infini/ops.h>
#include "native/cuda/qy/ops/moe_align/moe_align_kernel.h"
#include "native/cuda/qy/ops/moe_sum/moe_sum_kernel.h"
#include "native/cuda/qy/ops/moe_topk_sigmoid/moe_topk_sigmoid_kernel.h"
#include "native/cuda/qy/ops/silu_and_mul/silu_and_mul_kernel.h"

namespace {
namespace op = infini::ops;
namespace qy = op::qy;
using DT = infini::rt::DataType;
using T = at::Tensor;

void check(const T &x, at::ScalarType type, int dims) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == type && x.dim() == dims && x.numel() > 0, "Invalid QY input ", x.sizes());
}

op::Tensor view(const T &x) {
    return {x.data_ptr(), x.sizes().vec(), DT::kBFloat16,
            op::Device{op::Device::Type::kQy, x.get_device()}};
}

T norm(const T &x, const T &w, double eps, int64_t stream) {
    check(x, at::kBFloat16, 2);
    check(w, at::kBFloat16, 1);
    TORCH_CHECK(w.device() == x.device() && w.numel() == x.size(1));
    auto y = at::empty_like(x);
    op::Handle h;
    h.set_stream(reinterpret_cast<void *>(stream));
    op::RmsNorm::Call(h, op::RmsNorm::DefaultConfig(op::Device::Type::kQy),
                      view(x), view(w), float(eps), view(y));
    return y;
}

std::tuple<T, T, T, T, T> route(const T &logits, const T &bias, int64_t k,
                                int64_t block, double scale, int64_t stream) {
    check(logits, at::kFloat, 2);
    check(bias, at::kFloat, 1);
    auto m = logits.size(0), e = logits.size(1);
    TORCH_CHECK(bias.device() == logits.device() && e == bias.numel() && k > 0 && k <= std::min<int64_t>(64, e) && block > 0 && block <= 256);
    auto opts = logits.options().dtype(at::kInt);
    auto weights = at::empty({m, k}, logits.options());
    auto ids = at::empty({m, k}, opts);
    const auto cap = m * k + e * (block - 1);
    auto sorted = at::empty({cap}, opts);
    auto experts = at::empty({(cap + block - 1) / block}, opts);
    auto count = at::empty({1}, opts);
    auto tmp = at::empty({2 * (e + 1)}, opts);
    void *s = reinterpret_cast<void *>(stream);
    qy::moe_topk_sigmoid_launch(weights.data_ptr(), ids.data_ptr(), logits.data_ptr(),
                                bias.data_ptr(), m, e, k, true, int(DT::kFloat32), int(DT::kFloat32),
                                int(DT::kInt32), int(DT::kFloat32), s);
    weights.mul_(scale);
    qy::moe_align_launch(sorted.data_ptr(), experts.data_ptr(), count.data_ptr(),
                         ids.data_ptr(), nullptr, m * k, e, block, cap, experts.numel(), true, tmp.data_ptr(), s);
    return {weights, ids, sorted, experts, count};
}

T activate(const T &x, int64_t stream) {
    check(x, at::kBFloat16, 2);
    TORCH_CHECK(x.size(1) % 2 == 0);
    auto y = at::empty({x.size(0), x.size(1) / 2}, x.options());
    qy::silu_and_mul_launch(y.data_ptr(), x.data_ptr(), x.size(0), y.size(1),
                            int(DT::kBFloat16), reinterpret_cast<void *>(stream));
    return y;
}

T combine(const T &x, int64_t stream) {
    check(x, at::kBFloat16, 3);
    auto y = at::empty({x.size(0), x.size(2)}, x.options());
    qy::moe_sum_launch(y.data_ptr(), x.data_ptr(), x.size(0), x.size(1), x.size(2),
                       int(DT::kBFloat16), reinterpret_cast<void *>(stream));
    return y;
}
} // namespace
TORCH_LIBRARY(infinilm_qy, m) {
    m.def("rms", &norm);
    m.def("route", &route);
    m.def("activate", &activate);
    m.def("combine", &combine);
}
