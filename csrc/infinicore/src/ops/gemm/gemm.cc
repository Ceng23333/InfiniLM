#include "infinicore/ops/gemm.hpp"

#include "../../utils.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>

namespace infinicore::op {

#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)
namespace gemm_impl::mars_aten {
void run_direct(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta);
}
#endif

namespace {

bool gemm_trace_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("INFINILM_MARS_GEMM_TRACE");
        return value != nullptr && value[0] != '\0' &&
               std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool mars_gemm_aten_enabled() {
    static const bool enabled = [] {
        const char *backend = std::getenv("INFINILM_MARS_GEMM_BACKEND");
        return backend == nullptr || std::strcmp(backend, "infiniops") != 0;
    }();
    return enabled;
}

std::string shape_string(const Shape &shape) {
    std::ostringstream out;
    out << '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << shape[i];
    }
    out << ']';
    return out.str();
}

void trace_gemm(const char *stage,
                const Tensor &c,
                const Tensor &a,
                const Tensor &b,
                float alpha,
                float beta) {
    if (!gemm_trace_enabled()) {
        return;
    }
    std::fprintf(
        stderr,
        "[MARS_GEMM_TRACE] device=%d dtype=%d stage=%s c=%s a=%s b=%s "
        "alpha=%g beta=%g\n",
        c->device().index(),
        static_cast<int>(c->dtype()),
        stage,
        shape_string(c->shape()).c_str(),
        shape_string(a->shape()).c_str(),
        shape_string(b->shape()).c_str(),
        alpha,
        beta);
    std::fflush(stderr);
}

} // namespace
INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(Gemm);

Gemm::Gemm(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(c, a, b);
    INFINICORE_GRAPH_OP_DISPATCH(c->device().type(), c, a, b, alpha, beta);
}

void Gemm::execute(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta) {
    trace_gemm("begin", c, a, b, alpha, beta);
#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)
    if (c->device().type() == Device::Type::kMars &&
        mars_gemm_aten_enabled() &&
        c->ndim() == 2 && a->ndim() == 2 && b->ndim() == 2) {
        gemm_impl::mars_aten::run_direct(c, a, b, alpha, beta);
        trace_gemm("end", c, a, b, alpha, beta);
        return;
    }
#endif
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(Gemm, c, a, b, alpha, beta);
    trace_gemm("end", c, a, b, alpha, beta);
}

Tensor gemm(const Tensor &a, const Tensor &b, float alpha, float beta) {
    Shape shape = a->shape();
    Size size = a->ndim();
    shape[size - 1] = b->size(size - 1);
    auto c = Tensor::empty(shape, a->dtype(), a->device());
    gemm_(c, a, b, alpha, beta);
    return c;
}

void gemm_(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta) {
    Gemm::execute(c, a, b, alpha, beta);
}

} // namespace infinicore::op
