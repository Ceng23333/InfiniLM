// deepseek_v4_native_fused_experts_impl_int8.cc — NATIVE routed-expert MoE for DSV4 W8A8 on Mars (2026-12-04)
//
// Same math as vLLM-mars 0.30's Python pipeline behind `vllm::hpcc_outplace_fused_experts` (fused_experts_impl,
// int8 W8A8 per-channel weights + per-token dynamic activation quant, HCTLASS grouped GEMM), executed entirely in C++:
//   1. per-token dynamic int8 quant of the input        _C::dynamic_scaled_int8_quant      (registered C++ op)
//   2. expert assignment, block size = HCTLASS kernel_m  _moe_C::moe_align_block_size       (registered C++ op)
//   3. grouped GEMM x2                                   hctlassExInternalHandleWrapper::hctlass_fuse_moe_gemm_basic
//                                                        (exported member function of hctlassExIn.so, dlsym)
//   4. silu_and_mul                                      _C::silu_and_mul                   (registered C++ op)
//   5. weighted sum over top-k                           _moe_C::moe_sum                    (registered C++ op)
// Why: InfiniLM runs the TP ranks as threads of one process; the Python pipeline made every rank take the interpreter
// lock for ~15 Python-level steps per layer (8 ranks x 43 layers per step), which also deadlocked the server (see
// infinicore/utils/rank_sync.hpp). Same signature/semantics as deepseek_v4_vllm_fused_experts_impl_int8_; the `vllm`
// backend stays as the parity oracle.
#include "infinicore/ops/deepseek_v4_vllm_fused_experts_impl_int8.hpp"

#include "infinicore/device.hpp"

#ifdef ENABLE_ATEN
#include "infinicore/adaptor/aten_adaptor.hpp"
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <optional>
#if defined(ENABLE_MARS_API)
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAGuard.h>
#include <dlfcn.h>
#include <torch/python.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinicore::op {

#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)
namespace {

using OptTensor = std::optional<at::Tensor>;

// Registered C++ kernels of this image (torch dispatcher; no Python involved). Called through the BOXED interface:
// every op here is registered with its own by-value / by-reference argument mix (_C::dynamic_scaled_int8_quant takes
// references, _moe_C::moe_align_block_size takes values), and typed<T>() enforces that mix exactly.
struct RegisteredOp {
    c10::OperatorHandle handle;
    explicit RegisteredOp(const char *name)
        : handle(c10::Dispatcher::singleton().findSchemaOrThrow(name, "")) {}
    void operator()(std::initializer_list<c10::IValue> args) const {
        std::vector<c10::IValue> stack(args); // c10::Stack: the dispatcher derives the dispatch key from the arguments
        handle.callBoxed(&stack);
    }
};

// (result!, input, scale!, azp!)
inline const RegisteredOp &quant_op() {
    static const RegisteredOp op("_C::dynamic_scaled_int8_quant");
    return op;
}
// (result!, input)
inline const RegisteredOp &silu_op() {
    static const RegisteredOp op("_C::silu_and_mul");
    return op;
}
// (input, output!, topk_ids?, expert_map?)
inline const RegisteredOp &moe_sum_op() {
    static const RegisteredOp op("_moe_C::moe_sum");
    return op;
}
// (topk_ids, E, block, sorted!, experts!, post_pad!, expert_map?)
inline const RegisteredOp &align_op() {
    static const RegisteredOp op("_moe_C::moe_align_block_size");
    return op;
}

// hctlassEx exports the grouped-GEMM entry point as a member function of a wrapper class that has no exported
// constructor. Python builds one instance (as vLLM-Mars does); the instance and its C++ object are pinned for the
// process lifetime. Signatures verified against the exported symbols (nm -D -C) and hctlassEx/FusedMoeGEMM.py:
//   hctlass_fuse_moe_gemm_basic(A, B, C, scale_a, scale_b, bias, topk_weights, token_ids, expert_ids,
//       num_tokens_post_padded, num_experts, batch_size, N, K, num_valid_tokens, EM, topk, mul_routed_weight,
//       group_size, filter_expert, zp_b, is_scale_a_1d, is_scale_b_1d, is_scale_a_k_major, is_scale_b_k_major,
//       is_scale_ue8m0, is_b_e2m1fp4x2)
//   hctlass_fuse_moe_get_kernel_m_basic(A, B, C, num_experts, batch_size, N, K, num_valid_tokens, topk, group_size,
//       mul_weight, True, True, is_scale_ue8m0, is_b_e2m1fp4x2) -> int
using HctlassGemmFn = void (*)(void *, const at::Tensor &, const at::Tensor &, at::Tensor &, const OptTensor &,
                               const OptTensor &, const OptTensor &, const at::Tensor &, const at::Tensor &,
                               const at::Tensor &, const at::Tensor &, long, int, int, int, int, long, long, bool,
                               std::optional<int>, bool, const OptTensor &, bool, bool, bool, bool, bool, bool);
using HctlassKernelMFn = int (*)(void *, const at::Tensor &, const at::Tensor &, at::Tensor &, long, int, int, int,
                                int, long, std::optional<int>, bool, bool, bool, bool, bool);

struct Hctlass {
    HctlassGemmFn gemm = nullptr;
    HctlassKernelMFn kernel_m = nullptr;
    void *self = nullptr;
    std::mutex call_mutex; // the wrapper object is shared by all rank threads; its internal thread-safety is unknown
};

void *hctlass_symbols(HctlassGemmFn &gemm, HctlassKernelMFn &kernel_m) {
    // Called with the GIL held. Python loads extension modules RTLD_LOCAL, so their symbols are invisible to
    // dlsym(RTLD_DEFAULT); resolve through the already-loaded object instead (RTLD_NOLOAD never re-loads).
    const std::string so_path = py::module_::import("hctlassEx.hctlassExIn").attr("__file__").cast<std::string>();
    void *handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) {
        const char *err = dlerror();
        throw std::runtime_error(std::string("native MoE: hctlassExIn.so is not loaded: ") + (err ? err : "?"));
    }
    gemm = reinterpret_cast<HctlassGemmFn>(dlsym(
        handle,
        "_ZN30hctlassExInternalHandleWrapper27hctlass_fuse_moe_gemm_basicE"
        "RKN2at6TensorES3_RS1_RKSt8optionalIS1_ES8_S8_S3_S3_S3_S3_liiiillbS5_IiEbS8_bbbbbb"));
    kernel_m = reinterpret_cast<HctlassKernelMFn>(dlsym(
        handle,
        "_ZN30hctlassExInternalHandleWrapper35hctlass_fuse_moe_get_kernel_m_basicE"
        "RKN2at6TensorES3_RS1_liiiilSt8optionalIiEbbbbb"));
    return handle; // kept for the process lifetime (never dlclose'd)
}

void init_hctlass(Hctlass &out) {
    py::gil_scoped_acquire gil;
    void *handle = hctlass_symbols(out.gemm, out.kernel_m);
    if (out.gemm == nullptr || out.kernel_m == nullptr) {
        throw std::runtime_error(std::string("native MoE: hctlassEx symbols not found in ") +
                                 (handle ? "the loaded hctlassExIn.so" : "(no handle)"));
    }
    // pybind11 instance layout: the C++ object pointer is the first word after the PyObject header (verified
    // empirically on this image, pybind11 3.1.0: the pointee starts with a vtable pointer and is what
    // set_kernel_key() mutates). Leaked on purpose so the object outlives every rank thread.
    static py::object *keeper = new py::object(
        py::module_::import("hctlassEx").attr("hctlassExInternalHandleWrapper")());
    out.self = *reinterpret_cast<void **>(reinterpret_cast<char *>(keeper->ptr()) + sizeof(PyObject));
    if (out.self == nullptr) {
        throw std::runtime_error("native MoE: could not obtain the hctlassEx wrapper object");
    }
    std::fprintf(stderr, "[NATIVE_MOE] hctlassEx handle acquired (gemm=%p kernel_m=%p self=%p)\n",
                 reinterpret_cast<void *>(out.gemm), reinterpret_cast<void *>(out.kernel_m), out.self);
    std::fflush(stderr);
}

Hctlass &hctlass() {
    static Hctlass h;
    static std::once_flag init_once;
    std::call_once(init_once, [&] { init_hctlass(h); });
    return h;
}

// The kernel's token block size is a shape heuristic; query it once per shape.
int kernel_block_m(Hctlass &hc, const at::Tensor &a_int8, const at::Tensor &b, at::Tensor c,
                   long e, long m, long n, long k, long topk) {
    static std::mutex cache_mutex;
    static std::map<std::array<long, 5>, int> cache;
    const std::array<long, 5> key{e, m, n, k, topk};
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache.find(key);
        if (it != cache.end()) {
            return it->second;
        }
    }
    int block_m = 0;
    {
        std::lock_guard<std::mutex> lock(hc.call_mutex);
        block_m = hc.kernel_m(hc.self, a_int8, b, c, e, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                              static_cast<int>(m * topk), topk, std::nullopt, false, true, true, false, false);
    }
    TORCH_CHECK(block_m > 0, "native MoE: hctlassEx returned a non-positive kernel block size (", block_m, ")");
    std::lock_guard<std::mutex> lock(cache_mutex);
    cache.emplace(key, block_m);
    return block_m;
}

bool native_moe_trace() {
    static const bool on = [] {
        const char *e = std::getenv("INFINILM_NATIVE_MOE_TRACE");
        return e != nullptr && *e != '\0' && e[0] != '0';
    }();
    return on;
}

} // namespace

void deepseek_v4_native_fused_experts_impl_int8_(Tensor output,
                                                 const Tensor &hidden_states,
                                                 const Tensor &w1,
                                                 const Tensor &w2,
                                                 const Tensor &topk_weights,
                                                 const Tensor &topk_ids,
                                                 const Tensor &w1_scale,
                                                 const Tensor &w2_scale,
                                                 int64_t global_num_experts,
                                                 double routed_scaling_factor,
                                                 bool inplace)
{
    if (hidden_states->device().type() != Device::Type::kMars || output->device().type() != Device::Type::kMars) {
        throw std::runtime_error("deepseek_v4_native_fused_experts_impl_int8_ expects Mars tensors in this build.");
    }
    auto hidden_at = infinicore::adaptor::to_aten_tensor(hidden_states);
    // Kernels launch on the current device/stream of the calling thread: pin both to the tensor's.
    c10::DeviceGuard device_guard(hidden_at.device());
    c10::cuda::CUDAStreamGuard guard(infinicore::adaptor::get_cuda_stream());

    auto w1_at = infinicore::adaptor::to_aten_tensor(w1);
    auto w2_at = infinicore::adaptor::to_aten_tensor(w2);
    auto topk_weights_at = infinicore::adaptor::to_aten_tensor(topk_weights);
    auto topk_ids_at = infinicore::adaptor::to_aten_tensor(topk_ids);
    auto w1_scale_at = infinicore::adaptor::to_aten_tensor(w1_scale);
    auto w2_scale_at = infinicore::adaptor::to_aten_tensor(w2_scale);

    // Same contract handling as the vllm backend: int32 ids, float32 weights, 2-D per-channel scales.
    if (topk_ids_at.scalar_type() != at::kInt) {
        topk_ids_at = topk_ids_at.to(at::kInt);
    }
    if (topk_weights_at.scalar_type() != at::kFloat) {
        topk_weights_at = topk_weights_at.to(at::kFloat);
    }
    while (w1_scale_at.dim() > 2) w1_scale_at = w1_scale_at.squeeze(-1);
    while (w2_scale_at.dim() > 2) w2_scale_at = w2_scale_at.squeeze(-1);
    if (routed_scaling_factor != 1.0) {
        topk_weights_at = topk_weights_at * static_cast<float>(routed_scaling_factor);
    }
    topk_weights_at = topk_weights_at.contiguous(); // read flat by token id by both GEMMs

    const int64_t m = hidden_at.size(0);
    const int64_t e = w1_at.size(0);
    const int64_t n = w1_at.size(1); // 2 * intermediate (gate|up)
    const int64_t h = hidden_at.size(1);
    const int64_t topk = topk_ids_at.size(1);
    const int64_t num_valid = m * topk;
    TORCH_CHECK(hidden_at.dim() == 2 && w1_at.dim() == 3 && w2_at.dim() == 3, "native MoE: bad input ranks");
    TORCH_CHECK(w1_at.size(2) == h && w2_at.size(2) == n / 2 && w2_at.size(1) == h && n % 2 == 0,
                "native MoE: shape mismatch hidden=", h, " w1=", w1_at.sizes(), " w2=", w2_at.sizes());
    TORCH_CHECK(topk_weights_at.size(0) == m && topk_weights_at.size(1) == topk, "native MoE: topk shape mismatch");
    TORCH_CHECK(w1_scale_at.dim() == 2 && w1_scale_at.size(0) == e && w1_scale_at.size(1) == n &&
                w2_scale_at.dim() == 2 && w2_scale_at.size(0) == e && w2_scale_at.size(1) == h,
                "native MoE: per-channel scales must be [E, 2I] and [E, H]");
    if (global_num_experts <= 0) {
        global_num_experts = e;
    }
    (void)inplace; // always outplace; the result is copied into the caller's output

    const auto opts_bf16 = hidden_at.options();
    const auto opts_i8 = opts_bf16.dtype(at::kChar);
    const auto opts_i32 = opts_bf16.dtype(at::kInt);
    const auto opts_f32 = opts_bf16.dtype(at::kFloat);
    auto hidden_contig = hidden_at.contiguous();

    Hctlass &hc = hctlass();

    // ---- 1. per-token dynamic int8 quant of the input -------------------------------------------
    at::Tensor qhidden = at::empty({m, h}, opts_i8);
    at::Tensor a1_scale = at::empty({m, 1}, opts_f32);
    quant_op()({qhidden, hidden_contig, a1_scale, c10::IValue()});

    // ---- 2. expert assignment: block size = the GEMM kernel's token block (vLLM-Mars maybe_override_stage_block_size_m)
    at::Tensor cache1 = at::empty({num_valid, n}, opts_bf16);
    const int block_m = kernel_block_m(hc, qhidden, w1_at, cache1, e, m, n, h, topk);
    int64_t max_num_tokens_padded = topk_ids_at.numel() + e * (block_m - 1);
    if (topk_ids_at.numel() < e) {
        max_num_tokens_padded = std::min<int64_t>(topk_ids_at.numel() * block_m, max_num_tokens_padded);
    }
    const int64_t max_num_m_blocks = (max_num_tokens_padded + block_m - 1) / block_m;
    at::Tensor sorted_ids = at::empty({max_num_tokens_padded}, opts_i32);
    at::Tensor expert_ids = at::empty({max_num_m_blocks}, opts_i32);
    at::Tensor num_tokens_post_pad = at::empty({1}, opts_i32);
    align_op()({topk_ids_at, global_num_experts, static_cast<int64_t>(block_m), sorted_ids, expert_ids,
                num_tokens_post_pad, c10::IValue()});
    int64_t em = max_num_tokens_padded;
    if (m < block_m) {
        em = std::min<int64_t>(max_num_tokens_padded, num_valid * block_m);
    }

    // ---- 3. GEMM 1: w13 [E, 2I, H]; routing weights are NOT applied here (apply_router_weight_on_input = false)
    {
        std::lock_guard<std::mutex> lock(hc.call_mutex);
        hc.gemm(hc.self, qhidden, w1_at, cache1, OptTensor(a1_scale), OptTensor(w1_scale_at), std::nullopt,
                topk_weights_at, sorted_ids, expert_ids, num_tokens_post_pad, static_cast<long>(e),
                static_cast<int>(m), static_cast<int>(n), static_cast<int>(h), static_cast<int>(num_valid),
                static_cast<long>(em), static_cast<long>(topk), false, std::nullopt, false, std::nullopt,
                false, false, true, true, false, false);
    }

    // ---- 4. silu(gate) * up -----------------------------------------------------------------------
    at::Tensor cache2 = at::empty({num_valid, n / 2}, opts_bf16);
    silu_op()({cache2, cache1});

    // ---- 5. per-token dynamic int8 quant of the activation -----------------------------------------
    at::Tensor qcache2 = at::empty({num_valid, n / 2}, opts_i8);
    at::Tensor a2_scale = at::empty({num_valid, 1}, opts_f32);
    quant_op()({qcache2, cache2, a2_scale, c10::IValue()});

    // ---- 6. GEMM 2: w2 [E, H, I]; top_k = 1 over the M*topk rows, routing weights ARE applied
    at::Tensor cache3 = at::empty({num_valid, h}, opts_bf16);
    int64_t em2 = max_num_tokens_padded;
    if (num_valid < block_m) {
        em2 = std::min<int64_t>(max_num_tokens_padded, num_valid * block_m);
    }
    {
        std::lock_guard<std::mutex> lock(hc.call_mutex);
        hc.gemm(hc.self, qcache2, w2_at, cache3, OptTensor(a2_scale), OptTensor(w2_scale_at), std::nullopt,
                topk_weights_at, sorted_ids, expert_ids, num_tokens_post_pad, static_cast<long>(e),
                static_cast<int>(num_valid), static_cast<int>(h), static_cast<int>(n / 2),
                static_cast<int>(num_valid), static_cast<long>(em2), 1L, true, std::nullopt, false, std::nullopt,
                false, false, true, true, false, false);
    }

    // ---- 7. weighted sum over top-k ---------------------------------------------------------------
    at::Tensor out = at::empty({m, h}, opts_bf16);
    moe_sum_op()({cache3.view({m, topk, h}), out, c10::IValue(), c10::IValue()});

    auto output_at = infinicore::adaptor::to_aten_tensor(output);
    output_at.copy_(out);

    if (native_moe_trace()) {
        std::fprintf(stderr, "[NATIVE_MOE] m=%lld topk=%lld block_m=%d em=%lld/%lld\n", static_cast<long long>(m),
                     static_cast<long long>(topk), block_m, static_cast<long long>(em), static_cast<long long>(em2));
        std::fflush(stderr);
    }
}
#else
void deepseek_v4_native_fused_experts_impl_int8_(Tensor output, const Tensor &hidden_states, const Tensor &w1,
                                                 const Tensor &w2, const Tensor &topk_weights,
                                                 const Tensor &topk_ids, const Tensor &w1_scale,
                                                 const Tensor &w2_scale, int64_t global_num_experts,
                                                 double routed_scaling_factor, bool inplace) {
    (void)output; (void)hidden_states; (void)w1; (void)w2; (void)topk_weights; (void)topk_ids;
    (void)w1_scale; (void)w2_scale; (void)global_num_experts; (void)routed_scaling_factor; (void)inplace;
    throw std::runtime_error("deepseek_v4_native_fused_experts_impl_int8_ requires an ATen-enabled Mars build (ENABLE_MARS_API).");
}
#endif

} // namespace infinicore::op
