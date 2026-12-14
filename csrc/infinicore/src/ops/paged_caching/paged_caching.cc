#include "infinicore/ops/paged_caching.hpp"
#include "../../utils.hpp"

#include <cstdlib>
#include <cstring>

namespace infinicore::op {

#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)
namespace paged_caching_impl::mars_aten {
void run_direct(
    Tensor k_cache,
    Tensor v_cache,
    const Tensor &key,
    const Tensor &value,
    const Tensor &slot_mapping);
}

bool mars_paged_cache_aten_enabled() {
    static const bool enabled = [] {
        const char *backend = std::getenv("INFINILM_MARS_PAGED_CACHE_BACKEND");
        return backend == nullptr || std::strcmp(backend, "native") != 0;
    }();
    return enabled;
}
#endif
} // namespace infinicore::op

namespace infinicore::op {

INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(PagedCaching);

PagedCaching::PagedCaching(Tensor k_cache, Tensor v_cache, const Tensor &k, const Tensor &v, const Tensor &slot_mapping) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(k_cache, v_cache, k, v, slot_mapping);
    INFINICORE_GRAPH_OP_DISPATCH(k->device().type(), k_cache, v_cache, k, v, slot_mapping);
}

void PagedCaching::execute(Tensor k_cache, Tensor v_cache, const Tensor &k, const Tensor &v, const Tensor &slot_mapping) {
#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)
    if (k_cache->device().type() == Device::Type::kMars &&
        mars_paged_cache_aten_enabled()) {
        paged_caching_impl::mars_aten::run_direct(
            k_cache,
            v_cache,
            k,
            v,
            slot_mapping);
        return;
    }
#endif
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(PagedCaching, k_cache, v_cache, k, v, slot_mapping);
}

void paged_caching_(Tensor k_cache, Tensor v_cache, const Tensor &k, const Tensor &v, const Tensor &slot_mapping) {
    constexpr Size MAX_TOKENS_PER_LAUNCH = 32768;
    const Size num_tokens = k->size(0);

    for (Size start = 0; start < num_tokens; start += MAX_TOKENS_PER_LAUNCH) {
        const Size remaining = num_tokens - start;
        const Size chunk_size = remaining < MAX_TOKENS_PER_LAUNCH ? remaining : MAX_TOKENS_PER_LAUNCH;
        PagedCaching::execute(k_cache, v_cache,
                              k->narrow({{0, start, chunk_size}}),
                              v->narrow({{0, start, chunk_size}}),
                              slot_mapping->narrow({{0, start, chunk_size}}));
    }
}

} // namespace infinicore::op
