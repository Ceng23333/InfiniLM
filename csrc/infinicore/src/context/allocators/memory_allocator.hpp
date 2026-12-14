#pragma once

#include "infinicore/memory.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace infinicore {

// E0 (2026-12-05, mem-mechanism campaign): process-global allocator observability.
// Additive only — no behavior change. Counters are updated by the public
// allocate/deallocate of every MemoryAllocator implementation via track_alloc /
// track_free. A ptr->size registry recovers the size at deallocate time (the
// backend Free calls carry no size). The mutex is only hit on alloc/free, never
// in the per-op compute path.
class MemoryAllocator {
public:
    virtual ~MemoryAllocator() = default;

    virtual std::byte *allocate(size_t size) = 0;
    virtual void deallocate(std::byte *ptr) = 0;

    struct MemStats {
        size_t live_bytes = 0;    // bytes currently allocated (all devices)
        size_t peak_bytes = 0;    // high-water mark of live_bytes
        uint64_t alloc_count = 0; // number of allocate() calls served
        uint64_t free_count = 0;  // number of deallocate() calls served
        uint64_t live_count = 0;  // pointers currently live
    };

    static MemStats stats() {
        std::lock_guard<std::mutex> lk(mtx());
        MemStats s;
        s.live_bytes = live_bytes_.load(std::memory_order_relaxed);
        s.peak_bytes = peak_bytes_.load(std::memory_order_relaxed);
        s.alloc_count = alloc_count_.load(std::memory_order_relaxed);
        s.free_count = free_count_.load(std::memory_order_relaxed);
        s.live_count = live_ptrs_.size();
        return s;
    }

protected:
    static std::mutex &mtx() {
        static std::mutex m;
        return m;
    }

    inline static std::atomic<size_t> live_bytes_{0};
    inline static std::atomic<size_t> peak_bytes_{0};
    inline static std::atomic<uint64_t> alloc_count_{0};
    inline static std::atomic<uint64_t> free_count_{0};
    inline static std::unordered_map<void *, size_t> live_ptrs_;

    static void track_alloc(void *ptr, size_t size) {
        if (ptr == nullptr || size == 0) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx());
        live_ptrs_[ptr] = size;
        alloc_count_.fetch_add(1, std::memory_order_relaxed);
        const size_t live = live_bytes_.fetch_add(size, std::memory_order_relaxed) + size;
        size_t cur = peak_bytes_.load(std::memory_order_relaxed);
        while (live > cur && !peak_bytes_.compare_exchange_weak(cur, live, std::memory_order_relaxed)) {
        }
    }

    static void track_free(void *ptr) {
        if (ptr == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx());
        auto it = live_ptrs_.find(ptr);
        if (it != live_ptrs_.end()) {
            live_bytes_.fetch_sub(it->second, std::memory_order_relaxed);
            free_count_.fetch_add(1, std::memory_order_relaxed);
            live_ptrs_.erase(it);
        }
    }
};

} // namespace infinicore
