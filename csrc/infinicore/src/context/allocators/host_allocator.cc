#include "host_allocator.hpp"

namespace infinicore {
std::byte *HostAllocator::allocate(size_t size) {
    if (size == 0) {
        return nullptr;
    }
    std::byte *ptr = (std::byte *)std::malloc(size);
    track_alloc(ptr, size);
    return ptr;
}

void HostAllocator::deallocate(std::byte *ptr) {
    if (ptr == nullptr) {
        return;
    }
    track_free(ptr);
    std::free(ptr);
}

} // namespace infinicore
