#pragma once

#include <ATen/ATen.h>

namespace infinicore::op {

struct FlashMlaSparseCaptureOwners {
    at::Tensor q;
    at::Tensor q_flash;
    at::Tensor k_cache;
    at::Tensor indices;
    at::Tensor topk_lengths;
    at::Tensor attn_sink;
    at::Tensor tile_scheduler_metadata;
    at::Tensor num_splits;
    at::Tensor extra_k_cache;
    at::Tensor extra_indices;
    at::Tensor extra_topk_lengths;
    at::Tensor out;
    at::Tensor lse;
};

} // namespace infinicore::op
