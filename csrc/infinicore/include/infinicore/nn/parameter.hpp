#pragma once

#include "../tensor.hpp"

namespace infinicore::nn {
class Parameter : public Tensor {
public:
    Parameter();

    Parameter(const Tensor &tensor,
              Size tp_dim = 0,
              Size tp_rank = 0,
              Size tp_size = 1,
              Size num_shards = 0);

    Parameter(const Shape &shape,
              const DataType &dtype,
              const Device &device,
              Size tp_dim = 0,
              Size tp_rank = 0,
              Size tp_size = 1,
              Size num_shards = 0);

    Parameter(const Parameter &other);

    void load_blob(const void *data);

    void load(const Tensor &tensor);

    void load_no_sync(const Tensor &tensor);
    // LOADPERF-v3: async batch-load entry. When async && retain != nullptr,
        // sources that are plain views share parent memory; any materialized
        // contiguous temp is pushed into *retain. The caller must synchronize
        // the stream before releasing the retained tensors.
    void load_no_sync(const Tensor &tensor, bool async,
                      std::vector<Tensor> *retain = nullptr);

protected:
    // Tensor parallel configs
    Size tp_dim_;         // dimension partitioned
    Size tp_rank_;        // rank of this partition among tp group
    Size tp_size_;        // total number of partitions
    Size num_shards_ = 0; // number of logical shards, used when tp_size > num_kv_head
};
} // namespace infinicore::nn
