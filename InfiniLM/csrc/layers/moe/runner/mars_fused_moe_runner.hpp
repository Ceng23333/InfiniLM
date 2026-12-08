#pragma once

#include "base_runner.hpp"

namespace infinilm::layers::moe {

class MarsFusedMoeRunner final : public MoeRunnerCore {
public:
    MarsFusedMoeRunner(size_t num_local_experts,
                       size_t hidden_size,
                       size_t intermediate_size_per_partition);

    CombineInput run(const DispatchOutput &dispatch_output,
                     const MoeWeights &weights,
                     MoeWorkspace &workspace) const override;

private:
    size_t num_local_experts_ = 0;
    size_t hidden_size_ = 0;
    size_t intermediate_size_per_partition_ = 0;
};

} // namespace infinilm::layers::moe
