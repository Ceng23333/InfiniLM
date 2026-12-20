#pragma once

#include <cstddef>
#include <string>

namespace infinilm::layers::moe {

enum class EPBackend {
    Disabled,
    AllGatherReduceScatter,
    LocalAllReduce,
    DeepEP,
};

enum class DeepEPMode {
    Normal,
    LowLatency,
    Auto,
};

struct EPConfig {
    EPBackend backend = EPBackend::Disabled;
    size_t ep_rank = 0;
    size_t ep_size = 1;
    DeepEPMode deepep_mode = DeepEPMode::Auto;
    // When true, every rank holds ALL global experts with the expert FFN
    // intermediate dimension sharded across the TP group (the Qwen3MoeExperts
    // packing convention). make_expert_placement then yields an identity
    // all-local placement while ep_size/ep_rank still drive the combine
    // communication, giving classic TP-sharded MoE with allreduce.
    bool all_experts_local = false;
};

struct ExpertPlacement {
    size_t global_num_experts = 0;
    size_t local_num_experts = 0;
    size_t local_expert_start = 0;
    size_t local_expert_end = 0;

    bool owns(size_t global_expert) const {
        return global_expert >= local_expert_start && global_expert < local_expert_end;
    }

    size_t global_to_local(size_t global_expert) const {
        return global_expert - local_expert_start;
    }
};

const char *ep_backend_name(EPBackend backend);

EPConfig make_ep_config(const std::string &backend, size_t configured_ep_size,
                        size_t tp_size, size_t tp_rank);

ExpertPlacement make_expert_placement(const EPConfig &config,
                                      size_t global_num_experts);

} // namespace infinilm::layers::moe
