// IR-M1/M2 G1 construction smoke (PLAN-M17 S1-exit / S2.1):
// construct IrModel (from the plan artifact) and the native family (qwen3 dense
// or qwen3_moe MoE) from the SAME config in one process on the CPU device,
// then diff state_dict_keys().
// Exit: set-equal keys, 0 missing / 0 unexpected.
//
// usage: test_ir_model_smoke <checkpoint_config.json> <plan.json> [qwen3|qwen3_moe]

#include "../../csrc/global_state/global_state.hpp"
#include "../../csrc/models/ir_model/ir_model.hpp"
#include "../../csrc/models/qwen3/qwen3_for_causal_lm.hpp"
#include "../../csrc/models/qwen3_moe/qwen3_moe_for_causal_lm.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

using infinilm::config::ModelConfig;
using Device = infinilm::runtime::Device;

std::vector<std::string> sorted(const std::vector<std::string> &keys) {
    std::vector<std::string> copy = keys;
    std::sort(copy.begin(), copy.end());
    return copy;
}

void report(const char *label, const std::vector<std::string> &keys) {
    std::printf("%s: %zu keys\n", label, keys.size());
}

// Native family denominator: construct, take state_dict_keys(), and destroy —
// the two 30B-scale constructions never coexist (750 GB RAM budget).
std::vector<std::string> native_leg(const std::string &family, const std::string &config_path, int64_t plan_layers,
                                    infinilm::runtime::Runtime &runtime,
                                    const infinilm::engine::distributed::RankInfo &rank,
                                    const std::shared_ptr<infinilm::global_state::InfinilmConfig> &settings) {
    auto config = std::make_shared<ModelConfig>(config_path);
    config->get_config_json()["num_hidden_layers"] = plan_layers;
    if (family == "qwen3_moe") {
        infinilm::models::qwen3_moe::create_qwen3_moe_model_config(config);
        infinilm::models::qwen3_moe::Qwen3MoeForCausalLM model{runtime, config, rank, settings->attention_backend,
                                                              infinilm::layers::moe::EPConfig{}};
        const auto keys = sorted(model.state_dict_keys());
        report("native qwen3_moe", keys);
        return keys;
    }
    infinilm::models::qwen3::create_qwen3_model_config(config);
    infinilm::models::qwen3::Qwen3ForCausalLM model{runtime, config, rank, settings->attention_backend,
                                                   infinilm::layers::moe::EPConfig{}};
    const auto keys = sorted(model.state_dict_keys());
    report("native qwen3   ", keys);
    return keys;
}

// IrModel leg: same checkpoint config; the ir_model key routes
// create_ir_model_config (fail-closed gate) exactly as the factory path would.
std::vector<std::string> ir_leg(const std::string &config_path, const std::string &plan_path, int64_t plan_layers,
                                infinilm::runtime::Runtime &runtime,
                                const infinilm::engine::distributed::RankInfo &rank,
                                const std::shared_ptr<infinilm::global_state::InfinilmConfig> &settings) {
    auto config = std::make_shared<ModelConfig>(config_path);
    config->get_config_json()["num_hidden_layers"] = plan_layers;
    config->get_config_json()["ir_model"] = plan_path;
    config->get_config_json()["model_type"] = "ir_model";
    infinilm::models::ir_model::create_ir_model_config(config);
    infinilm::models::ir_model::IrModel model{runtime, config, rank, settings->attention_backend,
                                              infinilm::layers::moe::EPConfig{}};
    const auto keys = sorted(model.state_dict_keys());
    report("ir_model      ", keys);
    return keys;
}

int diff_keys(const std::vector<std::string> &native_keys, const std::vector<std::string> &ir_keys, const char *gate) {
    for (const auto &k : native_keys) {
        std::printf("  NATIVE %s\n", k.c_str());
    }
    for (const auto &k : ir_keys) {
        std::printf("  IR     %s\n", k.c_str());
    }
    std::set<std::string> missing, unexpected;
    std::set_difference(ir_keys.begin(), ir_keys.end(), native_keys.begin(),
                        native_keys.end(), std::inserter(missing, missing.end()));
    std::set_difference(native_keys.begin(), native_keys.end(), ir_keys.begin(),
                        ir_keys.end(), std::inserter(unexpected, unexpected.end()));
    for (const auto &k : missing) {
        std::printf("  MISSING in ir_model: %s\n", k.c_str());
    }
    for (const auto &k : unexpected) {
        std::printf("  UNEXPECTED in ir_model: %s\n", k.c_str());
    }
    if (!missing.empty() || !unexpected.empty()) {
        std::printf("%s FAIL: %zu missing / %zu unexpected\n", gate, missing.size(), unexpected.size());
        return 1;
    }
    std::printf("%s PASS: state_dict_keys set-equal (0 missing / 0 unexpected)\n", gate);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3 && argc != 4) {
            std::fprintf(stderr, "usage: %s <config.json> <plan.json> [qwen3|qwen3_moe]\n", argv[0]);
            return 2;
        }
        const std::string config_path = argv[1];
        const std::string plan_path = argv[2];
        const std::string family = argc == 4 ? argv[3] : "qwen3";
        if (family != "qwen3" && family != "qwen3_moe") {
            std::fprintf(stderr, "unknown native family '%s' (qwen3|qwen3_moe)\n", family.c_str());
            return 2;
        }
        const char *gate = family == "qwen3_moe" ? "G1-MOE" : "G1";

        // The smoke plan may be built with --layers <n>; align BOTH legs to the
        // plan's layer count so the configs are identical for the keys diff.
        std::ifstream plan_file(plan_path);
        nlohmann::json plan = nlohmann::json::parse(plan_file);
        const auto plan_layers = plan["native"]["num_layers"].get<int64_t>();

        auto runtime = infinilm::runtime::Runtime::create({Device::Type::kCpu, 0});
        auto settings = std::make_shared<infinilm::global_state::InfinilmConfig>();
        settings->attention_backend = infinilm::backends::AttentionBackend::STATIC_ATTN;
        infinilm::engine::distributed::RankInfo rank{runtime->device()};

        const auto native_keys = native_leg(family, config_path, plan_layers, *runtime, rank, settings);
        const auto ir_keys = ir_leg(config_path, plan_path, plan_layers, *runtime, rank, settings);
        return diff_keys(native_keys, ir_keys, gate);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "ir_model smoke FAIL: %s\n", error.what());
        return 1;
    }
}
