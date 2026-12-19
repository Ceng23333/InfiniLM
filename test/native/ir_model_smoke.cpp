// IR-M1 G1 construction smoke (PLAN-M17 S1-exit / S2.1):
// construct IrModel (from the plan artifact) and the native qwen3 family from the
// SAME config in one process on the CPU device, then diff state_dict_keys().
// Exit: set-equal keys, 0 missing / 0 unexpected.
//
// usage: test_ir_model_smoke <checkpoint_config.json> <plan.json>

#include "../../csrc/global_state/global_state.hpp"
#include "../../csrc/models/ir_model/ir_model.hpp"
#include "../../csrc/models/qwen3/qwen3_for_causal_lm.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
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

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3) {
            std::fprintf(stderr, "usage: %s <config.json> <plan.json>\n", argv[0]);
            return 2;
        }
        const std::string config_path = argv[1];
        const std::string plan_path = argv[2];

        // The smoke plan may be built with --layers <n>; align BOTH legs to the
        // plan's layer count so the configs are identical for the keys diff.
        std::ifstream plan_file(plan_path);
        nlohmann::json plan = nlohmann::json::parse(plan_file);
        const auto plan_layers = plan["native"]["num_layers"].get<int64_t>();

        auto runtime = infinilm::runtime::Runtime::create({Device::Type::kCpu, 0});
        auto settings = std::make_shared<infinilm::global_state::InfinilmConfig>();
        settings->attention_backend = infinilm::backends::AttentionBackend::STATIC_ATTN;
        infinilm::engine::distributed::RankInfo rank{runtime->device()};

        // ---- native qwen3 family, same trimmed config -------------------------
        auto native_config = std::make_shared<ModelConfig>(config_path);
        native_config->get_config_json()["num_hidden_layers"] = plan_layers;
        infinilm::models::qwen3::create_qwen3_model_config(native_config);
        infinilm::models::qwen3::Qwen3ForCausalLM native{
            *runtime, native_config, rank, settings->attention_backend,
            infinilm::layers::moe::EPConfig{}};
        const auto native_keys = sorted(native.state_dict_keys());
        report("native qwen3", native_keys);

        // ---- IrModel from the plan -------------------------------------------
        // Same checkpoint config; the ir_model key routes create_ir_model_config
        // (fail-closed gate) exactly as the factory path would.
        auto ir_config = std::make_shared<ModelConfig>(config_path);
        ir_config->get_config_json()["num_hidden_layers"] = plan_layers;
        ir_config->get_config_json()["ir_model"] = plan_path;
        ir_config->get_config_json()["model_type"] = "ir_model";
        infinilm::models::ir_model::create_ir_model_config(ir_config);
        infinilm::models::ir_model::IrModel ir_model{
            *runtime, ir_config, rank, settings->attention_backend,
            infinilm::layers::moe::EPConfig{}};
        const auto ir_keys = sorted(ir_model.state_dict_keys());
        report("ir_model      ", ir_keys);
        for (const auto &k : native_keys) {
            std::printf("  NATIVE %s\n", k.c_str());
        }
        for (const auto &k : ir_keys) {
            std::printf("  IR     %s\n", k.c_str());
        }

        // ---- G1: set equality -------------------------------------------------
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
            std::printf("G1 FAIL: %zu missing / %zu unexpected\n", missing.size(),
                        unexpected.size());
            return 1;
        }
        std::puts("G1 PASS: state_dict_keys set-equal (0 missing / 0 unexpected)");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "ir_model smoke FAIL: %s\n", error.what());
        return 1;
    }
}
