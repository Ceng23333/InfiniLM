#include "ir_model.hpp"

#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/mlp/mlp.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "../../utils.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include "../qwen3_moe/qwen3_moe_sparse_moe_block.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include "nlohmann/json.hpp"
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::ir_model {
namespace {

// ---------------------------------------------------------------------------
// Plan IR access: the parsed plan is stashed in the ModelConfig JSON under
// "ir_model_plan" by create_ir_model_config, so per-layer instances read their
// block by layer_idx without any process-global state.
// ---------------------------------------------------------------------------

const nlohmann::json &plan_block(const std::shared_ptr<config::ModelConfig> &model_config) {
    const auto &json = model_config->get_config_json();
    const auto it = json.find("ir_model_plan");
    if (it == json.end() || !it->is_object()) {
        throw std::runtime_error("infinilm::models::ir_model: config is missing the embedded ir_model_plan block");
    }
    return *it;
}

nlohmann::json layer_plan(const std::shared_ptr<config::ModelConfig> &model_config, size_t layer_idx) {
    const auto &plan = plan_block(model_config);
    const auto layers_it = plan.find("layers");
    if (layers_it == plan.end() || !layers_it->is_object()) {
        throw std::runtime_error("infinilm::models::ir_model: plan is missing the per-layer 'layers' map");
    }
    const auto layer_it = layers_it->find(std::to_string(layer_idx));
    if (layer_it == layers_it->end() || !layer_it->is_object()) {
        throw std::runtime_error("infinilm::models::ir_model: plan has no block for layer " + std::to_string(layer_idx));
    }
    return *layer_it;
}

// ---------------------------------------------------------------------------
// Local sha256 (no helper exists in the repo): compact public-domain-style
// implementation over the raw file bytes; 32-byte digest rendered as lowercase
// hex. Used to pin the plan artifact into the model config.
// ---------------------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

std::string sha256_hex(const std::vector<uint8_t> &data) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::vector<uint8_t> msg = data;
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8;
    msg.push_back(0x80);
    while (msg.size() % 64 != 56) {
        msg.push_back(0x00);
    }
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFF));
    }
    std::vector<uint8_t> block(64);
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int t = 0; t < 16; ++t) {
            w[t] = (static_cast<uint32_t>(msg[off + 4 * t]) << 24) |
                   (static_cast<uint32_t>(msg[off + 4 * t + 1]) << 16) |
                   (static_cast<uint32_t>(msg[off + 4 * t + 2]) << 8) |
                   static_cast<uint32_t>(msg[off + 4 * t + 3]);
        }
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = sha_rotr(w[t - 15], 7) ^ sha_rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = sha_rotr(w[t - 2], 17) ^ sha_rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int t = 0; t < 64; ++t) {
            const uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = hh + S1 + ch + kSha256K[t] + w[t];
            const uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char hex[65];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(hex + 8 * i, 9, "%08x", h[i]);
    }
    return std::string(hex, 64);
}

// ---------------------------------------------------------------------------
// Environment knobs (MILESTONE-M17 §3b). All names are INFINILM_IR_MODEL_*.
// ---------------------------------------------------------------------------

std::string env_or(const char *name, const char *default_value) {
    const char *v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string(default_value);
}

bool log_enabled() {
    // Default "1"; empty disables. (STRICT never disables the gate — see below.)
    const std::string v = env_or("INFINILM_IR_MODEL_LOG", "1");
    return v != "";
}

std::string plan_path_for(const std::shared_ptr<config::ModelConfig> &model_config) {
    // INFINILM_IR_MODEL_PLAN overrides the config key (A/B and staged rollouts).
    const std::string override_path = env_or("INFINILM_IR_MODEL_PLAN", "");
    if (!override_path.empty()) {
        return override_path;
    }
    const auto &json = model_config->get_config_json();
    const auto it = json.find("ir_model");
    if (it != json.end() && it->is_string() && !it->get<std::string>().empty()) {
        return it->get<std::string>();
    }
    return {};
}

[[noreturn]] void plan_decline(const std::string &why, const nlohmann::json &plan) {
    std::string message = "infinilm::models::ir_model: PlanDecline — " + why;
    for (const char *key : {"unsupported", "missing_config"}) {
        const auto it = plan.find(key);
        if (it != plan.end() && it->is_array() && !it->empty()) {
            message += " [" + std::string(key) + ": " + it->dump() + "]";
        }
    }
    throw std::invalid_argument(message);
}

// The PlanDecline contract: validate the whole plan BEFORE any allocation or
// device init. STRICT is on unless unset/"" — and even any other value is
// treated as strict: the flag exists but never disables the gate.
void validate_plan_or_decline(const nlohmann::json &plan, const std::string &path, const std::string &sha) {
    (void)env_or("INFINILM_IR_MODEL_STRICT", "1"); // recorded knob; gate below is unconditional.
    const std::string why_prefix = "plan '" + path + "' (sha256 " + sha + ")";

    const auto model_type_it = plan.find("model_type");
    if (model_type_it == plan.end() || !model_type_it->is_string() || model_type_it->get<std::string>() != "ir_model") {
        plan_decline(why_prefix + ": model_type is not \"ir_model\"", plan);
    }
    const auto supported_it = plan.find("supported");
    if (supported_it == plan.end() || !supported_it->is_boolean() || !supported_it->get<bool>()) {
        plan_decline(why_prefix + ": supported != true", plan);
    }
    for (const char *key : {"unsupported", "missing_config"}) {
        const auto it = plan.find(key);
        if (it != plan.end() && it->is_array() && !it->empty()) {
            plan_decline(why_prefix + ": non-empty " + key, plan);
        }
    }
    const auto sha_it = plan.find("plan_sha256");
    if (sha_it != plan.end() && sha_it->is_string() && sha_it->get<std::string>() != sha) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — " + why_prefix +
                                    ": plan_sha256 mismatch (artifact pins " + sha_it->get<std::string>() + ")");
    }
    const auto num_layers_it = plan.find("num_layers");
    if (num_layers_it == plan.end() || !num_layers_it->is_number_integer() || num_layers_it->get<int64_t>() <= 0) {
        plan_decline(why_prefix + ": num_layers missing or invalid", plan);
    }
    const size_t num_layers = static_cast<size_t>(num_layers_it->get<int64_t>());

    const std::set<std::string> attention_vocab{"gqa"};
    const std::set<std::string> ffn_vocab{"dense", "moe_softmax"};
    auto validate_kind = [&](const char *block, const std::set<std::string> &vocab, const nlohmann::json &kinds) {
        if (!kinds.is_array() || kinds.empty()) {
            plan_decline(why_prefix + ": layer_kinds." + block + " missing or empty", plan);
        }
        for (const auto &kind : kinds) {
            if (!kind.is_string() || vocab.count(kind.get<std::string>()) == 0) {
                plan_decline(why_prefix + ": " + block + " kind '" + kind.dump() + "' outside the vocabulary", plan);
            }
        }
    };
    const auto layer_kinds_it = plan.find("layer_kinds");
    if (layer_kinds_it == plan.end() || !layer_kinds_it->is_object()) {
        plan_decline(why_prefix + ": layer_kinds missing", plan);
    }
    validate_kind("attention", attention_vocab, layer_kinds_it->value("attention", nlohmann::json::array()));
    validate_kind("ffn", ffn_vocab, layer_kinds_it->value("ffn", nlohmann::json::array()));

    const auto layers_it = plan.find("layers");
    if (layers_it == plan.end() || !layers_it->is_object()) {
        plan_decline(why_prefix + ": per-layer 'layers' map missing", plan);
    }
    bool has_moe = false;
    for (size_t i = 0; i < num_layers; ++i) {
        const auto layer_it = layers_it->find(std::to_string(i));
        if (layer_it == layers_it->end() || !layer_it->is_object()) {
            plan_decline(why_prefix + ": per-layer block for layer " + std::to_string(i) + " missing", plan);
        }
        const auto attn_it = layer_it->find("attention");
        if (attn_it == layer_it->end() || !attn_it->is_object() ||
            !attn_it->contains("kind") || !(*attn_it)["kind"].is_string() ||
            attention_vocab.count((*attn_it)["kind"].get<std::string>()) == 0) {
            plan_decline(why_prefix + ": layer " + std::to_string(i) + " attention kind outside {gqa}", plan);
        }
        const auto ffn_it = layer_it->find("ffn");
        if (ffn_it == layer_it->end() || !ffn_it->is_object() ||
            !ffn_it->contains("kind") || !(*ffn_it)["kind"].is_string() ||
            ffn_vocab.count((*ffn_it)["kind"].get<std::string>()) == 0) {
            plan_decline(why_prefix + ": layer " + std::to_string(i) + " ffn kind outside {dense, moe_softmax}", plan);
        }
        if ((*ffn_it)["kind"].get<std::string>() == "moe_softmax") {
            has_moe = true;
        }
    }

    // Every layer must be expressible by the templates this build instantiates:
    // dense layers require the fused GateUp layout (layers::mlp::MLP is fused-only).
    for (size_t i = 0; i < num_layers; ++i) {
        const nlohmann::json layer = layers_it->at(std::to_string(i));
        const auto &ffn = layer.at("ffn");
        if (ffn.value("kind", std::string()) == "dense" && !(ffn.contains("fused_gate_up") && ffn["fused_gate_up"].get<bool>())) {
            plan_decline(why_prefix + ": layer " + std::to_string(i) + " dense ffn without fused_gate_up is not supported by layers::mlp::MLP", plan);
        }
        if (ffn.value("down_proj", std::string("row")) != "row") {
            plan_decline(why_prefix + ": layer " + std::to_string(i) + " ffn down_proj must be 'row'", plan);
        }
    }

    // MoE layers need the qwen3_moe geometry in the merged config.
    if (has_moe) {
        // Checked AFTER the config merge in create_ir_model_config (keys may
        // come from the plan's embedded config block).
    }
}

void require_moe_config_keys(const std::shared_ptr<config::ModelConfig> &model_config) {
    for (const char *key : {"num_experts", "num_experts_per_tok", "moe_intermediate_size"}) {
        if (!model_config->get_config_json().contains(key) || model_config->get<int64_t>(key) <= 0) {
            throw std::invalid_argument(std::string("infinilm::models::ir_model: PlanDecline — moe_softmax layers require a positive '") + key +
                                        "' in the merged config");
        }
    }
}

// Merge the plan's embedded `config` block (the full HF config) into the model
// config so downstream validators (validate_dense_construction_metadata, the
// RoPE factory, ...) see the complete metadata. `model_type` is preserved as
// "ir_model" — the registry dispatches on it after this creator returns — and
// the original type is kept for provenance/loader remaps (M17 §3.1).
void merge_plan_config(const std::shared_ptr<config::ModelConfig> &model_config, const nlohmann::json &plan) {
    auto &json = model_config->get_config_json();
    const auto config_it = plan.find("config");
    if (config_it != plan.end() && config_it->is_object()) {
        for (auto it = config_it->begin(); it != config_it->end(); ++it) {
            if (!json.contains(it.key())) {
                json[it.key()] = it.value();
            }
        }
        // Plan-provided values for the keys the templates actually consume win
        // over a possibly partial stock config, except the dispatch identity.
        for (const char *key : {"rope_theta", "rope_type", "rope_scaling", "head_dim", "rms_norm_eps",
                                "attention_bias", "mlp_bias", "partial_rotary_factor", "max_position_embeddings"}) {
            if (config_it->contains(key)) {
                json[key] = (*config_it)[key];
            }
        }
    }
    if (json.contains("model_type") && json["model_type"].is_string()) {
        const std::string original = json["model_type"].get<std::string>();
        if (original != "ir_model") {
            json["original_model_type"] = original;
        }
    }
    json["model_type"] = "ir_model";
}

void log_provenance(const std::string &path, const std::string &sha, const nlohmann::json &plan) {
    if (!log_enabled()) {
        return;
    }
    std::string attention_kinds, ffn_kinds;
    bool fused_qkv = true, qk_norm = true, fused_gate_up = true;
    const auto &layers = plan.at("layers");
    const size_t num_layers = static_cast<size_t>(plan.at("num_layers").get<int64_t>());
    for (size_t i = 0; i < num_layers; ++i) {
        const auto &layer = layers.at(std::to_string(i));
        attention_kinds += layer.at("attention").value("kind", std::string("?")) + (i + 1 < num_layers ? "," : "");
        ffn_kinds += layer.at("ffn").value("kind", std::string("?")) + (i + 1 < num_layers ? "," : "");
        fused_qkv = fused_qkv && layer.at("attention").value("fused_qkv", true);
        qk_norm = qk_norm && layer.at("attention").value("qk_norm", true);
        if (layer.at("ffn").value("kind", std::string()) == "dense") {
            fused_gate_up = fused_gate_up && layer.at("ffn").value("fused_gate_up", true);
        }
    }
    std::string unsupported;
    const auto uns_it = plan.find("unsupported");
    if (uns_it != plan.end() && uns_it->is_array()) {
        unsupported = uns_it->dump();
    }
    std::cerr << "[infinilm::ir_model] plan=" << path << " sha256=" << sha
              << " num_layers=" << num_layers
              << " attention_kinds=[" << attention_kinds << "] ffn_kinds=[" << ffn_kinds << "]"
              << " fused_qkv=" << (fused_qkv ? 1 : 0) << " qk_norm=" << (qk_norm ? 1 : 0)
              << " fused_gate_up=" << (fused_gate_up ? 1 : 0)
              << " unsupported=" << unsupported << std::endl;
}

} // namespace

// ---------------------------------------------------------------------------
// PlanAttention — verbatim Qwen3Attention construction/forward, with the fused
// flags sourced from the plan's per-layer attention block.
// ---------------------------------------------------------------------------

PlanAttention::PlanAttention(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                             size_t layer_idx, const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
    (void)ep_config; // dense attention consumes no EP resources.
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        const nlohmann::json layer = layer_plan(model_config, layer_idx);
        const auto &attention = layer.at("attention");
        if (attention.value("kind", std::string()) != "gqa") {
            throw std::invalid_argument("infinilm::models::ir_model: PlanAttention declines attention kind '" +
                                        attention.value("kind", std::string()) + "' (vocabulary: {gqa})");
        }
        fused_qkv_ = attention.value("fused_qkv", true);
        qk_norm_ = attention.value("qk_norm", true);

        layer_idx_ = layer_idx;
        hidden_size_ = model_config->get<size_t>("hidden_size");
        head_dim_ = model_config->get<size_t>("head_dim");

        const auto &dtype{model_config->get_dtype()};
        size_t total_num_heads = model_config->get<size_t>("num_attention_heads");
        size_t total_num_kv_heads = model_config->get<size_t>("num_key_value_heads");
        bool use_bias = model_config->get_or<bool>("attention_bias", true);
        bool use_output_bias = model_config->get_or<bool>("attention_output_bias", false);
        double rms_norm_eps = model_config->get<double>("rms_norm_eps");

        attention_backend_ = attention_backend;
        device_ = runtime.device();
        int tp_rank = rank_info.tp_rank;
        int tp_size = rank_info.tp_size;
        num_attention_heads_ = total_num_heads / tp_size;
        num_key_value_heads_ = total_num_kv_heads < static_cast<size_t>(tp_size)
                                 ? 1
                                 : total_num_kv_heads / tp_size;

        auto quantization_method = model_config->get_quantization_method();
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        if (fused_qkv_) {
            qkv_proj_ = std::make_shared<layers::linear::QKVParallelLinear>(
                runtime, hidden_size_, head_dim_, total_num_heads, total_num_kv_heads,
                "q_proj", "k_proj", "v_proj", register_fn,
                quantization_method, use_bias, dtype, rank_info);
        } else {
            q_proj_ = this->bind_child("q_proj", std::make_shared<layers::linear::ColumnParallelLinear>(
                          runtime, hidden_size_, total_num_heads * head_dim_, quantization_method, use_bias, dtype, tp_rank, tp_size));
            k_proj_ = this->bind_child("k_proj", std::make_shared<layers::linear::ColumnParallelLinear>(
                          runtime, hidden_size_, total_num_kv_heads * head_dim_, quantization_method, use_bias, dtype, tp_rank, tp_size));
            v_proj_ = this->bind_child("v_proj", std::make_shared<layers::linear::ColumnParallelLinear>(
                          runtime, hidden_size_, total_num_kv_heads * head_dim_, quantization_method, use_bias, dtype, tp_rank, tp_size));
        }
        o_proj_ = this->bind_child("o_proj", std::make_shared<layers::linear::RowParallelLinear>(runtime, total_num_heads * head_dim_, hidden_size_, quantization_method, use_output_bias, dtype, tp_rank, tp_size, rank_info.comm));

        rotary_emb_ = infinilm::layers::rotary_embedding::get_rope(runtime, model_config, runtime.device());

        float scaling = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(num_attention_heads_, head_dim_, scaling, num_key_value_heads_, layer_idx_,
                                                                              kv_cache_k_scale_, kv_cache_v_scale_, attention_backend_,
                                                                              model_config->get_kv_quant_scheme());

        q_norm_ = this->bind_child("q_norm", std::make_shared<std::remove_reference_t<decltype(*q_norm_)>>(runtime, head_dim_, rms_norm_eps, dtype));
        k_norm_ = this->bind_child("k_norm", std::make_shared<std::remove_reference_t<decltype(*k_norm_)>>(runtime, head_dim_, rms_norm_eps, dtype));
#if defined(INFINI_OPS_HAS_FUSED_QK_NORM)
        use_fused_qk_norm_ = fused_qkv_ && qk_norm_ && device_.type() == infinilm::runtime::Device::Type::kNvidia && head_dim_ == 128 && dtype == infinilm::runtime::DataType::kBFloat16 && !infini::ops::FusedQkNorm::active_implementation_indices(device_.type()).empty();
#endif
#if defined(INFINI_OPS_HAS_FUSED_QK_RMS_NORM)
        use_fused_qk_rms_norm_ = fused_qkv_ && qk_norm_ && device_.type() == infinilm::runtime::Device::Type::kNvidia && head_dim_ == 128 && dtype == infinilm::runtime::DataType::kBFloat16 && num_attention_heads_ == 16 && num_key_value_heads_ == 8 && !infini::ops::FusedQkRmsNorm::active_implementation_indices(device_.type()).empty();
#endif

        // NONE KV scales remain the original null Parameters; no Device allocation.
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
PlanAttention::project_qkv_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states,
                            size_t token_count) const {
    auto hidden_states_mutable = hidden_states;
    if (fused_qkv_) {
        return
#if defined(INFINI_OPS_HAS_FUSED_QK_RMS_NORM)
            use_fused_qk_rms_norm_
                ? forward_split_fused_qk_rms_norm_(runtime,
                                                   qkv_proj_->forward(runtime, hidden_states_mutable),
                                                   token_count)
                :
#endif
#if defined(INFINI_OPS_HAS_FUSED_QK_NORM)
            use_fused_qk_norm_
                ? forward_split_fused_qk_(runtime,
                                          qkv_proj_->forward(runtime, hidden_states_mutable),
                                          token_count)
                :
#endif
            qkv_proj_->forward_split(runtime, hidden_states_mutable);
    }
    // Unfused plan path: three ColumnParallelLinear projections. The fused
    // qk-norm kernels require the packed QKV layout, so they only apply on the
    // fused path; the separate RMSNorm pair runs below.
    auto q = q_proj_->forward(runtime, hidden_states_mutable);
    auto k = k_proj_->forward(runtime, hidden_states_mutable);
    auto v = v_proj_->forward(runtime, hidden_states_mutable);
    return {q, k, v};
}

infinilm::runtime::Tensor PlanAttention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (!forward_context.runtime) {
        throw std::invalid_argument("attention forward requires its worker Runtime");
    }
    if (::infinilm::backends::AttentionBackend::STATIC_ATTN == attention_backend_) {
        return forward_static_(positions, hidden_states, forward_context);
    }
    return forward_paged_(positions, hidden_states, forward_context);
}

infinilm::runtime::Tensor PlanAttention::forward_static_(const infinilm::runtime::Tensor &position_ids,
                                                         const infinilm::runtime::Tensor &hidden_states,
                                                         infinilm::global_state::ForwardContext &forward_context) const {
    // hidden_states shape: [batch, seq_len, hidden_size]
    auto shape = hidden_states->shape();
    size_t batch_size = shape[0];
    size_t seq_len = shape[1];

    // 1. Project Q, K, V
    auto [q, k, v] = project_qkv_(*forward_context.runtime, hidden_states, batch_size * seq_len);

    if (qk_norm_ && !use_fused_qk_rms_norm_ && !use_fused_qk_norm_) {
        q = q_norm_->forward(*forward_context.runtime, q->view({batch_size * seq_len, num_attention_heads_, head_dim_}));
        k = k_norm_->forward(*forward_context.runtime, k->view({batch_size * seq_len, num_key_value_heads_, head_dim_}));
    }

    // 2. Reshape for multi-head attention
    auto q_reshaped = q->view({batch_size, seq_len, num_attention_heads_, head_dim_});
    auto k_reshaped = k->view({batch_size, seq_len, num_key_value_heads_, head_dim_});
    auto v_reshaped = v->view({batch_size, seq_len, num_key_value_heads_, head_dim_});

    // 3. Prepare position_ids for RoPE
    auto pos_shape = position_ids->shape();
    infinilm::runtime::Tensor pos_ids_for_rope = position_ids;
    if (pos_shape.size() == 2) {
        ASSERT_EQ(pos_shape[0], batch_size);
        ASSERT_EQ(pos_shape[1], seq_len);
        pos_ids_for_rope = position_ids->contiguous(*forward_context.runtime);
    } else if (pos_shape.size() == 1) {
        ASSERT_EQ(batch_size, 1);
        ASSERT_EQ(pos_shape[0], seq_len);
        pos_ids_for_rope = position_ids->contiguous(*forward_context.runtime)->view({1, seq_len});
    } else {
        throw std::runtime_error("infinilm::models::ir_model::PlanAttention: Unexpected position_ids shape");
    }

    // 4. Apply RoPE to QK
    rotary_emb_->forward(*forward_context.runtime, q_reshaped, pos_ids_for_rope, true);
    rotary_emb_->forward(*forward_context.runtime, k_reshaped, pos_ids_for_rope, true);

    // 6. Attn Backend calculate
    auto attn_output = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);

    // 7. Project output
    auto output = o_proj_->forward(*forward_context.runtime, attn_output);
    return output;
}

infinilm::runtime::Tensor PlanAttention::forward_paged_(const infinilm::runtime::Tensor &position_ids,
                                                        const infinilm::runtime::Tensor &hidden_states,
                                                        infinilm::global_state::ForwardContext &forward_context) const {
    // hidden_states shape: [batch, seq_len, hidden_size]
    auto shape = hidden_states->shape();
    size_t batch_size = shape[0];
    size_t seq_len = shape[1];

    // Only support batchsize==1, all requests should be flattened along seqlen dimension
    ASSERT_EQ(batch_size, 1);

    // 1. Project Q, K, V
    auto [q, k, v] = project_qkv_(*forward_context.runtime, hidden_states, seq_len);

    // 2. Reshape for multi-head attention
    auto q_reshaped = q->view({seq_len, num_attention_heads_, head_dim_});
    auto k_reshaped = k->view({seq_len, num_key_value_heads_, head_dim_});
    auto v_reshaped = v->view({seq_len, num_key_value_heads_, head_dim_});
    if (qk_norm_ && !use_fused_qk_rms_norm_ && !use_fused_qk_norm_) {
        q_reshaped = q_norm_->forward(*forward_context.runtime, q_reshaped);
        k_reshaped = k_norm_->forward(*forward_context.runtime, k_reshaped);
    }

    // 3. Prepare position_ids for RoPE
    auto pos_shape = position_ids->shape();
    infinilm::runtime::Tensor pos_ids_for_rope = position_ids;
    if (pos_shape.size() == 2) {
        auto pos_narrowed = position_ids->narrow({{0, 0, 1}});
        pos_ids_for_rope = pos_narrowed->view({pos_shape[1]});
    } else if (pos_shape.size() == 1) {
        pos_ids_for_rope = position_ids;
    } else {
        throw std::runtime_error("Unexpected position_ids shape");
    }

    // 4. Apply RoPE to QK
    rotary_emb_->forward(*forward_context.runtime, q_reshaped, pos_ids_for_rope, true);
    rotary_emb_->forward(*forward_context.runtime, k_reshaped, pos_ids_for_rope, true);

    // 5. Attn Backend calculate
    auto attn_output = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);

    // 6. Project output
    auto output = o_proj_->forward(*forward_context.runtime, attn_output);
    return output;
}

std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> PlanAttention::loading_children() const {
    auto result = ModelWeights::loading_children();
    if (fused_qkv_) {
        result.push_back(qkv_proj_);
    } else {
        result.push_back(q_proj_);
        result.push_back(k_proj_);
        result.push_back(v_proj_);
    }
    return result;
}

#if defined(INFINI_OPS_HAS_FUSED_QK_NORM)

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
PlanAttention::forward_split_fused_qk_(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &qkv,
                                       size_t token_count) const {
    const size_t q_width = num_attention_heads_ * head_dim_;
    const size_t k_width = num_key_value_heads_ * head_dim_;
    const size_t total_width = qkv->shape()[2];

    auto packed_qkv = qkv->view({token_count, total_width});
    infinilm::execution::submit<infini::ops::FusedQkNorm>(
        runtime, infini::ops::FusedQkNorm::DefaultConfig(runtime.device().type()),
        packed_qkv, static_cast<int64_t>(num_attention_heads_),
        static_cast<int64_t>(num_key_value_heads_),
        static_cast<int64_t>(num_key_value_heads_),
        static_cast<int64_t>(head_dim_),
        static_cast<float>(q_norm_->eps()), q_norm_->weight(), k_norm_->weight());

    auto q = qkv->narrow({{2, 0, q_width}})
                 ->view({token_count, num_attention_heads_, head_dim_});
    auto k = qkv->narrow({{2, q_width, k_width}})
                 ->view({token_count, num_key_value_heads_, head_dim_});
    auto v = qkv->narrow({{2, q_width + k_width, qkv->shape()[2] - q_width - k_width}});
    return {q, k, v};
}
#endif

#if defined(INFINI_OPS_HAS_FUSED_QK_RMS_NORM)
std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
PlanAttention::forward_split_fused_qk_rms_norm_(infinilm::runtime::Runtime &runtime,
                                                const infinilm::runtime::Tensor &qkv,
                                                size_t token_count) const {
    const size_t q_width = num_attention_heads_ * head_dim_;
    const size_t k_width = num_key_value_heads_ * head_dim_;

    auto q_input = qkv->narrow({{2, 0, q_width}})
                       ->view({token_count, num_attention_heads_, head_dim_});
    auto k_input = qkv->narrow({{2, q_width, k_width}})
                       ->view({token_count, num_key_value_heads_, head_dim_});
    auto q_output = infinilm::runtime::Tensor::empty(runtime, {token_count, num_attention_heads_, head_dim_}, qkv->dtype());
    auto k_output = infinilm::runtime::Tensor::empty(runtime, {token_count, num_key_value_heads_, head_dim_}, qkv->dtype());
    infinilm::execution::submit<infini::ops::FusedQkRmsNorm>(
        runtime, infini::ops::FusedQkRmsNorm::DefaultConfig(runtime.device().type()),
        q_input, k_input, q_norm_->weight(), k_norm_->weight(),
        static_cast<float>(q_norm_->eps()), q_output, k_output);

    auto v = qkv->narrow({{2, q_width + k_width, qkv->shape()[2] - q_width - k_width}});
    return {q_output, k_output, v};
}
#endif

// ---------------------------------------------------------------------------
// PlanFFN — run-time polymorphic per layer_idx.
// ---------------------------------------------------------------------------

PlanFFN::PlanFFN(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                 size_t layer_idx, const engine::distributed::RankInfo &rank_info,
                 backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        const nlohmann::json layer = layer_plan(model_config, layer_idx);
        const auto &ffn = layer.at("ffn");
        const std::string kind = ffn.value("kind", std::string());
        if (kind == "dense") {
            kind_ = Kind::Dense;
            dense_ = this->bind_child("dense", std::make_shared<infinilm::layers::mlp::MLP>(
                          runtime, model_config, layer_idx, rank_info, attention_backend, ep_config));
        } else if (kind == "moe_softmax") {
            kind_ = Kind::MoE;
            moe_ = this->bind_child("moe", std::make_shared<infinilm::models::qwen3_moe::Qwen3MoeSparseMoeBlock>(
                                        runtime, model_config, layer_idx, rank_info, attention_backend, ep_config));
        } else {
            throw std::invalid_argument("infinilm::models::ir_model: PlanFFN declines ffn kind '" + kind +
                                        "' (vocabulary: {dense, moe_softmax})");
        }
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor PlanFFN::forward(infinilm::runtime::Runtime &runtime,
                                           const infinilm::runtime::Tensor &hidden_states) const {
    switch (kind_) {
    case Kind::Dense:
        return dense_->forward(runtime, hidden_states);
    case Kind::MoE:
        return moe_->forward(runtime, hidden_states);
    }
    throw std::logic_error("infinilm::models::ir_model: PlanFFN kind not configured");
}

// ---------------------------------------------------------------------------
// create_ir_model_config — the factory gate (PlanDecline contract).
// ---------------------------------------------------------------------------

std::shared_ptr<config::ModelConfig> create_ir_model_config(std::shared_ptr<config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("infinilm::models::ir_model: configuration is required");
    }
    const std::string path = plan_path_for(model_config);
    if (path.empty()) {
        // Stock native denominator: no plan key read (INFINILM_IR_MODEL_PLAN
        // unset and config.json without "ir_model") → byte-identical passthrough.
        return model_config;
    }

    // Read + hash the raw plan bytes BEFORE anything else (no allocation of
    // model state, no device init — PlanDecline fires from here on any defect).
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — cannot open plan file '" + path + "'");
    }
    const std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const std::vector<uint8_t> bytes(contents.begin(), contents.end());
    const std::string sha = sha256_hex(bytes);

    nlohmann::json plan;
    try {
        plan = nlohmann::json::parse(contents);
    } catch (const nlohmann::json::parse_error &e) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — plan '" + path +
                                    "' is not valid JSON: " + e.what());
    }
    if (!plan.is_object()) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — plan '" + path + "' is not a JSON object");
    }

    validate_plan_or_decline(plan, path, sha);

    // Merge the embedded config block, stash the parsed plan for the per-layer
    // classes, and pin the provenance.
    merge_plan_config(model_config, plan);
    auto &json = model_config->get_config_json();
    json["ir_model_plan"] = plan;
    json["ir_model_plan_path"] = path;
    json["ir_model_plan_sha256"] = sha;

    const size_t num_layers = static_cast<size_t>(plan.at("num_layers").get<int64_t>());
    if (model_config->get<int64_t>("num_hidden_layers") != static_cast<int64_t>(num_layers)) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — plan num_layers " + std::to_string(num_layers) +
                                    " != config num_hidden_layers " + std::to_string(model_config->get<int64_t>("num_hidden_layers")));
    }

    bool has_moe = false;
    for (size_t i = 0; i < num_layers; ++i) {
        if (plan.at("layers").at(std::to_string(i)).at("ffn").value("kind", std::string()) == "moe_softmax") {
            has_moe = true;
        }
    }
    if (has_moe) {
        require_moe_config_keys(model_config);
    } else {
        // Dense-only plan: the merged config must satisfy the dense validators.
        validate_dense_construction_metadata(model_config, "IrModel");
    }

    log_provenance(path, sha, plan);
    return model_config;
}

} // namespace infinilm::models::ir_model

namespace {

using IrModelT = infinilm::models::ir_model::IrModel;

// Primary data-driven entry: dispatch by model_type "ir_model".
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    ir_model,
    infinilm::models::ir_model::IrModel,
    infinilm::models::ir_model::create_ir_model_config);

// Override A/B (M17 §3.6): if INFINILM_IR_MODEL_OVERRIDE is set to a
// model_type string at static-init time, IrModel is ADDITIONALLY registered
// under that type. The registry maps are keyed by std::string and insertion
// overwrites, so this replaces the stock family for the whole process —
// explicit, env-gated, never a default. The ModelCreator lambda mirrors
// CausalLmRegistrar's, restricted to IrModel's constructor arity.
struct IrModelOverrideRegistrar {
    explicit IrModelOverrideRegistrar(const char *env_name) {
        const char *override_type = std::getenv(env_name);
        if (override_type == nullptr || override_type[0] == '\0') {
            return;
        }
        const std::string model_type(override_type);
        if (model_type == "ir_model") {
            return; // already registered above
        }
        infinilm::models::register_causal_lm_model(
            model_type,
            [](std::shared_ptr<infinilm::config::ModelConfig> config, infinilm::runtime::Runtime &runtime,
               infinilm::engine::distributed::RankInfo rank, infinilm::backends::AttentionBackend backend,
               infinilm::layers::moe::EPConfig ep, bool use_mla) {
                (void)use_mla; // IrModel exposes only the without-MLA constructor.
                return std::make_shared<IrModelT>(runtime, std::move(config), rank, backend, ep);
            });
        infinilm::models::register_model_config(model_type,
                                                infinilm::models::ir_model::create_ir_model_config);
        std::cerr << "[infinilm::ir_model] INFINILM_IR_MODEL_OVERRIDE: IrModel registered under model_type '"
                  << model_type << "' (overwrites the stock family for this process)" << std::endl;
    }
};
const IrModelOverrideRegistrar g_ir_model_override_registrar{"INFINILM_IR_MODEL_OVERRIDE"};

} // namespace
