#include "ir_model.hpp"
#include "op_coverage_mars.h" // GENERATED device covered-op tables (M17-IR-M5 W3)
#include "plan_sha.hpp"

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
#include <mutex>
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
//
// The real plan file's top level is {schema, provenance, config, inputs,
// weights, nodes, outputs, lowered, native}. Everything the gate and the
// per-layer classes consume — model_type, supported, unsupported,
// missing_config, num_layers, layer_kinds, layers{...}, fused_weights,
// plan_sha256 — lives inside the embedded `native` block.
// ---------------------------------------------------------------------------

// The embedded `native` block (declines if absent or not an object).
const nlohmann::json &native_block(const std::shared_ptr<config::ModelConfig> &model_config) {
    const auto &json = model_config->get_config_json();
    const auto plan_it = json.find("ir_model_plan");
    if (plan_it == json.end() || !plan_it->is_object()) {
        throw std::invalid_argument("infinilm::models::ir_model: config is missing the embedded ir_model_plan block");
    }
    const auto native_it = plan_it->find("native");
    if (native_it == plan_it->end() || !native_it->is_object()) {
        throw std::invalid_argument("infinilm::models::ir_model: plan is missing the embedded 'native' block");
    }
    return *native_it;
}

nlohmann::json layer_plan(const std::shared_ptr<config::ModelConfig> &model_config, size_t layer_idx) {
    const auto &native = native_block(model_config);
    const auto layers_it = native.find("layers");
    if (layers_it == native.end() || !layers_it->is_object()) {
        throw std::invalid_argument("infinilm::models::ir_model: plan native block is missing the per-layer 'layers' map");
    }
    const auto layer_it = layers_it->find(std::to_string(layer_idx));
    if (layer_it == layers_it->end() || !layer_it->is_object()) {
        throw std::invalid_argument("infinilm::models::ir_model: plan has no block for layer " + std::to_string(layer_idx));
    }
    return *layer_it;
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
//
// All validated fields live in the embedded `native` block (model_type,
// supported, unsupported, missing_config, plan_sha256, num_layers, layer_kinds,
// layers{...}). `content_sha` is the canonical content digest
// (plan_sha::canonical_plan_sha256) the builder pinned into
// provenance["plan_sha256"].
void validate_plan_or_decline(const nlohmann::json &plan, const std::string &path, const std::string &content_sha) {
    (void)env_or("INFINILM_IR_MODEL_STRICT", "1"); // recorded knob; gate below is unconditional.
    const std::string why_prefix = "plan '" + path + "'";

    const auto native_it = plan.find("native");
    if (native_it == plan.end() || !native_it->is_object()) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — " + why_prefix +
                                    ": embedded 'native' block missing or not an object");
    }
    const nlohmann::json &native = *native_it;

    const auto model_type_it = native.find("model_type");
    if (model_type_it == native.end() || !model_type_it->is_string() || model_type_it->get<std::string>() != "ir_model") {
        plan_decline(why_prefix + ": native.model_type is not \"ir_model\"", native);
    }
    const auto supported_it = native.find("supported");
    if (supported_it == native.end() || !supported_it->is_boolean() || !supported_it->get<bool>()) {
        plan_decline(why_prefix + ": native.supported != true", native);
    }
    for (const char *key : {"unsupported", "missing_config"}) {
        const auto it = native.find(key);
        if (it != native.end() && it->is_array() && !it->empty()) {
            plan_decline(why_prefix + ": non-empty native." + key, native);
        }
    }
    const auto sha_it = native.find("plan_sha256");
    if (sha_it != native.end() && sha_it->is_string() && sha_it->get<std::string>() != content_sha) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — " + why_prefix +
                                    ": native.plan_sha256 mismatch (artifact pins " + sha_it->get<std::string>() +
                                    ", canonical content sha is " + content_sha + ")");
    }
    const auto num_layers_it = native.find("num_layers");
    if (num_layers_it == native.end() || !num_layers_it->is_number_integer() || num_layers_it->get<int64_t>() <= 0) {
        plan_decline(why_prefix + ": native.num_layers missing or invalid", native);
    }
    const size_t num_layers = static_cast<size_t>(num_layers_it->get<int64_t>());

    const std::set<std::string> attention_vocab{"gqa"};
    const std::set<std::string> ffn_vocab{"dense", "moe_softmax"};
    auto validate_kind = [&](const char *block, const std::set<std::string> &vocab, const nlohmann::json &kinds) {
        if (!kinds.is_array() || kinds.empty()) {
            plan_decline(why_prefix + ": native.layer_kinds." + block + " missing or empty", native);
        }
        for (const auto &kind : kinds) {
            if (!kind.is_string() || vocab.count(kind.get<std::string>()) == 0) {
                plan_decline(why_prefix + ": native.layer_kinds." + block + " kind '" + kind.dump() +
                                 "' outside the vocabulary",
                             native);
            }
        }
    };
    const auto layer_kinds_it = native.find("layer_kinds");
    if (layer_kinds_it == native.end() || !layer_kinds_it->is_object()) {
        plan_decline(why_prefix + ": native.layer_kinds missing", native);
    }
    validate_kind("attention", attention_vocab, layer_kinds_it->value("attention", nlohmann::json::array()));
    validate_kind("ffn", ffn_vocab, layer_kinds_it->value("ffn", nlohmann::json::array()));

    const auto layers_it = native.find("layers");
    if (layers_it == native.end() || !layers_it->is_object()) {
        plan_decline(why_prefix + ": per-layer native.layers map missing", native);
    }
    for (size_t i = 0; i < num_layers; ++i) {
        const auto layer_it = layers_it->find(std::to_string(i));
        if (layer_it == layers_it->end() || !layer_it->is_object()) {
            plan_decline(why_prefix + ": per-layer block for layer " + std::to_string(i) + " missing", native);
        }
        const auto attn_it = layer_it->find("attention");
        if (attn_it == layer_it->end() || !attn_it->is_object() ||
            !attn_it->contains("kind") || !(*attn_it)["kind"].is_string() ||
            attention_vocab.count((*attn_it)["kind"].get<std::string>()) == 0) {
            plan_decline(why_prefix + ": layer " + std::to_string(i) + " attention kind outside {gqa}", native);
        }
        const auto ffn_it = layer_it->find("ffn");
        if (ffn_it == layer_it->end() || !ffn_it->is_object() ||
            !ffn_it->contains("kind") || !(*ffn_it)["kind"].is_string() ||
            ffn_vocab.count((*ffn_it)["kind"].get<std::string>()) == 0) {
            plan_decline(why_prefix + ": layer " + std::to_string(i) + " ffn kind outside {dense, moe_softmax}", native);
        }
    }

    // Every layer must be expressible by the templates this build instantiates:
    // dense layers require the fused GateUp layout (layers::mlp::MLP is fused-only).
    for (size_t i = 0; i < num_layers; ++i) {
        const auto layer_it = layers_it->find(std::to_string(i));
        const auto ffn_it = layer_it->find("ffn");
        if (ffn_it->value("kind", std::string()) == "dense" &&
            !(ffn_it->contains("fused_gate_up") && (*ffn_it)["fused_gate_up"].get<bool>())) {
            plan_decline(why_prefix + ": layer " + std::to_string(i) + " dense ffn without fused_gate_up is not supported by layers::mlp::MLP", native);
        }
        if (ffn_it->value("down_proj", std::string("row")) != "row") {
            plan_decline(why_prefix + ": layer " + std::to_string(i) + " ffn down_proj must be 'row'", native);
        }
    }

    // MoE layers need the qwen3_moe geometry in the merged config; that check
    // (require_moe_config_keys) runs AFTER the config merge in
    // create_ir_model_config (keys may come from the plan's top-level config
    // block). IR-M2: moe_softmax layers construct the native qwen3_moe family
    // through PlanFFN.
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

void log_provenance(const std::string &path, const std::string &integrity_sha, const std::string &content_sha,
                    const nlohmann::json &plan) {
    if (!log_enabled()) {
        return;
    }
    const auto native_it = plan.find("native");
    if (native_it == plan.end() || !native_it->is_object()) {
        return; // gate already declined before this point
    }
    const nlohmann::json &native = *native_it;
    std::string attention_kinds, ffn_kinds;
    bool fused_qkv = true, qk_norm = true, fused_gate_up = true;
    const auto layers_it = native.find("layers");
    const auto num_layers_it = native.find("num_layers");
    if (layers_it == native.end() || !layers_it->is_object() ||
        num_layers_it == native.end() || !num_layers_it->is_number_integer()) {
        return;
    }
    const auto &layers = *layers_it;
    const size_t num_layers = static_cast<size_t>(num_layers_it->get<int64_t>());
    for (size_t i = 0; i < num_layers; ++i) {
        const auto layer_it = layers.find(std::to_string(i));
        if (layer_it == layers.end()) {
            return;
        }
        const auto &layer = *layer_it;
        attention_kinds += layer.at("attention").value("kind", std::string("?")) + (i + 1 < num_layers ? "," : "");
        ffn_kinds += layer.at("ffn").value("kind", std::string("?")) + (i + 1 < num_layers ? "," : "");
        fused_qkv = fused_qkv && layer.at("attention").value("fused_qkv", true);
        qk_norm = qk_norm && layer.at("attention").value("qk_norm", true);
        if (layer.at("ffn").value("kind", std::string()) == "dense") {
            fused_gate_up = fused_gate_up && layer.at("ffn").value("fused_gate_up", true);
        }
    }
    std::string unsupported;
    const auto uns_it = native.find("unsupported");
    if (uns_it != native.end() && uns_it->is_array()) {
        unsupported = uns_it->dump();
    }
    std::cerr << "[infinilm::ir_model] plan=" << path
              << " sha256=" << integrity_sha << " content_sha256=" << content_sha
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
// PlanFFN — per-layer FFN dispatch (IR-M1 dense / IR-M2 moe_softmax).
// ---------------------------------------------------------------------------

PlanFFN::PlanFFN(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                 size_t layer_idx, const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
                 const layers::moe::EPConfig &ep_config) {
    const nlohmann::json layer = layer_plan(model_config, layer_idx);
    const auto &ffn = layer.at("ffn");
    const std::string kind = ffn.value("kind", std::string());
    if (kind == "dense") {
        if (!ffn.value("fused_gate_up", true)) {
            throw std::invalid_argument("infinilm::models::ir_model: PlanFFN declines dense ffn without fused_gate_up "
                                        "(layers::mlp::MLP is fused-only)");
        }
        // Dense: identical to the native MLP construction — MLP::init binds
        // gate_proj/up_proj (fused GateUpParallelLinear) + down_proj with the
        // native names on this instance.
        this->init(runtime, model_config, rank_info);
        return;
    }
    if (kind != "moe_softmax") {
        throw std::invalid_argument("infinilm::models::ir_model: PlanFFN declines ffn kind '" + kind +
                                    "' (vocabulary: {dense, moe_softmax})");
    }
    // moe_softmax: bind the native qwen3_moe children under the SAME names the
    // native Qwen3MoeSparseMoeBlock uses (gate / experts / fused_moe) so the
    // weight tree is native-identical by construction.
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        moe_ = true;
        gate_ = this->bind_child("gate", std::make_shared<models::qwen3_moe::Qwen3MoeTopKRouter>(runtime, model_config, rank_info, ep_config));
        experts_ = this->bind_child("experts", std::make_shared<models::qwen3_moe::Qwen3MoeExperts>(runtime, model_config, rank_info, ep_config));
        fused_moe_ = this->bind_child("fused_moe", std::make_shared<layers::moe::FusedMoE>(runtime, model_config, rank_info, ep_config, layer_idx, /*tp_sharded_experts=*/true));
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
    if (!moe_) {
        return MLP::forward(runtime, hidden_states);
    }
    // Verbatim Qwen3MoeSparseMoeBlock::forward — FusedMoE serving path.
    gate_->validate_runtime(runtime, hidden_states); // Before any view/allocation/submit.
    const auto weights = experts_->moe_weights(runtime);
    ASSERT(hidden_states->ndim() == 3);
    const auto shape = hidden_states->shape();
    infinilm::runtime::Tensor flattened, routing_weights, selected_experts, borrowed, independent, result;
    infinilm::layers::moe::TopKOutput topk;
    try {
        flattened = hidden_states->view({shape[0] * shape[1], shape[2]});
        std::tie(routing_weights, selected_experts) = gate_->forward(runtime, flattened);
        topk = {routing_weights, selected_experts, infinilm::runtime::Tensor()};
        borrowed = fused_moe_->forward(runtime, flattened, topk, weights);
        independent = infinilm::runtime::Tensor::empty(runtime, borrowed->shape(), borrowed->dtype());
        independent->copy_from(runtime, borrowed);
        result = independent->view({shape[0], shape[1], shape[2]});
        runtime.syncStream();
        return result;
    } catch (...) {
        if (runtime.isGraphRecording()) {
            runtime.cancelGraphRecording();
            if (runtime.isGraphRecording()) {
                std::terminate();
            }
        }
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> PlanFFN::loading_children() const {
    if (moe_) {
        // gate / experts / fused_moe are bound children; the default traversal
        // covers them (mirrors Qwen3MoeSparseMoeBlock).
        return ModelWeights::loading_children();
    }
    // Dense: MLP::loading_children (children + the prefix-less fused GateUp).
    return MLP::loading_children();
}

// ---------------------------------------------------------------------------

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
    const std::string integrity_sha = plan_sha::sha256_hex(bytes);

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
    // Canonical content digest: reproduces provenance["plan_sha256"] as the
    // builder computed it — sha256(json.dumps(raw_plan, sort_keys=True)) over
    // the plan WITHOUT "lowered" / "native" / provenance["plan_sha256"].
    const std::string content_sha = plan_sha::canonical_plan_sha256(plan);

    validate_plan_or_decline(plan, path, content_sha);

    // Device-coverage preflight (M17-IR-M5 W3): one-shot missing-kernel
    // inventory at plan-load time. Opt-in per device: INFINILM_IR_MODEL_DEVICE
    // names the profiled device; absent/unknown names hit no generated table
    // and the preflight stays out of the way (§5b behavior unchanged). The
    // kinds come from the plan's lowered census plus the native layer kinds;
    // anything outside the device's covered set declines ONCE with the
    // complete missing list — the preflight may only ADD declines, never
    // permit anything the vocabulary above declined.
    {
        const std::string cov_device = env_or("INFINILM_IR_MODEL_DEVICE", "");
        if (!cov_device.empty()) {
            const auto &tables = device_op_coverage_tables();
            const auto table_it = tables.find(cov_device);
            if (table_it != tables.end()) {
                std::set<std::string> lowered_kinds;
                const auto lowered_it = plan.find("lowered");
                if (lowered_it != plan.end() && lowered_it->is_object()) {
                    const auto inner_it = lowered_it->find("lowered");
                    if (inner_it != lowered_it->end() && inner_it->is_object()) {
                        const auto census_it = inner_it->find("census");
                        if (census_it != inner_it->end() && census_it->is_object()) {
                            for (auto kit = census_it->begin(); kit != census_it->end(); ++kit) {
                                lowered_kinds.insert(kit.key());
                            }
                        }
                    }
                }
                const auto native_lookup = plan.find("native");
                if (native_lookup != plan.end() && native_lookup->is_object()) {
                    const auto layer_kinds_it = native_lookup->find("layer_kinds");
                    if (layer_kinds_it != native_lookup->end() && layer_kinds_it->is_object()) {
                        for (auto bkit = layer_kinds_it->begin(); bkit != layer_kinds_it->end(); ++bkit) {
                            if (bkit->is_array()) {
                                for (const auto &kind : *bkit) {
                                    if (kind.is_string()) lowered_kinds.insert(kind.get<std::string>());
                                }
                            }
                        }
                    }
                }
                std::vector<std::string> missing;
                for (const auto &kind : lowered_kinds) {
                    if (table_it->second.count(kind) == 0) missing.push_back(kind);
                }
                if (!missing.empty()) {
                    std::string list;
                    for (size_t i = 0; i < missing.size(); ++i) {
                        list += missing[i];
                        if (i + 1 < missing.size()) list += ", ";
                    }
                    throw std::invalid_argument(
                        "infinilm::models::ir_model: PlanDecline — plan '" + path
                        + "': device '" + cov_device + "' coverage: missing [" + list + "]");
                }
            }
        }
    }

    // Merge the embedded config block (top-level `config`), stash the parsed
    // plan for the per-layer classes, and pin BOTH digests: the file-bytes
    // sha is the artifact integrity pin; the canonical content sha reproduces
    // provenance["plan_sha256"] as the builder computed it.
    merge_plan_config(model_config, plan);
    auto &json = model_config->get_config_json();
    json["ir_model_plan"] = plan;
    json["ir_model_plan_path"] = path;
    json["ir_model_plan_sha256"] = integrity_sha;
    json["ir_model_plan_content_sha256"] = content_sha;

    const auto native_it = plan.find("native");
    if (native_it == plan.end() || !native_it->is_object()) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — plan '" + path +
                                    "': embedded 'native' block missing or not an object");
    }
    const nlohmann::json &native = *native_it;
    const auto num_layers_it = native.find("num_layers");
    if (num_layers_it == native.end() || !num_layers_it->is_number_integer() || num_layers_it->get<int64_t>() <= 0) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — plan '" + path +
                                    "': native.num_layers missing or invalid");
    }
    const size_t num_layers = static_cast<size_t>(num_layers_it->get<int64_t>());
    if (!json.contains("num_hidden_layers") || !json["num_hidden_layers"].is_number_integer() ||
        json["num_hidden_layers"].get<int64_t>() != static_cast<int64_t>(num_layers)) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — plan '" + path + "': native.num_layers " +
                                    std::to_string(num_layers) + " != config num_hidden_layers " +
                                    (json.contains("num_hidden_layers") && json["num_hidden_layers"].is_number_integer()
                                         ? std::to_string(json["num_hidden_layers"].get<int64_t>())
                                         : "<missing>"));
    }

    const auto layers_it = native.find("layers");
    if (layers_it == native.end() || !layers_it->is_object()) {
        throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — plan '" + path +
                                    "': per-layer native.layers map missing");
    }
    bool has_moe = false;
    for (size_t i = 0; i < num_layers; ++i) {
        const auto layer_it = layers_it->find(std::to_string(i));
        const auto ffn_it = layer_it != layers_it->end() ? layer_it->find("ffn") : layers_it->end();
        if (layer_it == layers_it->end() || ffn_it == layer_it->end() || !ffn_it->is_object() ||
            !ffn_it->contains("kind") || !(*ffn_it)["kind"].is_string()) {
            throw std::invalid_argument("infinilm::models::ir_model: PlanDecline — plan '" + path +
                                        "': missing ffn kind for layer " + std::to_string(i));
        }
        if ((*ffn_it)["kind"].get<std::string>() == "moe_softmax") {
            has_moe = true;
        }
    }
    if (has_moe) {
        require_moe_config_keys(model_config);
    } else {
        // Dense-only plan: the merged config must satisfy the dense validators.
        validate_dense_construction_metadata(model_config, "IrModel");
    }

    log_provenance(path, integrity_sha, content_sha, plan);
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
// model_type string, IrModel is ADDITIONALLY registered under that type. The
// registry maps are keyed by std::string and insertion overwrites, so this
// replaces the stock family for the whole process — explicit, env-gated,
// never a default. The ModelCreator lambda mirrors CausalLmRegistrar's,
// restricted to IrModel's constructor arity.
void apply_ir_model_override() {
    const char *override_type = std::getenv("INFINILM_IR_MODEL_OVERRIDE");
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
}

} // namespace

namespace infinilm::models::ir_model {

void register_ir_model_override() {
    // Always re-register: the static-init registrar may have run before a
    // stock family registrar that overwrote the override back, so the python
    // import path (after all static inits) MUST re-apply it. Re-registering
    // is the same insertion overwrite — harmless and idempotent. Only the
    // log line is once-guarded to keep import output single-shot.
    static std::once_flag log_flag;
    std::call_once(log_flag, [] {
        const char *override_type = std::getenv("INFINILM_IR_MODEL_OVERRIDE");
        if (override_type != nullptr && override_type[0] != '\0'
            && std::string(override_type) != "ir_model") {
            std::cerr << "[infinilm::ir_model] INFINILM_IR_MODEL_OVERRIDE: IrModel registered under model_type '"
                      << override_type << "' (overwrites the stock family for this process)" << std::endl;
        }
    });
    apply_ir_model_override();
}

} // namespace infinilm::models::ir_model

namespace {

// Best-effort first attempt at static-init. Cross-TU registrar order vs. the
// stock families is unspecified, so this alone is NOT sufficient — the python
// import path calls register_ir_model_override() after all static inits to
// make the override deterministic-by-construction.
struct IrModelOverrideRegistrar {
    IrModelOverrideRegistrar() { infinilm::models::ir_model::register_ir_model_override(); }
};
const IrModelOverrideRegistrar g_ir_model_override_registrar;

} // namespace
