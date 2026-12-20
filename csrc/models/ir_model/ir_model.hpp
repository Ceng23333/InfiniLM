#pragma once

// IR-M1 (MILESTONE-M17 §3): data-driven causal LM. `IrModel` instantiates the
// engine's generic templates (TextCausalLM / TextModel / TextDecoderLayer) with
// two configured twins — PlanAttention and PlanFFN — whose per-layer structure
// (kinds, fused flags) is read from a "Plan IR" JSON artifact instead of being
// hard-wired per family. See csrc/models/ir_model/ir_model.cpp for the Plan IR
// consumption, the fail-closed PlanDecline gate, and the env knobs
// (INFINILM_IR_MODEL_PLAN / _STRICT / _LOG / _OVERRIDE).

#include "../../backends/attention_backends.hpp"
#include "../../config/model_config.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../layers/causal_lm_templates/text_causal_lm.hpp"
#include "../../layers/causal_lm_templates/text_decoder_layer.hpp"
#include "../../layers/causal_lm_templates/text_model.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/mlp/mlp.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../layers/moe/fused_moe.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include "../qwen3_moe/qwen3_moe_experts.hpp"
#include "../qwen3_moe/qwen3_moe_sparse_moe_block.hpp"
#include "../qwen3_moe/qwen3_moe_topk_router.hpp"

#include <cstddef>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

namespace infinilm {
namespace engine::distributed {
struct RankInfo;
}
namespace global_state {
struct ForwardContext;
}
namespace config {
class ModelConfig;
}
namespace runtime {
class Runtime;
class Tensor;
} // namespace runtime
} // namespace infinilm

namespace infinilm::models::ir_model {

/**
 * @brief Configured twin of qwen3::Qwen3Attention.
 *
 * Identical construction/forward logic to Qwen3Attention (same member set,
 * same device-gated fused-qk-norm fast paths, same RoPE via get_rope, same
 * AttentionLayer(backend) and RowParallelLinear o_proj), except that the
 * fused flags come from the plan's per-layer `attention` block:
 *   fused_qkv → one QKVParallelLinear, else three ColumnParallelLinear;
 *   qk_norm   → the RMSNorm q/k pair, else none.
 * Attention kinds outside {gqa} decline in the factory gate (PlanDecline).
 */
class PlanAttention : public infinilm::weights::ModelWeights {
public:
    PlanAttention(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                  size_t layer_idx, const engine::distributed::RankInfo &rank_info,
                  backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override;

    size_t layer_idx() const { return layer_idx_; }
    size_t num_heads() const { return num_attention_heads_; }
    size_t num_kv_heads() const { return num_key_value_heads_; }
    size_t head_dim() const { return head_dim_; }
    size_t hidden_size() const { return hidden_size_; }
    bool fused_qkv() const { return fused_qkv_; }
    bool qk_norm() const { return qk_norm_; }

protected:
    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    // Unfused plan path (fused_qkv = false): three ColumnParallelLinear.
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    ::infinilm::backends::AttentionBackend attention_backend_;
    size_t layer_idx_;
    size_t num_attention_heads_;
    size_t num_key_value_heads_;
    size_t hidden_size_;
    size_t head_dim_;
    infinilm::runtime::Device device_;
    bool fused_qkv_{true};
    bool qk_norm_{true};
    bool use_fused_qk_norm_{false};
    bool use_fused_qk_rms_norm_{false};

    // For off-line kv cache quantization
    infinilm::weights::Weight kv_cache_k_scale_;
    infinilm::weights::Weight kv_cache_v_scale_;

private:
    infinilm::runtime::Tensor forward_static_(const infinilm::runtime::Tensor &positions,
                                              const infinilm::runtime::Tensor &hidden_states,
                                              infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor forward_paged_(const infinilm::runtime::Tensor &positions,
                                             const infinilm::runtime::Tensor &hidden_states,
                                             infinilm::global_state::ForwardContext &forward_context) const;

    // Q/K/V projection + split; fused-qk-norm dispatch is verbatim Qwen3Attention
    // on the fused path. token_count is the flattened token dimension.
    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
    project_qkv_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states,
                 size_t token_count) const;

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
    forward_split_fused_qk_(infinilm::runtime::Runtime &runtime,
                            const infinilm::runtime::Tensor &qkv,
                            size_t token_count) const;

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
    forward_split_fused_qk_rms_norm_(infinilm::runtime::Runtime &runtime,
                                     const infinilm::runtime::Tensor &qkv,
                                     size_t token_count) const;
};

/**
 * @brief Run-time polymorphic per layer_idx MLP, satisfying the
 * TextDecoderLayer<Attention, MLP> MLP contract
 * `(Runtime&, shared_ptr<ModelConfig>, size_t, const RankInfo&, AttentionBackend, const EPConfig&)`
 * and `forward(Runtime&, const Tensor&) -> Tensor`.
 *
 * The plan's per-layer `ffn` block selects the implementation:
 *   dense       → layers::mlp::MLP (fused GateUpParallelLinear + RowParallelLinear down_proj);
 *   moe_softmax → models::qwen3_moe::Qwen3MoeSparseMoeBlock (Qwen3MoeTopKRouter +
 *                 Qwen3MoeExperts + FusedMoE; stacked per-expert params, IR-M2).
 * Anything else declines in the factory gate (PlanDecline).
 */
// IR-M1 dense / IR-M2 MoE: PlanFFN subclasses layers::mlp::MLP via its
// default-constructed base + init(...) path. Dense layers (ffn.kind =
// "dense") call MLP::init directly, so the weight tree is native-identical by
// construction — no extra child level, same gate_proj/up_proj/down_proj names
// and loading_children. MoE layers (ffn.kind = "moe_softmax") bind the native
// qwen3_moe children — gate (Qwen3MoeTopKRouter), experts (Qwen3MoeExperts),
// fused_moe (layers::moe::FusedMoE) — under the SAME names the native
// Qwen3MoeSparseMoeBlock uses, and forward() replicates its FusedMoE serving
// path verbatim, so layers.N.mlp.{gate,experts,fused_moe}.* keys match the
// native qwen3_moe family with no remapping.
class PlanFFN : public infinilm::layers::mlp::MLP {
public:
    PlanFFN(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
            size_t layer_idx, const engine::distributed::RankInfo &rank_info,
            backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override;

protected:
    bool moe_{false};
    std::shared_ptr<models::qwen3_moe::Qwen3MoeTopKRouter> gate_;
    std::shared_ptr<models::qwen3_moe::Qwen3MoeExperts> experts_;
    std::shared_ptr<infinilm::layers::moe::FusedMoE> fused_moe_;
};

using PlanDecoderLayer = infinilm::layers::causal_lm_templates::TextDecoderLayer<PlanAttention, PlanFFN>;
using IrModel = infinilm::layers::causal_lm_templates::TextCausalLM<
    infinilm::layers::causal_lm_templates::TextModel<PlanDecoderLayer, true>>;

/**
 * @brief Config post-processor (registry ConfigCreator) for model_type "ir_model".
 *
 * Reads the Plan IR JSON named by `model_config["ir_model"]` (env
 * INFINILM_IR_MODEL_PLAN overrides; unset + no key → returns model_config
 * unchanged so the stock registry path is byte-identical), pins the plan
 * sha256, merges the plan's embedded `config` block into the model config, and
 * declines fail-closed (`std::invalid_argument`) on any face outside the
 * vocabulary — before any allocation/device init (PlanDecline contract).
 */
std::shared_ptr<config::ModelConfig> create_ir_model_config(std::shared_ptr<config::ModelConfig> model_config);

/**
 * @brief Deterministically (re-)apply the INFINILM_IR_MODEL_OVERRIDE
 *        registration.
 *
 * The static-init registrar in ir_model.cpp races with the stock family
 * registrars across translation units (registration order is unspecified), so
 * on fresh builds the stock family can overwrite the override back after it
 * runs. This exported function performs the same env-driven registration and
 * is idempotent (std::once_flag): the python import path calls it after all
 * static initializers have run, guaranteeing the override wins regardless of
 * cross-TU order. Safe (harmless) to call when the env var is unset.
 */
void register_ir_model_override();

} // namespace infinilm::models::ir_model

static_assert(std::is_constructible_v<infinilm::models::ir_model::IrModel,
                                      infinilm::runtime::Runtime &, std::shared_ptr<infinilm::config::ModelConfig>,
                                      const infinilm::engine::distributed::RankInfo &, infinilm::backends::AttentionBackend,
                                      const infinilm::layers::moe::EPConfig &>,
              "IrModel selected constructor must consume explicit resources");
