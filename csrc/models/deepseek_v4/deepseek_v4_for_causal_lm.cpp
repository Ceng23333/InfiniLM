#include "deepseek_v4_for_causal_lm.hpp"

#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include "deepseek_v4_profile.hpp"

#include <infinicore/context/context.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace infinilm::models::deepseek_v4 {

namespace {

constexpr size_t kEagerSwaWindowSize = 128;
constexpr size_t kEagerSwaBlockSize = 256;
constexpr size_t kEagerC4Ratio = 4;
constexpr size_t kEagerC128Ratio = 128;
constexpr size_t kEagerC4Topk = 512;
constexpr size_t kEagerC128MetadataWidth = 128;

infinicore::Tensor make_i32_device(const std::vector<size_t> &shape,
                                   const std::vector<int32_t> &values,
                                   const infinicore::Device &device) {
    auto host = infinicore::Tensor::empty(shape, infinicore::DataType::kInt32,
                                           infinicore::Device{infinicore::Device::Type::kCpu, 0}, true);
    const size_t count = std::min(values.size(), host->numel());
    if (count != 0) {
        std::memcpy(host->data(), values.data(), count * sizeof(int32_t));
    }
    auto device_tensor = infinicore::Tensor::empty(shape, infinicore::DataType::kInt32, device, true);
    device_tensor->copy_from(host);
    return device_tensor;
}

std::vector<int64_t> read_i64(const infinicore::Tensor &tensor) {
    auto contiguous = tensor->contiguous();
    std::vector<int64_t> values(contiguous->numel(), 0);
    if (!values.empty()) {
        infinicore::context::memcpyD2H(values.data(), contiguous->data(), values.size() * sizeof(int64_t));
    }
    return values;
}

std::vector<int32_t> read_i32(const infinicore::Tensor &tensor) {
    auto contiguous = tensor->contiguous();
    std::vector<int32_t> values(contiguous->numel(), 0);
    if (!values.empty()) {
        infinicore::context::memcpyD2H(values.data(), contiguous->data(), values.size() * sizeof(int32_t));
    }
    return values;
}

void prepare_eager_dsv4_metadata(const infinilm::InfinilmModel::Input &input,
                                 const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    if (!input.position_ids.has_value() || !input.position_ids.value()
        || !input.block_tables.has_value() || !input.block_tables.value()) {
        return;
    }

    const auto device = input.position_ids.value()->device();
    const size_t tokens = input.position_ids.value()->numel();
    if (tokens == 0) {
        return;
    }

    auto positions = read_i64(input.position_ids.value());
    auto block_table = read_i32(input.block_tables.value());
    const size_t block_table_width = input.block_tables.value()->ndim() == 2
                                         ? input.block_tables.value()->size(1)
                                         : 0;
    if (block_table_width == 0 || positions.size() != tokens) {
        throw std::runtime_error("DeepSeek-V4 eager metadata expects 2-D block tables and valid positions");
    }

    auto query_offsets = input.input_offsets.has_value() && input.input_offsets.value()
                             ? read_i32(input.input_offsets.value())
                             : std::vector<int32_t>{0, static_cast<int32_t>(tokens)};
    if (query_offsets.size() < 2) {
        query_offsets = {0, static_cast<int32_t>(tokens)};
    }
    auto total_lengths = input.total_sequence_lengths.has_value() && input.total_sequence_lengths.value()
                             ? read_i32(input.total_sequence_lengths.value())
                             : std::vector<int32_t>{0};
    if (total_lengths.empty()) {
        total_lengths = {static_cast<int32_t>(positions.back() + 1)};
    }

    const size_t window = static_cast<size_t>(
        model_config->get_or<size_t>("sliding_window", kEagerSwaWindowSize));
    const size_t num_requests = std::max<size_t>(1, query_offsets.size() - 1);
    (void)num_requests;

    std::vector<int32_t> swa_indices(tokens * window, -1);
    std::vector<int32_t> swa_lengths(tokens, 0);
    std::vector<int32_t> raw_out_loc(tokens, -1);
    std::vector<int32_t> c4_out_loc(tokens, -1);
    std::vector<int32_t> c4_positions(tokens, 0);
    std::vector<int32_t> c4_lengths_raw(tokens, 0);
    std::vector<int32_t> c4_lengths_sparse(tokens, 0);
    std::vector<int32_t> c4_write_loc(tokens, 0);
    std::vector<int32_t> c4_extra_loc(tokens, 0);
    std::vector<int32_t> c128_out_loc(tokens, -1);
    std::vector<int32_t> c128_positions(tokens, 0);
    std::vector<int32_t> c128_page_indices(tokens * kEagerC128MetadataWidth, -1);
    std::vector<int32_t> c128_lengths(tokens, 0);
    std::vector<int32_t> c128_write_loc(tokens, 0);
    std::vector<int32_t> page_table(tokens * block_table_width, -1);

    for (size_t token = 0; token < tokens; ++token) {
        size_t request = 0;
        while (request + 2 < query_offsets.size()
               && static_cast<size_t>(query_offsets[request + 1]) <= token) {
            ++request;
        }
        const size_t query_start = static_cast<size_t>(query_offsets[request]);
        const size_t query_end = request + 1 < query_offsets.size()
                                     ? static_cast<size_t>(query_offsets[request + 1])
                                     : tokens;
        const size_t total = request < total_lengths.size()
                                 ? static_cast<size_t>(std::max(0, total_lengths[request]))
                                 : static_cast<size_t>(positions[token] + 1);
        const size_t query_length = query_end > query_start ? query_end - query_start : 1;
        const size_t prefix = total > query_length ? total - query_length : 0;
        const int64_t position = prefix + token - query_start;

        const size_t start = position + 1 > static_cast<int64_t>(window)
                                 ? static_cast<size_t>(position) - window + 1
                                 : 0;
        const size_t length = static_cast<size_t>(position) + 1 - start;
        for (size_t offset = 0; offset < length && offset < window; ++offset) {
            const int64_t logical_position = static_cast<int64_t>(start + offset);
            const size_t block_index = static_cast<size_t>(logical_position) / kEagerSwaBlockSize;
            const size_t block_offset = static_cast<size_t>(logical_position) % kEagerSwaBlockSize;
            const int32_t block = block_index < block_table_width
                                      ? block_table[request * block_table_width + block_index]
                                      : -1;
            swa_indices[token * window + offset] =
                block >= 0 ? static_cast<int32_t>(block * kEagerSwaBlockSize + block_offset) : -1;
        }
        swa_lengths[token] = static_cast<int32_t>(length);

        const size_t logical_block = static_cast<size_t>(position) / kEagerSwaBlockSize;
        const size_t logical_offset = static_cast<size_t>(position) % kEagerSwaBlockSize;
        const int32_t current_block = logical_block < block_table_width
                                          ? block_table[request * block_table_width + logical_block]
                                          : -1;
        raw_out_loc[token] = current_block >= 0
                                 ? static_cast<int32_t>(current_block * kEagerSwaBlockSize + logical_offset)
                                 : -1;

        const size_t c4_group = static_cast<size_t>(position) / kEagerC4Ratio;
        const size_t c4_previous = c4_group > 0 ? c4_group - 1 : 0;
        c4_out_loc[token] = static_cast<int32_t>(c4_group);
        c4_positions[token] = static_cast<int32_t>(position);
        c4_lengths_raw[token] = static_cast<int32_t>(std::min<size_t>(c4_group + 1, 65536));
        c4_lengths_sparse[token] = static_cast<int32_t>(std::min<size_t>(c4_group + 1, kEagerC4Topk));
        c4_write_loc[token] = static_cast<int32_t>(c4_previous);
        c4_extra_loc[token] = static_cast<int32_t>(c4_previous);

        const size_t c128_group = static_cast<size_t>(position) / kEagerC128Ratio;
        const size_t c128_previous = c128_group > 0 ? c128_group - 1 : 0;
        c128_out_loc[token] = static_cast<int32_t>(c128_group);
        c128_positions[token] = static_cast<int32_t>(position);
        c128_page_indices[token * kEagerC128MetadataWidth] = static_cast<int32_t>(c128_group);
        c128_lengths[token] = 1;
        c128_write_loc[token] = static_cast<int32_t>(c128_previous);

        std::copy_n(block_table.begin() + static_cast<std::ptrdiff_t>(request * block_table_width),
                    block_table_width,
                    page_table.begin() + static_cast<std::ptrdiff_t>(token * block_table_width));
    }

    auto &context = infinilm::global_state::get_forward_context();
    context.dsv4_attn_metadata = infinilm::global_state::DSV4AttnMetadata();
    context.dsv4_attn_metadata.swa_indices = make_i32_device({tokens, window}, swa_indices, device);
    context.dsv4_attn_metadata.swa_topk_lengths = make_i32_device({tokens}, swa_lengths, device);
    context.dsv4_attn_metadata.raw_out_loc = make_i32_device({tokens}, raw_out_loc, device);
    context.dsv4_attn_metadata.page_table = make_i32_device({tokens, block_table_width}, page_table, device);
    context.dsv4_attn_metadata.c4_out_loc = make_i32_device({tokens}, c4_out_loc, device);
    context.dsv4_attn_metadata.c4_positions = make_i32_device({tokens}, c4_positions, device);
    context.dsv4_attn_metadata.c4_topk_lengths_raw = make_i32_device({tokens}, c4_lengths_raw, device);
    context.dsv4_attn_metadata.c4_sparse_topk_lengths = make_i32_device({tokens}, c4_lengths_sparse, device);
    context.dsv4_attn_metadata.c4_compress_write_loc = make_i32_device({tokens}, c4_write_loc, device);
    context.dsv4_attn_metadata.c4_compress_extra_loc = make_i32_device({tokens, 1}, c4_extra_loc, device);
    context.dsv4_attn_metadata.c128_out_loc = make_i32_device({tokens}, c128_out_loc, device);
    context.dsv4_attn_metadata.c128_positions = make_i32_device({tokens}, c128_positions, device);
    context.dsv4_attn_metadata.c128_page_indices = make_i32_device({tokens, kEagerC128MetadataWidth}, c128_page_indices, device);
    context.dsv4_attn_metadata.c128_topk_lengths_clamp1 = make_i32_device({tokens}, c128_lengths, device);
    context.dsv4_attn_metadata.c128_compress_write_loc = make_i32_device({tokens}, c128_write_loc, device);
}

} // namespace

DeepseekV4ForCausalLM::DeepseekV4ForCausalLM(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                             const infinicore::Device &device) {
    model_config_ = model_config;
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const size_t vocab_size = model_config->get<size_t>("vocab_size");
    const auto dtype = model_config->get_dtype();

    INFINICORE_NN_MODULE_INIT(model, model_config, device);
    const auto &rank_info = infinilm::global_state::get_tensor_model_parallel_rank_info();
    use_parallellm_head_ = true;
    if (use_parallellm_head_) {
        parallel_lm_head_ = this->register_module<infinilm::layers::linear::ReplicatedLinear>(
            "lm_head",
            hidden_size,
            vocab_size,
            false,
            dtype,
            device,
            static_cast<infinicore::Size>(rank_info.tp_rank),
            static_cast<infinicore::Size>(rank_info.tp_size),
            rank_info.comm);
    } else {
        replicated_lm_head_ = this->register_module<infinilm::layers::linear::ReplicatedLinear>(
            "lm_head",
            hidden_size,
            vocab_size,
            false,
            dtype,
            device);
    }
}

void DeepseekV4ForCausalLM::reset_cache(const cache::CacheConfig *cache_config) {
    auto &forward_context = infinilm::global_state::get_forward_context();
    forward_context.kv_cache_vec.clear();
    forward_context.deepseek_v4_kv_cache_vec.clear();

    if (cache_config == nullptr) {
        cache_config_.reset();
        return;
    }

    cache_config_ = cache_config->unique_copy();
    const auto attention_backend = infinilm::global_state::get_infinilm_config().attention_backend;
    auto cache_tensors = deepseek_v4_allocate_kv_cache_tensors(cache_config, model_config_, attention_backend);
    forward_context.kv_cache_vec = std::move(cache_tensors.kv_cache_tensors);
    forward_context.deepseek_v4_kv_cache_vec = std::move(cache_tensors.deepseek_v4_kv_cache_tensors);
}

infinilm::InfinilmModel::Output DeepseekV4ForCausalLM::forward(const infinilm::InfinilmModel::Input &input) const {
    const size_t token_count = input.input_ids.has_value() ? input.input_ids.value()->numel() : 0;
    profile::ScopedTimer forward_timer(profile::Event::CausalForward, token_count);

    profile::ScopedTimer timer(profile::Event::CausalModel, token_count);
    prepare_eager_dsv4_metadata(input, model_config_);
    infinicore::Tensor hidden_states = model_->forward(input);

    infinicore::Tensor logits = _compute_lm_head_logits(hidden_states);

    if (logits->ndim() == 2) {
        logits = logits->view({1, logits->size(0), logits->size(1)});
    }

    return {logits, hidden_states};
}

infinicore::Tensor DeepseekV4ForCausalLM::_compute_lm_head_logits(const infinicore::Tensor &hidden_states) const {
    auto mutable_hidden = hidden_states;
    if (use_parallellm_head_) {
        if (!parallel_lm_head_) {
            throw std::runtime_error("DeepseekV4ForCausalLM: parallel lm_head is not initialized.");
        }
        return parallel_lm_head_->forward(mutable_hidden);
    }
    if (!replicated_lm_head_) {
        throw std::runtime_error("DeepseekV4ForCausalLM: replicated lm_head is not initialized.");
    }
    return replicated_lm_head_->forward(mutable_hidden);
}

infinicore::Tensor DeepseekV4ForCausalLM::logits_from_hidden(const infinicore::Tensor &hidden_states) const {
    auto logits = _compute_lm_head_logits(hidden_states);
    if (logits->ndim() == 2) {
        logits = logits->view({1, logits->size(0), logits->size(1)});
    }
    return logits;
}

std::shared_ptr<infinilm::config::ModelConfig> create_deepseek_v4_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string model_type = model_config->get<std::string>("model_type");
    if ("deepseek_v4" != model_type) {
        throw std::runtime_error("infinilm::models::deepseek_v4::create_deepseek_v4_model_config: model_type is not deepseek_v4");
    }

    nlohmann::json &config_json = model_config->get_config_json();
    if ((!config_json.contains("quantization_config") || config_json["quantization_config"].is_null()) && config_json.contains("compression_config")) {
        config_json["quantization_config"] = config_json["compression_config"];
    }
    if (config_json.contains("quantization_config") && config_json["quantization_config"].is_object()) {
        config_json["quantization_config"]["quant_method"] = "compressed-tensors";
    }
    if (!config_json.contains("qk_nope_head_dim")) {
        config_json["qk_nope_head_dim"] = config_json.value("head_dim", 512) - config_json.value("qk_rope_head_dim", 64);
    }
    return std::make_shared<infinilm::config::ModelConfig>(config_json);
}

} // namespace infinilm::models::deepseek_v4

namespace {
INFINILM_REGISTER_CAUSAL_LM_MODEL(
    deepseek_v4,
    infinilm::models::deepseek_v4::DeepseekV4ForCausalLM,
    infinilm::models::deepseek_v4::create_deepseek_v4_model_config);
} // namespace
