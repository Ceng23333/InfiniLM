#include "quant_config.hpp"
#include <stdexcept>

namespace infinilm::config {
QuantConfig::QuantConfig(const nlohmann::json &json, const nlohmann::json &model_config)
    : quantization_config(json), model_config(model_config) {
    this->quantization_method = get_quantization_method();
}

std::shared_ptr<infinilm::quantization::BaseQuantization>
QuantConfig::get_quantization_method() const {
    if (quantization_config.is_null()) {
        // Native DeepSeek-V4 checkpoints mark W8A8 with expert_dtype rather
        // than a HuggingFace quantization_config. Reuse the established W8A8
        // compressed-tensor layout so weight_scale parameters are allocated.
        const std::string expert_dtype = model_config.value("expert_dtype", "");
        if (expert_dtype == "int8") {
            nlohmann::json inferred_config = {
                {"quant_method", "compressed-tensors"},
                {"source", "expert_dtype"},
            };
            return std::make_shared<infinilm::quantization::CompressedTensors>(inferred_config);
        }
        return std::make_shared<infinilm::quantization::NoneQuantization>(quantization_config);
    }

    const std::string quant_method = quantization_config.value("quant_method", "");

    if (quant_method == "compressed-tensors") {
        return std::make_shared<infinilm::quantization::CompressedTensors>(quantization_config);
    } else if (quant_method == "awq") {
        return std::make_shared<infinilm::quantization::AWQ>(quantization_config);
    } else if (quant_method == "gptq") {
        return std::make_shared<infinilm::quantization::GPTQ>(quantization_config);
    } else if (quant_method == "quark") {
        return std::make_shared<infinilm::quantization::MXFP4>(quantization_config);
    } else {
        return std::make_shared<infinilm::quantization::NoneQuantization>(quantization_config);
    }
}
} // namespace infinilm::config
