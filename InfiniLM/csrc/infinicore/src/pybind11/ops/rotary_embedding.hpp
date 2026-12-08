#pragma once

#include <pybind11/pybind11.h>

#include "infinicore/ops/rotary_embedding.hpp"

namespace py = pybind11;

namespace infinicore::ops {

// W2 (B6 fix path): bind the fused cos-sin-cache rotary_embedding kernel
// (Mars impl exists under infiniops; graph-recordable via
// INFINICORE_GRAPH_OP_CLASS). In-place on `query` and the optional `key`.
// `is_neox=true` selects the GPT-NeoX half-rotation style (Qwen3-family);
// `is_neox=false` selects GPT-J interleaved style. The optional `key`
// follows the linear.hpp house pattern (py::object + explicit cast).
inline void py_rotary_embedding_(const infinicore::Tensor &positions,
                                 infinicore::Tensor query,
                                 pybind11::object key,
                                 const infinicore::Tensor &cos_sin_cache,
                                 int64_t head_size,
                                 bool is_neox,
                                 int64_t rope_dim_offset = 0,
                                 bool inverse = false) {
    std::optional<infinicore::Tensor> key_tensor = std::nullopt;
    if (!key.is_none()) {
        key_tensor = key.cast<infinicore::Tensor>();
    }
    op::rotary_embedding_(positions, query, key_tensor, cos_sin_cache,
                          head_size, is_neox, rope_dim_offset, inverse);
}

inline void bind_rotary_embedding(py::module &m) {
    m.def("rotary_embedding_",
          &py_rotary_embedding_,
          py::arg("positions"),
          py::arg("query"),
          py::arg("key") = pybind11::none(),
          py::arg("cos_sin_cache"),
          py::arg("head_size"),
          py::arg("is_neox"),
          py::arg("rope_dim_offset") = 0,
          py::arg("inverse") = false,
          R"doc(Rotary Position Embedding over a fused cos_sin cache (in-place).

Applies rotary position embeddings to `query` (and optionally `key`) using
precomputed cos/sin values indexed by `positions`. `key` may be None when
only the query is rotated.)doc");
}

} // namespace infinicore::ops
