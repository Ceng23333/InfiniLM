"""Source-B kernel-boundary stubs — the W3 DSv4 decline capture (M17-IR-M4b).

W0 (FINDINGS-W0-vllm-census-20261222.md SS7) showed DeepseekV4 capture FAILS at the mHC
tilelang boundary (dynamo data-dependent dtype asserts -> symbolic-shape asserts -> the
device kernel actually launches). DSv4 capture is feasible ONLY behind kernel-boundary
stubs: the exact callables the model calls are replaced with opaque ``torch.ops.vllm.*``
custom ops (fake impls only — dynamo traces with fake tensors, nothing executes), so the
stubs appear as unknown-but-recorded raw ops in the graph and ``plan_ir.native_spec``
declines with the named mechanisms (attention:mla_sparse / skeleton:mhc /
ffn:w8a8_grouped_moe). Every stub op maps to its declining mechanism in
plan_ir.RAW_DECLINE; the mapping is the W3 deliverable, derived from THIS graph.

Fake-only: no CUDA/CPU kernel exists behind these ops, and none is needed — the artifact
is a DECLINED plan (native.unsupported non-empty), never served.
"""
import torch

# op name (builder-canonical "vllm.<name>") -> declining mechanism (plan_ir.RAW_DECLINE)
STUB_MECHANISMS = {
    "vllm.mhc_pre_broadcast": "skeleton:mhc",
    "vllm.mhc_pre": "skeleton:mhc",
    "vllm.mhc_fused_post_pre": "skeleton:mhc",
    "vllm.mhc_post": "skeleton:mhc",
    "vllm.hc_head_fused": "skeleton:mhc",
    "vllm.mla_sparse_attention": "attention:mla_sparse",
    "vllm.w8a8_grouped_moe": "ffn:w8a8_grouped_moe",
}
STUB_OP_NAMES = sorted(STUB_MECHANISMS)

_REGISTERED = False


def _register_ops():
    """Fake-only torch.ops.vllm::* stubs (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    torch.library.define(
        "vllm::mhc_pre_broadcast",
        "(Tensor x, Tensor fn, Tensor scale, Tensor base, float post_alpha, "
        "Tensor norm_weight, Tensor fn_broadcast) -> (Tensor, Tensor, Tensor, Tensor)")

    @torch.library.register_fake("vllm::mhc_pre_broadcast")
    def _(x, fn, scale, base, post_alpha, norm_weight, fn_broadcast):
        t, h, m = x.shape[0], x.shape[-1], fn.shape[1] // x.shape[-1]
        return (x.new_empty((t, m, h)), x.new_empty((t, fn.shape[0])),
                x.new_empty((t, fn.shape[0])), x.new_empty((t, m, h)))

    torch.library.define(
        "vllm::mhc_pre",
        "(Tensor x, Tensor fn, Tensor scale, Tensor base, float post_alpha, "
        "Tensor norm_weight) -> (Tensor, Tensor, Tensor)")

    @torch.library.register_fake("vllm::mhc_pre")
    def _(x, fn, scale, base, post_alpha, norm_weight):
        t, h, m = x.shape[0], x.shape[-1], fn.shape[1] // x.shape[-1]
        return (x.new_empty((t, fn.shape[0])), x.new_empty((t, fn.shape[0])),
                x.new_empty((t, m, h)))

    torch.library.define(
        "vllm::mhc_fused_post_pre",
        "(Tensor x, Tensor residual, Tensor post_mix, Tensor res_mix, Tensor fn, "
        "Tensor scale, Tensor base, float post_alpha, Tensor norm_weight) "
        "-> (Tensor, Tensor, Tensor, Tensor)")

    @torch.library.register_fake("vllm::mhc_fused_post_pre")
    def _(x, residual, post_mix, res_mix, fn, scale, base, post_alpha, norm_weight):
        t = x.shape[0]
        return (residual, post_mix, res_mix,
                x.new_empty((t, residual.shape[-2], residual.shape[-1])))

    torch.library.define(
        "vllm::mhc_post",
        "(Tensor hidden, Tensor residual, Tensor post_mix, Tensor res_mix) -> Tensor")

    @torch.library.register_fake("vllm::mhc_post")
    def _(hidden, residual, post_mix, res_mix):
        return torch.empty_like(residual)

    torch.library.define(
        "vllm::hc_head_fused",
        "(Tensor hidden, Tensor fn, Tensor scale, Tensor base) -> Tensor")

    @torch.library.register_fake("vllm::hc_head_fused")
    def _(hidden, fn, scale, base):
        return hidden.new_empty((hidden.shape[0], hidden.shape[-1]))

    torch.library.define(
        "vllm::mla_sparse_attention", "(Tensor hidden, Tensor positions) -> Tensor")

    @torch.library.register_fake("vllm::mla_sparse_attention")
    def _(hidden, positions):
        return torch.empty_like(hidden)

    torch.library.define(
        "vllm::w8a8_grouped_moe", "(Tensor hidden, Tensor input_ids) -> Tensor")

    @torch.library.register_fake("vllm::w8a8_grouped_moe")
    def _(hidden, input_ids):
        return torch.empty_like(hidden)


def apply_mhc_stubs():
    """Replace the mHC tilelang entry points the DSv4 layer/model forwards resolve as
    module globals of vllm.models.deepseek_v4.nvidia.model (the W0 failure boundary)."""
    _register_ops()
    import vllm.models.deepseek_v4.nvidia.model as dsv4

    def pre_broadcast(x, fn, scale, base, rms_eps, hc_eps, hc_eps2, post_alpha, iters,
                      norm_weight=None, norm_eps=None, fn_broadcast=None):
        return torch.ops.vllm.mhc_pre_broadcast.default(x, fn, scale, base,
                                                        float(post_alpha), norm_weight,
                                                        fn_broadcast)

    def pre(x, fn, scale, base, rms_eps, hc_eps, hc_eps2, post_alpha, iters,
            norm_weight=None, norm_eps=None):
        return torch.ops.vllm.mhc_pre.default(x, fn, scale, base, float(post_alpha),
                                              norm_weight)

    def fused_post_pre(x, residual, post_mix, res_mix, fn, scale, base, rms_eps, hc_eps,
                       hc_eps2, post_alpha, iters, n_splits=None, tile_n=None,
                       norm_weight=None, norm_eps=None):
        return torch.ops.vllm.mhc_fused_post_pre.default(x, residual, post_mix, res_mix,
                                                         fn, scale, base,
                                                         float(post_alpha), norm_weight)

    def post(hidden, residual, post_mix, res_mix):
        return torch.ops.vllm.mhc_post.default(hidden, residual, post_mix, res_mix)

    def hc_head(hidden, fn, scale, base, rms_eps, hc_eps):
        return torch.ops.vllm.hc_head_fused.default(hidden, fn, scale, base)

    dsv4.mhc_pre_broadcast_tilelang = pre_broadcast
    dsv4.mhc_pre_tilelang = pre
    dsv4.mhc_fused_post_pre_tilelang = fused_post_pre
    dsv4.mhc_post_tilelang = post
    dsv4.hc_head_fused_kernel_tilelang = hc_head


def apply_instance_stubs(model):
    """Replace the attention / FFN module forwards with the sparse-MLA / grouped-MoE stubs.

    NOTE: an instance-attribute ``forward`` does NOT receive ``self``
    (nn.Module._call_impl calls ``self.forward(*args)`` directly), so the stubs take the
    layer args only. Every DSv4 FFN (hash-MoE top-2 AND the "dense" 1-expert layer) runs
    the same w8a8 grouped/fused-MoE kernel family (vllm DeepseekV4MoE -> fused_moe
    kernels; the dense layer surfaces ``moe_forward_shared``), so one declining mechanism
    covers both."""
    _register_ops()

    def make_stub_attn(attn):
        def stub(positions, hidden_states, llama_4_scaling=None):
            return torch.ops.vllm.mla_sparse_attention.default(hidden_states, positions)
        return stub

    def stub_hash_moe(hidden_states, input_ids=None):
        return torch.ops.vllm.w8a8_grouped_moe.default(hidden_states, input_ids)

    for layer in model.model.layers:
        layer.attn.forward = make_stub_attn(layer.attn)
        layer.ffn.forward = stub_hash_moe


def apply_all(model):
    apply_mhc_stubs()
    apply_instance_stubs(model)
