from infinicore.lib import _infinicore
from infinicore.tensor import Tensor

RoPEAlgo = _infinicore.RoPEAlgo


def _unwrap(value):
    return value._underlying


def add(input, other, *, out=None):
    if out is None:
        return Tensor(_infinicore.add(_unwrap(input), _unwrap(other)))
    _infinicore.add_(_unwrap(out), _unwrap(input), _unwrap(other))
    return out


def cat(tensors, dim=0, *, out=None):
    underlying = [_unwrap(tensor) for tensor in tensors]
    if out is None:
        return Tensor(_infinicore.cat(underlying, dim))
    _infinicore.cat_(_unwrap(out), underlying, dim)
    return out


def matmul(input, other, *, alpha=1.0, out=None):
    if out is None:
        return Tensor(_infinicore.matmul(_unwrap(input), _unwrap(other), alpha))
    _infinicore.matmul_(_unwrap(out), _unwrap(input), _unwrap(other), alpha)
    return out


def linear(input, weight, bias=None, *, alpha=1.0, out=None):
    raw_bias = None if bias is None else _unwrap(bias)
    if out is None:
        return Tensor(
            _infinicore.linear(_unwrap(input), _unwrap(weight), raw_bias, alpha)
        )
    _infinicore.linear_(_unwrap(out), _unwrap(input), _unwrap(weight), raw_bias, alpha)
    return out


def embedding(input, weight, *, out=None):
    if out is None:
        return Tensor(_infinicore.embedding(_unwrap(input), _unwrap(weight)))
    _infinicore.embedding_(_unwrap(out), _unwrap(input), _unwrap(weight))
    return out


def rms_norm(input, weight, epsilon=1e-5, *, out=None):
    if out is None:
        return Tensor(_infinicore.rms_norm(_unwrap(input), _unwrap(weight), epsilon))
    _infinicore.rms_norm_(_unwrap(out), _unwrap(input), _unwrap(weight), epsilon)
    return out


def rope(x, pos, sin_table, cos_table, algo, *, out=None):
    """Apply rotary position embeddings with the specified rotation algorithm."""
    arguments = (
        _unwrap(x),
        _unwrap(pos),
        _unwrap(sin_table),
        _unwrap(cos_table),
        algo,
    )
    if out is None:
        return Tensor(_infinicore.rope(*arguments))
    _infinicore.rope_(_unwrap(out), *arguments)
    return out


def causal_softmax(input, *, out=None):
    if out is None:
        return Tensor(_infinicore.causal_softmax(_unwrap(input)))
    _infinicore.causal_softmax_(_unwrap(out), _unwrap(input))
    return out


def silu(input, *, out=None):
    if out is None:
        return Tensor(_infinicore.silu(_unwrap(input)))
    _infinicore.silu_(_unwrap(out), _unwrap(input))
    return out


def silu_and_mul(input, *, out=None):
    if out is None:
        return Tensor(_infinicore.silu_and_mul(_unwrap(input)))
    _infinicore.silu_and_mul_(_unwrap(out), _unwrap(input))
    return out


def random_sample(logits, random_val, topp, topk, temperature, *, out=None):
    arguments = (_unwrap(logits), random_val, topp, topk, temperature)
    if out is None:
        return Tensor(_infinicore.random_sample(*arguments))
    _infinicore.random_sample_(_unwrap(out), *arguments)
    return out


def mul(input, other, *, out=None):
    if out is None:
        return Tensor(_infinicore.mul(_unwrap(input), _unwrap(other)))
    _infinicore.mul_(_unwrap(out), _unwrap(input), _unwrap(other))
    return out


def mul_scalar(input, alpha, *, out=None):
    if out is None:
        return Tensor(_infinicore.mul_scalar(_unwrap(input), alpha))
    _infinicore.mul_scalar_(_unwrap(out), _unwrap(input), alpha)
    return out


def rotary_embedding(positions, query, key, cos_sin_cache, head_size, is_neox,
                     rope_dim_offset=0, inverse=False):
    """In-place RoPE on `query` (and optional `key`) from a fused cos_sin cache.

    `is_neox=True` selects the GPT-NeoX half-rotation style (Qwen3-family);
    `is_neox=False` selects the GPT-J interleaved style. Returns `query` when
    `key` is None, else the (query, key) pair.
    """
    raw_key = None if key is None else _unwrap(key)
    _infinicore.rotary_embedding_(
        _unwrap(positions),
        _unwrap(query),
        raw_key,
        _unwrap(cos_sin_cache),
        head_size,
        is_neox,
        rope_dim_offset,
        inverse,
    )
    return query if key is None else (query, key)


def mha_kvcache(q, k_cache, v_cache, seqlens_k, block_table, scale,
                alibi_slopes=None, *, out=None):
    """Flash-attention KV-cache decode over a paged KV cache (M15 E2).

    q [B, Tq, H, D]; k/v caches [NB, BS, KVH, D] (paged layout);
    seqlens_k [B] int32 = total KV length per request;
    block_table [B, max_blocks] int32; scale = 1/sqrt(head_size).
    """
    raw_alibi = None if alibi_slopes is None else _unwrap(alibi_slopes)
    arguments = (
        _unwrap(q),
        _unwrap(k_cache),
        _unwrap(v_cache),
        _unwrap(seqlens_k),
        _unwrap(block_table),
        raw_alibi,
        scale,
    )
    if out is None:
        return Tensor(_infinicore.mha_kvcache(*arguments))
    _infinicore.mha_kvcache_(_unwrap(out), *arguments)
    return out
