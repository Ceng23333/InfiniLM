import torch
from flash_attn import flash_attn_varlen_func as va
from flash_attn import flash_attn_with_kvcache as fa

assert torch.cuda.device_count() == 2
torch.manual_seed(42)
cache = torch.zeros(128, 256, 1, 128, dtype=torch.bfloat16, device="cuda")
v = cache.clone()
table = torch.arange(128, dtype=torch.int32, device="cuda")[None, :]
for n, start in [(128, 0), (1, 128), (128, 129)]:
    q = torch.randn(1, n, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = q[:, :, :1].contiguous()
    cache.view(-1, 1, 128)[start : start + n].copy_(k[0])
    v.view(-1, 1, 128)[start : start + n].copy_(k[0])
    lens = torch.tensor([start + n], device="cuda", dtype=torch.int32)
    if n == 1:
        x = fa(q, cache, v, cache_seqlens=lens, block_table=table, causal=True)
    else:
        cuq = torch.tensor([0, n], device="cuda", dtype=torch.int32)
        cuk = torch.tensor([0, start + n], device="cuda", dtype=torch.int32)
        x = va(q[0], cache, v, cuq, cuk, n, start + n, block_table=table, causal=True)
    print(n, x.shape, x.float().norm(), cache.float().norm())
    ref = torch.nn.functional.scaled_dot_product_attention(
        q[0].float().cpu().transpose(0, 1),
        cache.view(-1, 1, 128)[: start + n].float().cpu().transpose(0, 1),
        v.view(-1, 1, 128)[: start + n].float().cpu().transpose(0, 1),
        attn_mask=torch.ones(n, start + n).tril(start).bool(),
    ).transpose(0, 1)
    error = (x.view_as(ref).float().cpu() - ref).norm() / ref.norm()
    print("relative error", error)
    assert error < 0.01
