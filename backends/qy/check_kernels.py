import torch
import torch.nn.functional as F
from infinilm.llm.model_runner.qy_ops import experts, load_ops

assert torch.cuda.device_count() == 2
load_ops()
torch.manual_seed(42)
ops = torch.ops.infinilm_qy
for rank in (0, 1):
    torch.cuda.set_device(rank)
    stream = torch.cuda.current_stream().cuda_stream
    for e, k in [(64, 6), (160, 16)]:
        h, d = 2048, 256
        bf = {"device": "cuda", "dtype": torch.bfloat16}
        a = torch.randn(e, 2 * d, h, **bf) * 0.02
        b = torch.randn(e, h, d, **bf) * 0.02
        for n in (1, 128):
            x = torch.randn(n, h, **bf)
            w = torch.ones(h, **bf)
            y = ops.rms(x, w, 1e-6, stream)
            torch.testing.assert_close(
                y.float(), F.rms_norm(x.float(), (h,), eps=1e-6), rtol=0.015, atol=0.01
            )
            logits = torch.randn(n, e, device="cuda")
            bias = torch.randn(e, device="cuda") * 0.05
            r = ops.route(logits, bias, k, 64, 3.66, stream)
            scores = logits.float().cpu().sigmoid()
            idx = (scores + bias.cpu()).topk(k).indices
            ref = scores.gather(1, idx)
            ref = ref / ref.sum(1, keepdim=True) * 3.66
            torch.testing.assert_close(r[1].cpu().long(), idx)
            torch.testing.assert_close(r[0].cpu(), ref, rtol=1e-4, atol=1e-5)
            print("route", rank, e, n, r[-1].item(), flush=True)
            out = experts(x, a, b, r).float().cpu()
            for i in {0, n - 1}:
                v = torch.zeros(h)
                for j, expert in enumerate(idx[i].tolist()):
                    g, u = (a[expert].float().cpu() @ x[i].float().cpu()).chunk(2)
                    v += (b[expert].float().cpu() @ (F.silu(g) * u)) * ref[i, j]
                err = ((out[i] - v).norm() / v.norm()).item()
                print("relative error", err, flush=True)
                assert err < 0.025
