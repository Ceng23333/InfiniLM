"""Denglin BF16 inference kernels for the QY tensor-parallel runner."""
import importlib.util
from pathlib import Path

import torch


def load_ops():
    root = Path(importlib.util.find_spec("vllm").origin).parent
    torch.ops.load_library(str(next(root.glob("_dl_C.*so"))))
    torch.ops.load_library(str(Path(__file__).resolve().parents[2] / "_lib/libinfinilm_qy.so"))


def experts(x, w13, w2, routing, block=64):
    weights, ids, sorted_ids, expert_ids, count = routing
    m, k = ids.shape
    # The vendor direct kernel for small batches selects its path by metadata size.
    if ids.numel() <= 16 * w13.size(0):
        sorted_ids, expert_ids = sorted_ids[:1], expert_ids[:1]
    stream = torch.cuda.current_stream().cuda_stream
    if (w13.shape != (w2.size(0), 2*w2.size(2), x.size(1))
            or x.shape != (m, w2.size(1)) or not all(
                t.is_contiguous() and t.device == x.device and t.dtype == torch.bfloat16
                for t in (x, w13, w2))):
        raise ValueError("Invalid TP expert shard")
    def project(a, w, down):
        top = 1 if down else k
        y = a.new_empty((m, k, w.size(1)))
        torch.ops._dl_C.invoke_fused_moe_opt(
            a, w, y.view(-1, top, w.size(1)), None, None, None,
            weights.view(-1, top), ids.view(-1, top), sorted_ids, expert_ids, count,
            down, top, block, 64, 32, False, False, False, False, [], m,
        )
        return y

    intermediate = project(x, w13, False)
    activated = torch.ops.infinilm_qy.activate(intermediate.flatten(0, 1), stream)
    return torch.ops.infinilm_qy.combine(project(activated, w2, True), stream)
