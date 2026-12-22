import os

import torch
import torch.distributed as dist

rank = int(os.getenv("LOCAL_RANK"))
assert torch.cuda.device_count() == 2
torch.cuda.set_device(rank)
a = torch.empty(4 * 1024**3, dtype=torch.uint8, device="cuda").zero_()
torch.cuda.synchronize()
print(
    rank, torch.cuda.get_device_properties(rank), torch.cuda.mem_get_info(), flush=True
)
del a
dist.init_process_group("nccl")
x = torch.full((2048,), rank + 1, dtype=torch.bfloat16, device="cuda")
dist.all_reduce(x)
assert x.eq(3).all()
print(rank, "allreduce pass")
dist.destroy_process_group()
