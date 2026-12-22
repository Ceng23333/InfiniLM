# QY MiniCPM5 bring-up

This runner targets the 16A3 BF16 checkpoint with two tensor-parallel ranks,
paged or static KV storage, greedy decoding and no prefix reuse. It uses the current
InfiniLM server, processor interface, scheduler and model runner. It is specific
to the gated-attention, 160-expert configuration checked in `QyMiniCPM`.

## Components

- InfiniRT selects QY devices. InfiniOps supplies RMSNorm, sigmoid routing,
  alignment, SiLU and expert reduction. The torch bridge links against these
  kernels, including implementation headers from the matching source tree.
- The worker uses the image's PyTorch linear layers, FlashAttention paged KV
  kernels, the vendor `_dl_C` fused expert projection op, and torch.distributed
  NCCL. Each worker checks a BF16 reduction before loading the model.
  A separate native InfiniCCL smoke test lives in the Core tree. The server
  does not use that native collective path.
- The paged scheduler uses the current InfiniLM BlockManager to allocate
  and reclaim physical pages. Decode requests lead a mixed scheduling step.
  The runner executes their batched decode and then the scheduled prompt
  chunks in order. A chunk may use multiple 128-token FlashAttention calls.
- Physical write slots come from each request's slot mapping. The runner
  checks every write against its block table before dispatch to either
  rank. Position IDs and attention lengths are logical sequence offsets.
  Decode graphs capture one shape per width and copy new slot IDs, lengths
  and page tables into fixed input buffers on every replay.
- Both ranks must return the same ordered token vector. QY GEMM and GEMV
  can round differently. Decode keeps dense projections row-wise for serial
  reproducibility, batching attention, MoE dispatch and TP reductions.
- The processor loads the serialized byte-level tokenizer and the checkpoint
  chat template directly to preserve whitespace and special tokens.

## Build and run

Use fresh, dedicated checkouts in `/work/InfiniLM` and `/work/InfiniCore`,
including pinned sources for InfiniRT, InfiniOps and InfiniCCL, plus the
InfiniLM json and spdlog dependencies. Use the Denglin SDK image `434bf325000a`
with dlrt, 16 GiB shared memory, and both DL_DEVICES and DENGLIN_DEVICES set to
`2,3` at container creation. Only physical GPU nodes 2 and 3 should be visible.
The image uses bash as its entrypoint. Use `-lc` for the command. When the
SDK needs the shared memory alias, link `/dev/dl-shmem` to `/dev/dlgpu-shm`
inside this container. Provision xmake on PATH, xxhash in /deps, and mount the
checkpoint read-only at /model.

```bash
cd /work/InfiniLM
export INFINI_ROOT=/work/infini-root-qy PYTHONPATH=/work/InfiniLM/python:/deps
export PATH=/opt/xmk/bin:$PATH
bash backends/qy/build.sh
bash backends/qy/check.sh
python3 backends/qy/check_batch_contracts.py
python3 backends/qy/check_paged.py
QY_CACHE=paged QY_ROWS=4 QY_BLOCKS=512 bash backends/qy/serve.sh
```

Build in an empty prefix. The extension installation also writes to the
InfiniLM Python package, so never rebuild a checkout used by a live process.
For a separate serving container mount the built prefix read-only at the same
path. Only run the preflight checks when the pair is idle. The server listens
on loopback port 18193. The request timeout is one hour.

## Continuous batching

The launch script defaults to four clients with a shared pool of 512
blocks of 256 tokens. With 28 layers, one local KV head, head dimension
128 and BF16 K and V, the pool costs 1,792 MiB per rank. The scheduler
admits requests against the total prompt plus generation budget and
the model's position limit. This configuration holds 131,072 tokens
across active sequences. Set `QY_BLOCKS` to tune the pool.

Paged mode enables mixed scheduling with 256-token prompt chunks. Active
decoders can advance between chunks. Prefill and decode use separate
attention calls within a mixed step. Prefix caching is disabled for the
serial comparison. Use `QY_CACHE=static QY_ROWS=1` for the earlier
single-request configuration. The standard server flag that controls
static capacity is `--static-cache-capacity`; paged mode uses
`--max-batch-size`. The graph count grows with the concurrency limit.

After the server is ready, run `python3 backends/qy/check_concurrency.py`
from the host. It compares seven serial and staggered requests, including
a page crossing, unequal output budgets and replacement of a short request
while a longer one remains active. Check the server's `QY first decode` and
`QY prefill` events for active widths and page assignments. Decode step counts are
cumulative by batch width. Multiply each count by its width for the number
of decoded tokens, then include the first token from each prefill.

The operator profile includes public declarations for additional InfiniLM
models to allow linking the shared extension. It does not provide full QY kernel
coverage for those models. This path has no support for speculative decoding,
KV transfer, non-greedy sampling or other TP sizes.
