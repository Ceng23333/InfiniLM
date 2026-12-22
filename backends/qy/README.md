# QY MiniCPM5 bring-up

This runner targets the 16A3 BF16 checkpoint with two tensor-parallel ranks,
one or more static cache rows, greedy decoding and no prefix reuse. It uses the current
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
- The static scheduler leases a separate KV row to each active request.
  Prefill handles one prompt at a time in 128-token chunks. Decode batches
  all ready leases. Completed or cancelled leases can be replaced before
  longer sequences finish. A prefill temporarily pauses other decodes.
- The KV page table and write slots are indexed by physical row. RoPE and
  attention lengths use the request's own token position. Decode captures
  one graph per batch size with replay inputs for row IDs and offsets.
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
QY_ROWS=4 bash backends/qy/serve.sh
```

Build in an empty prefix. The extension installation also writes to the
InfiniLM Python package, so never rebuild a checkout used by a live process.
For a separate serving container mount the built prefix read-only at the same
path. Only run the preflight checks when the pair is idle. The server listens
on loopback port 18193. The request timeout is one hour.

## Continuous batching

The launch script defaults to one row to preserve existing memory use.
Set `QY_ROWS=4` for the four-client configuration. The server flag that
controls static KV capacity is `--static-cache-capacity`. Each row reserves
a full context on both ranks. At 65,536 tokens this costs 896 MiB per rank
per row (28 layers, K and V, one local KV head of 128 BF16 values).
The graph count also grows with the row limit. Size the limit for available
memory. Static continuous decoding works independently of the paged scheduler's
mixed-prefill flag.

After the server is ready, run `python3 backends/qy/check_concurrency.py`
from the host. It compares seven serial and staggered requests, including
a page crossing, unequal output budgets and replacement of a short request
while a longer one remains active. Check the server's `QY first decode` and
`QY prefill` events for active widths and row reuse. Decode step counts are
cumulative by batch width. Multiply each count by its width for the number
of decoded tokens, then include the first token from each prefill.

The operator profile includes public declarations for additional InfiniLM
models to allow linking the shared extension. It does not provide full QY kernel
coverage for those models. This path has no support for speculative decoding,
KV transfer, mixed prefill and decode in one forward, non-greedy sampling or other TP sizes.
