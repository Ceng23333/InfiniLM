# QY MiniCPM5 bring-up

This runner targets the 16A3 BF16 checkpoint with two tensor-parallel ranks,
one static cache row, greedy decoding and no prefix reuse. It uses the current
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
- Prefill runs in 128-token chunks. Decode can use a captured one-token graph.
  Each request starts at offset zero. Both ranks must produce the same token.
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
bash backends/qy/serve.sh
```

Build in an empty prefix. The extension installation also writes to the
InfiniLM Python package, so never rebuild a checkout used by a live process.
For a separate serving container mount the built prefix read-only at the same
path. Only run the preflight checks when the pair is idle. The server listens
on loopback port 18193. The request timeout is one hour.

The operator profile includes public declarations for additional InfiniLM
models to allow linking the shared extension. It does not provide full QY kernel
coverage for those models. This path has no support for speculative decoding,
KV transfer, concurrent batches, non-greedy sampling or other TP sizes.
