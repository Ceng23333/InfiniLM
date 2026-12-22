#!/usr/bin/env bash
# Run with exclusive access to the pair, before launching the server.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${INFINI_ROOT:?Select the QY install prefix}"
[[ "$DL_DEVICES" == 2,3 && "$DENGLIN_DEVICES" == 2,3 ]]
[[ -c /dev/dlgpu2 && -c /dev/dlgpu3 && ! -e /dev/dlgpu0 && ! -e /dev/dlgpu1 ]]
export OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:${CUDA_HOME:-/usr/local/dlgpu/sdk}/lib:/usr/local/lib/python3.12/dist-packages/torch/lib:${LD_LIBRARY_PATH:-}"
if [[ -d "$INFINI_ROOT/build/InfiniRT" ]]; then
    ctest --test-dir "$INFINI_ROOT/build/InfiniRT" --output-on-failure
fi
timeout 90 python3 -m torch.distributed.run --master-port 29863 --nproc-per-node 2 backends/qy/check_tp.py
python3 backends/qy/check_kernels.py
python3 backends/qy/check_attention.py
python3 backends/qy/check_model.py graph
