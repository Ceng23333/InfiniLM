#!/usr/bin/env bash
set -e
cd /work/InfiniLM
export OMP_NUM_THREADS=2 INFINILM_SERVER_REQUEST_TIMEOUT=3600
export LD_LIBRARY_PATH=/work/infini-root-qy/lib:/usr/local/dlgpu/sdk/lib:/usr/local/lib/python3.12/dist-packages/torch/lib:$LD_LIBRARY_PATH
test "$DL_DEVICES" = "2,3" && test "$DENGLIN_DEVICES" = "2,3" || exit 1
test -e /dev/dlgpu2 && test -e /dev/dlgpu3 && ! test -e /dev/dlgpu0 && ! test -e /dev/dlgpu1 || exit 1
rows=${QY_ROWS:-4}
case ${QY_CACHE:-paged} in
    paged)
        cache=(--enable-paged-attn --num-blocks "${QY_BLOCKS:-512}" --block-size 256
               --enable-mixed-batching --chunked-prefill-size 256)
        ;;
    static)
        cache=(--static-cache-capacity "$rows")
        ;;
    *) echo "QY_CACHE must be paged or static" >&2; exit 2 ;;
esac
exec python3 -u -m infinilm.server.inference_server \
    --model /model --device qy --tp 2 --dtype bfloat16 \
    --max-batch-size "$rows" "${cache[@]}" --max-cache-len 65536 \
    --disable-prefix-caching --enable-graph --master-port 29865 \
    --tool-call-parser minicpm5 --host 127.0.0.1 --port 18193 \
    --temperature 0 --top-k 1
