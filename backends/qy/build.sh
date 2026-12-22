#!/usr/bin/env bash
# Run from a dedicated checkout inside the QY SDK image. Build only, no GPU calls.
set -euo pipefail
cd "$(dirname "$0")/../.."
lm=$PWD
core=$(realpath "${INFINI_CORE_SOURCE:-../InfiniCore}")
: "${INFINI_ROOT:?Select an empty, private install directory}"
mkdir -p "$INFINI_ROOT"
export INFINI_ROOT=$(realpath "$INFINI_ROOT")
if [[ -n $(ls -A "$INFINI_ROOT") || $(basename "$INFINI_ROOT") == infini-root ]]; then
    echo "Refusing a shared or nonempty install directory" >&2
    exit 1
fi
export QY_ROOT=${QY_ROOT:-/usr/local/dlgpu}
export CUDA_HOME=$QY_ROOT/sdk
export XMAKE_ROOT=y XMAKE_STATS=false
torch=$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent)')
export PYBIND11_INCLUDE=$torch/include
export PYTHON_INCLUDE_DIR=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
export LD_LIBRARY_PATH=$INFINI_ROOT/lib:$CUDA_HOME/lib:$torch/lib:${LD_LIBRARY_PATH:-}
jobs=${JOBS:-8}
build=$INFINI_ROOT/build
build_one() {
    local component=$1
    shift
    cmake -S "$core/submodules/$component" -B "$build/$component" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
        -DWITH_QY=ON -DQY_ROOT="$QY_ROOT" -DAUTO_DETECT_DEVICES=OFF "$@"
    cmake --build "$build/$component" --parallel "$jobs"
    cmake --install "$build/$component"
}
build_one InfiniRT -DWITH_CPU=ON -DINFINI_RT_BUILD_TESTING=ON
build_one InfiniOps -DINFINI_RT_ROOT="$INFINI_ROOT" -DWITH_CPU=OFF \
    -DWITH_TORCH=OFF -DWITH_LINKED=OFF -DWITH_TRITON=OFF \
    -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON -DGENERATE_PYTHON_BINDINGS=OFF \
    -DINFINI_OPS_OPS=scripts/configs/infiniops_ops_qy_infinilm.json \
    -DNLOHMANN_JSON_INCLUDE_DIR="$lm/third_party/json/single_include"
# The inference worker uses torch.distributed for TP. The main extension
# also links InfiniCCL for its standard C++ communication group.
build_one InfiniCCL -DWITH_OMPI=ON -DWITH_NCCL=OFF -DBUILD_EXAMPLES=OFF
xmake f -y -m release --cxx11-abi=1
xmake -j "$jobs" _infinilm
xmake install infinilm_runtime
xmake install _infinilm
out=python/infinilm/_lib/libinfinilm_qy.so
tmp=$(mktemp "$out.XXXXXX")
trap 'rm -f "$tmp"' EXIT
g++ -std=c++17 -O2 -shared -fPIC -I"$torch/include" -I"$INFINI_ROOT/include" \
    -I"$CUDA_HOME/include" -I"$core/submodules/InfiniOps/src" \
    -o "$tmp" backends/qy/ops.cc -L"$INFINI_ROOT/lib" -linfiniops -linfinirt \
    -L"$torch/lib" -ltorch_cpu -lc10
chmod 755 "$tmp"
mv "$tmp" "$out"
