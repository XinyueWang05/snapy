#!/bin/bash
# build_driver.sh <name> : compile gcm_bench.cpp into ./gcm_bench.<name> against one snapy CUDA build.
#   SNAPY_SRC   snapy source tree (default: two levels up from this directory)
#   SNAPY_BUILD its CMake build dir with lib/libsnap_release.so, lib/libsnap_cuda_release.so (default: $SNAPY_SRC/build)
#   PYTHON      the python of the env with torch, kintera, pyharp, pydisort, commux, pinc (default: python)
#   CUDA_HOME   CUDA toolkit (default: /usr/local/cuda); NETCDF_LIB libnetcdf.so (default: from nc-config, else /usr/lib64)
set -e
name=$1; [ -n "$name" ] || { echo "usage: $0 <name>"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${SNAPY_SRC:-$(cd "$HERE/../.." && pwd)}; B=${SNAPY_BUILD:-$SRC/build}
PY=${PYTHON:-python}; SP=$($PY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
CU=${CUDA_HOME:-/usr/local/cuda}; CUL=$CU/targets/x86_64-linux/lib
NC=${NETCDF_LIB:-$( (nc-config --libdir 2>/dev/null || echo /usr/lib64) | head -1)/libnetcdf.so}
c++ -DUSE_NVTX -DYAML_CPP_STATIC_DEFINE -D_GLIBCXX_USE_CXX11_ABI=1 -DHAVE_EXEC \
  -I$B/_deps/fmt-src/include -I$B/_deps/yaml-cpp-src/include -I$B/_deps/eigen-src -I$B -I$SP/kintera -I$SRC \
  -I$SP/pyharp -I$SP/torch/include -I$SP/torch/include/torch/csrc/api/include -isystem $SP/commux/include \
  -isystem $CU/targets/x86_64-linux/include -O3 -std=c++17 "$HERE/gcm_bench.cpp" -o "$HERE/gcm_bench.$name" \
  -Wl,-rpath,$SP/pyharp.libs:$B/lib:$SP/pydisort/lib:$SP/pyharp/lib:$SP/kintera/lib:$SP/pinc/lib:$SP/torch/lib:$SP/commux/lib:$CUL \
  $B/lib/libsnap_release.so $B/lib/libsnap_cuda_release.so $SP/pydisort/lib/libdisort_release.so \
  $SP/pyharp/lib/libharp_release.so $SP/kintera/lib/libkintera_release.so $NC $SP/pinc/lib/libpinc.so \
  $SP/torch/lib/libtorch.so $SP/torch/lib/libtorch_cpu.so $SP/torch/lib/libc10.so $B/lib/libfmt.a $B/lib/libyaml-cpp.a \
  $SP/commux/lib/libcommux.so $SP/commux/lib/libcommux_cuda.so $CUL/libcudart.so -ldl \
  $SP/kintera/lib/libkintera_cuda_release.so -Wl,--no-as-needed $SP/torch/lib/libtorch_cuda.so $SP/torch/lib/libc10_cuda.so
echo "built $HERE/gcm_bench.$name"
