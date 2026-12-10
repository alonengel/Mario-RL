#!/usr/bin/env bash
# Build NeSLE's GPU module (nesle._cuda_core) for an AMD card on Windows, with the HIP compiler that ships
# inside the ROCm training venv (pip package rocm-sdk-core 10.1.0: clang 24, HIP 7.16). No AMD HIP SDK
# installer and no admin rights. Nothing is installed into the venv: the result is one .pyd placed next
# to a copy of NeSLE's python package, used through PYTHONPATH.
#
# Before this script (git bash):
#   1. git clone https://github.com/hbofz/NeSLE src && git -C src checkout 5264dff
#      git -C src apply nesle-mario-rl.patch            # from public/project/gpu-env/ (branch baruh/gpu-env)
#   2. mkdir hip && cp -r src/cpp hip/cpp && mkdir -p hip/pkg && cp -r src/src/nesle hip/pkg/nesle
#   3. AMD's converter over the GPU sources (it is in the venv too):
#        H=$SDK/libexec/hipify/hipify-perl
#        for f in $(find hip/cpp/src/cuda hip/cpp/bindings/cuda_module.cu hip/cpp/include/nesle/cuda -type f) \
#                 hip/cpp/include/nesle/cpu.hpp; do perl $H -inplace $f; done
#   4. git apply --directory=hip hand-edits-after-hipify.patch     # 6 lines, see the patch
#   5. pybind11 headers into a side folder: python -m pip install --no-deps --target pydeps pybind11
#
# Set the three paths below, then: bash build_nesle_hip.sh -Wno-ignored-attributes
set -u
PORT=/path/to/work-folder                                   # holds hip/, pydeps/
SDK=/path/to/venv/Lib/site-packages/_rocm_sdk_core          # the ROCm SDK inside the venv
PYBASE=/path/to/base-python                                 # the venv's base interpreter (has Include/ and libs/)

CLANG="$SDK/lib/llvm/bin/clang++.exe"
OUT="$PORT/hip/pkg/nesle/_cuda_core.cp314-win_amd64.pyd"
B="$PORT/build"
mkdir -p "$B"
cd "$PORT/hip" || exit 1

INC=(-I"$PORT/hip/cpp/include" -I"$PORT/pydeps/pybind11/include" -I"$PYBASE/Include" -I"$SDK/include")
COMMON=(-std=c++20 -O3 -fms-extensions -fms-compatibility -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX "$@")
HIPF=(-x hip --offload-arch=gfx1100 --rocm-path="$SDK" --hip-path="$SDK" --rocm-device-lib-path="$SDK/lib/llvm/amdgcn/bitcode")

echo "== kernels.cu";     "$CLANG" "${HIPF[@]}" "${COMMON[@]}" "${INC[@]}" -c cpp/src/cuda/kernels.cu -o "$B/kernels.obj" || exit 11
echo "== cuda_module.cu"; "$CLANG" "${HIPF[@]}" "${COMMON[@]}" "${INC[@]}" -c cpp/bindings/cuda_module.cu -o "$B/cuda_module.obj" || exit 12
echo "== rom.cpp";        "$CLANG" "${COMMON[@]}" "${INC[@]}" -c cpp/src/rom.cpp -o "$B/rom.obj" || exit 13
echo "== link"
"$CLANG" -shared -fuse-ld=lld --hip-link --rocm-path="$SDK" --hip-path="$SDK" \
    "$B/kernels.obj" "$B/cuda_module.obj" "$B/rom.obj" \
    "$PYBASE/libs/python314.lib" -o "$OUT" || exit 14
rm -f "${OUT%.pyd}.lib" "${OUT%.pyd}.exp"
echo "built $OUT"
# Use: PYTHONPATH=<PORT>/hip/pkg, and import torch before nesle._cuda_core (torch loads amdhip64_7.dll,
# which the module links against). gfx1100 = RX 7900 XTX; another card needs its own --offload-arch.
