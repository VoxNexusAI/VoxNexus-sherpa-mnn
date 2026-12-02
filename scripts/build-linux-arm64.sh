#!/usr/bin/env bash
# Copyright (c) 2026 VoxNexus
# Licensed under the Apache License, Version 2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/linux-arm64}"
SDK_DIR="${SDK_DIR:-${OUT_DIR}/sdk}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"

PREFIX_MAP_FLAGS="-ffile-prefix-map=${REPO_ROOT}=. -ffile-prefix-map=${OUT_DIR}=. -ffile-prefix-map=${HOME:-/root}=. -ffile-prefix-map=/tmp=. -g0"
NOEXECSTACK_LD_FLAGS="-Wl,-z,noexecstack"

COMMON_MNN_FLAGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}"
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}"
  -DCMAKE_ASM_FLAGS="-Wa,--noexecstack"
  -DCMAKE_SHARED_LINKER_FLAGS="${NOEXECSTACK_LD_FLAGS}"
  -DCMAKE_EXE_LINKER_FLAGS="${NOEXECSTACK_LD_FLAGS}"
  -DMNN_SEP_BUILD=OFF
  -DMNN_BUILD_TOOLS=OFF
  -DMNN_BUILD_DEMO=OFF
  -DMNN_BUILD_QUANTOOLS=OFF
  -DMNN_EVALUATION=OFF
  -DMNN_BUILD_CONVERTER=OFF
  -DMNN_BUILD_TRAIN=OFF
  -DMNN_LOW_MEMORY=ON
  -DMNN_ARM82=ON
  -DMNN_SME2=OFF
  -DMNN_OPENCL=OFF
  -DMNN_VULKAN=OFF
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
)

mkdir -p "${OUT_DIR}" "${SDK_DIR}/lib" "${SDK_DIR}/include" "${SDK_DIR}/bin"

echo "=== [1/4] Building MNN 3.6.2 static (libMNN.a) for linux-arm64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-static-build" \
  "${COMMON_MNN_FLAGS[@]}" \
  -DMNN_BUILD_SHARED_LIBS=OFF \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/mnn-static-install"
cmake --build "${OUT_DIR}/mnn-static-build" -j "${JOBS}"

echo "=== [2/4] Building MNN 3.6.2 shared (libMNN.so) for linux-arm64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-shared-build" \
  "${COMMON_MNN_FLAGS[@]}" \
  -DMNN_BUILD_SHARED_LIBS=ON \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/mnn-shared-install"
cmake --build "${OUT_DIR}/mnn-shared-build" -j "${JOBS}"
MNN_SO_DIR="$(dirname "$(find "${OUT_DIR}/mnn-shared-build" -name "libMNN.so*" | head -n 1)")"
MNN_A_PATH="$(find "${OUT_DIR}/mnn-static-build" -name "libMNN.a" | head -n 1)"
mkdir -p "${OUT_DIR}/mnn-shared-install/lib" "${OUT_DIR}/mnn-shared-install/include"
cp -a "${MNN_SO_DIR}/libMNN.so"* "${OUT_DIR}/mnn-shared-install/lib/"
cp -R "${REPO_ROOT}/third_party/MNN/include/MNN" "${OUT_DIR}/mnn-shared-install/include/"

echo "=== [3/4] Building sherpa-mnn shared + static SDK for linux-arm64 ==="
mkdir -p "${OUT_DIR}/sherpa-build"
if [[ -n "${DEPS_CACHE_DIR:-}" && -d "${DEPS_CACHE_DIR}" ]]; then
  cp -f "${DEPS_CACHE_DIR}"/*.tar.gz "${OUT_DIR}/sherpa-build/" 2>/dev/null || true
fi

cmake -S "${REPO_ROOT}/sherpa-mnn" -B "${OUT_DIR}/sherpa-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_SHARED_LINKER_FLAGS="${NOEXECSTACK_LD_FLAGS}" \
  -DCMAKE_EXE_LINKER_FLAGS="${NOEXECSTACK_LD_FLAGS}" \
  -DCMAKE_INSTALL_RPATH='$ORIGIN' \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF \
  -DBUILD_SHARED_LIBS=ON \
  -DSHERPA_MNN_ENABLE_C_API=ON \
  -DSHERPA_MNN_ENABLE_JNI=OFF \
  -DSHERPA_MNN_ENABLE_TTS=OFF \
  -DSHERPA_MNN_ENABLE_SPEAKER_DIARIZATION=OFF \
  -DSHERPA_MNN_ENABLE_BINARY=OFF \
  -DSHERPA_MNN_BUILD_C_API_EXAMPLES=OFF \
  -DSHERPA_MNN_ENABLE_TESTS=OFF \
  -DSHERPA_MNN_ENABLE_CHECK=OFF \
  -DSHERPA_MNN_ENABLE_PORTAUDIO=OFF \
  -DSHERPA_MNN_ENABLE_WEBSOCKET=OFF \
  -DSHERPA_MNN_LINK_LIBSTDCPP_STATICALLY=OFF \
  -DMNN_LIB_DIR="${OUT_DIR}/mnn-shared-install" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/sherpa-install"
cmake --build "${OUT_DIR}/sherpa-build" -j "${JOBS}"
cmake --install "${OUT_DIR}/sherpa-build"

cp -a "${OUT_DIR}/mnn-shared-install/lib/libMNN.so"* "${SDK_DIR}/lib/"
cp -f "${MNN_A_PATH}" "${SDK_DIR}/lib/libMNN.a"
cp -a "${OUT_DIR}/sherpa-install/lib/"*.so* "${SDK_DIR}/lib/"
cp -f "${OUT_DIR}/sherpa-build/lib/"*.a "${SDK_DIR}/lib/"
cp -R "${OUT_DIR}/mnn-shared-install/include/MNN" "${SDK_DIR}/include/"
cp -R "${OUT_DIR}/sherpa-install/include/sherpa-mnn" "${SDK_DIR}/include/"

if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "${SDK_DIR}/lib/"*.so* || true
  for ar_f in "${SDK_DIR}/lib/"*.a; do
    strip --strip-debug "${ar_f}" 2>/dev/null || true
  done
fi

echo "=== [4/4] Building voxnexus-sherpa-mnn-cli & minimal example for linux-arm64 ==="
cmake -S "${REPO_ROOT}" -B "${OUT_DIR}/cli-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_EXE_LINKER_FLAGS="${NOEXECSTACK_LD_FLAGS}" \
  -DVOXNEXUS_SDK_DIR="${SDK_DIR}" \
  -DVOXNEXUS_BUILD_CLI=ON \
  -DVOXNEXUS_BUILD_EXAMPLES=ON \
  -DCMAKE_INSTALL_PREFIX="${SDK_DIR}"
cmake --build "${OUT_DIR}/cli-build" -j "${JOBS}"
cmake --install "${OUT_DIR}/cli-build"

if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "${SDK_DIR}/bin/voxnexus-sherpa-mnn-cli" || true
fi

mkdir -p "${SDK_DIR}/examples/c-api-minimal"
cp -f "${REPO_ROOT}/examples/c-api-minimal/CMakeLists.txt" \
      "${REPO_ROOT}/examples/c-api-minimal/README.md" \
      "${REPO_ROOT}/examples/c-api-minimal/main.c" \
      "${SDK_DIR}/examples/c-api-minimal/"
if [[ -d "${REPO_ROOT}/licenses" ]]; then
  mkdir -p "${SDK_DIR}/licenses"
  cp -R "${REPO_ROOT}/licenses/"* "${SDK_DIR}/licenses/"
fi
cp -f "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${REPO_ROOT}/README.md" "${SDK_DIR}/"
echo "=== Linux arm64 SDK & CLI ready at: ${SDK_DIR} ==="
