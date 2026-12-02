#!/usr/bin/env bash
# Copyright (c) 2026 VoxNexus
# Licensed under the Apache License, Version 2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/macos-x64}"
SDK_DIR="${SDK_DIR:-${OUT_DIR}/sdk}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 8)}"

mkdir -p "${OUT_DIR}" "${SDK_DIR}/lib" "${SDK_DIR}/include" "${SDK_DIR}/bin" "${SDK_DIR}/examples"
REPO_ROOT_REAL="$(cd "${REPO_ROOT}" && pwd -P)"
OUT_DIR_REAL="$(cd "${OUT_DIR}" && pwd -P)"

PREFIX_MAP_FLAGS="-ffile-prefix-map=${REPO_ROOT}=. -ffile-prefix-map=${REPO_ROOT_REAL}=. -ffile-prefix-map=${OUT_DIR}=. -ffile-prefix-map=${OUT_DIR_REAL}=. -ffile-prefix-map=${HOME:-/root}=. -ffile-prefix-map=/private/tmp=. -ffile-prefix-map=/tmp=. -g0"

COMMON_MNN_FLAGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DCMAKE_SYSTEM_PROCESSOR=x86_64
  -DARCHS=x86_64
  -DCMAKE_OSX_ARCHITECTURES=x86_64
  -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}"
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}"
  -DCMAKE_ASM_FLAGS="${PREFIX_MAP_FLAGS}"
  -DMNN_SEP_BUILD=OFF
  -DMNN_BUILD_TOOLS=OFF
  -DMNN_BUILD_DEMO=OFF
  -DMNN_BUILD_QUANTOOLS=OFF
  -DMNN_EVALUATION=OFF
  -DMNN_BUILD_CONVERTER=OFF
  -DMNN_BUILD_TRAIN=OFF
  -DMNN_LOW_MEMORY=ON
  -DMNN_ARM82=OFF
  -DMNN_SME2=OFF
  -DMNN_USE_SSE=ON
  -DMNN_AVX2=ON
  -DMNN_AVX512=ON
  -DMNN_METAL=OFF
  -DMNN_METAL_TENSOR=OFF
  -DMNN_COREML=OFF
  -DMNN_OPENCL=OFF
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
)

echo "=== [1/4] Building MNN 3.6.2 static (libMNN.a) for macos-x64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-static-build" \
  "${COMMON_MNN_FLAGS[@]}" \
  -DMNN_BUILD_SHARED_LIBS=OFF \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/mnn-static-install"
cmake --build "${OUT_DIR}/mnn-static-build" -j "${JOBS}"

echo "=== [2/4] Building MNN 3.6.2 shared (libMNN.dylib) for macos-x64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-shared-build" \
  "${COMMON_MNN_FLAGS[@]}" \
  -DMNN_BUILD_SHARED_LIBS=ON \
  -DCMAKE_INSTALL_NAME_DIR="@rpath" \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/mnn-shared-install"
cmake --build "${OUT_DIR}/mnn-shared-build" -j "${JOBS}"
cmake --install "${OUT_DIR}/mnn-shared-build"
install_name_tool -id "@rpath/libMNN.dylib" "${OUT_DIR}/mnn-shared-install/lib/libMNN.dylib"

echo "=== [3/4] Building sherpa-mnn shared + static SDK for macos-x64 ==="
mkdir -p "${OUT_DIR}/sherpa-build"
if [[ -n "${DEPS_CACHE_DIR:-}" && -d "${DEPS_CACHE_DIR}" ]]; then
  cp -f "${DEPS_CACHE_DIR}"/*.tar.gz "${OUT_DIR}/sherpa-build/" 2>/dev/null || true
fi

cmake -S "${REPO_ROOT}/sherpa-mnn" -B "${OUT_DIR}/sherpa-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_SYSTEM_PROCESSOR=x86_64 \
  -DCMAKE_OSX_ARCHITECTURES=x86_64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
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

# Stage unified SDK (both .dylib and .a + headers)
cp -f "${OUT_DIR}/mnn-shared-install/lib/libMNN.dylib" "${SDK_DIR}/lib/"
cp -f "${OUT_DIR}/mnn-static-build/libMNN.a" "${SDK_DIR}/lib/"
cp -f "${OUT_DIR}/sherpa-install/lib/"*.dylib "${SDK_DIR}/lib/"
cp -f "${OUT_DIR}/sherpa-build/lib/"*.a "${SDK_DIR}/lib/"
for dylib_f in "${SDK_DIR}/lib/"*.dylib; do
  install_name_tool -delete_rpath "${OUT_DIR}/mnn-shared-install/lib" "${dylib_f}" 2>/dev/null || true
  install_name_tool -delete_rpath "${OUT_DIR_REAL}/mnn-shared-install/lib" "${dylib_f}" 2>/dev/null || true
  if [[ "$(basename "${dylib_f}")" != "libMNN.dylib" ]]; then
    install_name_tool -add_rpath "@loader_path" "${dylib_f}" 2>/dev/null || true
  fi
  strip -x "${dylib_f}"
  codesign -f -s - "${dylib_f}" >/dev/null 2>&1 || true
done
cp -R "${OUT_DIR}/mnn-shared-install/include/MNN" "${SDK_DIR}/include/"
cp -R "${OUT_DIR}/sherpa-install/include/sherpa-mnn" "${SDK_DIR}/include/"

echo "=== [4/4] Building voxnexus-sherpa-mnn-cli & minimal example for macos-x64 ==="
cmake -S "${REPO_ROOT}" -B "${OUT_DIR}/cli-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_PROCESSOR=x86_64 \
  -DCMAKE_OSX_ARCHITECTURES=x86_64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DVOXNEXUS_SDK_DIR="${SDK_DIR}" \
  -DVOXNEXUS_BUILD_CLI=ON \
  -DVOXNEXUS_BUILD_EXAMPLES=ON \
  -DCMAKE_INSTALL_PREFIX="${SDK_DIR}"
cmake --build "${OUT_DIR}/cli-build" -j "${JOBS}"
cmake --install "${OUT_DIR}/cli-build"

strip -x "${SDK_DIR}/bin/voxnexus-sherpa-mnn-cli"
codesign -f -s - "${SDK_DIR}/bin/voxnexus-sherpa-mnn-cli" >/dev/null 2>&1 || true

cp -R "${REPO_ROOT}/examples/c-api-minimal" "${SDK_DIR}/examples/"
if [[ -d "${REPO_ROOT}/licenses" ]]; then
  cp -R "${REPO_ROOT}/licenses" "${SDK_DIR}/"
fi
cp -f "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${REPO_ROOT}/README.md" "${SDK_DIR}/"

echo "=== macOS x64 SDK & CLI ready at: ${SDK_DIR} ==="
