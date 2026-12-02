#!/usr/bin/env bash
# Copyright (c) 2026 VoxNexus
# Licensed under the Apache License, Version 2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/ios-arm64}"
SDK_DIR="${SDK_DIR:-${OUT_DIR}/sdk}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 8)}"

export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
IOS_CC="$(xcrun --sdk iphoneos -f clang)"
IOS_CXX="$(xcrun --sdk iphoneos -f clang++)"

mkdir -p "${OUT_DIR}" "${SDK_DIR}/lib" "${SDK_DIR}/include" "${SDK_DIR}/examples"
REPO_ROOT_REAL="$(cd "${REPO_ROOT}" && pwd -P)"
OUT_DIR_REAL="$(cd "${OUT_DIR}" && pwd -P)"

PREFIX_MAP_FLAGS="-ffile-prefix-map=${REPO_ROOT}=. -ffile-prefix-map=${REPO_ROOT_REAL}=. -ffile-prefix-map=${OUT_DIR}=. -ffile-prefix-map=${OUT_DIR_REAL}=. -ffile-prefix-map=${HOME:-/root}=. -ffile-prefix-map=/private/tmp=. -ffile-prefix-map=/tmp=. -g0"

echo "=== [1/2] Building MNN 3.6.2 static (libMNN.a) for ios-arm64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_SYSTEM_PROCESSOR=arm64 \
  -DARCHS=arm64 \
  -DCMAKE_OSX_SYSROOT="${IOS_SDK}" \
  -DCMAKE_C_COMPILER="${IOS_CC}" \
  -DCMAKE_CXX_COMPILER="${IOS_CXX}" \
  -DCMAKE_ASM_COMPILER="${IOS_CC}" \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_ASM_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DMNN_AAPL_FMWK=OFF \
  -DMNN_BUILD_SHARED_LIBS=OFF \
  -DMNN_SEP_BUILD=OFF \
  -DMNN_BUILD_TOOLS=OFF \
  -DMNN_BUILD_DEMO=OFF \
  -DMNN_BUILD_QUANTOOLS=OFF \
  -DMNN_EVALUATION=OFF \
  -DMNN_BUILD_CONVERTER=OFF \
  -DMNN_BUILD_TRAIN=OFF \
  -DMNN_LOW_MEMORY=ON \
  -DMNN_ARM82=ON \
  -DMNN_SME2=OFF \
  -DMNN_METAL=OFF \
  -DMNN_METAL_TENSOR=OFF \
  -DMNN_COREML=OFF \
  -DMNN_OPENCL=OFF \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/mnn-install"

cmake --build "${OUT_DIR}/mnn-build" -j "${JOBS}"
cmake --install "${OUT_DIR}/mnn-build"

echo "=== [2/2] Building sherpa-mnn static SDK for ios-arm64 ==="
mkdir -p "${OUT_DIR}/sherpa-build"
if [[ -n "${DEPS_CACHE_DIR:-}" && -d "${DEPS_CACHE_DIR}" ]]; then
  cp -f "${DEPS_CACHE_DIR}"/*.tar.gz "${OUT_DIR}/sherpa-build/" 2>/dev/null || true
fi

EXTRA_ARGS=()
if [[ -n "${EXTRA_SHERPA_CMAKE_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${EXTRA_SHERPA_CMAKE_ARGS})
fi

cmake -S "${REPO_ROOT}/sherpa-mnn" -B "${OUT_DIR}/sherpa-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_SYSTEM_PROCESSOR=arm64 \
  -DCMAKE_OSX_SYSROOT="${IOS_SDK}" \
  -DCMAKE_C_COMPILER="${IOS_CC}" \
  -DCMAKE_CXX_COMPILER="${IOS_CXX}" \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DBUILD_SHARED_LIBS=OFF \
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
  -DMNN_LIB_DIR="${OUT_DIR}/mnn-install" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/sherpa-install" \
  "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

cmake --build "${OUT_DIR}/sherpa-build" -j "${JOBS}"
cmake --install "${OUT_DIR}/sherpa-build"

MNN_A_PATH="$(find "${OUT_DIR}/mnn-install" "${OUT_DIR}/mnn-build" -name "libMNN.a" 2>/dev/null | head -n 1)"
cp -f "${MNN_A_PATH}" "${SDK_DIR}/lib/libMNN.a"
cp -f "${OUT_DIR}/sherpa-build/lib/"*.a "${SDK_DIR}/lib/"
cp -f "${OUT_DIR}/sherpa-install/lib/"*.a "${SDK_DIR}/lib/" 2>/dev/null || true
xcrun --sdk iphoneos ranlib "${SDK_DIR}/lib/"*.a

cp -R "${OUT_DIR}/mnn-install/include/MNN" "${SDK_DIR}/include/"
cp -R "${OUT_DIR}/sherpa-install/include/sherpa-mnn" "${SDK_DIR}/include/"
cp -R "${REPO_ROOT}/examples/c-api-minimal" "${SDK_DIR}/examples/"
if [[ -d "${REPO_ROOT}/licenses" ]]; then
  cp -R "${REPO_ROOT}/licenses" "${SDK_DIR}/"
fi
cp -f "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${REPO_ROOT}/README.md" "${SDK_DIR}/"

echo "=== iOS arm64 static SDK ready at: ${SDK_DIR} ==="
