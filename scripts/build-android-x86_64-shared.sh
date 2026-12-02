#!/usr/bin/env bash
# Copyright (c) 2026 VoxNexus
# Licensed under the Apache License, Version 2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/android-x86_64}"
SDK_DIR="${SDK_DIR:-${OUT_DIR}/sdk}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 8)}"

if [[ -z "${ANDROID_NDK:-}" ]]; then
  if [[ -d "/opt/homebrew/share/android-ndk" ]]; then
    ANDROID_NDK="/opt/homebrew/share/android-ndk"
  elif [[ -d "${HOME:-}/Library/Android/sdk/ndk/27.2.12479018" ]]; then
    ANDROID_NDK="${HOME}/Library/Android/sdk/ndk/27.2.12479018"
  else
    ANDROID_NDK="/opt/homebrew/share/android-ndk"
  fi
fi

if [[ ! -f "${ANDROID_NDK}/build/cmake/android.toolchain.cmake" ]]; then
  echo "ERROR: ANDROID_NDK toolchain not found at ${ANDROID_NDK}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}" "${SDK_DIR}/lib" "${SDK_DIR}/include" "${SDK_DIR}/examples"
REPO_ROOT_REAL="$(cd "${REPO_ROOT}" && pwd -P)"
OUT_DIR_REAL="$(cd "${OUT_DIR}" && pwd -P)"
ANDROID_NDK_REAL="$(cd "${ANDROID_NDK}" && pwd -P)"

PREFIX_MAP_FLAGS="-ffile-prefix-map=${REPO_ROOT}=. -ffile-prefix-map=${REPO_ROOT_REAL}=. -ffile-prefix-map=${OUT_DIR}=. -ffile-prefix-map=${OUT_DIR_REAL}=. -ffile-prefix-map=${ANDROID_NDK}=/ndk -ffile-prefix-map=${ANDROID_NDK_REAL}=/ndk -ffile-prefix-map=${HOME:-/root}=. -ffile-prefix-map=/private/tmp=. -ffile-prefix-map=/tmp=. -g0"
PAGE_ALIGN_FLAG="-Wl,-z,max-page-size=16384"

COMMON_MNN_FLAGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK}/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI=x86_64
  -DANDROID_PLATFORM=android-24
  -DANDROID_STL=c++_static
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
  -DMNN_METAL_TENSOR=OFF
  -DMNN_USE_LOGCAT=OFF
  -DMNN_OPENCL=OFF
  -DMNN_VULKAN=OFF
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
)

echo "=== [1/3] Building MNN 3.6.2 static (libMNN.a) for android-x86_64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-static-build" \
  "${COMMON_MNN_FLAGS[@]}" \
  -DMNN_BUILD_SHARED_LIBS=OFF
cmake --build "${OUT_DIR}/mnn-static-build" -j "${JOBS}"

echo "=== [2/3] Building MNN 3.6.2 shared (libMNN.so, 16KB aligned) for android-x86_64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-shared-build" \
  "${COMMON_MNN_FLAGS[@]}" \
  -DMNN_BUILD_SHARED_LIBS=ON \
  -DCMAKE_SHARED_LINKER_FLAGS="${PAGE_ALIGN_FLAG}"
cmake --build "${OUT_DIR}/mnn-shared-build" -j "${JOBS}"

MNN_SO_PATH="$(find "${OUT_DIR}/mnn-shared-build" -name "libMNN.so" | head -n 1)"
MNN_A_PATH="$(find "${OUT_DIR}/mnn-static-build" -name "libMNN.a" | head -n 1)"
mkdir -p "${OUT_DIR}/mnn-shared-install/lib" "${OUT_DIR}/mnn-shared-install/include"
cp -f "${MNN_SO_PATH}" "${OUT_DIR}/mnn-shared-install/lib/libMNN.so"
cp -R "${REPO_ROOT}/third_party/MNN/include/MNN" "${OUT_DIR}/mnn-shared-install/include/"

echo "=== [3/3] Building sherpa-mnn shared (.so) + static (.a) SDK for android-x86_64 ==="
mkdir -p "${OUT_DIR}/sherpa-build"
if [[ -n "${DEPS_CACHE_DIR:-}" && -d "${DEPS_CACHE_DIR}" ]]; then
  cp -f "${DEPS_CACHE_DIR}"/*.tar.gz "${OUT_DIR}/sherpa-build/" 2>/dev/null || true
fi

cmake -S "${REPO_ROOT}/sherpa-mnn" -B "${OUT_DIR}/sherpa-build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK}/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=x86_64 \
  -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_SHARED_LINKER_FLAGS="${PAGE_ALIGN_FLAG}" \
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
  -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=BOTH \
  -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=BOTH \
  -DMNN_LIB_DIR="${OUT_DIR}/mnn-shared-install" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/sherpa-install"
cmake --build "${OUT_DIR}/sherpa-build" -j "${JOBS}"
cmake --install "${OUT_DIR}/sherpa-build"

cp -f "${MNN_SO_PATH}" "${SDK_DIR}/lib/libMNN.so"
cp -f "${MNN_A_PATH}" "${SDK_DIR}/lib/libMNN.a"
cp -f "${OUT_DIR}/sherpa-install/lib/"*.so "${SDK_DIR}/lib/"
cp -f "${OUT_DIR}/sherpa-build/lib/"*.a "${SDK_DIR}/lib/"
cp -R "${OUT_DIR}/mnn-shared-install/include/MNN" "${SDK_DIR}/include/"
cp -R "${OUT_DIR}/sherpa-install/include/sherpa-mnn" "${SDK_DIR}/include/"
cp -R "${REPO_ROOT}/examples/android-jni-minimal" "${SDK_DIR}/examples/"
if [[ -d "${REPO_ROOT}/licenses" ]]; then
  cp -R "${REPO_ROOT}/licenses" "${SDK_DIR}/"
fi
cp -f "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${REPO_ROOT}/README.md" "${SDK_DIR}/"

LLVM_STRIP="$(find "${ANDROID_NDK}/toolchains/llvm/prebuilt" -name llvm-strip 2>/dev/null | head -n 1 || true)"
if [[ -n "${LLVM_STRIP}" ]]; then
  "${LLVM_STRIP}" --strip-unneeded "${SDK_DIR}/lib/"*.so
  for ar_f in "${SDK_DIR}/lib/"*.a; do
    "${LLVM_STRIP}" --strip-debug "${ar_f}" 2>/dev/null || true
  done
fi

echo "=== Android x86_64 SDK (shared .so + static .a) ready at: ${SDK_DIR} ==="
