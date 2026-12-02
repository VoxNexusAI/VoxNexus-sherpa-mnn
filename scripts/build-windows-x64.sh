#!/usr/bin/env bash
# Copyright (c) 2026 VoxNexus
# Licensed under the Apache License, Version 2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/windows-x64}"
SDK_DIR="${SDK_DIR:-${OUT_DIR}/sdk}"
JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)}"

if [[ -z "${CC_BIN:-}" ]]; then
  if command -v x86_64-w64-mingw32-gcc-posix >/dev/null 2>&1; then
    CC_BIN="x86_64-w64-mingw32-gcc-posix"
    CXX_BIN="${CXX_BIN:-x86_64-w64-mingw32-g++-posix}"
    RC_BIN="${RC_BIN:-x86_64-w64-mingw32-windres}"
    STRIP_BIN="${STRIP_BIN:-x86_64-w64-mingw32-strip}"
  elif command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
    CC_BIN="x86_64-w64-mingw32-gcc"
    CXX_BIN="${CXX_BIN:-x86_64-w64-mingw32-g++}"
    RC_BIN="${RC_BIN:-x86_64-w64-mingw32-windres}"
    STRIP_BIN="${STRIP_BIN:-x86_64-w64-mingw32-strip}"
  else
    CC_BIN="${CC:-gcc}"
    CXX_BIN="${CXX:-g++}"
    RC_BIN="${RC:-windres}"
    STRIP_BIN="${STRIP:-strip}"
  fi
fi

PREFIX_MAP_FLAGS="-ffile-prefix-map=${REPO_ROOT}=. -ffile-prefix-map=${OUT_DIR}=. -ffile-prefix-map=${HOME:-/root}=. -ffile-prefix-map=/tmp=. -g0"
WIN_STATIC_RT_LD_FLAGS="-static -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,--exclude-libs=libgcc.a:libgcc_eh.a:libstdc++.a:libpthread.a:libwinpthread.a"

TOOLCHAIN_FLAGS=(
  -DCMAKE_SYSTEM_NAME=Windows
  -DCMAKE_SYSTEM_PROCESSOR=x86_64
  -DCMAKE_C_COMPILER="${CC_BIN}"
  -DCMAKE_CXX_COMPILER="${CXX_BIN}"
  -DCMAKE_RC_COMPILER="${RC_BIN}"
)

COMMON_MNN_FLAGS=(
  "${TOOLCHAIN_FLAGS[@]}"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}"
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}"
  -DCMAKE_SHARED_LINKER_FLAGS="${WIN_STATIC_RT_LD_FLAGS}"
  -DCMAKE_EXE_LINKER_FLAGS="${WIN_STATIC_RT_LD_FLAGS}"
  -DMNN_SEP_BUILD=OFF
  -DMNN_BUILD_TOOLS=OFF
  -DMNN_BUILD_DEMO=OFF
  -DMNN_BUILD_QUANTOOLS=OFF
  -DMNN_EVALUATION=OFF
  -DMNN_BUILD_CONVERTER=OFF
  -DMNN_BUILD_TRAIN=OFF
  -DMNN_LOW_MEMORY=ON
  -DMNN_AVX512=ON
  -DMNN_OPENCL=OFF
  -DMNN_VULKAN=OFF
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
)

mkdir -p "${OUT_DIR}" "${SDK_DIR}/lib" "${SDK_DIR}/include" "${SDK_DIR}/bin"

echo "=== [1/4] Building MNN 3.6.2 static (libMNN.a) for windows-x64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-static-build" \
  "${COMMON_MNN_FLAGS[@]}" \
  -DMNN_BUILD_SHARED_LIBS=OFF \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/mnn-static-install"
cmake --build "${OUT_DIR}/mnn-static-build" -j "${JOBS}"

echo "=== [2/4] Building MNN 3.6.2 shared (libMNN.dll) for windows-x64 ==="
cmake -S "${REPO_ROOT}/third_party/MNN" -B "${OUT_DIR}/mnn-shared-build" \
  "${COMMON_MNN_FLAGS[@]}" \
  -DMNN_BUILD_SHARED_LIBS=ON \
  -DCMAKE_INSTALL_PREFIX="${OUT_DIR}/mnn-shared-install"
cmake --build "${OUT_DIR}/mnn-shared-build" -j "${JOBS}"

MNN_DLL_PATH="$(find "${OUT_DIR}/mnn-shared-build" -name "*MNN.dll" | head -n 1)"
MNN_IMPLIB_PATH="$(find "${OUT_DIR}/mnn-shared-build" -name "*MNN.dll.a" | head -n 1)"
MNN_STATIC_A_PATH="$(find "${OUT_DIR}/mnn-static-build" -name "libMNN.a" | head -n 1)"

mkdir -p "${OUT_DIR}/mnn-shared-install/bin" "${OUT_DIR}/mnn-shared-install/lib" "${OUT_DIR}/mnn-shared-install/include"
cp -f "${MNN_DLL_PATH}" "${OUT_DIR}/mnn-shared-install/bin/"
cp -f "${MNN_IMPLIB_PATH}" "${OUT_DIR}/mnn-shared-install/lib/libMNN.dll.a"
# Provide libMNN.a alias pointing to the DLL import library inside temporary mnn-shared-install
# so -static linker flag resolves -lMNN to the DLL import stubs while keeping runtime libs static.
cp -f "${MNN_IMPLIB_PATH}" "${OUT_DIR}/mnn-shared-install/lib/libMNN.a"
cp -R "${REPO_ROOT}/third_party/MNN/include/MNN" "${OUT_DIR}/mnn-shared-install/include/"

echo "=== [3/4] Building sherpa-mnn shared + static SDK for windows-x64 ==="
mkdir -p "${OUT_DIR}/sherpa-build"
if [[ -n "${DEPS_CACHE_DIR:-}" && -d "${DEPS_CACHE_DIR}" ]]; then
  cp -f "${DEPS_CACHE_DIR}"/*.tar.gz "${OUT_DIR}/sherpa-build/" 2>/dev/null || true
fi

cmake -S "${REPO_ROOT}/sherpa-mnn" -B "${OUT_DIR}/sherpa-build" \
  "${TOOLCHAIN_FLAGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_SHARED_LINKER_FLAGS="${WIN_STATIC_RT_LD_FLAGS}" \
  -DCMAKE_EXE_LINKER_FLAGS="${WIN_STATIC_RT_LD_FLAGS}" \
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

# Stage runtime DLLs into bin/ (next to voxnexus-sherpa-mnn-cli.exe)
cp -f "${MNN_DLL_PATH}" "${SDK_DIR}/bin/"
find "${OUT_DIR}/sherpa-build" "${OUT_DIR}/sherpa-install" -name "*.dll" -exec cp -f {} "${SDK_DIR}/bin/" \;

# Stage import libraries (.dll.a) and static archives (.a) into lib/
cp -f "${MNN_IMPLIB_PATH}" "${SDK_DIR}/lib/libMNN.dll.a"
cp -f "${MNN_STATIC_A_PATH}" "${SDK_DIR}/lib/libMNN.a"
find "${OUT_DIR}/sherpa-build/lib" "${OUT_DIR}/sherpa-install/lib" -maxdepth 1 -name "*.dll.a" -exec cp -f {} "${SDK_DIR}/lib/" \; 2>/dev/null || true
find "${OUT_DIR}/sherpa-build/lib" -maxdepth 1 -name "*.a" ! -name "*.dll.a" -exec cp -f {} "${SDK_DIR}/lib/" \;

cp -R "${OUT_DIR}/mnn-shared-install/include/MNN" "${SDK_DIR}/include/"
cp -R "${OUT_DIR}/sherpa-install/include/sherpa-mnn" "${SDK_DIR}/include/"

if command -v "${STRIP_BIN}" >/dev/null 2>&1; then
  "${STRIP_BIN}" --strip-unneeded "${SDK_DIR}/bin/"*.dll || true
  for ar_f in "${SDK_DIR}/lib/"*.a; do
    case "${ar_f}" in
      *.dll.a) continue ;;
    esac
    "${STRIP_BIN}" --strip-debug "${ar_f}" 2>/dev/null || true
  done
fi

echo "=== [4/4] Building voxnexus-sherpa-mnn-cli.exe & minimal example for windows-x64 ==="
cmake -S "${REPO_ROOT}" -B "${OUT_DIR}/cli-build" \
  "${TOOLCHAIN_FLAGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${PREFIX_MAP_FLAGS}" \
  -DCMAKE_EXE_LINKER_FLAGS="${WIN_STATIC_RT_LD_FLAGS}" \
  -DVOXNEXUS_SDK_DIR="${SDK_DIR}" \
  -DVOXNEXUS_BUILD_CLI=ON \
  -DVOXNEXUS_BUILD_EXAMPLES=ON \
  -DCMAKE_INSTALL_PREFIX="${SDK_DIR}"
cmake --build "${OUT_DIR}/cli-build" -j "${JOBS}"
cmake --install "${OUT_DIR}/cli-build"

if command -v "${STRIP_BIN}" >/dev/null 2>&1; then
  "${STRIP_BIN}" --strip-unneeded "${SDK_DIR}/bin/voxnexus-sherpa-mnn-cli.exe" || true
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
echo "=== Windows x64 SDK & CLI ready at: ${SDK_DIR} ==="
