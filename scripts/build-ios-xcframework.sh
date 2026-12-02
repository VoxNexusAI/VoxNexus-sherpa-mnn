#!/usr/bin/env bash
# Copyright (c) 2026 VoxNexus
# Licensed under the Apache License, Version 2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/ios-xcframework}"
SDK_DIR="${SDK_DIR:-${OUT_DIR}/sdk}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 8)}"

export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"

mkdir -p "${OUT_DIR}" "${SDK_DIR}/include" "${SDK_DIR}/examples"
REPO_ROOT_REAL="$(cd "${REPO_ROOT}" && pwd -P)"
OUT_DIR_REAL="$(cd "${OUT_DIR}" && pwd -P)"

build_ios_slice() {
  local slice_name="$1"
  local sdk_name="$2"
  local arch="$3"
  local enable_arm82="$4"
  local enable_sse="$5"
  local enable_avx2="$6"

  local slice_dir="${OUT_DIR}/${slice_name}"
  local slice_lib_dir="${slice_dir}/lib"
  mkdir -p "${slice_dir}" "${slice_lib_dir}"
  local slice_dir_real
  slice_dir_real="$(cd "${slice_dir}" && pwd -P)"

  local sysroot cc cxx
  sysroot="$(xcrun --sdk "${sdk_name}" --show-sdk-path)"
  cc="$(xcrun --sdk "${sdk_name}" -f clang)"
  cxx="$(xcrun --sdk "${sdk_name}" -f clang++)"

  local prefix_flags="-ffile-prefix-map=${REPO_ROOT}=. -ffile-prefix-map=${REPO_ROOT_REAL}=. -ffile-prefix-map=${OUT_DIR}=. -ffile-prefix-map=${OUT_DIR_REAL}=. -ffile-prefix-map=${slice_dir}=. -ffile-prefix-map=${slice_dir_real}=. -ffile-prefix-map=${HOME:-/root}=. -ffile-prefix-map=/private/tmp=. -ffile-prefix-map=/tmp=. -g0"

  echo "=== Building MNN 3.6.2 static for ${slice_name} (${sdk_name} / ${arch}) ==="
  cmake -S "${REPO_ROOT}/third_party/MNN" -B "${slice_dir}/mnn-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_SYSTEM_NAME=iOS \
    -DCMAKE_SYSTEM_PROCESSOR="${arch}" \
    -DARCHS="${arch}" \
    -DCMAKE_OSX_SYSROOT="${sysroot}" \
    -DCMAKE_C_COMPILER="${cc}" \
    -DCMAKE_CXX_COMPILER="${cxx}" \
    -DCMAKE_ASM_COMPILER="${cc}" \
    -DCMAKE_OSX_ARCHITECTURES="${arch}" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
    -DCMAKE_C_FLAGS="${prefix_flags}" \
    -DCMAKE_CXX_FLAGS="${prefix_flags}" \
    -DCMAKE_ASM_FLAGS="${prefix_flags}" \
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
    -DMNN_ARM82="${enable_arm82}" \
    -DMNN_SME2=OFF \
    -DMNN_USE_SSE="${enable_sse}" \
    -DMNN_AVX2="${enable_avx2}" \
    -DMNN_AVX512=OFF \
    -DMNN_METAL=OFF \
    -DMNN_METAL_TENSOR=OFF \
    -DMNN_COREML=OFF \
    -DMNN_OPENCL=OFF \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_INSTALL_PREFIX="${slice_dir}/mnn-install"
  cmake --build "${slice_dir}/mnn-build" -j "${JOBS}"
  cmake --install "${slice_dir}/mnn-build"

  echo "=== Building sherpa-mnn static for ${slice_name} (${sdk_name} / ${arch}) ==="
  mkdir -p "${slice_dir}/sherpa-build"
  if [[ -n "${DEPS_CACHE_DIR:-}" && -d "${DEPS_CACHE_DIR}" ]]; then
    cp -f "${DEPS_CACHE_DIR}"/*.tar.gz "${slice_dir}/sherpa-build/" 2>/dev/null || true
  fi

  cmake -S "${REPO_ROOT}/sherpa-mnn" -B "${slice_dir}/sherpa-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_SYSTEM_NAME=iOS \
    -DCMAKE_SYSTEM_PROCESSOR="${arch}" \
    -DCMAKE_OSX_SYSROOT="${sysroot}" \
    -DCMAKE_C_COMPILER="${cc}" \
    -DCMAKE_CXX_COMPILER="${cxx}" \
    -DCMAKE_OSX_ARCHITECTURES="${arch}" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
    -DCMAKE_C_FLAGS="${prefix_flags}" \
    -DCMAKE_CXX_FLAGS="${prefix_flags}" \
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
    -DMNN_LIB_DIR="${slice_dir}/mnn-install" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_INSTALL_PREFIX="${slice_dir}/sherpa-install"
  cmake --build "${slice_dir}/sherpa-build" -j "${JOBS}"
  cmake --install "${slice_dir}/sherpa-build"

  local mnn_a
  mnn_a="$(find "${slice_dir}/mnn-install" "${slice_dir}/mnn-build" -name "libMNN.a" 2>/dev/null | head -n 1)"
  cp -f "${mnn_a}" "${slice_lib_dir}/libMNN.a"
  cp -f "${slice_dir}/sherpa-build/lib/"*.a "${slice_lib_dir}/"
  cp -f "${slice_dir}/sherpa-install/lib/"*.a "${slice_lib_dir}/" 2>/dev/null || true
}

merge_static_libs() {
  local lib_dir="$1"
  local output_a="$2"
  mkdir -p "$(dirname "${output_a}")"
  xcrun libtool -static -no_warning_for_no_symbols -o "${output_a}" "${lib_dir}"/*.a
}

# 1. Obtain or build iphoneos-arm64 static slice
if [[ -n "${IOS_DEVICE_SDK_DIR:-}" && -f "${IOS_DEVICE_SDK_DIR}/lib/libMNN.a" && -f "${IOS_DEVICE_SDK_DIR}/lib/libsherpa-mnn-c-api.a" ]]; then
  echo "=== Reusing existing iphoneos-arm64 static SDK at ${IOS_DEVICE_SDK_DIR} ==="
  DEVICE_SDK_SOURCE="${IOS_DEVICE_SDK_DIR}"
else
  echo "=== Building iphoneos-arm64 slice via build-ios-arm64.sh ==="
  OUT_DIR="${OUT_DIR}/iphoneos-arm64" SDK_DIR="${OUT_DIR}/iphoneos-arm64/sdk" "${SCRIPT_DIR}/build-ios-arm64.sh"
  DEVICE_SDK_SOURCE="${OUT_DIR}/iphoneos-arm64/sdk"
fi

# 2. Build iphonesimulator slices (arm64 + x86_64)
build_ios_slice "iphonesimulator-arm64" "iphonesimulator" "arm64" "ON" "OFF" "OFF"
build_ios_slice "iphonesimulator-x86_64" "iphonesimulator" "x86_64" "OFF" "ON" "ON"

# 3. Merge static archives per slice and create fat simulator static archive
echo "=== Merging static archives into libVoxNexusSherpaMnn.a ==="
merge_static_libs "${DEVICE_SDK_SOURCE}/lib" "${OUT_DIR}/merged/ios-arm64/libVoxNexusSherpaMnn.a"
merge_static_libs "${OUT_DIR}/iphonesimulator-arm64/lib" "${OUT_DIR}/merged/sim-arm64/libVoxNexusSherpaMnn.a"
merge_static_libs "${OUT_DIR}/iphonesimulator-x86_64/lib" "${OUT_DIR}/merged/sim-x86_64/libVoxNexusSherpaMnn.a"

mkdir -p "${OUT_DIR}/merged/ios-arm64_x86_64-simulator"
xcrun lipo -create \
  "${OUT_DIR}/merged/sim-arm64/libVoxNexusSherpaMnn.a" \
  "${OUT_DIR}/merged/sim-x86_64/libVoxNexusSherpaMnn.a" \
  -output "${OUT_DIR}/merged/ios-arm64_x86_64-simulator/libVoxNexusSherpaMnn.a"

# 4. Stage unified headers and assemble XCFramework
cp -R "${DEVICE_SDK_SOURCE}/include/MNN" "${SDK_DIR}/include/"
cp -R "${DEVICE_SDK_SOURCE}/include/sherpa-mnn" "${SDK_DIR}/include/"

XCFRAMEWORK_PATH="${SDK_DIR}/VoxNexusSherpaMnn.xcframework"
if [[ -d "${XCFRAMEWORK_PATH}" ]]; then
  find "${XCFRAMEWORK_PATH}" -delete
fi

echo "=== Creating VoxNexusSherpaMnn.xcframework ==="
xcodebuild -create-xcframework \
  -library "${OUT_DIR}/merged/ios-arm64/libVoxNexusSherpaMnn.a" \
  -headers "${SDK_DIR}/include" \
  -library "${OUT_DIR}/merged/ios-arm64_x86_64-simulator/libVoxNexusSherpaMnn.a" \
  -headers "${SDK_DIR}/include" \
  -output "${XCFRAMEWORK_PATH}"

echo "=== Verifying XCFramework static linkability (iphoneos + iphonesimulator) ==="
mkdir -p "${OUT_DIR}/link-check"
xcrun --sdk iphoneos clang -arch arm64 -miphoneos-version-min=14.0 \
  "${REPO_ROOT}/examples/c-api-minimal/main.c" \
  -I"${XCFRAMEWORK_PATH}/ios-arm64/Headers" \
  "${XCFRAMEWORK_PATH}/ios-arm64/libVoxNexusSherpaMnn.a" \
  -framework Foundation -framework CoreML -lc++ \
  -o "${OUT_DIR}/link-check/test-iphoneos-arm64"
xcrun --sdk iphonesimulator clang -arch arm64 -mios-simulator-version-min=14.0 \
  "${REPO_ROOT}/examples/c-api-minimal/main.c" \
  -I"${XCFRAMEWORK_PATH}/ios-arm64_x86_64-simulator/Headers" \
  "${XCFRAMEWORK_PATH}/ios-arm64_x86_64-simulator/libVoxNexusSherpaMnn.a" \
  -framework Foundation -framework CoreML -lc++ \
  -o "${OUT_DIR}/link-check/test-iphonesimulator-arm64"

cp -R "${REPO_ROOT}/examples/c-api-minimal" "${SDK_DIR}/examples/"
if [[ -d "${REPO_ROOT}/licenses" ]]; then
  cp -R "${REPO_ROOT}/licenses" "${SDK_DIR}/"
fi
cp -f "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${REPO_ROOT}/README.md" "${SDK_DIR}/"

echo "=== iOS XCFramework SDK ready at: ${SDK_DIR} ==="
