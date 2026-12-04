cmake_minimum_required(VERSION 3.14 FATAL_ERROR)
project(VoxNexus-sherpa-mnn VERSION 0.1.1 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(UNIX AND NOT APPLE)
  set(CMAKE_ASM_FLAGS "${CMAKE_ASM_FLAGS} -Wa,--noexecstack")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-z,noexecstack")
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-z,noexecstack")
endif()

option(VOXNEXUS_BUILD_CLI "Build voxnexus-sherpa-mnn-cli executable" ON)
option(VOXNEXUS_BUILD_EXAMPLES "Build minimal C API example" ON)
option(VOXNEXUS_LINK_STATIC "Link CLI and examples statically against .a archives" OFF)
set(VOXNEXUS_SDK_DIR "" CACHE PATH "Path to staged VoxNexus-sherpa-mnn SDK prefix (include/ and lib/)")

message(STATUS "VoxNexus-sherpa-mnn ${PROJECT_VERSION}")

if(NOT VOXNEXUS_SDK_DIR)
  message(STATUS "Tip: Run one of the turnkey platform build scripts first:")
  message(STATUS "  ./scripts/build-linux-x64.sh")
  message(STATUS "  ./scripts/build-macos-arm64.sh")
  message(STATUS "  ./scripts/build-android-arm64-shared.sh")
  message(STATUS "  ./scripts/build-android-armv7-shared.sh")
  message(STATUS "Or pass -DVOXNEXUS_SDK_DIR=/path/to/sdk to build CLI and examples against a prebuilt SDK.")
  return()
endif()

if(NOT EXISTS "${VOXNEXUS_SDK_DIR}/include/sherpa-mnn/c-api/c-api.h")
  message(FATAL_ERROR "c-api.h not found under VOXNEXUS_SDK_DIR=${VOXNEXUS_SDK_DIR}/include/sherpa-mnn/c-api/c-api.h")
endif()

set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
if(APPLE)
  set(CMAKE_INSTALL_RPATH "@executable_path/../lib;@loader_path/../lib")
elseif(UNIX AND NOT ANDROID)
  set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
endif()

function(voxnexus_target_link_sdk target_name)
  target_include_directories(${target_name} PRIVATE "${VOXNEXUS_SDK_DIR}/include")
  if(VOXNEXUS_LINK_STATIC)
    target_link_libraries(${target_name} PRIVATE
      "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.a"
      "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-core.a"
      "${VOXNEXUS_SDK_DIR}/lib/libkaldi-native-fbank-core.a"
      "${VOXNEXUS_SDK_DIR}/lib/libkaldi-decoder-core.a"
      "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-kaldifst-core.a"
      "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-fstfar.a"
      "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-fst.a"
      "${VOXNEXUS_SDK_DIR}/lib/libssentencepiece_core.a"
      "${VOXNEXUS_SDK_DIR}/lib/libMNN.a"
    )
    if(APPLE)
      target_link_libraries(${target_name} PRIVATE "-framework Foundation" "-framework CoreML")
    elseif(ANDROID)
      target_link_libraries(${target_name} PRIVATE android log m)
    elseif(UNIX)
      target_link_libraries(${target_name} PRIVATE pthread dl m)
    endif()
  else()
    if(APPLE)
      target_link_libraries(${target_name} PRIVATE
        "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.dylib"
        "${VOXNEXUS_SDK_DIR}/lib/libMNN.dylib"
      )
    elseif(WIN32)
      if(EXISTS "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.dll.a")
        target_link_libraries(${target_name} PRIVATE
          "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.dll.a"
          "${VOXNEXUS_SDK_DIR}/lib/libMNN.dll.a"
        )
      else()
        target_link_libraries(${target_name} PRIVATE
          "${VOXNEXUS_SDK_DIR}/lib/sherpa-mnn-c-api.lib"
          "${VOXNEXUS_SDK_DIR}/lib/MNN.lib"
        )
      endif()
    else()
      target_link_libraries(${target_name} PRIVATE
        "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.so"
        "${VOXNEXUS_SDK_DIR}/lib/libMNN.so"
      )
      if(UNIX AND NOT ANDROID)
        target_link_options(${target_name} PRIVATE "-Wl,--disable-new-dtags")
      endif()
    endif()
  endif()
endfunction()

if(VOXNEXUS_BUILD_CLI)
  add_executable(voxnexus-sherpa-mnn-cli cli/voxnexus-sherpa-mnn-cli.cc)
  voxnexus_target_link_sdk(voxnexus-sherpa-mnn-cli)
  install(TARGETS voxnexus-sherpa-mnn-cli RUNTIME DESTINATION bin)
endif()

if(VOXNEXUS_BUILD_EXAMPLES)
  add_subdirectory(examples/c-api-minimal)
endif()
