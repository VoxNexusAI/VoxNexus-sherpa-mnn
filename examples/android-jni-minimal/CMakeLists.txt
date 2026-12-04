cmake_minimum_required(VERSION 3.18.1)
project(voxnexus_asr_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Point VOXNEXUS_ANDROID_SDK_DIR to the extracted Android SDK root
# (e.g. VoxNexus-sherpa-mnn-v0.1.1-android-arm64-v8a or jniLibs/${ANDROID_ABI} layout).
if(NOT VOXNEXUS_ANDROID_SDK_DIR)
  message(FATAL_ERROR "Set -DVOXNEXUS_ANDROID_SDK_DIR=/path/to/VoxNexus-sherpa-mnn-android-${ANDROID_ABI}")
endif()

option(VOXNEXUS_ANDROID_USE_STATIC "Link static .a archives into a single JNI .so instead of shared libMNN.so + libsherpa-mnn-c-api.so" OFF)

add_library(voxnexus_asr_jni SHARED voxnexus_asr_jni.cc)
target_include_directories(voxnexus_asr_jni PRIVATE "${VOXNEXUS_ANDROID_SDK_DIR}/include")
target_link_options(voxnexus_asr_jni PRIVATE "-Wl,-z,max-page-size=16384")

if(VOXNEXUS_ANDROID_USE_STATIC)
  target_link_libraries(voxnexus_asr_jni PRIVATE
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libsherpa-mnn-c-api.a"
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libsherpa-mnn-core.a"
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libkaldi-native-fbank-core.a"
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libkaldi-decoder-core.a"
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libsherpa-mnn-kaldifst-core.a"
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libsherpa-mnn-fstfar.a"
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libsherpa-mnn-fst.a"
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libssentencepiece_core.a"
    "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libMNN.a"
    android
    log
    m
  )
else()
  add_library(mnn_prebuilt SHARED IMPORTED)
  set_target_properties(mnn_prebuilt PROPERTIES
    IMPORTED_LOCATION "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libMNN.so"
  )

  add_library(sherpa_mnn_c_api_prebuilt SHARED IMPORTED)
  set_target_properties(sherpa_mnn_c_api_prebuilt PROPERTIES
    IMPORTED_LOCATION "${VOXNEXUS_ANDROID_SDK_DIR}/lib/libsherpa-mnn-c-api.so"
  )

  target_link_libraries(voxnexus_asr_jni PRIVATE
    sherpa_mnn_c_api_prebuilt
    mnn_prebuilt
    android
    log
  )
endif()
