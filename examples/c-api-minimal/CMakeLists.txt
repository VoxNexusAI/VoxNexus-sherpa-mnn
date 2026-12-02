cmake_minimum_required(VERSION 3.14 FATAL_ERROR)
project(voxnexus-c-api-minimal LANGUAGES C CXX)

add_executable(voxnexus-c-api-minimal main.c)

if(COMMAND voxnexus_target_link_sdk)
  voxnexus_target_link_sdk(voxnexus-c-api-minimal)
else()
  if(NOT VOXNEXUS_SDK_DIR)
    message(FATAL_ERROR "Pass -DVOXNEXUS_SDK_DIR=/path/to/VoxNexus-sherpa-mnn-sdk")
  endif()
  target_include_directories(voxnexus-c-api-minimal PRIVATE "${VOXNEXUS_SDK_DIR}/include")
  if(APPLE)
    set_target_properties(voxnexus-c-api-minimal PROPERTIES
      BUILD_RPATH "${VOXNEXUS_SDK_DIR}/lib"
      INSTALL_RPATH "@executable_path/../lib;@loader_path/../lib"
    )
    target_link_libraries(voxnexus-c-api-minimal PRIVATE
      "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.dylib"
      "${VOXNEXUS_SDK_DIR}/lib/libMNN.dylib"
    )
  elseif(WIN32)
    if(EXISTS "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.dll.a")
      target_link_libraries(voxnexus-c-api-minimal PRIVATE
        "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.dll.a"
        "${VOXNEXUS_SDK_DIR}/lib/libMNN.dll.a"
      )
    else()
      target_link_libraries(voxnexus-c-api-minimal PRIVATE
        "${VOXNEXUS_SDK_DIR}/lib/sherpa-mnn-c-api.lib"
        "${VOXNEXUS_SDK_DIR}/lib/MNN.lib"
      )
    endif()
  else()
    set_target_properties(voxnexus-c-api-minimal PROPERTIES
      BUILD_RPATH "${VOXNEXUS_SDK_DIR}/lib"
      INSTALL_RPATH "$ORIGIN/../lib"
    )
    target_link_libraries(voxnexus-c-api-minimal PRIVATE
      "${VOXNEXUS_SDK_DIR}/lib/libsherpa-mnn-c-api.so"
      "${VOXNEXUS_SDK_DIR}/lib/libMNN.so"
    )
  endif()
endif()
