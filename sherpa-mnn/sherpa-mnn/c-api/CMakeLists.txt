# Modifications Copyright (c) 2026 VoxNexus (Apache-2.0)
include_directories(${CMAKE_SOURCE_DIR})
add_library(sherpa-mnn-c-api c-api.cc)
target_link_libraries(sherpa-mnn-c-api sherpa-mnn-core)

if(BUILD_SHARED_LIBS)
  target_compile_definitions(sherpa-mnn-c-api PUBLIC
    SHERPA_MNN_BUILD_SHARED_LIBS=1
    SHERPA_MNN_BUILD_MAIN_LIB=1
    SHERPA_ONNX_BUILD_SHARED_LIBS=1
    SHERPA_ONNX_BUILD_MAIN_LIB=1
  )
  if(APPLE)
    set_target_properties(sherpa-mnn-c-api PROPERTIES INSTALL_NAME_DIR "@rpath")
  elseif(UNIX AND NOT ANDROID)
    set_target_properties(sherpa-mnn-c-api PROPERTIES
      BUILD_WITH_INSTALL_RPATH FALSE
      INSTALL_RPATH "$ORIGIN"
      INSTALL_RPATH_USE_LINK_PATH FALSE
    )
    target_link_options(sherpa-mnn-c-api PRIVATE "-Wl,--disable-new-dtags")
  endif()
endif()

add_library(sherpa-mnn-cxx-api cxx-api.cc)
target_link_libraries(sherpa-mnn-cxx-api sherpa-mnn-c-api)
if(BUILD_SHARED_LIBS)
  if(APPLE)
    set_target_properties(sherpa-mnn-cxx-api PROPERTIES INSTALL_NAME_DIR "@rpath")
  elseif(UNIX AND NOT ANDROID)
    set_target_properties(sherpa-mnn-cxx-api PROPERTIES
      BUILD_WITH_INSTALL_RPATH FALSE
      INSTALL_RPATH "$ORIGIN"
      INSTALL_RPATH_USE_LINK_PATH FALSE
    )
    target_link_options(sherpa-mnn-cxx-api PRIVATE "-Wl,--disable-new-dtags")
  endif()
endif()

if(BUILD_SHARED_LIBS)
  set_target_properties(sherpa-mnn-c-api sherpa-mnn-cxx-api PROPERTIES CLEAN_DIRECT_OUTPUT 1)
  # Also build static .a archives of c-api and cxx-api so SDK distributions
  # include both shared (.so/.dylib) and static (.a) libraries in a single pass.
  add_library(sherpa-mnn-c-api-static STATIC c-api.cc)
  set_target_properties(sherpa-mnn-c-api-static PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "sherpa-mnn-c-api"
    CLEAN_DIRECT_OUTPUT 1
  )
  target_link_libraries(sherpa-mnn-c-api-static sherpa-mnn-core)

  add_library(sherpa-mnn-cxx-api-static STATIC cxx-api.cc)
  set_target_properties(sherpa-mnn-cxx-api-static PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "sherpa-mnn-cxx-api"
    CLEAN_DIRECT_OUTPUT 1
  )
  target_link_libraries(sherpa-mnn-cxx-api-static sherpa-mnn-c-api-static)
endif()

install(
  TARGETS
    sherpa-mnn-c-api
    sherpa-mnn-cxx-api
  DESTINATION
    lib
)

install(
  FILES
    c-api.h
    cxx-api.h
  DESTINATION
    include/sherpa-mnn/c-api
)
