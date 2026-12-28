cmake_minimum_required(VERSION 3.24)
project(pureini LANGUAGES C CXX)

# To update Cloudini, change its version and checksum, and run the tests.
include(FetchContent)
FetchContent_Declare(
  cloudini
  URL https://github.com/facontidavide/cloudini/archive/refs/tags/1.6.0.tar.gz
  URL_HASH SHA256=d12715919fa88ba14e573b716cbcb29327f080b0fba6ecb1cfb724af7ae7033e
  SOURCE_SUBDIR cloudini_lib)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded) # Windows does not always have the C++ runtime.
FetchContent_MakeAvailable(cloudini)
if(MSVC)
  target_compile_options(cloudini_lib PRIVATE /FI${CMAKE_SOURCE_DIR}/src/msvc.h)
endif()

add_library(cloudini_c MODULE src/cloudini_c.cpp)
target_link_libraries(cloudini_c PRIVATE cloudini::cloudini_lib)
set_target_properties(cloudini_c PROPERTIES PREFIX "" WINDOWS_EXPORT_ALL_SYMBOLS ON)
install(TARGETS cloudini_c LIBRARY DESTINATION pureini)
foreach(dependency cloudini lz4 zstd)
  FetchContent_GetProperties(${dependency} SOURCE_DIR source_dir)
  install(FILES ${source_dir}/LICENSE DESTINATION ${SKBUILD_METADATA_DIR}/licenses/${dependency})
endforeach()
