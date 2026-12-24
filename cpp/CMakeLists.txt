cmake_minimum_required(VERSION 3.16)
project(epb_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------- warnings
option(EPB_WERROR "Treat warnings as errors" OFF)
add_library(epb_options INTERFACE)
target_compile_options(epb_options INTERFACE -Wall -Wextra -Wpedantic)
if(EPB_WERROR)
  target_compile_options(epb_options INTERFACE -Werror)
endif()

# -------------------------------------------------------------- sanitizers
# 用法：cmake -B build -DEPB_SANITIZE=thread
set(EPB_SANITIZE "" CACHE STRING "address | thread | undefined | (empty)")
if(EPB_SANITIZE)
  target_compile_options(epb_options INTERFACE
    -fsanitize=${EPB_SANITIZE} -fno-omit-frame-pointer -g)
  target_link_options(epb_options INTERFACE -fsanitize=${EPB_SANITIZE})
endif()

# --------------------------------------------------------------------- ACL
# 板端才有 CANN；本地缺失时降级为 EPB_HAS_ACL=0，保证骨架在任何环境可编译，
# 从而能在无板环境先跑 sanitizer 闭环（W1 目标）。
set(EPB_ACL_ROOT "/usr/local/Ascend/ascend-toolkit/latest"
    CACHE PATH "CANN toolkit root")
find_path(ACL_INCLUDE_DIR acl/acl.h
          HINTS ${EPB_ACL_ROOT}/include)
find_library(ACL_LIBRARY NAMES ascendcl
             HINTS ${EPB_ACL_ROOT}/lib64 ${EPB_ACL_ROOT}/lib)

if(ACL_INCLUDE_DIR AND ACL_LIBRARY)
  message(STATUS "ACL found: ${ACL_INCLUDE_DIR} | ${ACL_LIBRARY}")
  set(EPB_HAS_ACL 1)
else()
  message(STATUS "ACL not found -> EPB_HAS_ACL=0 (build without ACL)")
  set(EPB_HAS_ACL 0)
endif()

# ------------------------------------------------------------------- core
add_library(epb_core STATIC
  src/device_buffer.cpp)
target_include_directories(epb_core PUBLIC include)
target_link_libraries(epb_core PUBLIC epb_options)
target_compile_definitions(epb_core PUBLIC EPB_HAS_ACL=${EPB_HAS_ACL})
if(EPB_HAS_ACL)
  target_include_directories(epb_core PUBLIC ${ACL_INCLUDE_DIR})
  target_link_libraries(epb_core PUBLIC ${ACL_LIBRARY})
endif()

find_package(Threads REQUIRED)
target_link_libraries(epb_core PUBLIC Threads::Threads)

# ------------------------------------------------------------------ tests
# 零第三方依赖：板端可能无外网，不引入 GoogleTest。
enable_testing()

add_executable(test_smoke tests/test_main.cpp)
target_link_libraries(test_smoke PRIVATE epb_core)
add_test(NAME smoke COMMAND test_smoke)

add_executable(test_ring_queue tests/test_ring_queue.cpp)
target_link_libraries(test_ring_queue PRIVATE epb_core)
add_test(NAME ring_queue COMMAND test_ring_queue)

# ------------------------------------------------------------------ tools
add_executable(bench_e2e tools/bench_e2e.cpp)
target_link_libraries(bench_e2e PRIVATE epb_core)
