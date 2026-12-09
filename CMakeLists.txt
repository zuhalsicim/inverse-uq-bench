cmake_minimum_required(VERSION 3.20)
project(inverse_uq_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(INVERSE_UQ_BUILD_TESTS "Build C++ GoogleTest suite" ON)
option(INVERSE_UQ_BUILD_PYTHON "Build nanobind Python extension" OFF)

add_library(inverse_uq_core STATIC
  cpp/src/fem2d.cpp
  cpp/src/zernike.cpp
)
target_include_directories(inverse_uq_core PUBLIC cpp/include)
set_target_properties(inverse_uq_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(inverse_uq_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MSVC)
  target_compile_options(inverse_uq_core PRIVATE /W4 /O2)
else()
  target_compile_options(inverse_uq_core PRIVATE -Wall -Wextra -Wpedantic -O3)
endif()

if(INVERSE_UQ_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(test_core cpp/tests/test_core.cpp)
  target_link_libraries(test_core PRIVATE inverse_uq_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(test_core)
endif()

if(INVERSE_UQ_BUILD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR
  )
  list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core cpp/src/bindings.cpp)
  target_link_libraries(_core PRIVATE inverse_uq_core)
  install(TARGETS _core LIBRARY DESTINATION inverse_uq_bench)
endif()
