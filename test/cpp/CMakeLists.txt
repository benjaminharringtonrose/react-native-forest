cmake_minimum_required(VERSION 3.13)
project(forest_tests CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(FOREST_CPP ${CMAKE_CURRENT_SOURCE_DIR}/../../cpp)
add_executable(forest_test
  forest_test.cpp
  ${FOREST_CPP}/JsonValue.cpp
  ${FOREST_CPP}/ForestModel.cpp
  ${FOREST_CPP}/ModelLoader.cpp)
target_include_directories(forest_test PRIVATE ${FOREST_CPP})
target_compile_options(forest_test PRIVATE -Wall -Wextra -Wpedantic)
find_package(Threads REQUIRED)
target_link_libraries(forest_test PRIVATE Threads::Threads)

option(FOREST_SANITIZE "Build with address + undefined behaviour sanitizers" OFF)
if(FOREST_SANITIZE)
  target_compile_options(forest_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(forest_test PRIVATE -fsanitize=address,undefined)
endif()

add_executable(forest_bench
  bench.cpp
  ${FOREST_CPP}/JsonValue.cpp
  ${FOREST_CPP}/ForestModel.cpp
  ${FOREST_CPP}/ModelLoader.cpp)
target_include_directories(forest_bench PRIVATE ${FOREST_CPP})
target_link_libraries(forest_bench PRIVATE Threads::Threads)
