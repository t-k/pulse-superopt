cmake_minimum_required(VERSION 3.20)
project(PulseSuperoptPass LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(LLVM 22 REQUIRED CONFIG)
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} (${LLVM_DIR})")

include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

add_library(PulseSuperoptPass MODULE PulseSuperoptPass.cpp)

if(APPLE)
  set_target_properties(PulseSuperoptPass PROPERTIES
    LINK_FLAGS "-undefined dynamic_lookup"
  )
endif()

if(NOT LLVM_ENABLE_RTTI)
  target_compile_options(PulseSuperoptPass PRIVATE -fno-rtti)
endif()
target_compile_options(PulseSuperoptPass PRIVATE -Wall -Wextra)
