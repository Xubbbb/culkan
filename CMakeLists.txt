cmake_minimum_required(VERSION 3.18)
project(culkan VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Clang's -Wconversion includes -Wsign-conversion, but that of GCC does not.
add_compile_options(-Wall -Wextra -Wconversion -Wno-sign-conversion -Wshadow)

add_subdirectory(src/core)
add_subdirectory(src/drivers)
add_subdirectory(src/ipc)
add_subdirectory(src/platform)
add_subdirectory(tools)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
