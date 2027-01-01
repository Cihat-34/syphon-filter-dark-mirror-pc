cmake_minimum_required(VERSION 3.24)

project(syphon_filter_recomp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(MSVC)
    add_compile_options(/W4 /permissive- /EHsc)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

enable_testing()

option(SF_BUILD_RECOMPILER "Build allegrex_recomp tool" ON)

add_subdirectory(runtime/psp-gfx)
add_subdirectory(runtime/psp-hle)
add_subdirectory(engine/bend-common)
if(SF_BUILD_RECOMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/allegrex-recomp/CMakeLists.txt")
    add_subdirectory(tools/allegrex-recomp)
endif()
add_subdirectory(targets/dark-mirror)
add_subdirectory(tests)
