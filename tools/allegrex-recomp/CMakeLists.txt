cmake_minimum_required(VERSION 3.20)

add_executable(allegrex_recomp
    src/main.cpp
    src/target_config.cpp
    src/nid_table.cpp
    src/mips_decoder.cpp
    src/cfg_builder.cpp
    src/cpp_emitter.cpp
)

target_include_directories(allegrex_recomp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(allegrex_recomp PRIVATE
    psp_hle_core
)

target_compile_features(allegrex_recomp PRIVATE cxx_std_20)

if(MSVC)
    target_compile_options(allegrex_recomp PRIVATE /W4 /permissive-)
else()
    target_compile_options(allegrex_recomp PRIVATE -Wall -Wextra -Wpedantic)
endif()
