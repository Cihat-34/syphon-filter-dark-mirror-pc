find_package(SDL3 CONFIG REQUIRED)

add_library(psp_hle_core STATIC
    src/recomp_abi.cpp
    src/nid_table.cpp
    src/vfpu_ops.cpp
    src/iso_reader.cpp
    src/prx_loader.cpp
    src/kernel_hle.cpp
    src/io_hle.cpp
    src/display_hle.cpp
    src/ctrl_hle.cpp
    src/aim_hook.cpp
    src/audio_hle.cpp
    src/avc_decoder.cpp
    src/mpeg_hle.cpp
    src/ge_hle.cpp
    src/utility_hle.cpp
)

target_include_directories(psp_hle_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(psp_hle_core
    PUBLIC
        psp_gfx
    PRIVATE
        SDL3::SDL3
)

target_compile_features(psp_hle_core PUBLIC cxx_std_20)

add_library(psp_hle STATIC
    src/hle_runtime.cpp
)

target_link_libraries(psp_hle
    PUBLIC
        psp_hle_core
)

target_compile_features(psp_hle PUBLIC cxx_std_20)
