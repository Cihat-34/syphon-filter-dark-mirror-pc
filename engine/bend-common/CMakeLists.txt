add_library(bend_common STATIC
    src/target_config.cpp
)

target_include_directories(bend_common
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(bend_common PUBLIC cxx_std_20)
