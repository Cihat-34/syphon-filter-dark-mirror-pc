find_package(SDL3 CONFIG REQUIRED)

# Derive MSYS2 / compiler prefix (e.g. C:/msys64/clang64) so FindVulkan works without VULKAN_SDK
get_filename_component(_SF_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(_SF_PREFIX_DIR "${_SF_COMPILER_BIN_DIR}" DIRECTORY)
if(EXISTS "${_SF_PREFIX_DIR}/include/vulkan/vulkan.h")
    if(NOT Vulkan_INCLUDE_DIR)
        set(Vulkan_INCLUDE_DIR "${_SF_PREFIX_DIR}/include" CACHE PATH "Vulkan include dir" FORCE)
    endif()
    if(NOT Vulkan_LIBRARY AND EXISTS "${_SF_PREFIX_DIR}/lib/libvulkan-1.dll.a")
        set(Vulkan_LIBRARY "${_SF_PREFIX_DIR}/lib/libvulkan-1.dll.a" CACHE FILEPATH "Vulkan library" FORCE)
    endif()
endif()

find_package(Vulkan REQUIRED)

add_library(psp_gfx STATIC
    src/gfx_backend.cpp
    src/button_prompts.cpp
    src/texture_mods.cpp
)

target_include_directories(psp_gfx
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(psp_gfx
    PRIVATE
        SDL3::SDL3
        Vulkan::Vulkan
)

target_compile_features(psp_gfx PUBLIC cxx_std_20)
