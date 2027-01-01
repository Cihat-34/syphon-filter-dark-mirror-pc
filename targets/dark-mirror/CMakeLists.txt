option(SF_ENABLE_GENERATED "Compile generated/dark_mirror/*.cpp into sf_dark_mirror" ON)

set(SF_GENERATED_DIR "${CMAKE_SOURCE_DIR}/generated/dark_mirror")
set(SF_GENERATED_DISPATCH "${SF_GENERATED_DIR}/recomp_dispatch.cpp")

set(SF_DARK_MIRROR_SOURCES
    main.cpp
    launcher_ui.cpp
    discord_presence.cpp
)

if(SF_ENABLE_GENERATED AND EXISTS "${SF_GENERATED_DISPATCH}")
    file(GLOB SF_GENERATED_CPP CONFIGURE_DEPENDS "${SF_GENERATED_DIR}/*.cpp")
    list(APPEND SF_DARK_MIRROR_SOURCES ${SF_GENERATED_CPP})
endif()

add_executable(sf_dark_mirror ${SF_DARK_MIRROR_SOURCES})

if(SF_ENABLE_GENERATED AND EXISTS "${SF_GENERATED_DISPATCH}")
    target_compile_definitions(sf_dark_mirror PRIVATE SF_HAS_GENERATED=1)
    target_include_directories(sf_dark_mirror PRIVATE "${SF_GENERATED_DIR}")
    message(STATUS "[sf_dark_mirror] Including generated C++20 sources from ${SF_GENERATED_DIR}")
else()
    message(STATUS "[sf_dark_mirror] Building BYOG loader/verifier stub (generated/dark_mirror not yet emitted)")
endif()

# Embed the launcher logo so the executable stays self-contained.
set(SF_LOGO_PNG "${CMAKE_CURRENT_SOURCE_DIR}/assets/patriots_logo.png")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SF_LOGO_PNG}")
file(READ "${SF_LOGO_PNG}" SF_LOGO_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," SF_LOGO_BYTES "${SF_LOGO_HEX}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/patriots_logo_png.inc" CONTENT "${SF_LOGO_BYTES}")
target_include_directories(sf_dark_mirror PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

# Program icon. Another one: -DSF_ICON=path/to/icon.ico
if(WIN32)
    set(SF_ICON "${CMAKE_CURRENT_SOURCE_DIR}/assets/icon.ico" CACHE FILEPATH "Icon of sf_dark_mirror.exe")
    enable_language(RC)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/icon.rc" CONTENT "1 ICON \"${SF_ICON}\"\n")
    set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/icon.rc" PROPERTIES GENERATED TRUE OBJECT_DEPENDS "${SF_ICON}")
    target_sources(sf_dark_mirror PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/icon.rc")
endif()

find_package(SDL3 CONFIG REQUIRED)

target_link_libraries(sf_dark_mirror
    PRIVATE
        psp_hle
        psp_gfx
        bend_common
        SDL3::SDL3
)

if(WIN32)
    target_link_libraries(sf_dark_mirror
        PRIVATE
            gdi32
            ole32
            windowscodecs
    )
endif()

target_compile_features(sf_dark_mirror PRIVATE cxx_std_20)

# Keyboard, mouse and gamepad button pictures, loaded from the folder next to the executable.
add_custom_command(TARGET sf_dark_mirror POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/prompts" $<TARGET_FILE_DIR:sf_dark_mirror>/prompts
    COMMENT "Copying button pictures"
)

if(WIN32 AND TARGET SDL3::SDL3-shared)
    add_custom_command(TARGET sf_dark_mirror POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:SDL3::SDL3-shared>
            $<TARGET_FILE_DIR:sf_dark_mirror>
        COMMENT "Copying SDL3.dll to sf_dark_mirror output directory"
    )
endif()
