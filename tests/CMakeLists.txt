add_executable(test_vfpu test_vfpu.cpp)
target_link_libraries(test_vfpu PRIVATE psp_hle_core)
add_test(NAME psp_hle.vfpu COMMAND test_vfpu)

add_executable(test_prx_reloc test_prx_reloc.cpp)
target_link_libraries(test_prx_reloc PRIVATE psp_hle_core)
add_test(NAME psp_hle.prx_reloc COMMAND test_prx_reloc)

add_executable(test_iso_byog test_iso_byog.cpp)
target_link_libraries(test_iso_byog PRIVATE psp_hle_core bend_common)
add_test(NAME psp_hle.iso_byog COMMAND test_iso_byog)
