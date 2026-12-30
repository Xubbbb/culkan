# Stand-ins for Culkan, a program that uses the GPU, a library that it loads, and NVIDIA's kernel drivers.
find_package(Threads REQUIRED)
add_library(fake_culkan SHARED fake_culkan.c)
add_executable(fake_program fake_program.c)
add_library(fake_library SHARED fake_library.c)
add_library(fake_driver SHARED fake_driver.c)
set_target_properties(fake_driver PROPERTIES C_VISIBILITY_PRESET default)
foreach(fake fake_program fake_library fake_driver)
    target_link_libraries(${fake} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
endforeach()

culkan_add_tests(tools_tests
    LIBRARIES culkan_tool_parts culkan_admin_parts culkan_record_parts
    SOURCES
        checks.cpp
        simulated_gpu.cpp
        test_admin.cpp
        test_common.cpp
        test_culkan.cpp
        test_culkan_run.cpp
        test_isolate.cpp
        test_record.cpp
        test_verify.cpp
)

# The tests also start the tools themselves.
include(GNUInstallDirs)
file(RELATIVE_PATH from_bin_to_lib ${CMAKE_INSTALL_FULL_BINDIR} ${CMAKE_INSTALL_FULL_LIBDIR})
target_compile_definitions(tools_tests PRIVATE
    CULKAN_TOOL="$<TARGET_FILE:culkan_tool>"
    CULKAN_ADMIN_TOOL="$<TARGET_FILE:culkan-admin>"
    CULKAN_RECORD_TOOL="$<TARGET_FILE:culkan-record>"
    CULKAN_RECORD_LIBRARY="$<TARGET_FILE:culkan_record_hooks>"
    CULKAN_LIBRARY="$<TARGET_LINKER_FILE:culkan>"
    CULKAN_FROM_BIN_TO_LIB="${from_bin_to_lib}"
    CULKAN_FAKE_CULKAN="$<TARGET_FILE:fake_culkan>"
    CULKAN_FAKE_PROGRAM="$<TARGET_FILE:fake_program>"
    CULKAN_FAKE_LIBRARY="$<TARGET_FILE:fake_library>"
    CULKAN_FAKE_DRIVER="$<TARGET_FILE:fake_driver>"
    NM="${CMAKE_NM}"
    READELF="${CMAKE_READELF}")
add_dependencies(tools_tests culkan_tool culkan-admin culkan-record culkan
    fake_culkan fake_program fake_library fake_driver)
set_tests_properties(tools_tests PROPERTIES TIMEOUT 120) # in case something hangs
