culkan_add_tests(core_tests SOURCES
    test_chip.cpp
    test_commands.cpp
    test_config.cpp
    test_partition.cpp
    test_quota.cpp
    test_recording.cpp
    test_session.cpp
    test_sharing.cpp
)

# The C API as a C program sees it, once without settings and once with a quota.
add_executable(api_test api_test.c)
target_link_libraries(api_test PRIVATE culkan_core)
add_test(NAME api_default COMMAND api_test)
add_test(NAME api_quota COMMAND api_test)
set_tests_properties(api_quota PROPERTIES ENVIRONMENT "CULKAN_QUOTA=20;CULKAN_SHARE=0")
