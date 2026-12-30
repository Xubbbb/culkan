culkan_add_tests(rm_tests
    LIBRARIES culkan_drivers culkan_rm
    SOURCES
        fake_kernel.cpp
        fake_programs.cpp
        test_arguments.cpp
        test_driver_versions.cpp
        test_objects.cpp
        test_partition.cpp
        test_recordings.cpp
        test_refusals.cpp
        test_sharing.cpp
        test_threads.cpp
)
