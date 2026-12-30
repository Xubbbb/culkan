culkan_add_tests(nvgpu_tests LIBRARIES culkan_drivers culkan_nvgpu SOURCES
    fake_nvgpu.cpp
    fake_program.cpp
    test_partition.cpp
    test_recording.cpp
    test_sharing.cpp
)
set_tests_properties(nvgpu_tests PROPERTIES TIMEOUT 60) # so that a deadlock is a failure
