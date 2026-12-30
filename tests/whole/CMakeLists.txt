# Culkan as a whole. Only NVIDIA's kernel driver and the GPU are stand-ins here.
add_library(behind_culkan SHARED behind_culkan.cpp)
target_include_directories(behind_culkan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
target_compile_options(behind_culkan PRIVATE
    -U_FORTIFY_SOURCE  # This would define some of its functions, too.
    -fno-sanitize=all  # The C library calls these functions before a sanitizer is ready.
)

add_executable(print_status print_status.cpp)
target_include_directories(print_status PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(print_status PRIVATE behind_culkan ${CMAKE_DL_LIBS})

culkan_add_tests(whole_tests
    LIBRARIES behind_culkan ${CMAKE_DL_LIBS}
    SOURCES
        ../drivers/nvgpu/fake_nvgpu.cpp
        ../drivers/rm/fake_kernel.cpp
        test_whole.cpp
)
target_compile_definitions(whole_tests PRIVATE
    CALLING_LIBRARIES="$<TARGET_FILE_DIR:calls_from_libcuda.so.0>"
    CULKAN_TOOL="$<TARGET_FILE:culkan_tool>"
    PRINT_STATUS="$<TARGET_FILE:print_status>"
)
add_dependencies(whole_tests culkan culkan_tool print_status
    calls_from_libcuda.so.0 calls_from_libnvidia-eglcore.so.0 calls_from_libnvrm_gpu.so)
set(preload $<TARGET_FILE:culkan>:$<TARGET_FILE:behind_culkan>) # so that no sanitizer comes in between
set_tests_properties(whole_tests PROPERTIES TIMEOUT 60
    ENVIRONMENT "LD_PRELOAD=${preload};ASAN_OPTIONS=verify_asan_link_order=0;TSAN_OPTIONS=die_after_fork=0")
