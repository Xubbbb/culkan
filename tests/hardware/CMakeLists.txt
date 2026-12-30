# Tests on a real GPU. CONTRIBUTING.md says how to run them.
find_package(CUDAToolkit REQUIRED)
find_package(Vulkan REQUIRED)
find_program(GLSLANG_VALIDATOR glslangValidator HINTS $ENV{VULKAN_SDK}/bin REQUIRED)

set(compiled ${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx)
add_custom_command(OUTPUT ${compiled} DEPENDS kernels.cu
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} -ptx -o ${compiled} ${CMAKE_CURRENT_SOURCE_DIR}/kernels.cu)
foreach(shader rectangle.vert rectangle.frag count.comp)
    set(result ${CMAKE_CURRENT_BINARY_DIR}/${shader}.spv)
    add_custom_command(OUTPUT ${result} DEPENDS ${shader}
        COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.3 -o ${result} ${CMAKE_CURRENT_SOURCE_DIR}/${shader})
    list(APPEND compiled ${result})
endforeach()
add_custom_target(hardware_test_kernels_and_shaders DEPENDS ${compiled})

add_library(hardware_test_vulkan STATIC vulkan_device.cpp)
target_compile_definitions(hardware_test_vulkan PRIVATE SHADERS="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(hardware_test_vulkan PUBLIC culkan_test_support Vulkan::Vulkan)
add_dependencies(hardware_test_vulkan hardware_test_kernels_and_shaders)

add_executable(second_program second_program.cpp)
target_link_libraries(second_program PRIVATE hardware_test_vulkan)

add_executable(hardware_tests
    cuda_context.cpp
    status.cpp
    test_admin.cpp
    test_partition.cpp
    test_start_and_end.cpp
)
target_compile_definitions(hardware_tests PRIVATE
    KERNELS="${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx"
    CULKAN_ADMIN="$<TARGET_FILE:culkan-admin>"
    SECOND_PROGRAM="$<TARGET_FILE:second_program>")
target_link_libraries(hardware_tests PRIVATE culkan hardware_test_vulkan CUDA::cuda_driver)
add_dependencies(hardware_tests culkan_tool culkan-admin second_program)

# Each test is a process of its own, because it matters what CUDA and Vulkan do first in a process. It runs once with
# each of these options for `culkan run`. If a test also fails with everything switched off, it is not Culkan's fault.
set(options_off --no-share)
set(options_share)
set(options_quota --no-share --quota 4)
set(options_share_and_quota --quota 4)

# add_hardware_tests(FILE LABELS SETTING...) registers all tests in a file.
function(add_hardware_tests file labels)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${file})
    file(STRINGS ${file} lines REGEX "^TEST\\(")
    foreach(line ${lines})
        string(REGEX REPLACE "TEST\\((.*)\\).*" "\\1" test ${line})
        foreach(setting ${ARGN})
            set(name hardware.${setting}.${test})
            add_test(NAME ${name} COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check_gpu.sh
                $<TARGET_FILE:culkan_tool> run ${options_${setting}} -- $<TARGET_FILE:hardware_tests> ${test})
            set_tests_properties(${name} PROPERTIES LABELS "${labels}" RESOURCE_LOCK gpu TIMEOUT 60)
        endforeach()
    endforeach()
endfunction()
add_hardware_tests(test_start_and_end.cpp hardware off share quota share_and_quota)
add_hardware_tests(test_partition.cpp hardware off share quota share_and_quota)
add_hardware_tests(test_admin.cpp "hardware;root" share_and_quota)

# Otherwise, nobody notices if the GPU reports an error in the other tests.
add_test(NAME hardware.the_kernel_log_can_be_read COMMAND sh -c "dmesg > /dev/null || sudo -n dmesg > /dev/null")
set_tests_properties(hardware.the_kernel_log_can_be_read PROPERTIES LABELS "hardware;root")
