# What all tests share: the test framework, the player for recorded driver calls, and other helpers.
add_library(culkan_test_support STATIC main.cpp recording.cpp run_program.cpp)
target_include_directories(culkan_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(culkan_test_support PUBLIC culkan_core)
target_compile_definitions(culkan_test_support PRIVATE
    CULKAN_RECORDINGS="${CMAKE_CURRENT_SOURCE_DIR}/recordings")

# culkan_add_tests(name LIBRARIES library... SOURCES file...) builds one test program and registers it.
function(culkan_add_tests name)
    cmake_parse_arguments(TESTS "" "" "LIBRARIES;SOURCES" ${ARGN})
    add_executable(${name} ${TESTS_SOURCES})
    target_link_libraries(${name} PRIVATE culkan_test_support ${TESTS_LIBRARIES})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_subdirectory(core)
add_subdirectory(drivers/rm)
add_subdirectory(drivers/nvgpu)
add_subdirectory(ipc)
add_subdirectory(platform)
add_subdirectory(tools)
add_subdirectory(whole)

option(CULKAN_HARDWARE_TESTS "Build the tests that need a GPU, the CUDA toolkit and the Vulkan SDK" OFF)
if(CULKAN_HARDWARE_TESTS)
    add_subdirectory(hardware)
endif()
