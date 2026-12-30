find_package(Threads REQUIRED)

# Libraries that make calls, under the names of those that Culkan recognizes and of some others.
set(CMAKE_C_VISIBILITY_PRESET default)
set(calling_libraries ${CMAKE_CURRENT_BINARY_DIR}/libraries)
foreach(file_name libcuda.so.0 libnvidia-eglcore.so.0 libGLX_nvidia.so.0 libnvidia-ml.so.0 libnvrm_gpu.so
        libtracer.so)
    add_library(calls_from_${file_name} MODULE calls.c)
    # A call must return into this library, not right into the test.
    target_compile_options(calls_from_${file_name} PRIVATE -fno-optimize-sibling-calls)
    set_target_properties(calls_from_${file_name} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${calling_libraries} PREFIX "" OUTPUT_NAME ${file_name} SUFFIX "")
endforeach()
add_library(waits MODULE waits.c)
target_link_libraries(waits PRIVATE Threads::Threads)
set_target_properties(waits PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${calling_libraries})

# All parts of the library except the backends.
culkan_add_tests(platform_tests
    LIBRARIES culkan_linux culkan_ipc_client
    SOURCES
        stand_in_driver.cpp
        test_caller.cpp
        test_hooks.cpp
        test_platform.cpp
)
target_compile_definitions(platform_tests PRIVATE CALLING_LIBRARIES="${calling_libraries}")

# Programs that must not notice whether Culkan is there. They run without Culkan, with libculkan.so, and
# with a library that has the stand-in as its backend.
add_executable(look_around look_around.c)
culkan_add_tests(program_tests LIBRARIES Threads::Threads SOURCES test_program.cpp)
target_compile_definitions(program_tests PRIVATE LOOK_AROUND="$<TARGET_FILE:look_around>")
add_dependencies(program_tests look_around)

add_executable(load load.c)
target_link_libraries(load PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME load_library_that_waits COMMAND load $<TARGET_FILE:waits>)

add_library(culkan_with_stand_in SHARED stand_in_driver.cpp)
target_link_libraries(culkan_with_stand_in PRIVATE culkan_linux)
target_link_options(culkan_with_stand_in PRIVATE $<TARGET_PROPERTY:culkan,LINK_OPTIONS>)
target_include_directories(culkan_with_stand_in INTERFACE ${CMAKE_SOURCE_DIR}/include)

foreach(library culkan culkan_with_stand_in)
    add_test(NAME program_tests_with_${library} COMMAND program_tests)
    add_test(NAME load_library_that_waits_with_${library} COMMAND load $<TARGET_FILE:waits>)
    # The address sanitizer complains if it is not the first library, but preloaded ones come first.
    set_tests_properties(program_tests_with_${library} load_library_that_waits_with_${library} PROPERTIES
        ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:${library}>;ASAN_OPTIONS=verify_asan_link_order=0"
        TIMEOUT 60)
endforeach()

# The same programs, next to a library that uses the C API before Culkan's start code has run.
add_library(early MODULE early.c)
target_include_directories(early PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(early PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME program_tests_with_early_api_use COMMAND program_tests)
set(preload $<TARGET_FILE:culkan_with_stand_in>:$<TARGET_FILE:early>)
set_tests_properties(program_tests_with_early_api_use PROPERTIES
    ENVIRONMENT "LD_PRELOAD=${preload};ASAN_OPTIONS=verify_asan_link_order=0" TIMEOUT 60)

# Another tool that hooks ioctl() as well, on either side of Culkan.
add_library(tracer MODULE tracer.c)
add_executable(traced traced.c)
target_link_libraries(tracer PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(traced PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME tracer_behind_culkan COMMAND traced)
add_test(NAME tracer_in_front_of_culkan COMMAND traced)
set(culkan_file $<TARGET_FILE:culkan_with_stand_in>)
set(tracer_file $<TARGET_FILE:tracer>)
set_tests_properties(tracer_behind_culkan PROPERTIES
    ENVIRONMENT "LD_PRELOAD=${culkan_file}:${tracer_file};ASAN_OPTIONS=verify_asan_link_order=0")
set_tests_properties(tracer_in_front_of_culkan PROPERTIES
    ENVIRONMENT "LD_PRELOAD=${tracer_file}:${culkan_file};ASAN_OPTIONS=verify_asan_link_order=0")

# libculkan.so itself.
culkan_add_tests(library_tests LIBRARIES ${CMAKE_DL_LIBS} SOURCES test_library.cpp)
add_dependencies(library_tests culkan)
target_compile_definitions(library_tests PRIVATE
    LIBRARY="$<TARGET_FILE:culkan>"
    CULKAN_HEADER="${CMAKE_SOURCE_DIR}/include/culkan/culkan.h"
    NM="${CMAKE_NM}"
    READELF="${CMAKE_READELF}"
)

# A program that is linked with the library and uses the C API. The stand-in is the backend here, too, because a
# real one would open the device files of NVIDIA's driver.
add_executable(library_api_test ${CMAKE_SOURCE_DIR}/tests/core/api_test.c)
target_link_libraries(library_api_test PRIVATE culkan_with_stand_in)
add_test(NAME library_api COMMAND library_api_test)

# The same, but the C library is loaded first. Its ioctl() and close() are then in front of the hooks.
add_executable(library_behind_libc_test ${CMAKE_SOURCE_DIR}/tests/core/api_test.c)
target_link_libraries(library_behind_libc_test PRIVATE c culkan_with_stand_in)
add_test(NAME library_api_behind_libc COMMAND library_behind_libc_test)

# Most of these tests hang if something is wrong.
set_tests_properties(platform_tests program_tests library_tests PROPERTIES TIMEOUT 60)
