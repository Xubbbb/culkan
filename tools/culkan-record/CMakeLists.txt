# The culkan-record tool. Its parts are a library, so that the tests can use them.
add_library(culkan_record_parts STATIC calls.cpp recorder.cpp)
target_include_directories(culkan_record_parts PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(culkan_record_parts PUBLIC culkan_core)

# This library is loaded into other people's programs. So it brings its own C++ runtime, and hides
# everything but the functions that it replaces.
set(exports ${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
add_library(culkan_record_hooks SHARED hooks.cpp)
set_target_properties(culkan_record_hooks PROPERTIES OUTPUT_NAME culkan-record LINK_DEPENDS ${exports})
target_link_libraries(culkan_record_hooks PRIVATE culkan_record_parts culkan_hook_support)
target_link_options(culkan_record_hooks PRIVATE
    -static-libstdc++ -static-libgcc -Wl,--version-script=${exports})

add_executable(culkan-record main.cpp)
target_link_libraries(culkan-record PRIVATE culkan_tools_common)
add_dependencies(culkan-record culkan_record_hooks)
install(TARGETS culkan-record culkan_record_hooks RUNTIME LIBRARY)
