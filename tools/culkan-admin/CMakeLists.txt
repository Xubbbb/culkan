# The culkan-admin tool. Its parts are a library, so that the tests can use them.
add_library(culkan_admin_parts STATIC
    command_line.cpp
    connection.cpp
    gpu.cpp
    isolate.cpp
    nvgpu.cpp
    rm.cpp
    system.cpp
    tasks.cpp
    tpcs.cpp
    verify.cpp
    watch.cpp
)
target_link_libraries(culkan_admin_parts PUBLIC culkan_tools_common culkan_core)

add_executable(culkan-admin main.cpp)
target_link_libraries(culkan-admin PRIVATE culkan_admin_parts)
install(TARGETS culkan-admin RUNTIME)
