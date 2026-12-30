# The culkan tool. Its parts are a library, so that the tests can use them.
add_library(culkan_tool_parts STATIC command_line.cpp programs.cpp report.cpp talk.cpp)
target_link_libraries(culkan_tool_parts PUBLIC culkan_tools_common culkan_ipc_client culkan_core)

# The target cannot be called culkan, because the library is.
add_executable(culkan_tool main.cpp)
set_target_properties(culkan_tool PROPERTIES OUTPUT_NAME culkan)
target_link_libraries(culkan_tool PRIVATE culkan_tool_parts)
add_dependencies(culkan_tool culkan)
install(TARGETS culkan_tool RUNTIME)
