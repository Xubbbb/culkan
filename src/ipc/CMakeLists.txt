add_library(culkan_ipc_server STATIC requests.cpp server.cpp)
target_link_libraries(culkan_ipc_server PUBLIC culkan_core)

add_library(culkan_ipc_client STATIC client.cpp)
target_include_directories(culkan_ipc_client PUBLIC ${CMAKE_SOURCE_DIR}/src)
