# What both backends share.
add_library(culkan_own_channel STATIC own_channel.cpp)
target_link_libraries(culkan_own_channel PUBLIC culkan_core)

add_subdirectory(rm)
add_subdirectory(nvgpu)

add_library(culkan_drivers STATIC drivers.cpp)
target_link_libraries(culkan_drivers PUBLIC culkan_core PRIVATE culkan_rm culkan_nvgpu)
