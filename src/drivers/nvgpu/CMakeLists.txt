add_library(culkan_nvgpu STATIC
    calls.cpp
    driver.cpp
    own_channel.cpp
)
target_link_libraries(culkan_nvgpu PUBLIC culkan_core culkan_own_channel)
