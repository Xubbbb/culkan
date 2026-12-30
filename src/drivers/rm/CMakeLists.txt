add_library(culkan_rm STATIC
    address_spaces.cpp
    calls.cpp
    driver.cpp
    objects.cpp
    own_channel.cpp
)
target_link_libraries(culkan_rm PUBLIC culkan_core culkan_own_channel)
