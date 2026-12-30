# core and arch use nothing but the C++ standard library, so they build and run on any machine.
add_library(culkan_core STATIC
    ../arch/chip.cpp
    ../arch/commands.cpp
    ../arch/quota.cpp
    api.cpp
    config.cpp
    log.cpp
    partition.cpp
    session.cpp
    sharing.cpp
)
target_include_directories(culkan_core PUBLIC ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
find_package(Threads REQUIRED)
target_link_libraries(culkan_core PUBLIC Threads::Threads)
