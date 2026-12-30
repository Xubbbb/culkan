include(GNUInstallDirs)

# What a library with hooks needs. culkan-record has such a library, too.
add_library(culkan_hook_support STATIC
    caller.cpp
    ending_threads.cpp
    path_of_file.cpp
)
target_link_libraries(culkan_hook_support PUBLIC culkan_core ${CMAKE_DL_LIBS})

# Everything but the backends. The tests put a stand-in in their place.
add_library(culkan_linux OBJECT
    hooks.cpp
    platform.cpp
    start.cpp
)
target_link_libraries(culkan_linux PUBLIC culkan_hook_support culkan_ipc_server)

# The library itself. It has the C API as a file of its own, because the linker only takes those parts of
# culkan_core that something in the library uses.
add_library(culkan SHARED ${CMAKE_SOURCE_DIR}/src/core/api.cpp)
target_link_libraries(culkan PRIVATE culkan_linux culkan_drivers)
target_include_directories(culkan INTERFACE ${CMAKE_SOURCE_DIR}/include)
target_link_options(culkan PRIVATE
    -static-libstdc++ -static-libgcc # so that it loads into programs with an older C++ runtime
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map
    -Wl,--no-undefined # so that a missing function is found here, and not in somebody's program
    -Wl,-z,nodelete    # so that dlclose() does not remove it while its hooks are in use
)
set_target_properties(culkan PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/exports.map
)

install(TARGETS culkan LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_SOURCE_DIR}/include/culkan/culkan.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/culkan)
