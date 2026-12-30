# What the three tools share.
add_library(culkan_tools_common STATIC launch.cpp words.cpp)
target_include_directories(culkan_tools_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)

include(GNUInstallDirs)
file(RELATIVE_PATH from_bin_to_lib ${CMAKE_INSTALL_FULL_BINDIR} ${CMAKE_INSTALL_FULL_LIBDIR})
target_compile_definitions(culkan_tools_common PRIVATE CULKAN_FROM_BIN_TO_LIB="${from_bin_to_lib}")
