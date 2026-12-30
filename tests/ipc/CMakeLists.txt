culkan_add_tests(ipc_tests
    LIBRARIES culkan_ipc_server culkan_ipc_client
    SOURCES
        test_requests.cpp
        test_socket.cpp
)
# Many of these tests are processes with a thread. The thread sanitizer keeps each one for another second, and
# it ends forked children that start a thread.
set_tests_properties(ipc_tests PROPERTIES
    TIMEOUT 60 ENVIRONMENT "TSAN_OPTIONS=atexit_sleep_ms=0:die_after_fork=0")
