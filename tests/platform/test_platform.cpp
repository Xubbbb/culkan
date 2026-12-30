#include "platform/linux/platform.h"

#include "helpers.h"
#include "stand_in_driver.h"
#include "test.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

using namespace culkan;

namespace {

// Any file does for these tests. A device would behave the same.
class TemporaryFile {
public:
    TemporaryFile() { close(mkstemp(path)); }
    ~TemporaryFile() { unlink(path); }
    char path[32] = "/tmp/culkan-test-XXXXXX";
};

std::string value_of(const char *name) {
    const char *value = getenv(name);
    return value ? value : "(not set)";
}

int count(const char *name) {
    int found = 0;
    for (char **variable = environ; *variable; variable++)
        if (std::strncmp(*variable, name, std::strlen(name)) == 0) found++;
    return found;
}

} // namespace

TEST(a_device_can_be_opened_and_mapped) {
    const TemporaryFile device;
    LinuxPlatform       platform;
    const int           file = platform.open_device(device.path);
    CHECK(file >= 0);
    CHECK_EQ(ftruncate(file, 4096), 0);
    CHECK_EQ(platform.path_of(file), std::string(device.path));

    auto *words = static_cast<uint32_t *>(platform.map(file, 4096));
    CHECK(words != nullptr);
    words[3] = 42;
    uint32_t written = 0;
    CHECK_EQ(pread(file, &written, sizeof written, 12), 4);
    CHECK_EQ(written, 42u);
    platform.unmap(words, 4096);
    CHECK_EQ(msync(words, 4096, MS_ASYNC), -1); // Nothing is there any more.
    CHECK_EQ(errno, ENOMEM);

    platform.close_device(file);
    CHECK_EQ(fcntl(file, F_GETFD), -1);
}

TEST(memory_stays_when_the_program_closes_its_file) {
    const TemporaryFile memory;
    LinuxPlatform       platform;
    const int           of_program = platform.open_device(memory.path);
    CHECK_EQ(ftruncate(of_program, 12288), 0);
    CHECK_EQ(platform.size_of(of_program), 12288u);

    const int ours = platform.duplicate(of_program);
    CHECK(ours >= 0 && ours != of_program);
    CHECK(fcntl(ours, F_GETFD) & FD_CLOEXEC); // Programs that this one starts must not get it.
    platform.close_device(of_program);
    CHECK_EQ(platform.size_of(ours), 12288u);
    platform.close_device(ours);

    CHECK_EQ(platform.size_of(ours), 0u);
    CHECK_EQ(platform.duplicate(ours), -1);
}

TEST(a_device_can_be_looked_for_without_opening_it) {
    LinuxPlatform platform;
    CHECK(platform.has_device("/dev/null"));
    CHECK(!platform.has_device("/dev/there-is-no-such-device"));
}

TEST(a_device_that_cannot_be_opened_or_mapped_is_reported) {
    LinuxPlatform platform;
    CHECK_EQ(platform.open_device("/dev/there-is-no-such-device"), -1);
    CHECK(platform.map(-1, 4096) == nullptr);
}

TEST(other_programs_do_not_inherit_our_device_files) {
    const TemporaryFile device;
    LinuxPlatform       platform;
    const int           file = platform.open_device(device.path);
    CHECK_EQ(fcntl(file, F_GETFD), FD_CLOEXEC);
    platform.close_device(file);
}

TEST(a_file_that_is_not_open_has_no_path) {
    LinuxPlatform platform;
    errno = EBADF; // from the call that a backend is handling
    CHECK_EQ(platform.path_of(-1), std::string());
    CHECK_EQ(platform.path_of(987654), std::string());
    CHECK_EQ(errno, EBADF);
}

TEST(calls_that_culkan_makes_itself_do_not_go_through_its_hooks) {
    const TemporaryFile device;
    LinuxPlatform       platform;
    const int           calls = test::driver().calls, closes = test::driver().closes;

    const int file  = platform.open_device(device.path);
    int       bytes = -1;
    CHECK_EQ(platform.driver_call(file, FIONREAD, &bytes), 0);
    CHECK_EQ(bytes, 0);
    CHECK_EQ(platform.driver_call(-1, FIONREAD, &bytes), -1);
    CHECK_EQ(errno, EBADF);
    platform.close_device(file);

    CHECK_EQ(test::driver().calls.load(), calls);
    CHECK_EQ(test::driver().closes.load(), closes);
}

// set_environment() leaves old lists of variables behind, so these tests run in processes of their own.
TEST_IN_CHILD(environment_variables_can_be_set_and_changed) {
    LinuxPlatform platform;
    setenv("CULKAN_TEST_LONGER_NAME", "stays", 1);
    platform.set_environment("CULKAN_TEST", "1");
    REQUIRE(value_of("CULKAN_TEST") == "1");
    platform.set_environment("CULKAN_TEST", "0");
    REQUIRE(value_of("CULKAN_TEST") == "0");
    REQUIRE(count("CULKAN_TEST=") == 1);
    REQUIRE(value_of("CULKAN_TEST_LONGER_NAME") == "stays");

    // The program can still use the usual functions.
    setenv("CULKAN_TEST", "2", 1);
    setenv("CULKAN_TEST_2", "new", 1);
    REQUIRE(value_of("CULKAN_TEST") == "2");
    REQUIRE(value_of("CULKAN_TEST_2") == "new");
    unsetenv("CULKAN_TEST");
    REQUIRE(value_of("CULKAN_TEST") == "(not set)");
    REQUIRE(value_of("PATH") != "(not set)");

    clearenv();
    platform.set_environment("CULKAN_TEST", "3");
    REQUIRE(value_of("CULKAN_TEST") == "3");
    return true;
}

TEST_IN_CHILD(setting_a_variable_to_the_value_it_has_changes_nothing) {
    LinuxPlatform platform;
    platform.set_environment("CULKAN_TEST", "0");
    char **const list = environ;
    platform.set_environment("CULKAN_TEST", "0");
    REQUIRE(environ == list);
    return true;
}

TEST_IN_CHILD(other_threads_can_read_the_environment_while_it_changes) {
    setenv("CULKAN_TEST_STAYS", "here", 1);
    std::atomic<bool> done = false, always_there = true;
    std::thread       reader([&] {
        while (!done)
            if (value_of("CULKAN_TEST_STAYS") != "here") always_there = false;
    });
    LinuxPlatform platform;
    for (int i = 0; i < 500; i++) platform.set_environment(("CULKAN_" + std::to_string(i)).c_str(), "1");
    done = true;
    reader.join();
    return always_there;
}

TEST_IN_CHILD(no_variable_is_lost_if_several_threads_set_one_at_once) {
    LinuxPlatform            platform;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++)
        threads.emplace_back([&platform, t] {
            for (int i = 0; i < 100; i++) {
                const std::string name = "CULKAN_THREAD_" + std::to_string(t) + "_" + std::to_string(i);
                platform.set_environment(name.c_str(), "1");
            }
        });
    for (std::thread &thread : threads) thread.join();
    return count("CULKAN_THREAD_") == 400;
}
