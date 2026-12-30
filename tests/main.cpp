// Runs all tests, or those whose name contains the first argument.
#include "core/log.h"
#include "test.h"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

namespace {

struct Test {
    const char *name;
    void (*run)();
};

std::vector<Test> &tests() {
    static std::vector<Test> all;
    return all;
}

bool g_failed;

// Returns whether the test has passed.
bool passes(const Test &test) {
    g_failed = false;
    try {
        test.run();
    } catch (const std::exception &error) {
        std::cout << "an exception has ended this test: " << error.what() << "\n";
        g_failed = true;
    }
    return !g_failed;
}

} // namespace

void test::add(const char *name, void (*run)()) { tests().push_back({name, run}); }
void test::fail() { g_failed = true; }
bool test::has_failed() { return g_failed; }

int main(int argc, char **argv) {
    setenv("CULKAN_LOG", "off", 1); // for tests that start a session from the environment
    culkan::set_log_level(culkan::LogLevel::Off);
    int ran = 0, failed = 0;
    for (const Test &t : tests()) {
        if (argc > 1 && !std::strstr(t.name, argv[1])) continue;
        ran++;
        if (passes(t)) continue;
        failed++;
        std::cout << "FAILED " << t.name << "\n";
    }
    std::cout << ran - failed << " of " << ran << " tests passed\n";
    return failed > 0 || ran == 0;
}
