// Looks at the file libculkan.so, and loads it. Nothing in here may change the partition. With a real backend,
// that would open the device files of NVIDIA's driver.
#include "culkan/culkan.h"
#include "helpers.h"
#include "run_program.h"
#include "test.h"

#include <dlfcn.h>
#include <fstream>
#include <set>
#include <sstream>
#include <string>

namespace {

using Names = std::set<std::string>;

// The functions that culkan.h declares. Each starts with CULKAN_API, and its name with culkan_.
Names functions_of_the_api() {
    Names         names;
    std::ifstream header(CULKAN_HEADER);
    for (std::string line; std::getline(header, line);) {
        if (!line.starts_with("CULKAN_API ")) continue;
        const size_t end   = line.find('(');
        const size_t start = line.rfind("culkan_", end);
        names.insert(line.substr(start, end - start));
    }
    return names;
}

// The names in square brackets on all lines of readelf's output that contain `what`.
Names names_after(const std::string &what) {
    static const std::string about = test::run({READELF, "-d", LIBRARY}).output;
    Names                    names;
    std::istringstream       lines(about);
    for (std::string line; std::getline(lines, line);) {
        if (line.find(what) == std::string::npos) continue;
        const size_t start = line.find('[') + 1;
        names.insert(line.substr(start, line.find(']') - start));
    }
    return names;
}

std::string list(const Names &names) {
    std::string text;
    for (const std::string &name : names) text += name + " ";
    return text;
}

} // namespace

TEST(the_library_offers_its_hooks_and_the_c_api_and_nothing_else) {
    Names expected = functions_of_the_api();
    CHECK(expected.contains("culkan_get_status"));
    expected.insert({"ioctl", "close"});
    Names              offered;
    std::istringstream symbols(test::run({NM, "-D", "--defined-only", LIBRARY}).output);
    for (std::string address, type, name; symbols >> address >> type >> name;) offered.insert(name);
    CHECK_EQ(list(offered), list(expected));
}

// It has to load into programs that come with a C++ runtime of their own, or with none.
TEST(the_library_needs_nothing_but_the_c_library) {
    for (const std::string &needed : names_after("(NEEDED)")) {
        bool known = false;
        for (const char *part : {"libc.so.", "libm.so.", "libdl.so.", "libpthread.so.", "ld-linux-"})
            known |= needed.starts_with(part);
        for (const char *sanitizer : {"libasan.so.", "libtsan.so.", "libubsan.so."}) // in builds for tests
            known |= needed.starts_with(sanitizer);
        CHECK_EQ(known ? "" : needed, "");
    }
}

TEST(programs_ask_for_version_0_of_the_library) { CHECK_EQ(list(names_after("(SONAME)")), "libculkan.so.0 "); }

TEST(a_setting_that_makes_no_sense_is_reported) {
    test::Variables variables = {{"LD_PRELOAD", LIBRARY}, {"CULKAN_LOG", "error"}};
    CHECK_EQ(test::run({"/bin/true"}, variables).output, "");
    variables["CULKAN_QUOTA"] = "many";
    CHECK_EQ(test::run({"/bin/true"}, variables).output,
             "culkan: CULKAN_QUOTA=many is ignored; use a number of TPCs, or off\n");
}

TEST_IN_CHILD(the_library_stays_when_a_program_unloads_it) {
    void *library = dlopen(LIBRARY, RTLD_NOW);
    REQUIRE(library != nullptr);
    const auto get_status = reinterpret_cast<decltype(&culkan_get_status)>(dlsym(library, "culkan_get_status"));
    REQUIRE(get_status != nullptr);
    dlclose(library);
    REQUIRE(dlopen(LIBRARY, RTLD_NOW | RTLD_NOLOAD) == library);
    culkan_status_t status;
    REQUIRE(get_status(0, &status) == 0);
    return test::in_child([] { return true; }); // This runs the library's code for forked children.
}
