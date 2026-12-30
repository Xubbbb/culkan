// Starts ordinary programs with the culkan tool.
#include "checks.h"
#include "run_program.h"
#include "temporary_folder.h"
#include "test.h"

#include <csignal>
#include <filesystem>
#include <sys/stat.h>
#include <unistd.h>

using test::contains;
using test::expect_contains;

namespace {

// An installed copy of the tool, with a runtime folder of its own. A stand-in takes the place of
// libculkan.so.
struct Culkan {
    Culkan() {
        std::filesystem::create_directories(bin + "/" CULKAN_FROM_BIN_TO_LIB);
        std::filesystem::copy(CULKAN_TOOL, bin);
        std::filesystem::copy(CULKAN_FAKE_CULKAN, library);
    }

    test::Finished operator()(const std::vector<std::string> &words, test::Variables variables = {}) const {
        std::vector<std::string> command = {bin + "/culkan"};
        command.insert(command.end(), words.begin(), words.end());
        variables.insert({"XDG_RUNTIME_DIR", folder.path()});
        return test::run(command, variables);
    }

    const test::TemporaryFolder folder;
    const std::string           bin = folder.file("usr/bin");
    const std::string           library =
        std::filesystem::path(bin + "/" CULKAN_FROM_BIN_TO_LIB "/libculkan.so").lexically_normal();
};

} // namespace

TEST(the_program_gets_the_settings_and_the_library) {
    Culkan            culkan;
    const std::string output =
        culkan({"run", "--quota", "20", "--cap", "always", "--no-share", "--log", "off", "env"}).output;
    expect_contains(output, "CULKAN_QUOTA=20\n");
    expect_contains(output, "CULKAN_CAP=always\n");
    expect_contains(output, "CULKAN_SHARE=0\n");
    expect_contains(output, "CULKAN_LOG=off\n");
    expect_contains(output, "CULKAN_SOCKET=" + culkan.folder.file("culkan/%p") + "\n");
    expect_contains(output, "LD_PRELOAD=" + culkan.library + "\n");
}

TEST(settings_that_are_not_given_stay_as_they_are) {
    Culkan            culkan;
    const std::string output = culkan({"run", "env"}, {{"CULKAN_QUOTA", "31"}}).output;
    expect_contains(output, "CULKAN_QUOTA=31\n");
    CHECK(!contains(output, "CULKAN_SHARE="));
    CHECK(!contains(output, "CULKAN_CAP="));
}

TEST(libraries_that_were_already_preloaded_come_after_ours) {
    Culkan            culkan;
    const std::string output = culkan({"run", "env"}, {{"LD_PRELOAD", "libm.so.6"}}).output;
    expect_contains(output, "LD_PRELOAD=" + culkan.library + ":libm.so.6\n");
}

TEST(the_program_takes_the_place_of_the_tool) {
    Culkan               culkan;
    const test::Finished shell = culkan({"run", "sh", "-c", "echo $$; echo \"$1\"", "sh", "two  words"});
    CHECK_EQ(shell.output, std::to_string(shell.process) + "\ntwo  words\n");
}

TEST(the_exit_status_is_the_programs_own) {
    Culkan culkan;
    CHECK_EQ(culkan({"run", "true"}).exit_status, 0);
    CHECK_EQ(culkan({"run", "false"}).exit_status, 1);
    CHECK_EQ(culkan({"run", "--", "sh", "-c", "exit 7"}).exit_status, 7);
    CHECK_EQ(culkan({"run", "sh", "-c", "kill -TERM $$"}).signal, SIGTERM);
}

TEST(a_program_that_cannot_be_started_has_the_exit_status_of_a_shell) {
    Culkan               culkan;
    const test::Finished missing = culkan({"run", "no-such-program"});
    CHECK_EQ(missing.exit_status, 127);
    CHECK_EQ(missing.output, "culkan: cannot start no-such-program: No such file or directory\n");
    CHECK_EQ(culkan({"run", culkan.folder.path()}).exit_status, 126);
}

TEST(a_wrong_command_line_starts_nothing) {
    Culkan               culkan;
    const test::Finished finished = culkan({"run", "--quota", "many", "echo", "started"});
    CHECK_EQ(finished.exit_status, 2);
    CHECK_EQ(finished.output, "culkan: --quota has to be a number from 1, not \"many\" (see --help)\n");
    CHECK_EQ(culkan({"dance"}).exit_status, 2);
}

TEST(the_folder_for_sockets_is_made_for_the_user_alone) {
    Culkan culkan;
    culkan({"run", "true"});
    struct stat info;
    CHECK_EQ(stat(culkan.folder.file("culkan").c_str(), &info), 0);
    CHECK_EQ(info.st_mode & 0777, 0700u);
}

TEST(without_a_folder_for_sockets_the_program_still_runs) {
    Culkan               culkan;
    const test::Finished finished = culkan({"run", "env"}, {{"XDG_RUNTIME_DIR", "/no/such/folder"}});
    CHECK_EQ(finished.exit_status, 0);
    expect_contains(finished.output, "culkan: the other commands will not find this program: cannot make");
    expect_contains(finished.output, "LD_PRELOAD=" + culkan.library + "\n");
    CHECK(!contains(finished.output, "CULKAN_SOCKET"));
}

TEST(without_the_library_nothing_is_started) {
    Culkan culkan;
    std::filesystem::remove(culkan.library);
    const test::Finished finished = culkan({"run", "echo", "started"});
    CHECK_EQ(finished.exit_status, 1);
    CHECK_EQ(finished.output, "culkan: cannot find libculkan.so, which should have been installed together with "
                              "this tool\n");
}

TEST(in_the_build_tree_the_tool_finds_the_library_that_was_built) {
    const test::TemporaryFolder folder;
    const test::Finished        finished =
        test::run({CULKAN_TOOL, "run", "env"}, {{"XDG_RUNTIME_DIR", folder.path()}, {"CULKAN_QUOTA", "off"}});
    CHECK_EQ(finished.exit_status, 0);
    expect_contains(finished.output, "LD_PRELOAD=" CULKAN_LIBRARY "\n");
}

TEST(help_names_every_command) {
    Culkan               culkan;
    const test::Finished help = culkan({"--help"});
    CHECK_EQ(help.exit_status, 0);
    for (const char *command : {"run", "status", "set-quota", "set-mode", "set-cap"}) {
        expect_contains(help.output, command);
        CHECK_EQ(culkan({command, "--help"}).output, help.output);
    }
    CHECK_EQ(culkan({}).output, help.output);
}

TEST(a_programs_own_help_option_is_left_to_the_program) {
    Culkan culkan;
    CHECK_EQ(culkan({"run", "sh", "-c", "echo $1", "sh", "--help"}).output, "--help\n");
}

TEST(the_other_commands_need_a_running_program) {
    Culkan               culkan;
    const test::Finished status = culkan({"status"});
    CHECK_EQ(status.exit_status, 1);
    CHECK_EQ(status.output, "culkan: no program that was started with culkan run is using a GPU\n");
}
