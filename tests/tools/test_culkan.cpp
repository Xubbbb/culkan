// The parts of the culkan tool, without starting it.
#include "checks.h"
#include "culkan/command_line.h"
#include "culkan/culkan.h"
#include "culkan/programs.h"
#include "culkan/report.h"
#include "culkan/talk.h"
#include "run_program.h"
#include "temporary_folder.h"
#include "test.h"

#include <filesystem>
#include <fstream>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

using namespace culkan::tool;
using culkan::Reply;
using test::contains;
using test::expect_contains;
using test::expect_error;

namespace {

// The socket of a program that runs with Culkan. When the object goes away, the file stays behind, as it
// does when a program is killed.
class ProgramSocket {
public:
    ProgramSocket(const test::TemporaryFolder &folder, pid_t process)
        : ProgramSocket(folder, std::to_string(process)) {}

    ProgramSocket(const test::TemporaryFolder &folder, const std::string &name) {
        sockaddr_un       address{};
        const std::string path = folder.file(name);
        address.sun_family     = AF_UNIX;
        path.copy(address.sun_path, sizeof address.sun_path - 1);
        CHECK_EQ(bind(socket_, reinterpret_cast<const sockaddr *>(&address), sizeof address), 0);
        CHECK_EQ(listen(socket_, 1), 0);
    }
    ~ProgramSocket() { close(socket_); }
    ProgramSocket(const ProgramSocket &) = delete;
    ProgramSocket &operator=(const ProgramSocket &) = delete;

    bool has_visitor() const {
        pollfd wanted = {socket_, POLLIN, 0};
        return poll(&wanted, 1, 0) > 0;
    }

private:
    const int socket_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
};

// A program that renders and computes on an RTX 4090, with everything in order.
Reply rtx4090() {
    return {{"chip", "AD102"},
            {"address", "0000:01:00.0"},
            {"tpcs", "64"},
            {"gpcs", "11"},
            {"sharing", "active"},
            {"sharing_reason", culkan_explain(CULKAN_NO_REASON)},
            {"channels", "8"},
            {"partition", "active"},
            {"partition_reason", culkan_explain(CULKAN_NO_REASON)},
            {"mode", "inter-sm"},
            {"quota", "20"},
            {"cap", "beside-graphics"}};
}

std::string with(Reply status, const std::string &field, const std::string &value) {
    status[field] = value;
    return describe(status);
}

} // namespace

// ---- The command line ----

TEST(options_of_run_become_settings) {
    const Run run = parse_run(
        Words({"--quota", "20", "--cap", "always", "--no-share", "--log", "info", "./app", "-x"}));
    const Environment expected = {
        {"CULKAN_QUOTA", "20"}, {"CULKAN_CAP", "always"}, {"CULKAN_SHARE", "0"}, {"CULKAN_LOG", "info"}};
    CHECK(run.settings == expected);
    CHECK(run.program == std::vector<std::string>({"./app", "-x"}));
}

TEST(run_without_options_changes_no_setting) {
    const Run run = parse_run(Words({"./app", "--quota", "20"}));
    CHECK(run.settings.empty());
    CHECK_EQ(run.program.size(), 3u);
}

TEST(two_dashes_end_the_options_of_run) {
    const Run run = parse_run(Words({"--no-share", "--", "--strange-program"}));
    CHECK(run.program == std::vector<std::string>({"--strange-program"}));
}

TEST(run_refuses_what_culkan_would_not_understand) {
    expect_error("--quota", [] { parse_run(Words({"--quota", "0", "app"})); });
    expect_error("--cap", [] { parse_run(Words({"--cap", "never", "app"})); });
    expect_error("--log", [] { parse_run(Words({"--log", "3", "app"})); });
    expect_error("there is no option --fast", [] { parse_run(Words({"--fast", "app"})); });
    expect_error("the value for --quota is missing", [] { parse_run(Words({"--quota"})); });
    expect_error("the program to start is missing", [] { parse_run(Words({"--quota", "20"})); });
}

TEST(the_other_commands_become_requests) {
    CHECK_EQ(parse_talk("status", Words({})).request, "");
    CHECK_EQ(parse_talk("set-quota", Words({"20"})).request, "quota 20");
    CHECK_EQ(parse_talk("set-mode", Words({"intra-sm"})).request, "mode intra-sm");
    CHECK_EQ(parse_talk("set-cap", Words({"always"})).request, "cap always");
}

TEST(the_process_comes_before_the_value) {
    CHECK(!parse_talk("status", Words({})).process);
    CHECK_EQ(parse_talk("status", Words({"4711"})).process.value_or(0), 4711);
    CHECK(!parse_talk("set-quota", Words({"20"})).process);
    const Talk talk = parse_talk("set-quota", Words({"4711", "20"}));
    CHECK_EQ(talk.process.value_or(0), 4711);
    CHECK_EQ(talk.request, "quota 20");
}

TEST(the_other_commands_check_their_words) {
    expect_error("the number of TPCs is missing", [] { parse_talk("set-quota", Words({})); });
    expect_error("TPCS", [] { parse_talk("set-quota", Words({"many"})); });
    expect_error("TPCS", [] { parse_talk("set-quota", Words({"0"})); });
    expect_error("inter-sm, intra-sm", [] { parse_talk("set-mode", Words({"fast"})); });
    expect_error("beside-graphics, always", [] { parse_talk("set-cap", Words({"never"})); });
    expect_error("PID", [] { parse_talk("status", Words({"firefox"})); });
    expect_error("PID", [] { parse_talk("status", Words({"0"})); });
    expect_error("one word too many", [] { parse_talk("status", Words({"1", "2"})); });
}

// ---- The control sockets ----

TEST(the_sockets_are_in_the_runtime_folder_of_the_user) {
    CHECK_EQ(socket_folder("/run/user/1000", 1000), "/run/user/1000/culkan");
    CHECK_EQ(socket_folder(nullptr, 1000), "/tmp/culkan-1000");
    CHECK_EQ(socket_folder("", 1000), "/tmp/culkan-1000");
}

TEST(only_the_user_can_access_the_folder_for_sockets) {
    const test::TemporaryFolder temporary;
    const std::string           folder = temporary.file("culkan");
    make_private(folder);
    make_private(folder); // It can be there already.
    struct stat info;
    CHECK_EQ(stat(folder.c_str(), &info), 0);
    CHECK_EQ(info.st_mode & 0777, 0700u);
}

TEST(a_folder_that_others_can_access_is_not_used) {
    const test::TemporaryFolder temporary;
    const std::string           folder = temporary.file("culkan");
    make_private(folder);
    for (const mode_t others : {0010, 0020, 0001, 0002}) {
        chmod(folder.c_str(), 0700 | others);
        expect_error("not a folder that only you can access", [&] { make_private(folder); });
    }

    // Another user can have made it.
    if (geteuid() != 0) expect_error("not a folder that only you can access", [] { make_private("/root"); });
}

TEST(only_a_folder_is_used_as_the_folder_for_sockets) {
    const test::TemporaryFolder temporary;
    const std::string           link = temporary.file("link"), file = temporary.file("file");
    std::filesystem::create_directory_symlink(temporary.path(), link);
    std::ofstream(file) << "";
    chmod(file.c_str(), 0600);
    expect_error("not a folder", [&] { make_private(link); });
    expect_error("not a folder", [&] { make_private(file); });
    expect_error("cannot make", [&] { make_private(temporary.file("missing/culkan")); });
}

TEST(running_programs_are_listed_in_the_order_of_their_numbers) {
    const test::TemporaryFolder folder;
    const ProgramSocket         sockets[] = {{folder, 40}, {folder, 5}, {folder, 300}, {folder, 1}, {folder, 200}};
    CHECK(find_processes(folder.path()) == std::vector<pid_t>({1, 5, 40, 200, 300}));
}

TEST(sockets_of_programs_that_have_ended_are_deleted) {
    const test::TemporaryFolder folder;
    const ProgramSocket         running(folder, 200);
    { const ProgramSocket ended(folder, 100); }
    CHECK(find_processes(folder.path()) == std::vector<pid_t>({200}));
    CHECK(!std::filesystem::exists(folder.file("100")));
    CHECK(std::filesystem::exists(folder.file("200")));
    CHECK(!running.has_visitor()); // The program does not notice that we look for it.
}

TEST(other_files_in_the_folder_are_ignored) {
    const test::TemporaryFolder folder;
    std::ofstream(folder.file("100")) << "";
    for (const char *name : {"0", "-1", "100.log", "notes"}) { const ProgramSocket abandoned(folder, name); }
    CHECK(find_processes(folder.path()).empty());
    for (const char *name : {"100", "0", "-1", "100.log", "notes"})
        CHECK(std::filesystem::exists(folder.file(name)));
}

TEST(a_folder_with_a_path_that_is_too_long_for_sockets_does_no_harm) {
    const test::TemporaryFolder temporary;
    { const ProgramSocket abandoned(temporary, 100); }
    const std::string folder = temporary.file(std::string(200, 'x'));
    std::filesystem::create_directory(folder);
    std::filesystem::rename(temporary.file("100"), folder + "/100");
    find_processes(folder);
    CHECK(std::filesystem::exists(folder + "/100")); // Nobody can tell whether it is abandoned.
}

TEST(the_only_running_program_does_not_have_to_be_named) {
    const test::TemporaryFolder folder;
    expect_error("no program", [&] { choose_process(folder.path(), std::nullopt); });

    const pid_t         us = getpid();
    const ProgramSocket first(folder, us);
    CHECK_EQ(choose_process(folder.path(), std::nullopt), us);
    CHECK_EQ(choose_process(folder.path(), us), us);
    expect_error("was not started with culkan run", [&] { choose_process(folder.path(), us + 1); });

    const pid_t         in_a_container = 1 << 30; // Outside, there is no such process.
    const ProgramSocket second(folder, in_a_container);
    expect_error("several programs are running, so add the number of the one you mean:\n"
                 "  " + std::to_string(us) + "  tools_tests\n"
                 "  " + std::to_string(in_a_container) + "  ?",
                 [&] { choose_process(folder.path(), std::nullopt); });
    CHECK_EQ(choose_process(folder.path(), in_a_container), in_a_container);
}

TEST(a_request_goes_to_the_socket_of_the_process) {
    std::string   path, request;
    const Program program("/run/user/1000/culkan", 4711, [&](const std::string &p, const std::string &r) {
        path    = p;
        request = r;
        return Reply{{"quota", "20"}};
    });
    CHECK_EQ(program.send("quota 20").at("quota"), "20");
    CHECK_EQ(path, "/run/user/1000/culkan/4711");
    CHECK_EQ(request, "quota 20");
}

TEST(a_program_that_does_not_answer_or_reports_an_error_is_an_error) {
    const Program silent("/x", 4711, [](auto &, auto &) { return std::nullopt; });
    expect_error("(process 4711) does not answer", [&] { silent.send("status 0"); });
    const Program unhappy("/x", 4711, [](auto &, auto &) { return Reply{{"error", "This does not work."}}; });
    expect_error("This does not work.", [&] { unhappy.send("quota 20"); });
}

TEST(the_status_has_every_gpu) {
    const Program program("/x", 4711, [](auto &, const std::string &request) {
        if (request == "status 2") return Reply{{"error", "There is no GPU 2."}};
        return Reply{{"chip", request}};
    });
    const std::vector<Reply> gpus = program.status();
    CHECK_EQ(gpus.size(), 2u);
    CHECK_EQ(gpus[0].at("chip"), "status 0");
    CHECK_EQ(gpus[1].at("chip"), "status 1");
}

TEST(a_change_is_made_before_the_status_is_shown) {
    const test::TemporaryFolder folder;
    const ProgramSocket         socket(folder, getpid());
    std::string                 quota = "20";
    const auto                  ask   = [&](const std::string &path, const std::string &request) {
        CHECK_EQ(path, folder.file(std::to_string(getpid())));
        if (request == "quota 41") quota = "41";
        else if (request != "status 0") return Reply{{"error", "There is only one GPU."}};
        Reply reply    = rtx4090();
        reply["quota"] = quota;
        return reply;
    };
    const std::string name = "tools_tests (process " + std::to_string(getpid()) + ")\n\n";

    CHECK_EQ(talk(parse_talk("status", Words({})), folder.path(), ask), name + describe(rtx4090()));
    const std::string changed = talk(parse_talk("set-quota", Words({"41"})), folder.path(), ask);
    CHECK_EQ(changed, name + with(rtx4090(), "quota", "41"));
    expect_contains(changed, "The nearest balanced quota is 42.");
}

TEST(after_a_change_the_gpu_gets_a_moment_to_confirm_it) {
    const test::TemporaryFolder folder;
    const ProgramSocket         socket(folder, getpid());
    int                         until_confirmed = 0;
    const auto                  ask             = [&](auto &, const std::string &request) {
        if (request == "status 1") return Reply{{"error", "There is only one GPU."}};
        Reply reply = rtx4090();
        if (request == "status 0" && until_confirmed-- > 0) reply["partition"] = "waiting";
        return reply;
    };
    const auto text_of = [&](const char *command, Words words) {
        return talk(parse_talk(command, words), folder.path(), ask);
    };

    until_confirmed = 3;
    expect_contains(text_of("set-quota", Words({"20"})), "Partitioning  active: ");
    until_confirmed = 1000000; // The program does not render at the moment.
    expect_contains(text_of("set-quota", Words({"20"})), "Partitioning  waiting: ");
    until_confirmed = 3;
    expect_contains(text_of("status", Words({})), "Partitioning  waiting: "); // This only looks.
}

TEST(a_change_that_the_program_refuses_is_an_error) {
    const test::TemporaryFolder folder;
    const ProgramSocket         socket(folder, getpid());
    const auto refuse = [](auto &, auto &) { return Reply{{"error", "This does not work."}}; };
    expect_error("This does not work.",
                 [&] { talk(parse_talk("set-quota", Words({"41"})), folder.path(), refuse); });
}

// ---- What the status says ----

TEST(the_status_of_a_program_that_works_as_it_should) {
    CHECK_EQ(describe(rtx4090()),
             "GPU           AD102 at 0000:01:00.0, with 64 TPCs in 11 GPCs\n"
             "Sharing       active: CUDA runs in Vulkan's context, with 8 channels\n"
             "Partitioning  active: the GPU has confirmed the settings below\n"
             "Mode          inter-sm: CUDA's work runs in TPCs of its own\n"
             "Quota         20 TPCs while the GPU also renders\n");
}

// Another version of Culkan could leave the reason out.
TEST(without_a_reason_everything_is_in_order) {
    CHECK_EQ(with(rtx4090(), "sharing_reason", ""), describe(rtx4090()));
}

TEST(the_status_says_why_cuda_does_not_share) {
    Reply status             = rtx4090();
    status["sharing_reason"] = culkan_explain(CULKAN_CUDA_STARTED_FIRST);
    expect_contains(with(status, "sharing", "inactive"),
                    "Sharing       inactive\n              CUDA started before there was a Vulkan device");
    expect_contains(describe(status), "But another CUDA context runs on its own. CUDA started before");
    expect_contains(with(status, "sharing", "off"), "Sharing       off: CUDA runs in a context of its own");
    expect_contains(with(status, "sharing", "waiting"), "Sharing       waiting: ");
}

TEST(the_status_says_whether_the_gpu_has_confirmed_the_settings) {
    Reply status               = rtx4090();
    status["partition_reason"] = culkan_explain(CULKAN_GPU_NOT_RESPONDING);
    expect_contains(with(status, "partition", "waiting"), "has not confirmed the settings below yet");
    expect_contains(with(status, "partition", "inactive"), "inactive\n              The GPU has not run");
}

TEST(without_partitioning_there_is_no_mode_and_no_quota) {
    const std::string text = with(rtx4090(), "partition", "off");
    expect_contains(text, "Partitioning  off");
    CHECK(!contains(text, "Mode"));
    CHECK(!contains(text, "Quota"));
}

TEST(the_status_says_when_the_quota_counts) {
    expect_contains(with(rtx4090(), "cap", "always"), "20 TPCs all the time");
    expect_contains(with(rtx4090(), "quota", "1"), "1 TPC while the GPU also renders");
    expect_contains(with(rtx4090(), "mode", "intra-sm"), "Quota         has no effect in this mode");
    expect_contains(with(rtx4090(), "quota", "0"), "NVIDIA's own");
}

TEST(for_an_unbalanced_quota_the_nearest_balanced_one_is_named) {
    // On an RTX 4090, 9, 20, 31, 42 and 53 are balanced.
    const auto advice = [](const char *quota) { return with(rtx4090(), "quota", quota); };
    expect_contains(advice("41"), "not balanced");
    expect_contains(advice("41"), "nearest balanced quota is 42.\n");
    expect_contains(advice("33"), "nearest balanced quota is 31.\n");
    expect_contains(advice("1"), "nearest balanced quota is 9.\n");
    expect_contains(advice("52"), "nearest balanced quota is 53.\n");
    for (const char *balanced : {"9", "20", "31", "42", "53"}) CHECK(!contains(advice(balanced), "balanced"));
    expect_contains(advice("53"), "the highest possible");
}

TEST(before_the_program_uses_a_gpu_the_status_only_says_what_is_switched_on) {
    const std::string text = describe({{"chip", ""}, {"tpcs", "0"}, {"gpcs", "0"}, {"sharing", "waiting"},
                                       {"partition", "waiting"}, {"mode", "inter-sm"}, {"quota", "41"}});
    expect_contains(text, "GPU           none yet");
    expect_contains(text, "Quota         41 TPCs while the GPU also renders\n");
    CHECK(!contains(text, "balanced"));
}

TEST(a_status_from_another_version_of_culkan_is_no_problem) {
    expect_contains(describe({}), "GPU           none yet");
    expect_contains(with(rtx4090(), "sharing", "resting"), "Sharing       resting\n");
    expect_contains(with(rtx4090(), "mode", "super-sm"), "Mode          super-sm\n");
}
