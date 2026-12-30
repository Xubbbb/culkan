// Tests the control socket with real connections. Each test runs in a process of its own, because the
// thread that answers lives as long as its process.
#include "core/session.h"
#include "ipc/address.h"
#include "ipc/client.h"
#include "ipc/server.h"
#include "platform/helpers.h"
#include "temporary_folder.h"
#include "test.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <poll.h>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <vector>

using namespace culkan;
using test::contains;
using test::in_child;
using test::log_of;
using Clock = std::chrono::steady_clock;

namespace {

// For all sockets of these tests.
const test::TemporaryFolder g_folder;

// The session of a program that uses an RTX 4090.
Session &running_session() {
    Session &session = *new Session(Config());
    session.add_gpu({find_chip(0x190, 0x2), {64, 11}, "0000:01:00.0"});
    return session;
}

// The path of a new control socket.
std::string open_control_socket() {
    static int        number = 0;
    const std::string path   = g_folder.file(std::to_string(getpid()) + "-" + std::to_string(number++));
    start_server(running_session(), path);
    return path;
}

// The number that the next new file of this process gets.
int next_file_number() {
    const int number = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    close(number);
    return number;
}

bool answers(const std::string &path) {
    const auto reply = ask(path, "status 0");
    return reply && reply->count("chip") && reply->at("chip") == "AD102";
}

// Connects like a client that does not know the rules. Returns -1 if that fails.
int connect_by_hand(const std::string &path, int type = SOCK_SEQPACKET) {
    const int client = socket(AF_UNIX, type, 0);
    if (connect_to(client, *socket_address(path)) == 0) return client;
    close(client);
    return -1;
}

std::string exchange_by_hand(const std::string &path, const std::string &request) {
    const int client = connect_by_hand(path);
    char      text[4096];
    send(client, request.data(), request.size(), MSG_NOSIGNAL);
    const ssize_t length = recv(client, text, sizeof text, 0);
    close(client);
    return length > 0 ? std::string(text, static_cast<size_t>(length)) : "";
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Runs `body` as a program that ends in the normal way, with exit(). Returns its exit status.
int run_program(const std::function<void()> &body) {
    std::cout.flush();
    const pid_t program = fork();
    if (program == 0) {
        alarm(20);
        [&]() noexcept { body(); }(); // An exception must end the child here, as in in_child().
        exit(0);
    }
    return test::status_of(program);
}

} // namespace

// ---- Clients that behave ----

TEST_IN_CHILD(a_client_gets_an_answer) {
    const std::string path = open_control_socket();
    REQUIRE(answers(path));
    REQUIRE(ask(path, "quota 60") == (Reply{{"quota", "53"}}));
    REQUIRE(ask(path, "status 0")->at("quota") == "53");
    REQUIRE(ask(path, "nonsense")->count("error") == 1);
    return true;
}

TEST_IN_CHILD(several_clients_can_come_at_once) {
    const std::string        path   = open_control_socket();
    std::atomic<int>         failed = 0;
    std::vector<std::thread> clients;
    for (int c = 0; c < 8; c++)
        clients.emplace_back([&] {
            for (int i = 0; i < 100; i++) failed += !answers(path);
        });
    for (std::thread &client : clients) client.join();
    REQUIRE(failed == 0);
    return true;
}

TEST_IN_CHILD(the_path_can_contain_the_number_of_the_process) {
    const std::string number = std::to_string(getpid());
    start_server(running_session(), g_folder.file("%p-of-%p"));
    REQUIRE(answers(g_folder.file(number + "-of-" + number)));
    return true;
}

TEST_IN_CHILD(other_users_cannot_open_the_socket) {
    umask(0);
    struct stat file;
    REQUIRE(stat(open_control_socket().c_str(), &file) == 0);
    REQUIRE((file.st_mode & 0777) == 0600);
    return true;
}

TEST_IN_CHILD(nobody_answers_where_no_program_listens) {
    const std::string file = g_folder.file("file"), too_long(200, 'x');
    std::ofstream(file) << "text";
    for (const std::string &path : {g_folder.file("nothing-here"), file, too_long, std::string()})
        REQUIRE(!ask(path, "status 0"));
    return true;
}

TEST_IN_CHILD(a_client_does_not_wait_forever_for_a_program_that_hangs) {
    const std::string path    = g_folder.file("hangs");
    const pid_t       program = fork();
    if (program == 0) {
        alarm(20);
        start_server(running_session(), path);
        for (;;) pause();
    }
    while (!answers(path)) usleep(1000);
    kill(program, SIGSTOP);
    waitpid(program, nullptr, WUNTRACED); // until it has stopped
    const auto start = Clock::now();
    REQUIRE(!ask(path, "status 0"));
    REQUIRE(seconds_since(start) < 10);
    kill(program, SIGKILL);
    return true;
}

// ---- Clients that do not ----

TEST_IN_CHILD(clients_that_say_nothing_do_not_keep_others_waiting_for_long) {
    const std::string path = open_control_socket();
    for (int i = 0; i < 5; i++) REQUIRE(connect_by_hand(path) >= 0);
    const auto start = Clock::now();
    REQUIRE(answers(path));
    REQUIRE(seconds_since(start) < 3);
    return true;
}

TEST_IN_CHILD(clients_that_leave_early_do_no_harm) {
    const std::string path = open_control_socket();
    for (int i = 0; i < 100; i++) {
        close(connect_by_hand(path));
        const int client = connect_by_hand(path);
        send(client, "status 0", 8, MSG_NOSIGNAL);
        close(client);
    }
    REQUIRE(answers(path));
    return true;
}

TEST_IN_CHILD(garbage_gets_an_error) {
    const std::string path = open_control_socket();
    for (const std::string &garbage : {std::string("\0\1\2\3", 4), std::string(128, 'x'), std::string(129, 'x'),
                                       std::string(100000, '\xff')})
        REQUIRE(exchange_by_hand(path, garbage).starts_with("error="));
    REQUIRE(answers(path));
    return true;
}

TEST_IN_CHILD(a_request_that_is_too_long_is_not_cut_until_it_makes_sense) {
    const std::string path = open_control_socket();
    REQUIRE(exchange_by_hand(path, "quota " + std::string(200, '0') + "7").starts_with("error="));
    REQUIRE(ask(path, "status 0")->at("partition") == "off");
    return true;
}

TEST_IN_CHILD(an_empty_message_gets_no_answer) {
    const std::string path = open_control_socket();
    REQUIRE(exchange_by_hand(path, "").empty());
    REQUIRE(answers(path));
    return true;
}

TEST_IN_CHILD(other_kinds_of_sockets_cannot_connect) {
    const std::string path = open_control_socket();
    REQUIRE(connect_by_hand(path, SOCK_STREAM) == -1);
    REQUIRE(connect_by_hand(path, SOCK_DGRAM) == -1);
    REQUIRE(answers(path));
    return true;
}

// ---- The program around it ----

TEST_IN_CHILD(the_programs_signals_are_not_delivered_to_the_thread) {
    const std::string path = open_control_socket();
    // The program waits for a signal here. If the thread did not block it, the signal would end the process.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    kill(getpid(), SIGTERM);
    const timespec second = {.tv_sec = 1, .tv_nsec = 0};
    REQUIRE(sigtimedwait(&signals, nullptr, &second) == SIGTERM);
    REQUIRE(answers(path));

    sigset_t blocked;
    pthread_sigmask(SIG_SETMASK, nullptr, &blocked);
    REQUIRE(!sigismember(&blocked, SIGINT)); // The program's own thread is as before.
    return true;
}

TEST_IN_CHILD(a_program_can_have_too_many_open_files_for_a_while) {
    // The new file gets the lowest free number. So there is room for one more after that, which is the
    // socket itself, but not for a connection.
    const int client = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    rlimit    limit;
    getrlimit(RLIMIT_NOFILE, &limit);
    const rlimit full = {.rlim_cur = static_cast<rlim_t>(client) + 2, .rlim_max = limit.rlim_max};
    setrlimit(RLIMIT_NOFILE, &full);
    const std::string path = open_control_socket();
    REQUIRE(connect_to(client, *socket_address(path)) == 0);
    send(client, "status 0", 8, MSG_NOSIGNAL);

    // The client has to wait, and the thread must not keep a processor core busy in the meantime.
    const std::clock_t before = std::clock();
    char               text[1000];
    usleep(300000);
    REQUIRE(std::clock() - before < CLOCKS_PER_SEC / 10);
    REQUIRE(recv(client, text, sizeof text, MSG_DONTWAIT) == -1);

    setrlimit(RLIMIT_NOFILE, &limit);
    REQUIRE(recv(client, text, sizeof text, 0) > 0);
    return true;
}

TEST_IN_CHILD(without_room_for_another_thread_there_is_no_socket) {
    if (geteuid() == 0) return true; // There is always room for root.
    const std::string path = g_folder.file("no-thread");
    const rlimit      none = {.rlim_cur = 0, .rlim_max = 0};
    setrlimit(RLIMIT_NPROC, &none);
    const std::string log = log_of(LogLevel::Error, [&] { start_server(running_session(), path); });
    REQUIRE(contains(log, "cannot start the thread"));
    REQUIRE(!std::filesystem::exists(path));
    return true;
}

TEST_IN_CHILD(a_program_can_close_files_that_it_does_not_know) {
    const std::string path = open_control_socket();
    REQUIRE(answers(path));
    for (int file = 3; file < 100; file++) close(file);
    ask(path, "status 0"); // The thread was already waiting for this one.
    REQUIRE(!ask(path, "status 0"));
    return true;
}

TEST_IN_CHILD(other_programs_do_not_inherit_the_socket) {
    const int socket = next_file_number();
    open_control_socket();
    REQUIRE(fcntl(socket, F_GETFD) == FD_CLOEXEC);
    return true;
}

TEST_IN_CHILD(a_file_of_the_program_that_gets_the_number_of_our_socket_is_left_alone) {
    const int         number = next_file_number();
    const std::string path   = open_control_socket();
    close(number);

    // The file is another socket at which the program itself listens.
    const std::string own_path    = g_folder.file("own-socket");
    const sockaddr_un own_address = *socket_address(own_path);
    REQUIRE(socket(AF_UNIX, SOCK_SEQPACKET, 0) == number);
    REQUIRE(bind(number, reinterpret_cast<const sockaddr *>(&own_address), sizeof own_address) == 0);
    REQUIRE(listen(number, 1) == 0);

    ask(path, "status 0"); // The thread was already waiting for this one. Does it wait for another?
    REQUIRE(connect_by_hand(own_path) >= 0);
    usleep(50000);
    pollfd own_client = {.fd = number, .events = POLLIN, .revents = 0};
    REQUIRE(poll(&own_client, 1, 0) == 1); // Nobody has taken it from the program.

    REQUIRE(in_child([number] { return test::is_open(number); }));
    return true;
}

// ---- The socket's file ----

TEST(the_file_is_removed_when_the_program_exits) {
    const std::string path = g_folder.file("exits");
    CHECK_EQ(run_program([&] {
                 start_server(running_session(), path);
                 if (!answers(path)) abort();
             }), 0);
    CHECK(!std::filesystem::exists(path));
}

TEST(the_program_can_be_in_another_directory_when_it_exits) {
    CHECK_EQ(run_program([] {
                 if (chdir(g_folder.path().c_str()) != 0) abort();
                 start_server(running_session(), "relative");
                 if (!answers("relative") || chdir("/") != 0) abort();
             }), 0);
    CHECK(!std::filesystem::exists(g_folder.file("relative")));
}

TEST(a_file_that_has_taken_the_place_of_ours_is_not_removed) {
    const std::string path = g_folder.file("replaced");
    CHECK_EQ(run_program([&] {
                 start_server(running_session(), path);
                 unlink(path.c_str());
                 std::ofstream(path) << "from another program";
             }), 0);
    CHECK(std::filesystem::exists(path));
}

TEST_IN_CHILD(a_forked_child_does_not_remove_the_file_when_it_exits) {
    const std::string path = open_control_socket();
    // The address sanitizer hangs in the child if another thread allocates memory during the fork(). So
    // give the new thread the time to start.
    usleep(50000);
    REQUIRE(run_program([] {}) == 0);
    REQUIRE(answers(path));
    return true;
}

TEST_IN_CHILD(a_forked_child_can_have_a_socket_of_its_own) {
    const std::string pattern = g_folder.file("family-%p");
    const auto        path_of = [](pid_t process) {
        return g_folder.file("family-" + std::to_string(process));
    };
    start_server(running_session(), pattern);
    REQUIRE(answers(path_of(getpid())));

    REQUIRE(in_child([&] {
        start_server(running_session(), pattern);
        return answers(path_of(getpid())) && answers(path_of(getppid()));
    }));
    REQUIRE(answers(path_of(getpid())));
    return true;
}

TEST_IN_CHILD(a_child_that_outlives_its_parent_does_not_keep_the_socket) {
    const std::string path = g_folder.file("killed");
    int               ends[2];
    REQUIRE(pipe(ends) == 0);
    const pid_t program = fork();
    if (program == 0) {
        alarm(20);
        start_server(running_session(), path);
        const pid_t child = fork();
        if (child == 0) alarm(20);
        else if (write(ends[1], &child, sizeof child) != sizeof child) abort();
        for (;;) pause();
    }
    pid_t child = 0;
    REQUIRE(read(ends[0], &child, sizeof child) == sizeof child);
    REQUIRE(answers(path));
    kill(program, SIGKILL);
    test::status_of(program);

    // Its file is still there, but it is clear at once that nobody listens. So another program can use it.
    REQUIRE(std::filesystem::exists(path));
    const auto start = Clock::now();
    REQUIRE(!ask(path, "status 0"));
    REQUIRE(seconds_since(start) < 2);
    start_server(running_session(), path);
    REQUIRE(answers(path));
    kill(child, SIGKILL);
    return true;
}

TEST_IN_CHILD(a_socket_that_is_in_use_is_left_alone) {
    const std::string path = open_control_socket();
    REQUIRE(ask(path, "quota 11")->at("quota") == "11");
    const std::string log = log_of(LogLevel::Error, [&] { start_server(running_session(), path); });
    REQUIRE(contains(log, path));
    REQUIRE(contains(log, "in use"));
    REQUIRE(ask(path, "status 0")->at("quota") == "11");
    return true;
}

TEST_IN_CHILD(a_file_that_is_not_a_socket_is_left_alone) {
    const std::string path = g_folder.file("important");
    std::ofstream(path) << "text";
    const std::string log = log_of(LogLevel::Error, [&] { start_server(running_session(), path); });
    REQUIRE(contains(log, path));
    REQUIRE(std::filesystem::file_size(path) == 4);
    return true;
}

TEST_IN_CHILD(the_log_says_why_a_socket_cannot_be_opened) {
    const auto open_at = [](const std::string &path) {
        return log_of(LogLevel::Error, [&] { start_server(running_session(), path); });
    };
    REQUIRE(contains(open_at(g_folder.file("no/such/directory")), "No such file or directory"));
    REQUIRE(contains(open_at(g_folder.file(std::string(200, 'x'))), "too long"));
    REQUIRE(open_at(g_folder.file("works")).empty());
    return true;
}
