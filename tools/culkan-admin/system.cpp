#include "culkan-admin/system.h"

#include "common/error.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>

namespace culkan::admin {

bool System::is_root() { return geteuid() == 0; }

bool System::has(const char *path) { return access(path, F_OK) == 0; }

int System::open(const char *path) { return ::open(path, O_RDWR | O_CLOEXEC); }

int System::call(int file, unsigned long request, void *arguments) {
    return ::ioctl(file, request, arguments);
}

bool System::write(const char *path, const char *text) {
    const int file = ::open(path, O_WRONLY | O_CLOEXEC);
    if (file < 0) return false;
    const bool written = ::write(file, text, std::strlen(text)) >= 0;
    close(file);
    return written;
}

std::string System::read(const std::string &path) {
    std::ifstream file(path);
    return {std::istreambuf_iterator<char>(file), {}};
}

bool System::lock(int file) { return flock(file, LOCK_EX | LOCK_NB) == 0; }

std::chrono::steady_clock::time_point System::now() { return std::chrono::steady_clock::now(); }

void System::sleep(std::chrono::nanoseconds time) { std::this_thread::sleep_for(time); }

int open_file(System &system, const std::string &path) {
    const int file = system.open(path.c_str());
    if (file < 0) throw tool::Error("cannot open " + path + ": " + std::strerror(errno));
    return file;
}

void call_driver(System &system, int file, unsigned long request, void *arguments, const std::string &purpose) {
    if (system.call(file, request, arguments) < 0)
        throw tool::Error("cannot ask NVIDIA's driver to " + purpose + ": " + std::strerror(errno));
}

int open_alone(System &system, const std::string &path) {
    const int file = open_file(system, path);
    if (!system.lock(file)) throw tool::Error("another culkan-admin is working with this GPU");
    return file;
}

} // namespace culkan::admin
