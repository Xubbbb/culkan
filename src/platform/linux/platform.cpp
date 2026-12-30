#include "platform/linux/platform.h"

#include "platform/linux/original.h"
#include "platform/linux/path_of_file.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace culkan {

int LinuxPlatform::driver_call(int file, unsigned long request, void *arguments) {
    return original_ioctl(file, request, arguments);
}

bool LinuxPlatform::has_device(const char *path) { return access(path, F_OK) == 0; }

int LinuxPlatform::open_device(const char *path) { return open(path, O_RDWR | O_CLOEXEC); }

void LinuxPlatform::close_device(int file) { original_close(file); }

int LinuxPlatform::duplicate(int file) { return fcntl(file, F_DUPFD_CLOEXEC, 0); }

size_t LinuxPlatform::size_of(int file) {
    // For memory of a driver, this only asks for the size. It has no position that could change.
    const off_t size = lseek(file, 0, SEEK_END);
    return size < 0 ? 0 : static_cast<size_t>(size);
}

// This does not use setenv(), which can free the list of variables while another thread is reading it.
// It makes a new list instead, and never frees the old one.
void LinuxPlatform::set_environment(const char *name, const char *value) {
    const std::string variable    = std::string(name) + "=" + value;
    const size_t      name_length = std::strlen(name) + 1; // with the equals sign
    const auto        is_this_one = [&](const char *entry) {
        return std::strncmp(entry, variable.c_str(), name_length) == 0;
    };

    std::atomic_ref list_in_use(environ);
    char          **old = list_in_use.load(std::memory_order_acquire);
    while (true) {
        std::vector<char *> variables;
        for (char **entry = old; entry && *entry; entry++) variables.push_back(*entry);
        const auto current = std::ranges::find_if(variables, is_this_one);
        if (current != variables.end() && *current == variable) return;

        char  *mine = strdup(variable.c_str());
        char **list = new char *[variables.size() + 2];
        char **end  = list;
        *end++      = mine;
        end         = std::ranges::remove_copy_if(variables, end, is_this_one).out;
        *end        = nullptr;
        if (list_in_use.compare_exchange_strong(old, list, std::memory_order_acq_rel)) return;

        // Another thread has replaced the list in the meantime. So add the variable to that one.
        delete[] list;
        free(mine);
    }
}

std::string LinuxPlatform::path_of(int file) {
    PathBuffer buffer;
    return std::string(culkan::path_of(file, buffer));
}

void *LinuxPlatform::map(int file, size_t size) {
    void *address = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    return address == MAP_FAILED ? nullptr : address;
}

void LinuxPlatform::unmap(void *address, size_t size) { munmap(address, size); }

} // namespace culkan
