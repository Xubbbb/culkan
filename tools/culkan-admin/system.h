// What culkan-admin needs from the system.
#pragma once

#include <chrono>
#include <string>

namespace culkan::admin {

// The tests have a version of their own, with a simulated driver.
class System {
public:
    virtual ~System() = default;

    virtual bool is_root();
    virtual bool has(const char *path); // Is there such a file?

    // These return -1 or false if they fail, and errno then says why.
    virtual int  open(const char *path);
    virtual int  call(int file, unsigned long request, void *arguments);
    virtual bool write(const char *path, const char *text); // for the settings of a driver

    // Returns the whole text of a file, or nothing if that is not possible. Then errno says why.
    virtual std::string read(const std::string &path);

    // Locks a file until this process ends. Returns false if another process has locked it.
    virtual bool lock(int file);

    virtual std::chrono::steady_clock::time_point now();
    virtual void                                  sleep(std::chrono::nanoseconds time);
};

// The same for a kernel driver of NVIDIA, but these throw if it fails. `purpose` is what the driver should do.
int  open_file(System &system, const std::string &path);
void call_driver(System &system, int file, unsigned long request, void *arguments, const std::string &purpose);

// Opens a file that belongs to one GPU, and keeps every other culkan-admin off that GPU. Two of them would undo
// each other's changes.
int open_alone(System &system, const std::string &path);

} // namespace culkan::admin
