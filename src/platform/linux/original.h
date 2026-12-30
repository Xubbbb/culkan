// The function that a hook stands in front of, such as the C library's own ioctl().
#pragma once

#include <atomic>
#include <dlfcn.h>

namespace culkan {

template <typename Function>
class Original {
public:
    // `library` is where the function comes from.
    constexpr Original(const char *name, const char *library) : name_(name), library_(library) {}

    // Returns null if the library is not loaded (yet). Several threads may look for the function at the
    // same time, since they all find the same.
    Function *get() {
        Function *function = found_;
        if (!function) found_ = function = reinterpret_cast<Function *>(look_up());
        return function;
    }

    // For libraries that are always loaded.
    template <typename... Arguments>
    auto operator()(Arguments... arguments) {
        return get()(arguments...);
    }

private:
    void *look_up() const {
        // The next function with this name can also be the hook of another tool, which must not be left out.
        if (void *next = dlsym(RTLD_NEXT, name_)) return next;

        // The library is not behind this one. It was loaded first, or for one part of the program only.
        void *library = dlopen(library_, RTLD_LAZY | RTLD_NOLOAD);
        if (!library) return nullptr;
        void *function = dlsym(library, name_);
        dlclose(library);
        return function;
    }

    const char *const       name_;
    const char *const       library_;
    std::atomic<Function *> found_ = nullptr;
};

inline constinit Original<int(int file, unsigned long request, ...)> original_ioctl("ioctl", "libc.so.6");
inline constinit Original<int(int file)>                             original_close("close", "libc.so.6");

// A library that has hooks for these two must call this when it is loaded. The hooks could find the
// functions when they need them. But then a thread that makes a call waits while another one loads a library
// with dlopen(), and that library may be waiting for the first.
inline void find_original_functions() {
    original_ioctl.get();
    original_close.get();
}

} // namespace culkan
