#include "platform/linux/caller.h"

#include "core/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <link.h>

namespace culkan {

// dladdr() would do this, too. But it waits for a lock, and there are two cases in which that never ends:
// if a library that is being loaded with dlopen() waits for the thread that makes this call, and in the
// child of a fork(), if another thread of the parent held the lock at that moment.
const char *library_at(const void *address) {
#if __GLIBC_PREREQ(2, 35)
    dl_find_object found;
    if (_dl_find_object(const_cast<void *>(address), &found) != 0) return "";
    return found.dlfo_link_map->l_name;
#else
    // This takes another lock, which is only held for short moments. So only the second case is left.
    struct Search {
        const uintptr_t address;
        const char     *found = "";
    } search{reinterpret_cast<uintptr_t>(address)};
    dl_iterate_phdr(
        [](dl_phdr_info *library, size_t, void *argument) {
            Search &s = *static_cast<Search *>(argument);
            for (int i = 0; i < library->dlpi_phnum; i++) {
                const ElfW(Phdr) &part = library->dlpi_phdr[i];
                if (part.p_type != PT_LOAD) continue;
                if (s.address - library->dlpi_addr - part.p_vaddr < part.p_memsz)
                    s.found = library->dlpi_name;
            }
            return 0;
        },
        &search);
    return search.found;
#endif
}

Caller caller_from_path(std::string_view library) {
    // NVIDIA's Vulkan driver. Vulkan's loader loads one of the first two files, and the others call the kernel
    // driver for it. NVIDIA has more libraries with such names, for OpenCL, video and NVML for example. If they
    // use the GPU, they do that in contexts of their own, which do not concern Culkan.
    static constexpr std::string_view kVulkanDriver[] = {
        "libGLX_nvidia.so", "libEGL_nvidia.so", "libnvidia-glcore.so", "libnvidia-eglcore.so", "libnvidia-glsi.so",
    };
    const std::string_view name    = library.substr(library.rfind('/') + 1);
    const auto             is_name = [&](std::string_view start) { return name.starts_with(start); };
    if (is_name("libcuda.so")) return Caller::Cuda;
    return std::ranges::any_of(kVulkanDriver, is_name) ? Caller::Graphics : Caller::Other;
}

Caller caller_at(const void *address) {
    // Each entry holds an address and, in the two lowest bits, the answer for it. The table has a fixed
    // size because generated code can make calls from ever new addresses. It needs no lock, so signal
    // handlers and forked children can use it. Its size is a prime number, which spreads addresses well.
    static constinit std::array<std::atomic<uint64_t>, 1021> answers;

    const auto             wanted = reinterpret_cast<uint64_t>(address);
    std::atomic<uint64_t> &entry  = answers[wanted % answers.size()];
    const uint64_t         known  = entry;
    if (known >> 2 == wanted) return static_cast<Caller>(known & 3);

    const Caller caller = caller_from_path(library_at(address));
    entry               = wanted << 2 | static_cast<uint64_t>(caller);
    return caller;
}

void mention_caller(const char *library, std::string_view file) {
    if (!file.starts_with("/dev/nvidia")) return;

    static constinit std::array<std::atomic<const char *>, 16> mentioned;
    for (std::atomic<const char *> &entry : mentioned) {
        const char *other = nullptr;
        if (entry.compare_exchange_strong(other, library)) {
            log_info("%s also calls NVIDIA's kernel driver. If it is a tracer that hooks ioctl(), load "
                     "Culkan before it, or CUDA's calls seem to come from there",
                     *library ? library : "the program itself");
            return;
        }
        if (other == library) return;
    }
}

} // namespace culkan
