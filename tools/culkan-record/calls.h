// What a recording needs to know about the calls into NVIDIA's kernel drivers: which files belong to the
// drivers, and which memory belongs to a call.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace culkan::record {

// `path` is the path of an open file, or what Linux shows for a file that has none.
bool is_driver_file(std::string_view path);

// A piece of the program's memory that belongs to a call.
struct Memory {
    int                  pointer_at; // where the arguments point to it, or -1 for the arguments themselves
    const void          *address;
    std::vector<uint8_t> bytes;

    // The place of a number in `bytes` that tells this one GPU from all others. It must not be recorded.
    struct Id {
        size_t at   = 0;
        size_t size = 0;
    };
    Id id = {};
};

// Copies the arguments of a call and the memory that they point to. This is empty for calls that no driver
// backend needs to understand.
std::vector<Memory> copy_memory(std::string_view path, unsigned long request, const void *arguments);

// Copies the same memory once more, to see what the driver has changed.
std::vector<Memory> copy_again(const std::vector<Memory> &memory);

// How large is the memory that a call makes accessible to the GPU? Returns 0 if it does not do that, or if the
// arguments say it. On Jetson, they only contain a file.
size_t size_of_mapped_file(std::string_view path, unsigned long request, const void *arguments);

} // namespace culkan::record
