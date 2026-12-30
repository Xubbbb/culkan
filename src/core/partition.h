// Partitioning: while the GPU also renders, CUDA's work runs in TPCs of its own, and a quota limits
// how many. This class holds what the user asked for. The driver backend passes it on to the GPUs.
#pragma once

#include "arch/quota.h"
#include "culkan/culkan.h"

#include <mutex>
#include <optional>

namespace culkan {

class Partition {
public:
    struct Setting {
        culkan_mode_t           mode;
        std::optional<unsigned> quota; // NVIDIA's own quota applies until someone asks for one
        culkan_cap_t            cap;

        bool operator==(const Setting &) const = default;
    };

    // Partitioning starts switched off if there is no quota.
    Partition(std::optional<unsigned> quota, culkan_cap_t cap);

    // These two switch partitioning on, if it is not on already.
    void     set_mode(culkan_mode_t mode);
    unsigned set_quota(unsigned tpcs); // returns the quota as it was stored, which is at least 1

    void set_cap(culkan_cap_t cap);

    // What the user asked for, or nothing if partitioning is off.
    std::optional<Setting> requested() const;

    // What one GPU should do, which is as much of the request as it can follow. A backend that sends
    // settings from several threads must read this while it holds the lock it sends under. Otherwise
    // an old setting could overtake a newer one.
    std::optional<Setting> setting_for(Topology gpu) const;

private:
    mutable std::mutex           mutex_; // protects everything below
    std::optional<culkan_mode_t> mode_;
    std::optional<unsigned>      quota_;
    culkan_cap_t                 cap_;
};

} // namespace culkan
