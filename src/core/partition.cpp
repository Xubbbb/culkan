#include "core/partition.h"

#include <algorithm>

namespace culkan {

Partition::Partition(std::optional<unsigned> quota, culkan_cap_t cap) : cap_(cap) {
    if (quota) set_quota(*quota);
}

void Partition::set_mode(culkan_mode_t mode) {
    std::lock_guard lock(mutex_);
    mode_ = mode;
}

unsigned Partition::set_quota(unsigned tpcs) {
    std::lock_guard lock(mutex_);
    quota_ = std::clamp(tpcs, 1u, kLargestQuota);
    return *quota_;
}

void Partition::set_cap(culkan_cap_t cap) {
    std::lock_guard lock(mutex_);
    cap_ = cap;
}

std::optional<Partition::Setting> Partition::requested() const {
    std::lock_guard lock(mutex_);
    if (!mode_ && !quota_) return std::nullopt;
    return Setting{mode_.value_or(CULKAN_INTER_SM), quota_, cap_};
}

std::optional<Partition::Setting> Partition::setting_for(Topology gpu) const {
    std::optional<Setting> setting = requested();
    if (setting && setting->quota) setting->quota = limit_quota(gpu, *setting->quota);
    return setting;
}

} // namespace culkan
