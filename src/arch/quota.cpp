#include "arch/quota.h"

#include <algorithm>

namespace culkan {

unsigned max_quota(Topology gpu) {
    return gpu.tpcs > gpu.gpcs ? gpu.tpcs - gpu.gpcs : 1;
}

unsigned limit_quota(Topology gpu, unsigned tpcs) {
    return std::clamp(tpcs, 1u, max_quota(gpu));
}

unsigned balanced_quota(Topology gpu, unsigned tpcs) {
    unsigned quota = max_quota(gpu);
    if (gpu.gpcs == 0) return quota;
    while (quota > tpcs && quota > gpu.gpcs) quota -= gpu.gpcs;
    return quota;
}

} // namespace culkan
