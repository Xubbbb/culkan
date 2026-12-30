// Which quotas a GPU can use, and which of them are balanced.
#pragma once

namespace culkan {

// How many TPCs and GPCs a GPU has. Only working ones count: an RTX 4090 has 64 TPCs in 11 GPCs,
// although its AD102 chip has room for 72 in 12.
struct Topology {
    unsigned tpcs = 0;
    unsigned gpcs = 0;
};

// No GPU can hold a higher quota than this, because the hardware stores it in 9 bits.
constexpr unsigned kLargestQuota = 511;

// The highest quota. Every GPC must keep one TPC for graphics, or the GPU hangs (Xid 109).
unsigned max_quota(Topology gpu);

// The nearest quota to `tpcs` that the GPU can use.
unsigned limit_quota(Topology gpu, unsigned tpcs);

// The largest balanced quota that is not above `tpcs`, or the smallest one if all are above.
//
// The GPU takes a quota's TPCs from one GPC after another. Counting down from the highest quota, each
// balanced one therefore gives graphics one more TPC in every GPC.
unsigned balanced_quota(Topology gpu, unsigned tpcs);

} // namespace culkan
