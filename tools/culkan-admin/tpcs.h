// Sets of TPCs, in the form in which the GPU's registers show them.
#pragma once

#include "arch/quota.h"

#include <bitset>
#include <vector>

namespace culkan::admin {

// One bit for each TPC, GPC by GPC. Every GPC has the same number of bits, but some of the bits stand for
// a TPC that is not there or does not work.
using TpcSet = std::bitset<256>;

// The TPCs that work on one GPU.
struct Board {
    Board() = default;
    Board(const TpcSet &working, unsigned bits_per_gpc);

    TpcSet              tpcs;
    std::vector<TpcSet> gpcs; // the same TPCs, split into GPCs

    Topology topology() const;
};

} // namespace culkan::admin
