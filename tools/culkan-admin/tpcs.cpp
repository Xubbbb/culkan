#include "culkan-admin/tpcs.h"

namespace culkan::admin {

Board::Board(const TpcSet &working, unsigned bits_per_gpc) : tpcs(working) {
    const TpcSet first_gpc = ~TpcSet() >> (working.size() - bits_per_gpc);
    for (size_t bit = 0; bits_per_gpc > 0 && bit < working.size(); bit += bits_per_gpc) {
        const TpcSet gpc = working & first_gpc << bit;
        if (gpc.any()) gpcs.push_back(gpc);
    }
}

Topology Board::topology() const {
    return {static_cast<unsigned>(tpcs.count()), static_cast<unsigned>(gpcs.size())};
}

} // namespace culkan::admin
