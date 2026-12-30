// Does CUDA get as many TPCs as its quota says?
#pragma once

#include "culkan-admin/gpu.h"
#include "culkan-admin/watch.h"

#include <iosfwd>
#include <string>
#include <vector>

namespace culkan::admin {

// Counts how the TPCs were split between compute work and graphics.
//
// Only samples in which both sides had TPCs count. If one side has nothing to do, the other one can have
// all of them, whatever the quota is. And because TPCs change hands one by one, there are short moments
// with any number of them. So the answer is the split that was seen most often.
class SplitStatistics {
public:
    explicit SplitStatistics(Topology gpu) : gpu_(gpu) {}

    void add(const Sample &sample);

    // Was the most frequent split the one that the quota asks for?
    bool quota_works() const;

    // Lists the splits and explains the answer.
    std::string report() const;

private:
    struct Split {
        unsigned quota; // at that time
        unsigned compute_tpcs;
        unsigned samples;
    };

    void               count(unsigned quota, unsigned compute_tpcs);
    std::vector<Split> most_frequent_first() const;
    std::string        why_no_splits() const;

    Topology           gpu_;
    std::vector<Split> splits_;
    unsigned           samples_ = 0;

    // Samples in which there was nothing to check.
    unsigned intra_sm_      = 0;
    unsigned isolated_      = 0; // when graphics had to stay off some TPCs
    unsigned without_quota_ = 0;
};

// Watches the GPU and prints the report. Returns true if the quota works.
bool verify(const Gpu &gpu, TimeLimit limit, std::ostream &out);

} // namespace culkan::admin
