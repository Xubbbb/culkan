#include "culkan-admin/verify.h"

#include "common/text.h"

#include <algorithm>
#include <cstdio>
#include <ostream>

namespace culkan::admin {
namespace {

std::string table_line(const std::string &quota, const std::string &tpcs, unsigned samples, unsigned all) {
    char line[80];
    std::snprintf(line, sizeof line, "  %6s  %12s  %5.1f%%\n", quota.c_str(), tpcs.c_str(),
                  100.0 * samples / all);
    return line;
}

std::string verdict(unsigned quota, unsigned compute_tpcs) {
    const std::string tpcs = tool::number_of("TPC", compute_tpcs);
    if (compute_tpcs == quota) return "The quota works: most often, compute work had " + tpcs + ".\n";
    if (compute_tpcs > quota)
        return "The quota does not work: most often, compute work had " + tpcs + ", but the quota was " +
               std::to_string(quota) + ".\n";
    return "Most often, compute work had only " + tpcs + ", but the quota was " + std::to_string(quota) +
           ". It may not have enough to do for more.\n";
}

} // namespace

void SplitStatistics::add(const Sample &sample) {
    samples_++;
    const auto tpcs = static_cast<unsigned>(sample.compute.count());
    if (sample.intra_sm) intra_sm_++;
    else if (sample.skipped.any()) isolated_++; // The GPU does not show which TPCs compute work has then.
    else if (sample.quota == 0) without_quota_++;
    else if (tpcs > 0 && tpcs < gpu_.tpcs) count(sample.quota, tpcs);
}

void SplitStatistics::count(unsigned quota, unsigned compute_tpcs) {
    for (Split &split : splits_) {
        if (split.quota != quota || split.compute_tpcs != compute_tpcs) continue;
        split.samples++;
        return;
    }
    splits_.push_back({quota, compute_tpcs, 1});
}

std::vector<SplitStatistics::Split> SplitStatistics::most_frequent_first() const {
    std::vector<Split> splits = splits_;
    std::stable_sort(splits.begin(), splits.end(),
                     [](const Split &a, const Split &b) { return a.samples > b.samples; });
    return splits;
}

bool SplitStatistics::quota_works() const {
    if (splits_.empty()) return false;
    const Split most_frequent = most_frequent_first()[0];
    return most_frequent.compute_tpcs == most_frequent.quota;
}

std::string SplitStatistics::report() const {
    if (splits_.empty()) return why_no_splits();
    const std::vector<Split> splits = most_frequent_first();

    unsigned all = 0;
    for (const Split &split : splits) all += split.samples;
    std::string text = "Compute work and graphics both had TPCs in " + std::to_string(all) + " of " +
                       std::to_string(samples_) + " samples:\n\n";

    text += "   Quota  Compute TPCs   Share\n";
    unsigned others = all;
    for (size_t i = 0; i < splits.size() && i < 5; i++) {
        text += table_line(std::to_string(splits[i].quota), std::to_string(splits[i].compute_tpcs),
                           splits[i].samples, all);
        others -= splits[i].samples;
    }
    if (others > 0) text += table_line("", "others", others, all);
    return text + "\n" + verdict(splits[0].quota, splits[0].compute_tpcs);
}

std::string SplitStatistics::why_no_splits() const {
    if (intra_sm_ > samples_ / 2)
        return "The GPU was in intra-SM mode. Graphics and compute work run in the same SMs then, and quotas "
               "have no effect.\n";
    if (isolated_ > samples_ / 2)
        return "Graphics has to stay off some TPCs, and then the GPU does not show the split. Stop "
               "culkan-admin isolate for this check, or run culkan-admin isolate --clear if it was killed.\n";
    if (without_quota_ > samples_ / 2)
        return "There was no quota on this GPU. The program has to run during this check.\n";
    return "Compute work and graphics never had TPCs at the same time, so there was no split to check.\n";
}

bool verify(const Gpu &gpu, TimeLimit limit, std::ostream &out) {
    const StopSignals signals;
    SplitStatistics   statistics(gpu.board().topology());
    watch(gpu, signals, limit, [&](const Sample &sample) { statistics.add(sample); });
    out << statistics.report();
    return statistics.quota_works();
}

} // namespace culkan::admin
