#include "checks.h"
#include "culkan-admin/verify.h"
#include "simulated_gpu.h"
#include "test.h"

#include <sstream>

using namespace culkan::admin;
using test::expect_contains;

namespace {

constexpr culkan::Topology kRtx4090{64, 11};

// A sample in which compute work has the first `compute_tpcs` TPCs.
Sample sample(unsigned quota, unsigned compute_tpcs) {
    Sample s;
    s.quota = quota;
    for (unsigned i = 0; i < compute_tpcs; i++) s.compute.set(i);
    return s;
}

void add(SplitStatistics &statistics, unsigned times, const Sample &s) {
    for (unsigned i = 0; i < times; i++) statistics.add(s);
}

} // namespace

TEST(the_quota_works_if_the_most_frequent_split_has_as_many_tpcs) {
    SplitStatistics statistics(kRtx4090);
    add(statistics, 90, sample(20, 20));
    add(statistics, 7, sample(20, 1));
    add(statistics, 3, sample(20, 22));
    CHECK(statistics.quota_works());
    CHECK_EQ(statistics.report(), "Compute work and graphics both had TPCs in 100 of 100 samples:\n"
                                  "\n"
                                  "   Quota  Compute TPCs   Share\n"
                                  "      20            20   90.0%\n"
                                  "      20             1    7.0%\n"
                                  "      20            22    3.0%\n"
                                  "\n"
                                  "The quota works: most often, compute work had 20 TPCs.\n");
}

TEST(a_single_tpc_is_named_correctly) {
    SplitStatistics statistics(kRtx4090);
    statistics.add(sample(1, 1));
    expect_contains(statistics.report(), "The quota works: most often, compute work had 1 TPC.\n");
}

TEST(times_when_only_one_side_was_running_do_not_count) {
    SplitStatistics statistics(kRtx4090);
    add(statistics, 500, sample(20, 64)); // only CUDA
    add(statistics, 300, sample(20, 0));  // only graphics, or nothing
    add(statistics, 10, sample(20, 20));
    CHECK(statistics.quota_works());
    expect_contains(statistics.report(), "in 10 of 810 samples");
    expect_contains(statistics.report(), "      20            20  100.0%\n");
}

TEST(a_split_that_lasts_long_but_is_seen_less_often_does_not_decide) {
    SplitStatistics statistics(kRtx4090);
    add(statistics, 40, sample(20, 30));
    for (int i = 0; i < 60; i++) {
        statistics.add(sample(20, 20));
        statistics.add(sample(20, 64));
    }
    CHECK(statistics.quota_works());
}

TEST(each_split_is_compared_with_the_quota_at_that_time) {
    SplitStatistics statistics(kRtx4090);
    add(statistics, 30, sample(9, 9));
    add(statistics, 2, sample(42, 9)); // The quota has just changed.
    add(statistics, 50, sample(42, 42));
    CHECK(statistics.quota_works());
    expect_contains(statistics.report(), "      42            42   61.0%\n");
    expect_contains(statistics.report(), "       9             9   36.6%\n");
}

TEST(too_many_tpcs_and_too_few_are_told_apart) {
    SplitStatistics too_many(kRtx4090);
    add(too_many, 10, sample(20, 22));
    CHECK(!too_many.quota_works());
    expect_contains(too_many.report(), "The quota does not work: most often, compute work had 22 TPCs, but "
                                       "the quota was 20.\n");

    SplitStatistics too_few(kRtx4090);
    add(too_few, 10, sample(20, 8));
    CHECK(!too_few.quota_works());
    expect_contains(too_few.report(), "compute work had only 8 TPCs, but the quota was 20. It may not have");
}

TEST(rare_splits_are_summed_up) {
    SplitStatistics statistics(kRtx4090);
    add(statistics, 90, sample(20, 20));
    for (unsigned tpcs = 1; tpcs <= 10; tpcs++) add(statistics, 1, sample(20, tpcs));
    expect_contains(statistics.report(), "              others    6.0%\n");
}

TEST(without_a_split_the_report_says_why) {
    SplitStatistics one_sided(kRtx4090);
    add(one_sided, 10, sample(20, 64));
    CHECK(!one_sided.quota_works());
    expect_contains(one_sided.report(), "never had TPCs at the same time");

    SplitStatistics intra_sm(kRtx4090);
    Sample          s = sample(20, 0);
    s.intra_sm        = true;
    add(intra_sm, 10, s);
    CHECK(!intra_sm.quota_works());
    expect_contains(intra_sm.report(), "intra-SM mode");

    SplitStatistics isolated(kRtx4090);
    Sample          skipping = sample(20, 20);
    skipping.skipped.set(0);
    add(isolated, 10, skipping);
    CHECK(!isolated.quota_works());
    expect_contains(isolated.report(), "Stop culkan-admin isolate for this check");

    SplitStatistics without_quota(kRtx4090);
    add(without_quota, 10, sample(0, 20));
    CHECK(!without_quota.quota_works());
    expect_contains(without_quota.report(), "There was no quota");
}

TEST(verify_watches_the_gpu_and_prints_the_answer) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    int                    step = 0;
    system.next                 = [&] {
        system.run_both_at(20);
        if (++step % 3 == 0) system.compute = test::kRtx4090; // There is no graphics work now and then.
    };
    std::ostringstream out;
    CHECK(verify(gpu, std::chrono::milliseconds(30), out));
    expect_contains(out.str(), "The quota works: most often, compute work had 20 TPCs.");
    CHECK(system.written.empty());

    system.next = [&] {
        system.run_both_at(20);
        system.compute = test::rtx4090_split(42);
    };
    CHECK(!verify(gpu, std::chrono::milliseconds(5), out));
}
