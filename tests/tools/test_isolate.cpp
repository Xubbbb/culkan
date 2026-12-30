#include "checks.h"
#include "culkan-admin/isolate.h"
#include "simulated_gpu.h"
#include "test.h"

#include <csignal>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <utility>

using namespace culkan::admin;
using namespace std::chrono_literals;
using test::expect_contains;
using test::kRtx4090;
using test::rtx4090_split;
using test::skip;
using test::tpcs;

namespace {

const Board kBoard(kRtx4090, 6);

// A GPU on which the tool runs: the register always contains what the isolation has asked for last.
class Simulation {
public:
    explicit Simulation(const Board &board = kBoard) : isolation(board) {}

    void sample(unsigned quota, const TpcSet &compute, bool intra_sm = false, uint32_t context = 7) {
        Sample now;
        now.compute     = compute | skipped; // The GPU counts both.
        now.skipped     = skipped;
        now.intra_sm    = intra_sm;
        now.quota       = quota;
        now.context     = context;
        now.has_kernels = compute.any();
        skipped         = isolation.next(now);
    }

    // CUDA and graphics run at the same time.
    void run_both_at(unsigned quota, unsigned samples) {
        for (unsigned i = 0; i < samples; i++) sample(quota, rtx4090_split(quota));
    }

    // Another program renders. It has the quota that NVIDIA's driver sets, or none. As long as a program has no
    // compute work, the register has no effect on it.
    void run_desktop(unsigned quota, unsigned samples) {
        for (unsigned i = 0; i < samples; i++) {
            Sample now;
            now.skipped = skipped;
            now.quota   = quota;
            now.context = 8;
            skipped     = isolation.next(now);
        }
    }

    // Lets the isolation learn a quota.
    void learn(unsigned quota) {
        run_both_at(quota, 10);
        CHECK_EQ(skipped, rtx4090_split(quota));
    }

    Isolation isolation;
    TpcSet    skipped;
};

size_t first_of(const TpcSet &tpcs) {
    size_t bit = 0;
    while (!tpcs[bit]) bit++;
    return bit;
}

} // namespace

// ---- The check before every write ----

TEST(the_tpcs_that_real_gpus_give_to_cuda_are_safe) {
    for (const unsigned quota : {1, 9, 20, 22, 31, 42, 43, 53})
        CHECK_EQ(problem_with(rtx4090_split(quota), quota, kBoard), "");
    for (const unsigned quota : {1, 2, 3, 4, 5, 6})
        CHECK_EQ(problem_with(test::orin_split(quota), quota, Board(test::kOrin, 4)), "");
}

TEST(tpcs_that_do_not_exist_are_not_safe) {
    expect_contains(problem_with(tpcs({0x20}), 1, kBoard), "does not have"); // The first GPC has 5 TPCs.
    expect_contains(problem_with(tpcs({0, 0, 0x4}), 1, kBoard), "does not have");
}

TEST(another_number_of_tpcs_than_the_quota_is_not_safe) {
    expect_contains(problem_with(rtx4090_split(20), 22, kBoard), "does not fit");
    expect_contains(problem_with({}, 1, kBoard), "does not fit");
}

TEST(every_gpc_has_to_keep_a_tpc_for_graphics) {
    expect_contains(problem_with(tpcs({0x1f}), 5, kBoard), "no TPC left for graphics");
    CHECK_EQ(problem_with(tpcs({0x0f}), 4, kBoard), "");
    expect_contains(problem_with(tpcs({0, 0xf0000000, 0x3}), 6, kBoard), "no TPC left for graphics");
}

// ---- Learning ----

TEST(a_quota_is_isolated_when_its_split_is_stable) {
    Simulation gpu;
    expect_contains(gpu.isolation.state(), "Waiting until exactly one program uses Culkan");
    gpu.run_both_at(20, 9);
    CHECK(gpu.skipped.none());
    gpu.run_both_at(20, 1);
    CHECK_EQ(gpu.skipped, rtx4090_split(20));
    CHECK_EQ(gpu.isolation.state(), "Quota 20: graphics stays off CUDA's 20 TPCs.");
}

TEST(a_split_with_another_number_of_tpcs_is_never_learned) {
    Simulation gpu;
    for (int i = 0; i < 100; i++) gpu.sample(20, rtx4090_split(22));
    for (int i = 0; i < 100; i++) gpu.sample(20, kRtx4090); // only CUDA runs
    for (int i = 0; i < 100; i++) gpu.sample(20, {});       // only graphics runs
    CHECK(gpu.skipped.none());
}

TEST(a_split_that_keeps_changing_is_not_learned) {
    // While TPCs change hands, their number can be right for a moment, but they are not the final ones.
    Simulation gpu;
    for (unsigned i = 0; i < 100; i++) gpu.sample(1, TpcSet(1) << 12 + i % 6);
    CHECK(gpu.skipped.none());
    gpu.run_both_at(1, 10);
    CHECK_EQ(gpu.skipped, rtx4090_split(1));
}

TEST(pauses_of_one_side_do_not_keep_a_split_from_being_learned) {
    Simulation gpu;
    for (int i = 0; i < 10; i++) {
        gpu.sample(20, kRtx4090);
        gpu.sample(20, {});
        gpu.sample(20, rtx4090_split(20));
    }
    CHECK_EQ(gpu.skipped, rtx4090_split(20));
}

TEST(nothing_is_learned_while_graphics_has_to_stay_off_tpcs) {
    // The GPU counts these as compute TPCs. Here someone else has set 20 of them, and CUDA uses none.
    Isolation isolation(kBoard);
    Sample    now;
    now.quota   = 20;
    now.compute = now.skipped = rtx4090_split(20);
    for (int i = 0; i < 100; i++) CHECK(isolation.next(now).none());
}

TEST(a_split_that_is_not_safe_is_refused) {
    const Board tiny(tpcs({0x3f}), 3); // 2 GPCs with 3 TPCs each
    Simulation  gpu(tiny);
    for (int i = 0; i < 20; i++) gpu.sample(3, tpcs({0x07})); // all of the first GPC
    CHECK(gpu.skipped.none());
    expect_contains(gpu.isolation.state(), "Quota 3: graphics can use all TPCs, because a GPC would have");

    // The GPU may have been about to change it.
    for (int i = 0; i < 10; i++) gpu.sample(3, tpcs({0x0b}));
    CHECK_EQ(gpu.skipped, tpcs({0x0b}));
    CHECK_EQ(gpu.isolation.state(), "Quota 3: graphics stays off CUDA's 3 TPCs.");
}

TEST(every_quota_of_the_board_can_be_isolated) {
    // The real board hands out TPCs in rounds: every GPC gives one before the first one gives another.
    Simulation gpu;
    TpcSet     split;
    unsigned   quota = 0;
    for (int round = 0; round < 5; round++) {
        for (const TpcSet &gpc : kBoard.gpcs) {
            const TpcSet left = gpc & ~split;
            if (left.count() == 1) continue;
            split.set(first_of(left));
            quota++;
            for (int i = 0; i < 10; i++) gpu.sample(quota, split);
            CHECK_EQ(gpu.skipped, split);
        }
    }
    CHECK_EQ(quota, 53u);
}

// ---- Following the quota ----

TEST(a_higher_quota_only_takes_more_tpcs_from_graphics) {
    Simulation gpu;
    gpu.learn(9);
    for (const unsigned quota : {20, 42, 53}) {
        const TpcSet before = gpu.skipped;
        gpu.run_both_at(quota, 9);
        CHECK_EQ(gpu.skipped, before);
        gpu.run_both_at(quota, 1);
        CHECK_EQ(gpu.skipped, rtx4090_split(quota));
    }
}

TEST(for_a_lower_quota_graphics_first_gets_all_tpcs_back) {
    Simulation gpu;
    gpu.learn(42);
    for (const unsigned quota : {20, 9, 1}) {
        const TpcSet before = gpu.skipped;
        gpu.run_both_at(quota, 9);
        CHECK_EQ(gpu.skipped, before);
        gpu.run_both_at(quota, 1);
        CHECK(gpu.skipped.none());
        gpu.run_both_at(quota, 9);
        CHECK(gpu.skipped.none());
        gpu.run_both_at(quota, 1);
        CHECK_EQ(gpu.skipped, rtx4090_split(quota));
    }
}

TEST(other_programs_change_nothing) {
    Simulation gpu;
    gpu.learn(20);
    for (const unsigned quota : {9, 42, 20})
        for (int i = 0; i < 1000; i++) gpu.sample(quota, rtx4090_split(quota), false, 9); // This one also uses Culkan.
    for (int i = 0; i < 1000; i++) gpu.sample(0, kRtx4090, false, 10);                    // This one only uses CUDA.
    CHECK_EQ(gpu.skipped, rtx4090_split(20));
    CHECK(gpu.isolation.context() == 7u);
}

TEST(the_isolation_stays_until_the_program_has_ended) {
    Simulation gpu;
    CHECK(!gpu.isolation.is_missing());
    gpu.learn(20);
    gpu.run_desktop(22, 99);
    CHECK(!gpu.isolation.is_missing());
    gpu.run_both_at(20, 1);
    for (int i = 0; i < 3; i++) { // This is not true all the time, because looking for the program takes a moment.
        gpu.run_desktop(22, 99);
        CHECK(!gpu.isolation.is_missing());
        gpu.run_desktop(22, 1);
        CHECK(gpu.isolation.is_missing());
    }
    CHECK_EQ(gpu.skipped, rtx4090_split(20)); // It may only pause.

    gpu.isolation.forget();
    CHECK(!gpu.isolation.context());
    CHECK(!gpu.isolation.is_missing());
    gpu.run_desktop(22, 1);
    CHECK(gpu.skipped.none());
    expect_contains(gpu.isolation.state(), "Waiting");
    for (int i = 0; i < 10; i++) gpu.sample(9, rtx4090_split(9), false, 9); // the next one
    CHECK_EQ(gpu.skipped, rtx4090_split(9));
    CHECK(gpu.isolation.context() == 9u);
}

TEST(while_only_one_side_runs_the_isolation_stays) {
    Simulation gpu;
    gpu.learn(20);
    for (int i = 0; i < 1000; i++) gpu.sample(20, kRtx4090);
    for (int i = 0; i < 1000; i++) gpu.sample(20, {});
    CHECK_EQ(gpu.skipped, rtx4090_split(20));
}

TEST(a_desktop_that_renders_between_two_frames_changes_nothing) {
    Simulation gpu;
    gpu.learn(20);
    for (int frame = 0; frame < 100; frame++) {
        gpu.run_desktop(frame % 2 ? 22 : 0, 15);
        CHECK_EQ(gpu.skipped, rtx4090_split(20));
        gpu.run_both_at(20, 1);
        CHECK_EQ(gpu.skipped, rtx4090_split(20));
    }
}

TEST(a_desktop_changes_nothing_if_the_gpu_does_not_show_the_context) {
    Simulation gpu; // It is from before Ampere.
    for (int i = 0; i < 10; i++) gpu.sample(20, rtx4090_split(20), false, 0);
    for (int i = 0; i < 1000; i++) gpu.sample(i % 2 ? 9 : 0, {}, false, 0);
    CHECK_EQ(gpu.skipped, rtx4090_split(20));
}

TEST(a_new_quota_is_learned_although_a_desktop_renders_in_between) {
    Simulation gpu;
    gpu.learn(20);
    for (int frame = 0; frame < 20; frame++) {
        gpu.run_desktop(22, 6);
        gpu.run_both_at(42, 10);
    }
    CHECK_EQ(gpu.skipped, rtx4090_split(42));
}

TEST(a_new_quota_is_followed_although_a_desktop_has_the_old_one) {
    Simulation gpu;
    gpu.learn(22); // NVIDIA's own quota, which the desktop can have as well
    for (int frame = 0; frame < 20; frame++) {
        gpu.run_desktop(22, 6);
        gpu.run_both_at(9, 10);
    }
    CHECK_EQ(gpu.skipped, rtx4090_split(9));
}

TEST(nothing_is_learned_while_the_engine_changes_the_context) {
    // Such a sample can show the split and the quota of a program that has just left.
    Isolation isolation(kBoard);
    Sample    now;
    now.compute     = rtx4090_split(20);
    now.quota       = 20;
    now.has_kernels = true;
    for (int i = 0; i < 100; i++) CHECK(isolation.next(now).none());
    CHECK(!isolation.context());

    now.context = 7;
    for (int i = 0; i < 9; i++) CHECK(isolation.next(now).none());
    now.context.reset();
    CHECK(isolation.next(now).none());
    now.context = 7;
    CHECK_EQ(isolation.next(now), rtx4090_split(20));
    CHECK(isolation.context() == 7u);
}

TEST(without_a_quota_graphics_gets_all_tpcs_back) {
    Simulation gpu;
    gpu.learn(20);
    for (int i = 0; i < 9; i++) gpu.sample(0, kRtx4090);
    CHECK_EQ(gpu.skipped, rtx4090_split(20));
    gpu.sample(0, kRtx4090);
    CHECK(gpu.skipped.none());
    expect_contains(gpu.isolation.state(), "Waiting");

    gpu.run_both_at(20, 10);
    CHECK_EQ(gpu.skipped, rtx4090_split(20));
}

TEST(nothing_is_learned_in_intra_sm_mode) {
    Simulation gpu;
    for (int i = 0; i < 100; i++) gpu.sample(42, rtx4090_split(42), true);
    gpu.run_both_at(42, 9);
    CHECK(gpu.skipped.none());
}

TEST(in_intra_sm_mode_the_isolation_stays) {
    // The GPU does not give TPCs back to graphics in this mode.
    Simulation gpu;
    gpu.learn(20);
    for (const unsigned quota : {20, 9, 0})
        for (int i = 0; i < 200; i++) gpu.sample(quota, kRtx4090, true);
    CHECK_EQ(gpu.skipped, rtx4090_split(20));
}

// ---- The tool as a whole ----

namespace {

// Runs the tool next to a program that changes its quota, and checks what the tool does.
void isolate_quotas(test::SimulatedGpu &system, unsigned low, unsigned high) {
    const Gpu gpu(system);
    int       step = 0;
    system.run_both_at(low);
    system.next = [&] {
        step++;
        if (step == 200) system.run_both_at(high);
        if (step == 400) system.run_both_at(low);
        if (step == 800) raise(SIGTERM);
    };
    std::ostringstream out;
    CHECK(isolate(gpu, test::kTooLong, out));

    // When the quota goes down, graphics first gets all TPCs back.
    const TpcSet few = system.split(low), many = system.split(high);
    CHECK(system.written == std::vector<TpcSet>({few, many, {}, few, {}}));
    CHECK_EQ(system.gpu_quota(), low);

    const auto isolated = [](unsigned quota) {
        const std::string number = std::to_string(quota);
        return "Quota " + number + ": graphics stays off CUDA's " + number + " TPCs.\n";
    };
    const std::string waiting = "Waiting until exactly one program uses Culkan, and runs CUDA and graphics at the same "
                                "time with a quota. Graphics can use all TPCs.\n";
    CHECK_EQ(out.str(), waiting + isolated(low) + isolated(high) + waiting + isolated(low) +
                            "Stopped. Graphics can use all TPCs again.\n");
}

} // namespace

TEST(isolate_follows_the_quota_and_clears_the_register_at_the_end) {
    test::SimulatedRtx4090 rtx4090;
    isolate_quotas(rtx4090, 20, 42);
    test::SimulatedOrin orin;
    isolate_quotas(orin, 2, 6);
}

TEST(isolate_tries_again_if_the_engine_has_not_followed) {
    test::SimulatedOrin system;
    const Gpu           gpu(system);
    std::ostringstream  out;
    int                 changes = 0;
    bool                is_over = false;
    system.run_both_at(4);
    system.does_not_follow = test::kOrin;
    system.next_change     = [&] {
        changes++;
        if (changes < 10) CHECK(out.str().find("stays off") == std::string::npos);
        if (changes == 9) system.does_not_follow = {}; // Until then, each change was taken back.
        if (changes == 10) CHECK(system.skipped.any());
    };
    system.next = [&] {
        if (changes == 9 && !system.host_is_stopped && !std::exchange(is_over, true)) raise(SIGTERM);
    };
    CHECK(isolate(gpu, test::kTooLong, out));
    CHECK_EQ(changes, 10);
    expect_contains(out.str(), "Quota 4: graphics stays off CUDA's 4 TPCs.\nStopped.");
}

TEST(isolate_works_beside_an_ordinary_cuda_program) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(20);
    system.switch_to(8);
    system.compute = system.working; // It uses all TPCs, and has no quota.
    system.take_turns_with(7, 1000us);
    bool is_over       = false;
    system.next_change = [&] { CHECK_EQ(system.context, 7u); };
    system.next        = [&] {
        if (system.skipped.any() && !system.host_is_stopped && !std::exchange(is_over, true)) raise(SIGTERM);
    };
    std::ostringstream out;
    CHECK(isolate(gpu, test::kTooLong, out));
    expect_contains(out.str(), "Quota 20: graphics stays off");
    CHECK(system.written == std::vector<TpcSet>({rtx4090_split(20), {}}));
}

TEST(isolate_stays_with_a_program_until_it_has_ended) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    int                    step = 0;
    system.run_both_at(20);
    system.next = [&] {
        step++;
        if (step == 100 || step == 1200) { // The program pauses, and only a desktop is there.
            system.compute = {};
            system.switch_to(8);
        }
        if (step == 300) { // It goes on.
            system.switch_to(7);
            system.run_both_at(20);
        }
        if (step == 400) { // Now it has ended,
            system.compute = {};
            system.switch_to(8);
            system.programs.clear();
        }
        if (step == 1100) { // and here is the next one.
            system.programs = {4712};
            system.switch_to(9);
            system.run_both_at(9);
        }
        if (step == 1400) {
            system.switch_to(9);
            system.run_both_at(9);
        }
        if (step == 1500) raise(SIGTERM);
    };
    std::ostringstream out;
    CHECK(isolate(gpu, test::kTooLong, out));
    CHECK(system.written == std::vector<TpcSet>({rtx4090_split(20), {}, rtx4090_split(9), {}}));
}

TEST(isolate_changes_nothing_while_a_second_program_uses_culkan) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    int                    step = 0;
    system.run_both_at(20);
    system.next = [&] {
        step++;
        if (step == 100) {
            system.programs = {4711, 4712};
            system.run_both_at(42);
        }
        if (step == 200) {
            CHECK_EQ(system.skipped, rtx4090_split(20));
            system.programs = {4711};
        }
        if (step == 300) raise(SIGTERM);
    };
    std::ostringstream out;
    CHECK(isolate(gpu, test::kTooLong, out));
    CHECK(system.written == std::vector<TpcSet>({rtx4090_split(20), rtx4090_split(42), {}}));
}

TEST(isolate_says_so_if_it_cannot_clear_the_register_in_the_end) {
    using Reason           = std::function<void(test::SimulatedGpu &, bool)>;
    const Reason reasons[] = {
        [](test::SimulatedGpu &system, bool is_there) { system.kernels_pause = is_there; },
        [](test::SimulatedGpu &system, bool is_there) { system.mode = is_there ? 2 : 0; }, // intra-SM
        [](test::SimulatedGpu &system, bool is_there) { system.programs.resize(is_there ? 2 : 1); },
    };
    for (const Reason &reason : reasons) {
        test::SimulatedRtx4090 system;
        const Gpu              gpu(system);
        bool                   is_over = false;
        system.run_both_at(20);
        system.next = [&] {
            if (system.skipped.none() || system.host_is_stopped || std::exchange(is_over, true)) return;
            reason(system, true);
            raise(SIGTERM);
        };
        std::ostringstream out;
        CHECK(!isolate(gpu, test::kTooLong, out));
        CHECK_EQ(system.skipped, rtx4090_split(20)); // Changing it now could hang the GPU.
        CHECK_EQ(system.written.size(), 1u);
        expect_contains(out.str(), "Stopped. Graphics still stays off some TPCs.");

        reason(system, false);
        CHECK(clear(gpu));
        CHECK(system.skipped.none());
    }
}

TEST(clear_lends_cuda_the_old_quota_if_it_is_lower_now) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(42);
    CHECK(skip(gpu, rtx4090_split(42)));
    system.run_both_at(31);
    const uint32_t quota = system.quota;
    system.next_change   = [&] { CHECK_EQ(system.gpu_quota(), 42u); };
    system.written.clear();
    CHECK(clear(gpu));
    CHECK(system.written == std::vector<TpcSet>({TpcSet()})); // It works at once.
    CHECK_EQ(system.quota, quota);
}

TEST(clear_first_isolates_all_tpcs_of_cuda_if_these_are_more) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(20);
    CHECK(skip(gpu, rtx4090_split(20)));
    system.run_both_at(42);
    system.written.clear();
    CHECK(clear(gpu));
    CHECK(system.written == std::vector<TpcSet>({rtx4090_split(42), {}}));
    CHECK_EQ(system.gpu_quota(), 42u);
}

TEST(clear_never_takes_all_tpcs_from_graphics) {
    test::SimulatedOrin system;
    const Gpu           gpu(system);
    system.run_both_at(4);
    CHECK(skip(gpu, test::orin_split(4)));
    system.compute      = test::kOrin; // Now CUDA runs alone.
    system.cuda_is_last = true;
    CHECK(clear(gpu)); // The simulated GPU checks each value.
    CHECK(system.skipped.none());
}

TEST(clear_does_not_give_the_quota_of_one_program_to_the_next) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(42);
    CHECK(skip(gpu, rtx4090_split(42)));
    system.run_both_at(31);
    system.next = [&] {
        if (system.gpu_quota() != 42 || system.host_is_stopped || system.context == 8) return;
        system.compute = {}; // While the program has the old quota, it ends.
        system.programs.clear();
        system.switch_to(8);
        system.run_both_at(42); // The next one has this quota anyway.
        system.kept_off = rtx4090_split(42);
    };
    clear(gpu, 7);
    CHECK_EQ(system.context, 8u);
    CHECK_EQ(system.gpu_quota(), 42u);
}

TEST(clear_finds_the_program_beside_others) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(20);
    CHECK(skip(gpu, rtx4090_split(20)));
    for (const bool has_cuda : {false, true}) { // a desktop, or an ordinary CUDA program
        CHECK(gpu.skip_graphics(rtx4090_split(20), 7));
        system.switch_to(8);
        if (has_cuda) system.compute = system.working;
        system.take_turns_with(7, 1000us);
        CHECK(clear(gpu)); // This does not know which one it is.
        CHECK(system.skipped.none());
        CHECK_EQ(system.context, 7u);
        CHECK(system.kept_off.none());
        system.take_turns_with(8, 1h);
    }
}

TEST(clear_only_takes_the_kernels_of_the_right_program) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(20);
    CHECK(skip(gpu, rtx4090_split(20)));
    system.switch_to(8); // This one also uses Culkan, and its graphics stays off the same TPCs.
    system.run_both_at(20);
    system.kept_off    = rtx4090_split(20);
    int calls          = 0;
    system.next_change = [&] { CHECK_EQ(system.context, 7u); };
    system.next        = [&] {
        if (++calls != 100) return;
        system.compute = {};
        system.switch_to(7);
    };
    CHECK(clear(gpu, 7));
    CHECK(calls > 100);
    CHECK(system.kept_off.none());
}

TEST(clear_does_not_need_kernels_if_the_program_has_ended) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(22); // NVIDIA's own quota for the desktop
    system.compute = {};
    system.skipped = rtx4090_split(42);
    system.next    = [&] { CHECK_EQ(system.gpu_quota(), 22u); };
    CHECK(!clear(gpu));
    CHECK_EQ(system.skipped, rtx4090_split(42));
    system.programs.clear();
    const auto start = system.now();
    CHECK(clear(gpu));
    CHECK(system.skipped.none());
    CHECK(system.now() - start > 400ms); // It takes a moment until its contexts are gone.
}

TEST(isolate_ends_when_the_time_is_over) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(20);
    std::ostringstream out;
    isolate(gpu, 5ms, out);
    CHECK(system.skipped.none());
    expect_contains(out.str(), "Stopped.");
}

TEST(any_signal_clears_the_register) {
    for (const int signal : {SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGPIPE, SIGTSTP, SIGUSR1}) {
        test::SimulatedRtx4090 system;
        const Gpu              gpu(system);
        system.run_both_at(20);
        system.next = [&] {
            if (system.skipped.any()) raise(signal); // Also while the tool clears the register.
        };
        const StopSignals  wait_for_us; // or the last one would end the test
        std::ostringstream out;
        isolate(gpu, test::kTooLong, out);
        CHECK_EQ(system.written.at(0), rtx4090_split(20));
        CHECK(system.skipped.none());
        CHECK(wait_for_us.wait(0ns));
    }
}

TEST(a_problem_clears_the_register_too) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(20);
    system.next = [&] {
        if (system.skipped.none() || system.host_is_stopped) return;
        system.next = [] {};
        throw std::runtime_error("something went wrong");
    };
    std::ostringstream out;
    bool               noticed = false;
    try {
        isolate(gpu, test::kTooLong, out);
    } catch (const std::runtime_error &) {
        noticed = true;
    }
    CHECK(noticed);
    CHECK_EQ(system.written.size(), 2u);
    CHECK(system.skipped.none());
}

TEST(what_a_killed_tool_has_left_behind_is_cleared_first) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    system.run_both_at(20);
    system.skipped = system.kept_off = rtx4090_split(20);
    std::ostringstream out;
    isolate(gpu, 1ms, out);
    CHECK(system.written.at(0).none());

    // It can also have stopped the whole engine.
    test::SimulatedRtx4090 stopped;
    const Gpu              other(stopped);
    stopped.run_both_at(20);
    stopped.host_is_stopped = true;
    isolate(other, 100ms, out);
    expect_contains(out.str(), "Quota 20: graphics stays off");
}

TEST(a_register_that_the_gpu_has_reset_is_set_again) {
    test::SimulatedRtx4090 system;
    const Gpu              gpu(system);
    int                    resets = 0;
    int                    calls  = 0; // since the register was set, and the first one is still a part of that
    system.run_both_at(20);
    system.next = [&] {
        calls = system.skipped.any() ? calls + 1 : 0;
        if (calls == 2 && ++resets <= 2) system.skipped = {}; // as the GPU does after a fault
        if (calls == 2 && resets == 3) raise(SIGTERM);
    };
    std::ostringstream out;
    isolate(gpu, test::kTooLong, out);
    const std::vector<TpcSet> expected = {rtx4090_split(20), rtx4090_split(20), rtx4090_split(20), {}};
    CHECK(system.written == expected);
}
