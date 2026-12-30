// How culkan-admin reads its command line, reaches the GPU, and starts its tasks.
#include "checks.h"
#include "culkan-admin/command_line.h"
#include "culkan-admin/gpu.h"
#include "culkan-admin/isolate.h"
#include "culkan-admin/tasks.h"
#include "culkan-admin/watch.h"
#include "run_program.h"
#include "simulated_gpu.h"
#include "test.h"

#include <cerrno>
#include <csignal>
#include <functional>
#include <limits>
#include <sstream>
#include <unistd.h>
#include <utility>

using namespace culkan::admin;
using namespace std::chrono_literals;
using culkan::tool::Words;
using test::SimulatedGpu;
using test::SimulatedOrin;
using test::SimulatedRtx4090;
using test::expect_contains;
using test::expect_error;
using test::skip;
using test::tpcs;
using Task = Options::Task;

// ---- The command line ----

TEST(admin_reads_its_task_and_options) {
    const Options verify = parse(Words({"verify"})).value();
    CHECK(verify.task == Task::Verify);
    CHECK_EQ(verify.gpu, "");
    CHECK(!verify.seconds);

    const Options isolate = parse(Words({"isolate", "--gpu", "2", "--seconds", "30"})).value();
    CHECK(isolate.task == Task::Isolate);
    CHECK_EQ(isolate.gpu, "2");
    CHECK_EQ(isolate.seconds.value_or(0), 30);

    const Options clear = parse(Words({"isolate", "--gpu", "0000:01:00.0", "--clear"})).value();
    CHECK(clear.task == Task::Clear);
    CHECK_EQ(clear.gpu, "0000:01:00.0");
}

TEST(admin_offers_its_help_text_wherever_the_user_asks_for_it) {
    CHECK(!parse(Words({})));
    CHECK(!parse(Words({"--help"})));
    CHECK(!parse(Words({"verify", "--help"})));
    CHECK(!parse(Words({"isolate", "--gpu", "1", "--help"})));
}

TEST(admin_refuses_what_it_does_not_understand) {
    expect_error("there is no task destroy", [] { parse(Words({"destroy"})); });
    expect_error("there is no option --clear for verify", [] { parse(Words({"verify", "--clear"})); });
    expect_error("the value for --gpu is missing", [] { parse(Words({"verify", "--gpu"})); });
    expect_error("--seconds", [] { parse(Words({"verify", "--seconds", "0"})); });
}

// This is all that the tests do with the tool itself. Everything else could reach the real GPU.
TEST(admin_has_a_help_text_and_an_exit_status_for_wrong_command_lines) {
    const test::Finished help = test::run({CULKAN_ADMIN_TOOL, "--help"});
    CHECK_EQ(help.exit_status, 0);
    expect_contains(help.output, "culkan-admin isolate --clear");
    CHECK_EQ(test::run({CULKAN_ADMIN_TOOL, "destroy"}).exit_status, 2);
}

// ---- The TPCs of a board ----

TEST(a_board_knows_its_gpcs) {
    const Board rtx4090(test::kRtx4090, 6);
    CHECK_EQ(rtx4090.topology().tpcs, 64u);
    CHECK_EQ(rtx4090.topology().gpcs, 11u);
    CHECK_EQ(rtx4090.gpcs[0].count(), 5u);
    CHECK_EQ(rtx4090.gpcs[2], tpcs({0x0003f000}));
    CHECK_EQ(rtx4090.gpcs[10], tpcs({0, 0xf0000000, 0x3}));

    // The registers of an A100 have 8 bits for each GPC. This one lacks a whole GPC and some TPCs.
    const Board a100(tpcs({0xff00ffff, 0x7f7fffff}), 8);
    CHECK_EQ(a100.topology().tpcs, 54u);
    CHECK_EQ(a100.topology().gpcs, 7u);
}

TEST(a_board_with_an_impossible_number_of_bits_has_no_gpcs) {
    CHECK_EQ(Board(test::kRtx4090, 0).gpcs.size(), 0u);
    CHECK_EQ(Board(test::kRtx4090, 1000).gpcs.size(), 0u);
}

// ---- The GPU ----

namespace {

// Runs a test on each kind of GPU, with a quota whose split is known there.
void on_each_gpu(const std::function<void(SimulatedGpu &system, unsigned quota)> &test) {
    SimulatedRtx4090 rtx4090;
    test(rtx4090, 20);
    SimulatedOrin orin;
    test(orin, 4);
}

} // namespace

TEST(the_gpu_is_found_by_its_address_or_the_number_of_its_device_file) {
    for (const char *which : {"", "0000:01:00.0", "0"}) {
        SimulatedRtx4090 system;
        const Gpu        gpu(system, which);
        CHECK_EQ(gpu.name(), "AD102 at 0000:01:00.0");
        CHECK_EQ(gpu.board().topology().tpcs, 64u);
        CHECK_EQ(gpu.board().topology().gpcs, 11u);
    }
    for (const std::string which : {"1", "0000:02:00.0"})
        expect_error("there is no GPU " + which, [&] { SimulatedRtx4090 other; Gpu(other, which); });
}

TEST(in_a_container_the_first_gpu_is_the_one_that_has_a_file) {
    SimulatedRtx4090 system;
    system.in_container = true;
    CHECK_EQ(Gpu(system).name(), "AD102 at 0000:01:00.0");

    SimulatedRtx4090 other;
    other.in_container = true;
    expect_error("cannot open /dev/nvidia0: No such file or directory", [&] { Gpu(other, "0"); });
}

TEST(only_root_can_open_the_gpu) {
    on_each_gpu([](SimulatedGpu &system, unsigned) {
        system.root = false;
        expect_error("only root may use the GPU's registers, so start culkan-admin with sudo",
                     [&] { Gpu{system}; });
        CHECK(system.opened.empty());
    });
}

TEST(only_one_culkan_admin_can_work_with_a_gpu) {
    on_each_gpu([](SimulatedGpu &system, unsigned) {
        system.is_taken = true;
        expect_error("another culkan-admin is working with this GPU", [&] { Gpu{system}; });
        CHECK(system.written.empty());
    });
}

TEST(a_gpu_that_culkan_does_not_support_is_refused) {
    SimulatedRtx4090 blackwell;
    blackwell.architecture = 0x1b0;
    expect_error("Culkan does not support the GPU at 0000:01:00.0", [&] { Gpu{blackwell}; });

    SimulatedOrin xavier;
    xavier.architecture = 0x150;
    expect_error("Culkan does not support the GPU at igpu0", [&] { Gpu{xavier}; });
}

TEST(a_board_with_another_number_of_gpcs_than_the_driver_says_is_refused) {
    on_each_gpu([](SimulatedGpu &system, unsigned) {
        system.bits_per_gpc *= 2;
        expect_error("cannot tell which TPCs belong to which GPC", [&] { Gpu{system}; });
    });
}

TEST(problems_with_the_driver_are_explained) {
    class NoDriver : public System {
        bool is_root() override { return true; }
        bool has(const char *) override { return false; }
        int  open(const char *) override {
            errno = ENOENT;
            return -1;
        }
    } none;
    expect_error("cannot open /dev/nvidiactl: No such file or directory", [&] { Gpu{none}; });

    SimulatedRtx4090 broken;
    broken.broken = true;
    expect_error("cannot ask NVIDIA's driver to open the GPU: Input/output error", [&] { Gpu{broken}; });

    SimulatedRtx4090 strict;
    strict.register_status = 0x1f;
    expect_error("NVIDIA's driver refused to read the GPU's registers (status 0x1f)",
                 [&] { Gpu{strict}; });
}

TEST(a_sample_is_an_error_if_the_driver_refuses_one_of_the_registers) {
    on_each_gpu([](SimulatedGpu &system, unsigned) {
        const Gpu gpu(system);
        system.refused_register = 0x00405b38; // the quota
        expect_error("read the GPU's registers", [&] { gpu.sample(); });
    });
}

TEST(a_sample_shows_what_happens_on_the_gpu) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        const Sample both = gpu.sample();
        CHECK_EQ(both.compute, system.compute);
        CHECK_EQ(both.compute.count(), quota);
        CHECK(both.skipped.none());
        CHECK(!both.intra_sm);
        CHECK_EQ(both.quota, quota);

        system.mode = 1; // only compute work
        CHECK(!gpu.sample().intra_sm);
        system.mode = 2;
        CHECK(gpu.sample().intra_sm);
        system.mode = 0xfffffffe; // Only the lowest two bits are the mode.
        CHECK(gpu.sample().intra_sm);
    });
}

TEST(a_sample_shows_whether_there_are_kernels) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        CHECK(!gpu.sample().has_kernels);
        system.run_both_at(quota);
        CHECK(gpu.sample().has_kernels);
        for (const uint32_t one_unit : {1 << 15, 1 << 18}) {
            system.activity = one_unit;
            CHECK(gpu.sample().has_kernels);
        }
        system.kernels_pause = true;
        CHECK(!gpu.sample().has_kernels);
    });
}

TEST(a_register_without_a_quota_is_recognized) {
    SimulatedRtx4090 system;
    const Gpu        gpu(system);
    CHECK_EQ(gpu.sample().quota, 0u); // It contains 256, because no context has set a quota yet.
    system.quota = 53;
    CHECK_EQ(gpu.sample().quota, 53u); // This is the highest one that the board can use.
    system.quota = 54;
    CHECK_EQ(gpu.sample().quota, 0u);
    system.quota = 256 + 20;
    CHECK_EQ(gpu.sample().quota, 0u);
    system.quota = 0xbadf1014; // The GPU cannot read it.
    CHECK_EQ(gpu.sample().quota, 0u);
}

TEST(only_programs_that_use_the_gpu_with_culkan_count) {
    on_each_gpu([](SimulatedGpu &system, unsigned) {
        const Gpu gpu(system);
        CHECK(gpu.programs() == std::vector<int>({4711}));
        system.programs = {4711, 4712};
        CHECK(gpu.programs() == std::vector<int>({4711, 4712}));
        system.programs.clear();
        CHECK(gpu.programs().empty()); // The desktop is still there.
    });
    for (const uint32_t type : {0xc597, 0xc697, 0xc797}) { // TURING_A, AMPERE_A, AMPERE_B
        SimulatedRtx4090 older;
        older.graphics_type = type;
        CHECK_EQ(Gpu(older).programs().size(), 1u);
    }
}

TEST(it_is_an_error_if_the_tool_may_not_look_into_a_program) {
    on_each_gpu([](SimulatedGpu &system, unsigned) {
        const Gpu gpu(system);
        system.may_look_into_programs = false;
        expect_error("uses Culkan. In a container, this takes the capability SYS_PTRACE", [&] { gpu.programs(); });
        CHECK(system.written.empty());
    });
}

TEST(on_a_jetson_it_is_an_error_if_nobody_knows_who_uses_the_gpu) {
    SimulatedOrin system;
    const Gpu     gpu(system);
    system.run_both_at(4);
    system.has_debug_files = false;
    expect_error("which programs use the GPU", [&] { skip(gpu, test::orin_split(4)); });
    expect_error("which programs use the GPU", [&] { gpu.reset(); });
    CHECK(system.written.empty());
}

TEST(a_file_is_read_as_a_whole) {
    culkan::admin::System system;
    expect_contains(system.read("/proc/" + std::to_string(getpid()) + "/maps"), "/libc.so");
    CHECK_EQ(system.read("/proc/0/maps"), ""); // There is no such process.
}

// ---- Keeping graphics off TPCs ----

TEST(skipped_tpcs_are_written_and_read_back) {
    on_each_gpu([](SimulatedGpu &system, unsigned) {
        const Gpu    gpu(system);
        const TpcSet odd = system.working & tpcs({0x2aaaaaaa, 0xaaaaaaaa, 0x2}); // some in every register
        system.compute   = odd;
        CHECK(skip(gpu, odd));
        CHECK_EQ(system.skipped, odd);
        CHECK(skip(gpu, {}));
        CHECK(system.skipped.none());

        system.read_only = true;
        expect_error("did not accept", [&] { skip(gpu, odd); });
    });
}

TEST(tpcs_only_change_hands_while_cuda_has_them) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu    gpu(system);
        const TpcSet half = system.split(quota / 2);
        system.run_both_at(quota / 2);
        system.next = [&] { CHECK(!system.host_is_stopped); }; // That would cost time, and be of no use.
        CHECK(!skip(gpu, system.split(quota)));
        CHECK(system.written.empty());

        system.next = [] {};
        for (const TpcSet &tpcs : {half, TpcSet(), half}) {
            CHECK(skip(gpu, tpcs));
            CHECK_EQ(system.skipped, tpcs);
            CHECK_EQ(system.kept_off, tpcs);
            CHECK(!system.host_is_stopped);
        }

        // The desktop has no kernels, so the register has no effect on it.
        system.compute = system.kept_off = {};
        system.next                      = [&] { CHECK(!system.host_is_stopped); };
        CHECK(!skip(gpu, {}));
    });
}

TEST(no_tpcs_change_hands_while_kernels_pause) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        CHECK(skip(gpu, system.split(quota)));
        system.kernels_pause = true;
        CHECK_EQ(gpu.sample().compute, system.split(quota)); // These still count as compute TPCs.
        CHECK(!skip(gpu, {}));
        CHECK_EQ(system.written.size(), 1u);
    });
}

TEST(no_tpcs_change_hands_while_the_engine_changes_the_context) {
    for (const uint32_t next : {7, 8}) { // to the program's own, or another one
        on_each_gpu([&](SimulatedGpu &system, unsigned quota) {
            const Gpu gpu(system);
            system.run_both_at(quota);
            system.next_context = next;
            CHECK_EQ(gpu.sample().compute, system.working); // as if CUDA ran alone
            CHECK(!skip(gpu, system.split(quota)));
            CHECK(!gpu.skip_graphics(system.split(quota), 7));
            CHECK(system.written.empty());
        });
    }
}

TEST(no_tpcs_change_hands_in_another_context) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        system.switch_to(8); // This program also uses CUDA.
        system.run_both_at(quota);
        CHECK(!gpu.skip_graphics(system.split(quota), 7));
        CHECK(system.written.empty());
    });
}

TEST(no_tpcs_change_hands_unless_exactly_one_program_uses_culkan) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        for (const std::vector<int> &programs : {std::vector<int>({4711, 4712}), std::vector<int>()}) {
            system.programs = programs;
            CHECK(!skip(gpu, system.split(quota)));
            CHECK(system.written.empty());
        }
    });
}

TEST(tpcs_change_hands_in_the_middle_of_a_turn) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        system.take_turns_with(8, 1000us); // This one only draws.
        const auto start   = system.now();
        int        changes = 0;
        system.next_change = [&] {
            CHECK_EQ(system.context, 7u);
            CHECK(system.time_of_turn() > 300us && system.time_of_turn() < 900us);
            CHECK(system.now() - start > 1000us); // The tool cannot know when the first turn has begun.
            changes++;
        };
        for (const TpcSet &tpcs : {system.split(quota), TpcSet()}) {
            CHECK(gpu.skip_graphics(tpcs, 7));
            CHECK_EQ(system.kept_off_in(7), tpcs);
        }
        CHECK_EQ(changes, 2);
    });
}

TEST(no_tpcs_change_hands_if_there_is_no_good_moment) {
    // Either the turns are too short, or CUDA only gets the TPCs in the end.
    for (const bool are_short : {true, false}) {
        on_each_gpu([&](SimulatedGpu &system, unsigned quota) {
            const Gpu gpu(system);
            system.run_both_at(quota);
            system.take_turns_with(8, are_short ? 250us : 1000us);
            system.next = [&] {
                if (system.context == 7 && !are_short)
                    system.compute = system.split(system.time_of_turn() < 700us ? quota / 2 : quota);
            };
            const auto start = system.now();
            CHECK(!gpu.skip_graphics(system.split(quota), 7));
            CHECK(system.written.empty());
            CHECK(system.now() - start < 100ms); // The tool has other things to do.
        });
    }
}

TEST(no_tpcs_change_hands_while_other_programs_use_the_driver) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        const auto usual       = system.time_per_access;
        system.time_per_access = usual * 3; // because the tool has to wait for them
        CHECK(!skip(gpu, system.split(quota)));
        CHECK(system.written.empty());
        system.time_per_access = usual * 3 / 2; // This can happen anyway.
        CHECK(skip(gpu, system.split(quota)));

        // If it happens once, the rest of this turn does not count either.
        system.take_turns_with(8, 1000us);
        system.next = [&] { system.time_per_access = system.time_of_turn() < 200us ? usual * 3 : usual; };
        CHECK(!gpu.skip_graphics({}, 7));
        CHECK_EQ(system.written.size(), 1u);
    });
}

TEST(host_stays_stopped_until_the_kernels_have_finished) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        system.work = 100;
        for (const TpcSet &tpcs : {system.split(quota), TpcSet()}) {
            int calls          = 0;
            system.next_change = [&] { calls = 1; };
            system.next        = [&] {
                if (calls == 0) return;
                CHECK(system.host_is_stopped);
                calls++;
            };
            CHECK(skip(gpu, tpcs)); // The simulated GPU checks that it cannot hang when Host goes on.
            CHECK(calls > 100);
            system.next = [] {};
        }
    });
}

TEST(host_stops_again_if_the_driver_has_let_it_go_on) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        int       times = 0;
        system.run_both_at(quota);
        system.next = [&] {
            if (!system.host_is_stopped || times == 3) return;
            system.host_is_stopped = false; // because another program creates a context
            times++;
        };
        CHECK(skip(gpu, system.split(quota)));
        CHECK_EQ(times, 3);
        CHECK_EQ(system.kept_off, system.split(quota));
    });
}

TEST(a_change_that_comes_too_late_takes_effect_when_the_context_is_back) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        for (const TpcSet &tpcs : {system.split(quota), TpcSet()}) {
            bool has_changed   = false;
            system.next_change = [&] {
                has_changed = true;
                system.switch_to(8); // Now it is another one's turn, and that takes some time.
                system.take_turns_with(7, 700us);
            };
            system.next = [&] {
                if (has_changed) CHECK(system.host_is_stopped); // It only goes on during a call.
            };
            CHECK(gpu.skip_graphics(tpcs, 7));
            CHECK_EQ(system.written.back(), tpcs);
            CHECK_EQ(system.kept_off_in(7), tpcs);
        }
        CHECK_EQ(system.written.size(), 2u);
    });
}

TEST(a_change_that_the_engine_does_not_follow_is_taken_back) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        system.does_not_follow = system.working;
        CHECK(!skip(gpu, system.split(quota)));
        CHECK(system.written == std::vector<TpcSet>({system.split(quota), {}}));
        CHECK(!system.host_is_stopped);
    });
}

TEST(a_correction_is_checked_as_well) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu    gpu(system);
        const TpcSet tpcs = system.split(quota);
        system.run_both_at(quota);
        system.does_not_follow = system.working;
        system.next_change     = [&] {
            // The driver has let Host go on before the correction, so the engine has followed after all.
            if (system.written.size() == 1) system.kept_off = tpcs;
        };
        CHECK(skip(gpu, tpcs));
        CHECK(system.written == std::vector<TpcSet>({tpcs, {}, tpcs}));
    });
}

TEST(the_register_says_what_the_engine_does_in_the_end) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu    gpu(system);
        const TpcSet half = system.split(quota / 2), all = system.split(quota);
        system.run_both_at(quota);
        system.does_not_follow = all & ~half; // So graphics only stays off half of them.
        CHECK(!skip(gpu, all));
        CHECK_EQ(system.kept_off, half);
        CHECK_EQ(system.skipped, half);

        system.does_not_follow = {};
        CHECK(skip(gpu, all));
        system.does_not_follow = half; // And here, it only gets the others back.
        CHECK(!skip(gpu, {}));
        CHECK_EQ(system.kept_off, half);
        CHECK_EQ(system.skipped, half);
    });
}

TEST(a_change_also_works_if_cuda_is_alone_in_the_end) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.cuda_is_last = true;
        system.run_both_at(quota);
        for (const TpcSet &tpcs : {system.split(quota), TpcSet()}) {
            CHECK(skip(gpu, tpcs));
            CHECK_EQ(system.skipped, tpcs);
            CHECK_EQ(system.written.back(), tpcs);
        }
        CHECK_EQ(system.written.size(), 2u);
    });
}

TEST(a_kernel_that_does_not_end_only_stops_host_for_some_seconds) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu  gpu(system);
        const auto start = system.now();
        system.run_both_at(quota);
        system.work = std::numeric_limits<int>::max();
        CHECK(!skip(gpu, system.split(quota)));
        CHECK(!system.host_is_stopped);
        CHECK(system.skipped.none()); // The engine cannot have followed.
        CHECK(system.now() - start < 4s);
    });
}

TEST(the_register_is_only_reset_without_a_program_that_uses_culkan) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        CHECK(skip(gpu, system.split(quota)));
        CHECK(!gpu.reset());
        CHECK_EQ(system.skipped, system.split(quota));
        system.programs.clear();
        system.compute = {};
        CHECK(gpu.reset());
        CHECK(system.skipped.none());
    });
}

TEST(host_goes_on_after_a_problem) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        system.next = [&] {
            if (!system.host_is_stopped) return;
            system.refused_register = 0x00405b38; // the quota
            system.kernels_pause    = true;       // Otherwise, the GPU could hang now.
        };
        expect_error("change the GPU's registers", [&] { skip(gpu, system.split(quota)); });
        CHECK(!system.host_is_stopped);
    });
}

TEST(signals_have_to_wait_until_host_goes_on) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        int       calls = 0;
        system.run_both_at(quota);
        system.next = [&] {
            if (!system.host_is_stopped) return;
            sigset_t held_back;
            pthread_sigmask(SIG_BLOCK, nullptr, &held_back);
            CHECK(sigismember(&held_back, SIGINT) && sigismember(&held_back, SIGTERM));
            calls++;
        };
        CHECK(skip(gpu, system.split(quota)));
        CHECK(calls > 0);
    });
}

TEST(a_quota_is_replaced_while_its_context_is_on_the_engine) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        system.run_both_at(quota);
        const uint32_t context = system.context, others = system.quota & ~0x1ffu;
        int            calls = 0;
        system.work = 1200;
        system.next = [&] {
            calls++;
            if (calls == 2) { // First, there is another program.
                system.switch_to(8);
                system.run_both_at(quota / 2);
            }
            if (calls == 6) system.next_context = context; // Now ours comes back, but that takes some time.
            if (calls == 10) system.switch_to(context);
        };
        CHECK(gpu.replace_quota(context, quota, quota / 2, test::kTooLong));
        CHECK(calls > 10);
        CHECK_EQ(system.gpu_quota(), quota / 2);
        CHECK_EQ(system.quota & ~0x1ffu, others);
        CHECK(!system.host_is_stopped);
        system.next = [] {};
        system.switch_to(8);
        CHECK_EQ(system.gpu_quota(), quota / 2);
        system.switch_to(context);

        CHECK(!gpu.replace_quota(context, quota, quota, test::kTooLong)); // It has another one by now, and keeps it.
        CHECK_EQ(system.gpu_quota(), quota / 2);
        CHECK(!gpu.replace_quota(context + 1, quota / 2, quota, 1ms)); // This one has ended.
        CHECK_EQ(system.gpu_quota(), quota / 2);
    });
}

TEST(a_quota_that_another_context_got_by_mistake_is_put_back) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        const Gpu gpu(system);
        int       calls = 0;
        system.run_both_at(quota);
        system.switch_to(8);
        system.run_both_at(quota / 2);
        system.switch_to(7);
        system.next = [&] {
            calls++;
            if (calls == 3) system.switch_to(8); // The driver has let Host go on, just before the change.
            if (calls == 5) system.switch_to(7);
        };
        CHECK(gpu.replace_quota(7, quota, 1, test::kTooLong));
        CHECK(calls > 5);
        CHECK_EQ(system.gpu_quota(), 1u);
        system.next = [] {};
        system.switch_to(8);
        CHECK_EQ(system.gpu_quota(), quota / 2);
    });
}

TEST(on_a_gpu_before_ampere_the_register_can_change_at_any_moment) {
    SimulatedRtx4090 turing;
    turing.architecture = culkan::kTuring;
    const Gpu gpu(turing);
    CHECK_EQ(gpu.name(), "Turing at 0000:01:00.0");
    CHECK(!gpu.can_stop_host());
    CHECK(!gpu.skip_graphics(test::rtx4090_split(20), {})); // Which context should this be for?
    CHECK(skip(gpu, test::rtx4090_split(20)));
    CHECK_EQ(turing.skipped, test::rtx4090_split(20));
    turing.run_both_at(9); // For a lower quota, the tool cannot lend CUDA the old one.
    CHECK(clear(gpu));
    CHECK(turing.skipped.none());
}

// ---- Jetson ----

TEST(a_jetson_has_one_gpu) {
    SimulatedOrin system;
    const Gpu     gpu(system);
    CHECK_EQ(gpu.name(), "GA10B at igpu0");
    CHECK_EQ(gpu.board().topology().tpcs, 8u);
    CHECK_EQ(gpu.board().topology().gpcs, 2u);
    for (const char *which : {"0", "igpu0"}) CHECK_EQ(Gpu(system, which).name(), "GA10B at igpu0");
    expect_error("there is no GPU 1, because a Jetson has only one", [&] { Gpu(system, "1"); });
}

TEST(on_a_jetson_all_registers_are_allowed_only_during_an_access) {
    SimulatedOrin system;
    system.next = [&] { CHECK(system.allows_all_registers); };
    const Gpu gpu(system);
    CHECK(!system.allows_all_registers);
    gpu.sample();
    CHECK(!system.allows_all_registers);
    system.run_both_at(4);
    CHECK(skip(gpu, test::orin_split(4)));
    CHECK(!system.allows_all_registers);

    system.broken = true;
    expect_error("cannot ask NVIDIA's driver to read the GPU's registers: Input/output error",
                 [&] { gpu.sample(); });
    CHECK(!system.allows_all_registers);
}

TEST(on_a_jetson_many_registers_take_several_calls) {
    SimulatedOrin system;
    system.time_per_register = 100ns; // So waiting takes more of them than the driver accepts at once.
    const Gpu gpu(system);
    system.run_both_at(4);
    CHECK(skip(gpu, test::orin_split(4)));
    CHECK(!system.allows_all_registers);
}

TEST(on_a_jetson_the_gpu_stays_awake) {
    SimulatedOrin system;
    const Gpu     gpu(system);
    CHECK(!system.saves_power); // The driver sets this back when it closes the file.
}

TEST(on_a_jetson_problems_with_the_driver_are_explained) {
    SimulatedOrin locked;
    locked.settings_are_locked = true;
    expect_error("cannot change /sys/devices/platform/gpu.0/allow_all", [&] { Gpu{locked}; });

    SimulatedOrin broken;
    broken.broken = true;
    expect_error("cannot ask NVIDIA's driver to keep the GPU awake: Input/output error",
                 [&] { Gpu{broken}; });
}

// ---- Watching it ----

TEST(watching_ends_when_the_time_is_over) {
    SimulatedRtx4090  system;
    const Gpu         gpu(system);
    const StopSignals signals;
    int               samples = 0;
    const auto        start   = std::chrono::steady_clock::now();
    watch(gpu, signals, 20ms, [&](const Sample &) { samples++; });
    CHECK(std::chrono::steady_clock::now() - start >= 20ms);
    CHECK(samples >= 1);
    CHECK(samples <= 21); // There is a pause of a millisecond after each.
}

TEST(watching_ends_when_a_signal_arrives) {
    for (const int signal : {SIGINT, SIGTERM, SIGHUP, SIGPIPE, SIGTSTP}) {
        SimulatedRtx4090  system;
        const Gpu         gpu(system);
        const StopSignals signals;
        int               samples = 0;
        watch(gpu, signals, test::kTooLong, [&](const Sample &) { if (++samples == 3) raise(signal); });
        CHECK_EQ(samples, 3);
    }
}

TEST(without_a_time_limit_watching_goes_on_until_a_signal_arrives) {
    SimulatedRtx4090  system;
    const Gpu         gpu(system);
    const StopSignals signals;
    int               samples = 0;
    watch(gpu, signals, std::nullopt, [&](const Sample &) { if (++samples == 30) raise(SIGINT); });
    CHECK_EQ(samples, 30);
}

TEST(signals_that_would_not_end_the_tool_do_not_stop_it) {
    const StopSignals signals;
    raise(SIGWINCH); // for example because the user has made the window larger
    CHECK(!signals.wait(1ms));
}

// ---- The tasks ----

namespace {

// Runs culkan-admin with these words, but on the simulated GPU. Checks the exit status, and returns what it
// prints.
std::string admin(SimulatedGpu &system, const std::vector<std::string> &words, int exit_status) {
    std::ostringstream out;
    CHECK_EQ(run(parse(Words(words)).value(), system, out), exit_status);
    return out.str();
}

// Lets the user press Ctrl+C after some time.
void stop_soon(SimulatedGpu &system) {
    system.next = [accesses = 0]() mutable {
        if (++accesses == 30) raise(SIGINT);
    };
}

} // namespace

TEST(the_exit_status_of_verify_says_whether_the_quota_works) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        system.run_both_at(quota);
        stop_soon(system);
        const std::string text = admin(system, {"verify"}, 0);
        expect_contains(text, "Watching ");
        expect_contains(text, "The quota works: most often, compute work had " + std::to_string(quota));
        CHECK(system.written.empty());
    });

    SimulatedRtx4090 other;
    other.run_both_at(20);
    other.compute = test::rtx4090_split(42);
    stop_soon(other);
    expect_contains(admin(other, {"verify"}, 1), "The quota does not work");
}

TEST(isolate_ends_after_the_given_number_of_seconds) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        system.run_both_at(quota);
        const auto        start = std::chrono::steady_clock::now();
        const std::string text  = admin(system, {"isolate", "--seconds", "1"}, 0);
        const auto        time  = std::chrono::steady_clock::now() - start;
        CHECK(time >= 1s);
        CHECK(time < test::kTooLong);
        const std::string number = std::to_string(quota);
        expect_contains(text, "Isolating CUDA from graphics on ");
        expect_contains(text, "Quota " + number + ": graphics stays off CUDA's " + number + " TPCs.\n");
        CHECK(system.written == std::vector<TpcSet>({system.compute, {}}));
        CHECK(system.skipped.none());
    });
}

TEST(the_exit_status_of_isolate_says_whether_graphics_can_use_all_tpcs_again) {
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        system.run_both_at(quota);
        system.next = [&] {
            if (system.skipped.none() || system.host_is_stopped || std::exchange(system.kernels_pause, true)) return;
            raise(SIGTERM);
        };
        expect_contains(admin(system, {"isolate"}, 1), "Stopped. Graphics still stays off some TPCs.");
    });
    on_each_gpu([](SimulatedGpu &system, unsigned quota) {
        system.run_both_at(quota);
        system.skipped = system.kept_off = system.split(quota);
        system.kernels_pause             = true;
        expect_contains(admin(system, {"isolate", "--clear"}, 1), "Graphics still stays off some TPCs.");
    });
}

TEST(clear_undoes_what_a_killed_tool_has_left_behind) {
    for (const bool was_stopped : {false, true}) { // Had it stopped Host when it was killed?
        on_each_gpu([&](SimulatedGpu &system, unsigned quota) {
            system.run_both_at(quota);
            system.skipped = system.kept_off = system.split(quota);
            system.host_is_stopped           = was_stopped;
            const std::string text           = admin(system, {"isolate", "--clear"}, 0);
            expect_contains(text, "Graphics can use all TPCs of ");
            expect_contains(text, " again.\n");
            CHECK(system.written == std::vector<TpcSet>({TpcSet()}));
            CHECK(!system.host_is_stopped);
        });
    }

    SimulatedOrin orin;
    orin.allows_all_registers = true;
    admin(orin, {"isolate", "--clear"}, 0);
    CHECK(!orin.allows_all_registers);
}

TEST(a_task_goes_to_the_gpu_that_the_user_names) {
    on_each_gpu([](SimulatedGpu &system, unsigned) {
        expect_error("there is no GPU 1", [&] { admin(system, {"isolate", "--clear", "--gpu", "1"}, 0); });
    });
}
