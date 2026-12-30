#include "core/session.h"
#include "test.h"

#include <chrono>
#include <string>
#include <thread>
#include <vector>

using namespace culkan;

namespace {

// Stands in for a backend. It confirms every setting at once.
class FakeDriver : public Driver {
public:
    int  on_call(const DriverCall &) override { return 0; }
    void on_close(int) override {}
    void partition_changed() override { changes++; }
    PartitionStatus partition_status(const Gpu &) override { return answer; }

    std::atomic<int> changes = 0;
    PartitionStatus  answer  = {CULKAN_ACTIVE, CULKAN_NO_REASON};
};

FakeDriver &use_fake_driver(Session &session) {
    auto        driver = std::make_unique<FakeDriver>();
    FakeDriver &fake   = *driver;
    session.set_driver(std::move(driver));
    return fake;
}

Config settings(bool share, std::optional<unsigned> quota) {
    Config config;
    config.share = share;
    config.quota = quota;
    config.log   = LogLevel::Off;
    return config;
}

const GpuInfo kRtx4090{find_chip(0x190, 0x2), {64, 11}, "0000:01:00.0"};
const GpuInfo kA800{find_chip(0x170, 0x0), {54, 7}, "0000:81:00.0"};
const GpuInfo kUnknown{nullptr, {80, 10}, "0000:02:00.0"};

culkan_status_t status_of(const Session &session, unsigned gpu) {
    culkan_status_t status;
    CHECK_EQ(session.status(gpu, &status), 0);
    return status;
}

// How the session of this process gets its driver. If this is null, it has none.
std::unique_ptr<Driver> (*g_make_driver)() = nullptr;

// Lets the process start over with another driver, as the child of a fork() does.
void start_over(std::unique_ptr<Driver> (*make_driver)()) {
    // The leak checker complains about a session that nobody points to at the end.
    static auto &forgotten = *new std::vector<Session *>;
    if (session_exists()) forgotten.push_back(&session());
    g_make_driver = make_driver;
    forget_session();
}

} // namespace

std::unique_ptr<Driver> culkan::make_driver_for(Session &) {
    return g_make_driver ? g_make_driver() : nullptr;
}

TEST(before_a_gpu_is_used_the_status_says_what_is_switched_on) {
    const Session session(settings(true, 20));
    const auto    status = status_of(session, 0);
    CHECK_EQ(std::string(status.chip), "");
    CHECK_EQ(status.sharing, CULKAN_WAITING);
    CHECK_EQ(status.partition, CULKAN_WAITING);
    CHECK_EQ(status.mode, CULKAN_INTER_SM);
    CHECK_EQ(status.quota, 20u);

    const Session off(settings(false, std::nullopt));
    CHECK_EQ(status_of(off, 0).sharing, CULKAN_OFF);
    CHECK_EQ(status_of(off, 0).partition, CULKAN_OFF);

    culkan_status_t unused;
    CHECK_EQ(session.status(1, &unused), -1);
}

TEST(the_status_describes_the_gpu) {
    Session session(settings(true, 20));
    use_fake_driver(session);
    Gpu &gpu = session.add_gpu(kRtx4090);
    gpu.sharing.graphics_ready();
    gpu.sharing.cuda_starting(1);
    gpu.sharing.channel_joined(1);

    const auto status = status_of(session, 0);
    CHECK_EQ(std::string(status.chip), "AD102");
    CHECK_EQ(std::string(status.address), "0000:01:00.0");
    CHECK_EQ(status.tpcs, 64u);
    CHECK_EQ(status.gpcs, 11u);
    CHECK_EQ(status.sharing, CULKAN_ACTIVE);
    CHECK_EQ(status.channels, 1u);
    CHECK_EQ(status.partition, CULKAN_ACTIVE);
    CHECK_EQ(status.mode, CULKAN_INTER_SM);
    CHECK_EQ(status.quota, 20u);
}

TEST(the_status_passes_on_what_the_backend_says_about_the_partition) {
    Session session(settings(true, 20));
    use_fake_driver(session).answer = {CULKAN_INACTIVE, CULKAN_GPU_NOT_RESPONDING};
    session.add_gpu(kRtx4090);
    CHECK_EQ(status_of(session, 0).partition, CULKAN_INACTIVE);
    CHECK_EQ(status_of(session, 0).partition_reason, CULKAN_GPU_NOT_RESPONDING);
}

TEST(the_status_works_while_there_is_no_backend) {
    Session session(settings(true, 20));
    session.add_gpu(kRtx4090);
    CHECK_EQ(status_of(session, 0).partition, CULKAN_WAITING);
    CHECK_EQ(status_of(session, 0).quota, 20u);
}

TEST(a_program_can_switch_partitioning_on_while_it_runs) {
    Session     session(settings(true, std::nullopt));
    FakeDriver &driver = use_fake_driver(session);
    session.add_gpu(kRtx4090);
    CHECK_EQ(status_of(session, 0).partition, CULKAN_OFF);
    CHECK_EQ(status_of(session, 0).quota, 0u);

    CHECK_EQ(session.set_mode(CULKAN_INTER_SM), 0);
    CHECK_EQ(driver.changes.load(), 1);
    CHECK_EQ(status_of(session, 0).partition, CULKAN_ACTIVE);
    CHECK_EQ(status_of(session, 0).mode, CULKAN_INTER_SM);
    CHECK_EQ(status_of(session, 0).quota, 0u);

    CHECK_EQ(session.set_quota(60), 53);
    CHECK_EQ(session.set_cap(CULKAN_CAP_ALWAYS), 0);
    CHECK_EQ(driver.changes.load(), 3);
    CHECK_EQ(status_of(session, 0).quota, 53u);
    CHECK_EQ(status_of(session, 0).cap, CULKAN_CAP_ALWAYS);
}

TEST(a_backend_hears_at_the_start_whether_partitioning_is_on) {
    Session with_quota(settings(true, 20)), without(settings(true, std::nullopt));
    CHECK_EQ(use_fake_driver(with_quota).changes.load(), 1);
    CHECK_EQ(use_fake_driver(without).changes.load(), 0);
}

TEST(a_new_quota_reaches_the_backend) {
    Session     session(settings(true, 20));
    FakeDriver &driver = use_fake_driver(session);
    session.add_gpu(kRtx4090);
    driver.changes = 0;
    CHECK_EQ(session.set_quota(31), 31);
    CHECK_EQ(session.set_mode(CULKAN_INTRA_SM), 0);
    CHECK_EQ(driver.changes.load(), 2);
    CHECK_EQ(status_of(session, 0).quota, 31u);
    CHECK_EQ(status_of(session, 0).mode, CULKAN_INTRA_SM);
}

TEST(a_quota_can_be_set_before_the_program_uses_a_gpu) {
    Session session(settings(true, 20));
    CHECK_EQ(session.set_quota(60), 60);
    CHECK_EQ(session.balanced_quota(60), -1);
    use_fake_driver(session);
    session.add_gpu(kRtx4090);
    CHECK_EQ(status_of(session, 0).quota, 53u);
    CHECK_EQ(session.balanced_quota(60), 53);
}

TEST(with_several_gpus_the_smallest_quota_is_returned) {
    Session session(settings(true, 20));
    use_fake_driver(session);
    session.add_gpu(kRtx4090);
    session.add_gpu(kA800);
    CHECK_EQ(session.set_quota(60), 47);
    CHECK_EQ(status_of(session, 0).quota, 53u);
    CHECK_EQ(status_of(session, 1).quota, 47u);
}

TEST(each_gpu_shares_on_its_own) {
    Session session(settings(true, std::nullopt));
    use_fake_driver(session);
    Gpu &first  = session.add_gpu(kA800);
    Gpu &second = session.add_gpu(kA800);

    // The program renders on the second GPU only. CUDA uses both.
    second.sharing.graphics_ready();
    CHECK(!first.sharing.cuda_starting(1));
    CHECK(second.sharing.cuda_starting(2));
    second.sharing.channel_joined(2);
    CHECK_EQ(status_of(session, 0).sharing, CULKAN_INACTIVE);
    CHECK_EQ(status_of(session, 1).sharing, CULKAN_ACTIVE);
}

TEST(the_session_of_the_process_starts_when_it_is_needed) {
    start_over(nullptr);
    CHECK(!session_exists());
    CHECK(session().driver() == nullptr);
    CHECK(session_exists());
    CHECK(&session() == &session());
}

TEST(after_a_fork_the_child_gets_a_new_session_with_a_new_driver) {
    start_over([]() -> std::unique_ptr<Driver> { return std::make_unique<FakeDriver>(); });
    Session      &old        = session();
    const Driver *old_driver = old.driver();
    old.set_quota(20);
    CHECK_EQ(status_of(session(), 0).partition, CULKAN_WAITING);

    start_over([]() -> std::unique_ptr<Driver> { return std::make_unique<FakeDriver>(); });
    CHECK(&session() != &old);
    CHECK(session().driver() != nullptr && session().driver() != old_driver);
    CHECK_EQ(status_of(session(), 0).partition, CULKAN_OFF);
    start_over(nullptr);
}

TEST(threads_that_need_the_session_at_the_same_time_get_the_same_one) {
    static std::atomic<int> drivers = 0;
    drivers = 0;
    start_over([]() -> std::unique_ptr<Driver> {
        drivers++;
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); // so that the others start one as well
        return std::make_unique<FakeDriver>();
    });
    Session                 *found[8] = {};
    std::vector<std::thread> threads;
    for (Session *&one : found) threads.emplace_back([&one] { one = &session(); });
    for (std::thread &thread : threads) thread.join();
    CHECK(drivers > 1);
    for (const Session *one : found) CHECK(one == &session());
    start_over(nullptr);
}

TEST(an_unsupported_gpu_is_left_alone) {
    Session session(settings(true, 20));
    use_fake_driver(session);
    Gpu &gpu = session.add_gpu(kUnknown);
    CHECK(!gpu.sharing.wanted());
    const auto status = status_of(session, 0);
    CHECK_EQ(std::string(status.chip), "unknown");
    CHECK_EQ(status.sharing_reason, CULKAN_UNKNOWN_GPU);
    CHECK_EQ(status.partition, CULKAN_INACTIVE);
    CHECK_EQ(status.partition_reason, CULKAN_UNKNOWN_GPU);
}

TEST(all_functions_can_be_called_from_several_threads) {
    Session session(settings(true, 20));
    use_fake_driver(session);
    Gpu &gpu = session.add_gpu(kRtx4090);
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < 4; t++)
        threads.emplace_back([&, t] {
            for (unsigned i = 0; i < 2000; i++) {
                culkan_status_t status;
                session.set_quota(1 + (i + t) % 53);
                session.status(0, &status);
                gpu.sharing.cuda_starting(t);
                gpu.sharing.channel_joined(t);
                gpu.sharing.cuda_gone(t);
                if (i % 500 == 0) session.add_gpu(kA800);
            }
        });
    for (std::thread &thread : threads) thread.join();
    CHECK_EQ(status_of(session, 0).channels, 0u);
    CHECK_EQ(status_of(session, 16).tpcs, 54u);
}
