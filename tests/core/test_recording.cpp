#include "recording.h"
#include "test.h"

using namespace culkan;

namespace {

// Passes every call on.
class PassThrough : public Driver {
public:
    explicit PassThrough(Platform &platform) : platform_(platform) {}

    int on_call(const DriverCall &call) override {
        calls++;
        return platform_.driver_call(call.file, call.request, call.arguments);
    }
    void            on_close(int) override { closes++; }
    void            partition_changed() override {}
    PartitionStatus partition_status(const Gpu &) override { return {CULKAN_WAITING, CULKAN_NO_REASON}; }

    int calls = 0, closes = 0;

private:
    Platform &platform_;
};

class NoCallsOfItsOwn : public test::RecordedPlatform {
    int own_call(int, unsigned long, void *) override {
        test::fail();
        return -1;
    }
};

} // namespace

TEST(a_backend_that_passes_everything_on_changes_nothing) {
    for (const char *name :
         {"rtx4090-610.43.02-vulkan-then-cuda.txt", "rtx4090-610.43.02-restart.txt", "a800-610.57.04-restart.txt"}) {
        NoCallsOfItsOwn platform;
        PassThrough     driver(platform);
        platform.play(driver, test::load_recording(name));
        CHECK(driver.calls > 1000);
        CHECK(driver.closes > 10);
        CHECK_EQ(platform.changes.size(), 0u);
        CHECK_EQ(platform.answered.size(), 0u);
    }
}
