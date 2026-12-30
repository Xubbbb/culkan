// A process with Culkan in it, for tests.
#pragma once

#include "core/session.h"
#include "drivers/drivers.h"
#include "fake_nvgpu.h"
#include "fake_program.h"
#include "test.h"

#include <functional>
#include <optional>

namespace test {

struct Settings {
    bool                    share = true;
    std::optional<unsigned> quota = std::nullopt;
};

struct Process {
    explicit Process(Settings settings = {}, const std::function<void(FakeNvgpu &)> &prepare = {})
        : session(config_from(settings)), driver(start(prepare)), program(driver, nvgpu) {}

    culkan_status_t status() {
        culkan_status_t status;
        CHECK_EQ(session.status(0, &status), 0);
        return status;
    }

    FakeNvgpu       nvgpu;
    culkan::Session session;
    culkan::Driver &driver;
    FakeProgram     program;

private:
    culkan::Driver &start(const std::function<void(FakeNvgpu &)> &prepare) {
        if (prepare) prepare(nvgpu);
        session.set_driver(culkan::make_driver(session, nvgpu)); // This has to choose the right backend.
        return *session.driver();
    }

    static culkan::Config config_from(Settings settings) {
        culkan::Config config;
        config.share = settings.share;
        config.quota = settings.quota;
        return config;
    }
};

// What the GPU gets for a quota that only counts beside graphics.
constexpr uint32_t beside_graphics(uint32_t quota) { return quota | 1u << 24; }

constexpr uint32_t kInterSm = 0;
constexpr uint32_t kIntraSm = 1;

} // namespace test
