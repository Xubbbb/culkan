#include "core/session.h"

#include "core/log.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <utility>

namespace culkan {

Session::Session(const Config &settings) : config(settings), partition(settings.quota, settings.cap) {}

void Session::set_driver(std::unique_ptr<Driver> driver) {
    driver_ = std::move(driver);
    if (partition.requested()) tell_driver();
}

Gpu &Session::add_gpu(const GpuInfo &info) {
    std::unique_lock lock(mutex_);
    Gpu &gpu = gpus_.emplace_back(info, config.share);
    lock.unlock();

    if (!info.chip) {
        log_error("the GPU at %s is not supported, so Culkan leaves it alone", info.address.c_str());
        gpu.sharing.rule_out(CULKAN_UNKNOWN_GPU);
    } else {
        log_info("using %s at %s, with %u TPCs in %u GPCs%s", info.chip->name, info.address.c_str(),
                 info.topology.tpcs, info.topology.gpcs,
                 info.chip->tested ? "" : "; Culkan has not been tested on this chip");
    }
    return gpu;
}

bool Session::uses_gpu() const { return gpu(0) != nullptr; }

const Gpu *Session::gpu(size_t index) const {
    std::lock_guard lock(mutex_);
    return index < gpus_.size() ? &gpus_[index] : nullptr;
}

void Session::tell_driver() {
    if (driver_) driver_->partition_changed();
}

int Session::set_mode(culkan_mode_t mode) {
    if (mode != CULKAN_INTRA_SM && mode != CULKAN_INTER_SM) return -1;
    partition.set_mode(mode);
    tell_driver();
    return 0;
}

int Session::set_quota(unsigned tpcs) {
    unsigned used = partition.set_quota(tpcs);
    tell_driver();
    for (size_t i = 0; const Gpu *g = gpu(i); i++) used = limit_quota(g->info.topology, used);
    return static_cast<int>(used);
}

int Session::set_cap(culkan_cap_t cap) {
    if (cap != CULKAN_CAP_BESIDE_GRAPHICS && cap != CULKAN_CAP_ALWAYS) return -1;
    partition.set_cap(cap);
    tell_driver();
    return 0;
}

int Session::balanced_quota(unsigned tpcs) const {
    const Gpu *first = gpu(0);
    return first ? static_cast<int>(culkan::balanced_quota(first->info.topology, tpcs)) : -1;
}

int Session::status(unsigned index, culkan_status_t *out) const {
    const Gpu *g = gpu(index);
    if (!out || (!g && index > 0)) return -1;
    *out      = {};
    out->mode = CULKAN_INTER_SM; // unless the program asks for the other one

    const auto setting = g ? partition.setting_for(g->info.topology) : partition.requested();
    if (setting) {
        out->partition = CULKAN_WAITING;
        out->mode      = setting->mode;
        out->quota     = setting->quota.value_or(0);
        out->cap       = setting->cap;
    }
    if (!g) {
        out->sharing = config.share ? CULKAN_WAITING : CULKAN_OFF;
        return 0;
    }

    const Chip *chip = g->info.chip;
    std::snprintf(out->chip, sizeof out->chip, "%s", chip ? chip->name : "unknown");
    std::snprintf(out->address, sizeof out->address, "%s", g->info.address.c_str());
    out->tpcs = g->info.topology.tpcs;
    out->gpcs = g->info.topology.gpcs;

    const Sharing::Status sharing = g->sharing.status();
    out->sharing        = sharing.state;
    out->sharing_reason = sharing.reason;
    out->channels       = sharing.channels;

    if (setting && !chip) {
        out->partition        = CULKAN_INACTIVE;
        out->partition_reason = CULKAN_UNKNOWN_GPU;
    } else if (setting && driver_) {
        const Driver::PartitionStatus sent = driver_->partition_status(*g);
        out->partition        = sent.state;
        out->partition_reason = sent.reason;
    }
    return 0;
}

// ---- The session of this process ----

namespace {

constinit std::atomic<Session *> g_session = nullptr;

std::unique_ptr<Session> create_session() {
    const Config config = read_config([](const char *name) { return std::getenv(name); });
    set_log_level(config.log);

    // The forked children of a process have the same settings, so it is enough to say this once.
    static constinit std::atomic<bool> reported = false;
    if (!reported.exchange(true))
        for (const std::string &problem : config.problems) log_error("%s", problem.c_str());

    auto created = std::make_unique<Session>(config);
    created->set_driver(make_driver_for(*created));
    return created;
}

} // namespace

// The linker takes this one only if there is no other.
[[gnu::weak]] std::unique_ptr<Driver> make_driver_for(Session &) { return nullptr; }

Session &session() {
    if (Session *existing = g_session) return *existing;
    std::unique_ptr<Session> created = create_session();
    Session                 *faster  = nullptr; // Another thread may have started one in the meantime.
    if (!g_session.compare_exchange_strong(faster, created.get())) return *faster;
    return *created.release();
}

bool session_exists() { return g_session != nullptr; }

void forget_session() { g_session = nullptr; }

} // namespace culkan
