#include "culkan-admin/nvgpu.h"

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <sstream>

namespace culkan::admin::nvgpu {
namespace {

using tool::Error;

uint64_t address_of(const void *data) { return reinterpret_cast<uintptr_t>(data); }

// Lets the driver accept all registers, as long as this exists.
//
// It should not exist for long. If a program creates a graphics context in the meantime, the driver lets that
// context use all registers as well, for as long as it lives.
class AllRegisters {
public:
    explicit AllRegisters(System &system) : system_(system) {
        if (!system.write(kAllowAllRegisters, "1"))
            throw Error(std::string("cannot change ") + kAllowAllRegisters);
    }
    ~AllRegisters() { system_.write(kAllowAllRegisters, "0"); }
    AllRegisters(const AllRegisters &)            = delete;
    AllRegisters &operator=(const AllRegisters &) = delete;

private:
    System &system_;
};

class JetsonConnection final : public Connection {
public:
    explicit JetsonConnection(System &system) : system_(system), file_(open_alone(system, kProfilerPath)) {
        // When the GPU goes to sleep, it forgets which TPCs graphics has to stay off. The driver would also
        // switch power saving off and on again for each access, which takes almost a millisecond.
        SetPowerSavingArgs off{SetPowerSavingArgs::kOff};
        call_driver(system, file_, kSetPowerSaving, &off, "keep the GPU awake");
    }

    Description describe() const override {
        GpuDescription  gpu{};
        DescribeGpuArgs args{sizeof gpu, address_of(&gpu)};
        call_driver(system_, open_file(system_, kControlPath), kDescribeGpu, &args, "describe the GPU");
        return {.chip         = find_chip(gpu.architecture, gpu.implementation),
                .address      = kGpuAddress,
                .gpcs         = gpu.gpcs,
                .tpcs_per_gpc = gpu.tpcs_per_gpc};
    }

    void access(std::vector<Register> &registers) const override {
        using Access = AccessRegistersArgs::Access;
        access_with<Access>(registers, [&](std::vector<Access> &accesses, const std::string &purpose) {
            const AllRegisters allowed(system_);
            for (size_t first = 0; first < accesses.size(); first += kMostRegisters) {
                const size_t        count = std::min(accesses.size() - first, kMostRegisters);
                AccessRegistersArgs args{address_of(&accesses[first]), static_cast<uint32_t>(count), 0};
                call_driver(system_, file_, kAccessRegisters, &args, purpose);
            }
        });
    }

    // Most lines look like "user  gnome-shell  3062  29740K". The number of the process is the last column but one, and
    // the name before it can contain spaces.
    std::vector<int> processes() const override {
        const std::string text = system_.read(kMemoryUsers);
        if (text.empty()) throw Error(std::string("cannot find out which programs use the GPU from ") + kMemoryUsers);

        std::vector<int>   found;
        std::istringstream lines(text);
        for (std::string line; std::getline(lines, line);) {
            std::istringstream             columns(line);
            const std::vector<std::string> words{std::istream_iterator<std::string>(columns), {}};
            const int process = words.size() < 4 ? 0 : std::atoi(words[words.size() - 2].c_str());
            if (process != 0) found.push_back(process);
        }
        return found;
    }

private:
    System   &system_;
    const int file_;
};

} // namespace

std::unique_ptr<Connection> connect(System &system, const std::string &which) {
    if (!which.empty() && which != "0" && which != kGpuAddress)
        throw Error("there is no GPU " + which + ", because a Jetson has only one");
    return std::make_unique<JetsonConnection>(system);
}

} // namespace culkan::admin::nvgpu
