#include "culkan-admin/rm.h"

#include <algorithm>
#include <cstdio>
#include <sys/ioctl.h>

namespace culkan::admin::rm {
namespace {

using tool::Error;
using Card = ListCardsArgs::Card;

std::string pci_address(const Card &card) {
    char text[32];
    std::snprintf(text, sizeof text, "%04x:%02x:%02x.0", card.pci_domain, card.pci_bus, card.pci_slot);
    return text;
}

std::string device_file(const Card &card) { return "/dev/nvidia" + std::to_string(card.minor); }

// The driver returns a status of its own, besides the result of the system call.
void check(uint32_t status, const std::string &purpose) {
    if (status == 0) return;
    char code[16];
    std::snprintf(code, sizeof code, "0x%x", status);
    throw Error("NVIDIA's driver refused to " + purpose + " (status " + code + ")");
}

// The objects that this creates last until the tool ends, because the driver then closes the file and frees
// them.
class RmConnection final : public Connection {
public:
    RmConnection(System &system, const std::string &which) : system_(system), file_(open_file(system, kRmPath)) {
        client_    = create(0, /*type=*/0, nullptr, 0);
        card_      = find_card(which);
        subdevice_ = open_card();
    }

    Description describe() const override {
        ChipParameters id{};
        control(subdevice_, kGetChip, id, "identify the chip");

        using Engine = EngineParameters;
        Engine::Number numbers[] = {{Engine::kGpcs, 0}, {Engine::kTpcsPerGpc, 0}};
        Engine         engine{};
        engine.count   = 2;
        engine.numbers = numbers;
        control(subdevice_, kDescribeEngine, engine, "describe the GPU");

        return {.chip         = find_chip(id.architecture, id.implementation),
                .address      = pci_address(card_),
                .gpcs         = numbers[0].value,
                .tpcs_per_gpc = numbers[1].value};
    }

    void access(std::vector<Register> &registers) const override {
        using Access = RegisterParameters::Access;
        access_with<Access>(registers, [&](std::vector<Access> &accesses, const std::string &purpose) {
            RegisterParameters parameters{};
            parameters.count    = static_cast<uint32_t>(accesses.size());
            parameters.accesses = accesses.data();
            control(subdevice_, kAccessRegisters, parameters, purpose);
        });
    }

    std::vector<int> processes() const override {
        std::vector<int> all;
        for (const uint32_t type : kGraphicsTypes) {
            ProcessesParameters found{};
            found.type = type;
            control(subdevice_, kGetProcesses, found, "list the programs");
            all.insert(all.end(), found.processes, found.processes + found.count);
        }
        return all;
    }

private:
    Card find_card(const std::string &which) const {
        ListCardsArgs all{};
        call(all, "list the GPUs");
        const auto card = std::ranges::find_if(all.cards, [&](const Card &candidate) {
            if (!candidate.valid) return false;
            // In a container, the driver also lists GPUs that the container has no files for.
            if (which.empty()) return system_.has(device_file(candidate).c_str());
            return which == pci_address(candidate) || which == std::to_string(candidate.minor);
        });
        if (card == std::end(all.cards)) throw Error("there is no GPU" + (which.empty() ? "" : " " + which));
        return *card;
    }

    // Creates what stands for the GPU, and returns its subdevice.
    Handle open_card() const {
        // The driver only knows a GPU while someone has its device file open.
        open_alone(system_, device_file(card_));

        GpuNumberParameters found{};
        found.id = card_.id;
        control(client_, kGetGpuNumber, found, "identify the GPU");

        DeviceParameters for_device{};
        for_device.gpu = found.gpu;
        SubdeviceParameters for_subdevice{found.subdevice};
        const Handle        device = create(client_, kDevice, &for_device, sizeof for_device);
        return create(device, kSubdevice, &for_subdevice, sizeof for_subdevice);
    }

    Handle create(Handle parent, uint32_t type, void *parameters, uint32_t size) const {
        CreateArgs args{};
        args.client          = client_;
        args.parent          = parent;
        args.type            = type;
        args.parameters      = parameters;
        args.parameters_size = size;
        call(args, "open the GPU");
        check(args.status, "open the GPU");
        return args.object;
    }

    // Gives a command to an object.
    template <typename Parameters>
    void control(Handle object, uint32_t command, Parameters &parameters, const std::string &purpose) const {
        ControlArgs args{};
        args.client          = client_;
        args.object          = object;
        args.command         = command;
        args.parameters      = &parameters;
        args.parameters_size = sizeof parameters;
        call(args, purpose);
        check(args.status, purpose);
    }

    template <typename Args> void call(Args &args, const std::string &purpose) const {
        call_driver(system_, file_, _IOWR('F', Args::kNumber, Args), &args, purpose);
    }

    System   &system_;
    const int file_;
    Handle    client_ = 0;
    Card      card_{};
    Handle    subdevice_ = 0;
};

} // namespace

std::unique_ptr<Connection> connect(System &system, const std::string &which) {
    return std::make_unique<RmConnection>(system, which);
}

} // namespace culkan::admin::rm
