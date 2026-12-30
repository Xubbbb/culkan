#include "culkan/report.h"

#include "arch/quota.h"
#include "common/text.h"
#include "culkan/culkan.h"

#include <cstdlib>

namespace culkan::tool {
namespace {

// A program can use another version of Culkan than this tool. So a field may be missing, and a word may
// be new, which is then printed as it is.
std::string text(const Reply &status, const char *field) {
    const auto found = status.find(field);
    return found == status.end() ? "" : found->second;
}

unsigned count(const Reply &status, const char *field) {
    return static_cast<unsigned>(std::strtoul(text(status, field).c_str(), nullptr, 10));
}

std::string gpu(const Reply &status) {
    if (text(status, "chip").empty()) return "none yet: the program has not started to use one";
    return text(status, "chip") + " at " + text(status, "address") + ", with " +
           number_of("TPC", count(status, "tpcs")) + " in " + number_of("GPC", count(status, "gpcs"));
}

std::string sharing(const Reply &status) {
    const std::string state  = text(status, "sharing");
    const std::string reason = text(status, "sharing_reason");
    if (state == "off") return "off: CUDA runs in a context of its own";
    if (state == "waiting") return "waiting: CUDA has not joined Vulkan's context yet";
    if (state == "inactive") return "inactive\n" + reason;
    if (state != "active") return state;

    const bool all_share = reason.empty() || reason == culkan_explain(CULKAN_NO_REASON);
    return "active: CUDA runs in Vulkan's context, with " + number_of("channel", count(status, "channels")) +
           (all_share ? "" : "\nBut another CUDA context runs on its own. " + reason);
}

std::string partitioning(const Reply &status) {
    const std::string state = text(status, "partition");
    if (state == "off") return "off: NVIDIA's driver makes its own choices";
    if (state == "waiting") return "waiting: the GPU has not confirmed the settings below yet";
    if (state == "active") return "active: the GPU has confirmed the settings below";
    if (state == "inactive") return "inactive\n" + text(status, "partition_reason");
    return state;
}

std::string mode(const Reply &status) {
    const std::string mode = text(status, "mode");
    if (mode == "inter-sm") return "inter-sm: CUDA's work runs in TPCs of its own";
    if (mode == "intra-sm") return "intra-sm: CUDA's work runs in the same SMs as graphics";
    return mode;
}

// Balanced quotas are gpu.gpcs apart. So the nearest one is at most half of that away.
unsigned nearest_balanced_quota(Topology gpu, unsigned quota) {
    return balanced_quota(gpu, quota + gpu.gpcs / 2);
}

std::string quota(const Reply &status) {
    const unsigned quota = count(status, "quota");
    if (text(status, "mode") == "intra-sm") return "has no effect in this mode";
    if (quota == 0) return "NVIDIA's own, because the program has not set one";

    std::string lines = number_of("TPC", quota);
    lines += text(status, "cap") == "always" ? " all the time" : " while the GPU also renders";

    const Topology gpu{count(status, "tpcs"), count(status, "gpcs")};
    if (gpu.gpcs == 0) return lines; // The program does not use a GPU yet.
    if (quota == max_quota(gpu)) lines += ", which is the highest possible";
    const unsigned balanced = nearest_balanced_quota(gpu, quota);
    if (balanced != quota)
        lines += "\nThis is not balanced, so one GPC finishes last and holds up the frame."
                 "\nThe nearest balanced quota is " + std::to_string(balanced) + ".";
    return lines;
}

// One entry of the report. If the text has several lines, all of them start in the same column.
std::string entry(const std::string &name, const std::string &text) {
    constexpr size_t kColumn = 14;
    std::string      lines   = name + std::string(kColumn - name.size(), ' ');
    for (const char c : text) {
        lines += c;
        if (c == '\n') lines += std::string(kColumn, ' ');
    }
    return lines + "\n";
}

} // namespace

std::string describe(const Reply &status) {
    std::string report = entry("GPU", gpu(status)) + entry("Sharing", sharing(status)) +
                         entry("Partitioning", partitioning(status));
    if (text(status, "partition") != "off")
        report += entry("Mode", mode(status)) + entry("Quota", quota(status));
    return report;
}

} // namespace culkan::tool
