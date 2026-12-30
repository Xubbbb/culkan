#include "culkan-admin/tasks.h"

#include "culkan-admin/gpu.h"
#include "culkan-admin/isolate.h"
#include "culkan-admin/verify.h"

#include <ostream>

namespace culkan::admin {

int run(const Options &options, System &system, std::ostream &out) {
    const Gpu gpu(system, options.gpu);
    TimeLimit limit;
    if (options.seconds) limit = std::chrono::seconds(*options.seconds);

    switch (options.task) {
    case Options::Task::Verify:
        out << "Watching " << gpu.name() << std::endl;
        return verify(gpu, limit.value_or(std::chrono::seconds(5)), out) ? 0 : 1;
    case Options::Task::Isolate:
        out << "Isolating CUDA from graphics on " << gpu.name() << std::endl;
        return isolate(gpu, limit, out) ? 0 : 1;
    case Options::Task::Clear:
        if (!clear(gpu)) {
            out << kStillIsolated << std::endl;
            return 1;
        }
        out << "Graphics can use all TPCs of " << gpu.name() << " again." << std::endl;
        return 0;
    }
    return 0;
}

} // namespace culkan::admin
