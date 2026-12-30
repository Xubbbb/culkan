// What happens when libculkan.so is loaded, and in the child of a fork().
#include "core/session.h"
#include "drivers/drivers.h"
#include "platform/linux/ending_threads.h"
#include "platform/linux/hooks.h"
#include "platform/linux/original.h"
#include "platform/linux/platform.h"

#include <pthread.h>

namespace culkan {

std::unique_ptr<Driver> make_driver_for(Session &session) {
    static LinuxPlatform &platform = *new LinuxPlatform; // Like the session, it is never destroyed.
    return make_driver(session, platform);
}

namespace {

// Another thread of the parent may have held a lock of the session or of its driver, so the child must not
// touch them. It gets new ones when it first needs them. Most children never do, because they start another
// program right away.
void start_over_in_child() {
    forget_session();
    start_hooks();
}

// Users load Culkan into every program they start from a shell, and most of these do not use a GPU. So
// this must be quick, and nobody must notice it.
[[gnu::constructor]] void on_load() {
    prepare_runtime_for_ending_threads();
    find_original_functions();
    session(); // This cannot wait. The driver may have to set a variable before Vulkan's driver starts.
    start_hooks();
    pthread_atfork(nullptr, nullptr, start_over_in_child);
}

} // namespace
} // namespace culkan
