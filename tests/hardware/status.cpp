#include "status.h"

#include "test.h"

#include <chrono>
#include <thread>

namespace test {

culkan_status_t status() {
    culkan_status_t status;
    CHECK_EQ(culkan_get_status(0, &status), 0);
    return status;
}

void expect_active(std::source_location here) {
    const auto as_wanted = [](culkan_state_t state) { return state == CULKAN_OFF || state == CULKAN_ACTIVE; };
    culkan_status_t now  = status();
    // The GPU can take a moment to confirm the quota.
    for (int i = 0; i < 100 && !as_wanted(now.partition); i++, now = status())
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

    if (as_wanted(now.sharing) && as_wanted(now.partition)) return;
    std::cout << here.file_name() << ":" << here.line() << ": sharing is in state " << now.sharing << " ("
              << culkan_explain(now.sharing_reason) << "), and partitioning in state " << now.partition << " ("
              << culkan_explain(now.partition_reason) << ")\n";
    fail();
}

} // namespace test
