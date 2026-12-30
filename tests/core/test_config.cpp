#include "core/config.h"
#include "test.h"

#include <map>
#include <string>

using namespace culkan;

namespace {

Config read(const std::map<std::string, std::string> &environment) {
    return read_config([&](const char *name) -> const char * {
        const auto found = environment.find(name);
        return found == environment.end() ? nullptr : found->second.c_str();
    });
}

} // namespace

TEST(by_default_culkan_shares_and_does_not_partition) {
    const Config config = read({});
    CHECK(config.share);
    CHECK(!config.quota);
    CHECK_EQ(config.cap, CULKAN_CAP_BESIDE_GRAPHICS);
    CHECK(config.socket.empty());
    CHECK(config.log == LogLevel::Error);
    CHECK(config.problems.empty());
}

TEST(sharing_and_partitioning_are_switched_separately) {
    const Config config = read({{"CULKAN_SHARE", "0"}, {"CULKAN_QUOTA", "20"}});
    CHECK(!config.share);
    CHECK_EQ(config.quota.value_or(0), 20u);
}

TEST(empty_values_count_as_not_set) {
    const Config config = read({{"CULKAN_SHARE", ""}, {"CULKAN_QUOTA", ""}, {"CULKAN_LOG", ""}});
    CHECK(config.share);
    CHECK(!config.quota);
    CHECK(config.problems.empty());
}

TEST(a_quota_can_be_switched_off_by_name) {
    const Config config = read({{"CULKAN_QUOTA", "off"}});
    CHECK(!config.quota);
    CHECK(config.problems.empty());
}

TEST(the_quota_can_count_all_the_time) {
    CHECK_EQ(read({{"CULKAN_CAP", "always"}}).cap, CULKAN_CAP_ALWAYS);
    CHECK_EQ(read({{"CULKAN_CAP", "beside-graphics"}}).cap, CULKAN_CAP_BESIDE_GRAPHICS);
    CHECK_EQ(read({{"CULKAN_CAP", "sometimes"}}).problems.size(), 1u);
}

TEST(log_levels_have_names) {
    CHECK(read({{"CULKAN_LOG", "off"}}).log == LogLevel::Off);
    CHECK(read({{"CULKAN_LOG", "info"}}).log == LogLevel::Info);
    CHECK(read({{"CULKAN_LOG", "debug"}}).log == LogLevel::Debug);
}

TEST(a_value_we_do_not_understand_keeps_the_default_and_is_reported) {
    for (const char *quota : {"0", "-1", "20x", " 20", "abc", "99999999999"}) {
        const Config config = read({{"CULKAN_QUOTA", quota}});
        CHECK(!config.quota);
        CHECK_EQ(config.problems.size(), 1u);
    }
    const Config config = read({{"CULKAN_SHARE", "yes"}, {"CULKAN_LOG", "3"}});
    CHECK(config.share);
    CHECK(config.log == LogLevel::Error);
    CHECK_EQ(config.problems.size(), 2u);
    CHECK_EQ(config.problems[0], std::string("CULKAN_SHARE=yes is ignored; use 1 or 0"));
}
