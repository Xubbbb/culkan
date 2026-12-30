#include "core/session.h"
#include "ipc/client.h"
#include "ipc/requests.h"
#include "test.h"

#include <string>

using namespace culkan;

namespace {

Config settings(std::optional<unsigned> quota) {
    Config config;
    config.quota = quota;
    return config;
}

const GpuInfo kRtx4090{find_chip(0x190, 0x2), {64, 11}, "0000:01:00.0"};
const GpuInfo kA800{find_chip(0x170, 0x0), {54, 7}, "0000:81:00.0"};

// What the culkan tool gets when it sends this request.
Reply reply_to(Session &session, std::string_view request) { return read_reply(answer(session, request)); }

} // namespace

TEST(the_status_has_all_fields_of_the_c_api) {
    Session session(settings(60));
    Gpu    &gpu = session.add_gpu(kRtx4090);
    gpu.sharing.graphics_ready();
    gpu.sharing.cuda_starting(1);
    gpu.sharing.channel_joined(1);
    session.set_cap(CULKAN_CAP_ALWAYS);

    CHECK_EQ(answer(session, "status 0"), "chip=AD102\n"
                                          "address=0000:01:00.0\n"
                                          "tpcs=64\n"
                                          "gpcs=11\n"
                                          "sharing=active\n"
                                          "sharing_reason=Nothing is wrong.\n"
                                          "channels=1\n"
                                          "partition=waiting\n"
                                          "partition_reason=Nothing is wrong.\n"
                                          "mode=inter-sm\n"
                                          "quota=53\n"
                                          "cap=always\n");
}

TEST(the_status_has_words_for_every_state) {
    Session session(settings(std::nullopt));
    Gpu    &gpu = session.add_gpu(kRtx4090);
    CHECK_EQ(reply_to(session, "status 0")["sharing"], "waiting");
    CHECK_EQ(reply_to(session, "status 0")["partition"], "off");
    CHECK_EQ(reply_to(session, "status 0")["mode"], "inter-sm");
    CHECK_EQ(reply_to(session, "status 0")["cap"], "beside-graphics");

    gpu.sharing.cuda_starting(1);
    CHECK_EQ(reply_to(session, "status 0")["sharing"], "inactive");
    CHECK_EQ(reply_to(session, "status 0")["sharing_reason"], culkan_explain(CULKAN_CUDA_STARTED_FIRST));
}

TEST(each_gpu_has_a_status) {
    Session session(settings(60));
    session.add_gpu(kRtx4090);
    session.add_gpu(kA800);
    CHECK_EQ(reply_to(session, "status 1")["chip"], "GA100");
    CHECK_EQ(reply_to(session, "status 1")["quota"], "47");
    CHECK_EQ(reply_to(session, "status 2").count("error"), 1u);
    CHECK_EQ(reply_to(session, "status 2").size(), 1u);
}

TEST(a_new_setting_is_repeated_in_the_reply) {
    Session session(settings(std::nullopt));
    session.add_gpu(kRtx4090);
    CHECK_EQ(answer(session, "quota 20"), "quota=20\n");
    CHECK_EQ(answer(session, "quota 60"), "quota=53\n"); // as much as the GPU can use
    CHECK_EQ(answer(session, "mode intra-sm"), "mode=intra-sm\n");
    CHECK_EQ(answer(session, "cap always"), "cap=always\n");
    CHECK_EQ(reply_to(session, "status 0")["quota"], "53");
    CHECK_EQ(reply_to(session, "status 0")["mode"], "intra-sm");
    CHECK_EQ(reply_to(session, "status 0")["cap"], "always");

    CHECK_EQ(answer(session, "mode inter-sm"), "mode=inter-sm\n");
    CHECK_EQ(answer(session, "cap beside-graphics"), "cap=beside-graphics\n");
    CHECK_EQ(reply_to(session, "status 0")["mode"], "inter-sm");
    CHECK_EQ(reply_to(session, "status 0")["cap"], "beside-graphics");
}

TEST(a_balanced_quota_is_only_an_answer) {
    Session session(settings(std::nullopt));
    CHECK_EQ(reply_to(session, "balanced 45").count("error"), 1u); // The program does not use a GPU yet.
    session.add_gpu(kRtx4090);
    CHECK_EQ(answer(session, "balanced 45"), "balanced=42\n");
    CHECK(!session.partition.requested());
}

TEST(a_request_can_end_with_a_new_line) {
    Session session(settings(std::nullopt));
    CHECK_EQ(answer(session, "quota 20\n"), "quota=20\n");
}

TEST(requests_that_make_no_sense_get_an_error_and_change_nothing) {
    Session session(settings(std::nullopt));
    session.add_gpu(kRtx4090);
    for (const std::string_view request : std::initializer_list<std::string_view>{
             "", "\n", " ", "hello", "status", "status ", "status x", "status -1", "status 0 0", "status  0",
             "status 0x0", "STATUS 0", " status 0", "status 0\n\n", "status 99999999999", "quota", "quota off",
             "quota 1.5", "quota 20 ", "quota +20", "quota 20\nquota 30", "mode", "mode 1", "mode pascal",
             "mode intra-sm inter-sm", "mode always", "cap", "cap 1", "cap inter-sm", "balanced", "balanced x",
             "=", "quota=20", {"\0\0\0\0", 4}, {"quota 20\0", 9}, "\xff\xfe\x80"}) {
        const Reply reply = reply_to(session, request);
        CHECK_EQ(reply.size(), 1u);
        CHECK_EQ(reply.count("error"), 1u);
    }
    CHECK(!session.partition.requested());
}

TEST(a_reply_is_taken_apart_line_by_line) {
    CHECK(read_reply("").empty());
    CHECK(read_reply("\n\nno equals sign\n").empty());
    CHECK((read_reply("quota=20\n") == Reply{{"quota", "20"}}));
    CHECK((read_reply("a=1\nb=x=y\nc=\nd=no new line") ==
           Reply{{"a", "1"}, {"b", "x=y"}, {"c", ""}, {"d", "no new line"}}));
}
