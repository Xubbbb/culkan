// The expected words for the mode and the quota are those of the library behind the paper's results, which
// were checked against the GPU's registers.
#include "arch/commands.h"
#include "test.h"

using namespace culkan;

TEST(quota_commands_match_the_paper) {
    CHECK(quota_commands(11, CULKAN_CAP_BESIDE_GRAPHICS) ==
          (std::array<uint32_t, 2>{0x2001209c, 0x0100000b}));
    CHECK(quota_commands(53, CULKAN_CAP_BESIDE_GRAPHICS) ==
          (std::array<uint32_t, 2>{0x2001209c, 0x01000035}));
    CHECK(quota_commands(11, CULKAN_CAP_ALWAYS) ==
          (std::array<uint32_t, 2>{0x2001209c, 0x0000000b}));
}

TEST(mode_commands_match_the_paper) {
    CHECK(mode_commands(CULKAN_INTER_SM, 0xc9c0) ==
          (std::array<uint32_t, 5>{0x80002052, 0x8001201e, 0x8000207a, 0x8000201e, 0x80002053}));
    CHECK(mode_commands(CULKAN_INTRA_SM, 0xc9c0) ==
          (std::array<uint32_t, 5>{0x80002052, 0x8001201e, 0x8001207a, 0x8000201e, 0x80002053}));
}

// Vulkan's driver sends the same words there. This has not been tried on such a chip.
TEST(turing_has_a_command_of_its_own_for_the_mode) {
    CHECK(mode_commands(CULKAN_INTER_SM, 0xc5c0) ==
          (std::array<uint32_t, 5>{0x80002052, 0x8001201e, 0x8000214a, 0x8000201e, 0x80002053}));
    CHECK(mode_commands(CULKAN_INTRA_SM, 0xc5c0) ==
          (std::array<uint32_t, 5>{0x80002052, 0x8001201e, 0x8001214a, 0x8000201e, 0x80002053}));
}

// Compared with NVIDIA's header for ADA_COMPUTE_A (clc9c0.h), where this is NVC9C0_MME_DMA_SYSMEMBAR.
TEST(the_macro_engine_moves_for_a_barrier) {
    CHECK(take_macro_engine_commands() == (std::array<uint32_t, 2>{0x2001215b, 0}));
}

// In the same header, this is NVC9C0_SET_MME_SWITCH_STATE.
TEST(the_macro_engine_drops_its_state) {
    CHECK(drop_macro_engine_state_commands() == (std::array<uint32_t, 2>{0x2001207b, 0}));
}

// These are compared with NVIDIA's header for AMPERE_CHANNEL_GPFIFO_A (clc56f.h).
TEST(an_object_is_selected_on_the_subchannel_of_the_other_commands) {
    constexpr uint32_t kSubchannel = 7u << 13;
    CHECK(object_commands(0xc9c0) == (std::array<uint32_t, 2>{0x20012000, 0xc9c0}));
    CHECK_EQ(object_commands(0xc9c0)[0] & kSubchannel, quota_commands(1, CULKAN_CAP_ALWAYS)[0] & kSubchannel);
}

TEST(a_report_writes_the_number_after_all_earlier_work) {
    CHECK(report_commands(0x1234567890, 7) ==
          (std::array<uint32_t, 6>{0x20052017, 0x34567890, 0x12, 7, 0, 0x00100001}));
}
