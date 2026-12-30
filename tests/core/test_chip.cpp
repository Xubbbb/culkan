#include "arch/chip.h"
#include "test.h"

#include <string>

using namespace culkan;

TEST(tested_chips_have_a_row_of_their_own) {
    const Chip *rtx4090 = find_chip(0x190, 0x2);
    CHECK_EQ(std::string(rtx4090->name), "AD102");
    CHECK(rtx4090->tested && rtx4090->has_switch_buffer);

    const Chip *a800 = find_chip(0x170, 0x0);
    CHECK_EQ(std::string(a800->name), "GA100");
    CHECK(a800->tested && !a800->has_switch_buffer);

    const Chip *orin = find_chip(0x170, 0xb);
    CHECK_EQ(std::string(orin->name), "GA10B");
    CHECK(orin->tested);
}

TEST(an_untested_chip_uses_the_row_of_its_generation) {
    const Chip *rtx4070 = find_chip(0x190, 0x4);
    CHECK_EQ(std::string(rtx4070->name), "Ada");
    CHECK(!rtx4070->tested);
    CHECK_EQ(std::string(find_chip(0x170, 0x2)->name), "Ampere");
}

TEST(chips_have_a_switch_buffer_since_ga10x) {
    CHECK(!find_chip(0x160, 0x2)->has_switch_buffer); // TU102
    CHECK(!find_chip(0x170, 0x0)->has_switch_buffer); // GA100
    CHECK(find_chip(0x170, 0x2)->has_switch_buffer);  // GA102
    CHECK(find_chip(0x190, 0x3)->has_switch_buffer);  // AD103
}

TEST(hopper_and_blackwell_are_not_supported) {
    CHECK(find_chip(0x180, 0x0) == nullptr);
    CHECK(find_chip(0x1a0, 0x0) == nullptr);
    CHECK(find_chip(0x1b0, 0x2) == nullptr);
}
