#include "checks.h"
#include "common/error.h"
#include "common/launch.h"
#include "common/words.h"
#include "test.h"

#include <iostream>
#include <sstream>

using namespace culkan::tool;
using test::expect_error;

TEST(words_are_taken_from_left_to_right) {
    Words words({"--option", "value", "program", "--its-option"});
    CHECK(words.next_is_option());
    CHECK(words.next_is("--option"));
    CHECK_EQ(words.take("an option"), "--option");
    CHECK(!words.next_is_option());
    CHECK(!words.next_is("--option"));
    CHECK_EQ(words.take("a value"), "value");
    CHECK_EQ(words.left(), 2u);
    CHECK(words.take_rest() == std::vector<std::string>({"program", "--its-option"}));
    CHECK_EQ(words.left(), 0u);
    CHECK(!words.next_is_option());
    CHECK(!words.next_is(""));
    words.expect_end();
}

TEST(a_missing_word_or_one_too_many_is_named) {
    Words none({});
    expect_error("the quota is missing (see --help)", [&] { none.take("the quota"); });
    expect_error("\"20\" is one word too many (see --help)", [] { Words({"20"}).expect_end(); });
}

TEST(a_number_is_checked) {
    CHECK_EQ(number("--quota", "20", 1), 20);
    CHECK_EQ(number("--gpu", "0", 0), 0);
    for (const std::string wrong : {"", "0", "-1", "20x", " 20", "2.5", "99999999999"})
        expect_error("--quota has to be a number from 1, not \"" + wrong + "\"",
                     [&] { number("--quota", wrong, 1); });
    expect_error("--gpu has to be a number from 0", [] { number("--gpu", "99999999999", 0); });
}

TEST(a_word_from_a_list_is_checked) {
    CHECK_EQ(one_of("--cap", "always", {"beside-graphics", "always"}), "always");
    expect_error("--cap has to be one of beside-graphics, always, not \"never\"",
                 [] { one_of("--cap", "never", {"beside-graphics", "always"}); });
}

TEST(a_tool_prints_its_errors_and_returns_another_exit_status_for_a_wrong_command_line) {
    std::ostringstream printed;
    std::streambuf    *before = std::cerr.rdbuf(printed.rdbuf());
    CHECK_EQ(run_tool("tool", [] { return 5; }), 5);
    CHECK_EQ(run_tool("tool", []() -> int { throw Error("this does not work"); }), 1);
    CHECK_EQ(run_tool("tool", []() -> int { throw UsageError("this makes no sense"); }), 2);
    CHECK_EQ(run_tool("tool", []() -> int { throw std::runtime_error("something else"); }), 1);
    std::cerr.rdbuf(before);
    CHECK_EQ(printed.str(), "tool: this does not work\n"
                             "tool: this makes no sense (see --help)\n"
                             "tool: something else\n");
}

TEST(our_library_is_loaded_first_and_others_are_kept) {
    CHECK_EQ(preload_first("/lib/ours.so", nullptr), "/lib/ours.so");
    CHECK_EQ(preload_first("/lib/ours.so", ""), "/lib/ours.so");
    CHECK_EQ(preload_first("/lib/ours.so", "/lib/a.so:/lib/b.so"), "/lib/ours.so:/lib/a.so:/lib/b.so");
}

TEST(a_library_that_cannot_be_preloaded_is_an_error) {
    expect_error("a space or a colon", [] { preload_first("/my programs/ours.so", nullptr); });
    expect_error("a space or a colon", [] { preload_first("/my:programs/ours.so", nullptr); });
}

TEST(a_missing_library_is_an_error) {
    expect_error("cannot find libnothing.so", [] { find_library("libnothing.so", "."); });
}
