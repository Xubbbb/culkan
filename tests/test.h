// A minimal test framework, so that the tests need nothing but a C++ compiler.
//
//     TEST(a_quota_is_at_least_one) {
//         CHECK_EQ(limit_quota({64, 11}, 0), 1u);
//     }
#pragma once

#include <cstdint>
#include <iostream>
#include <string>

namespace test {

void add(const char *name, void (*run)());
void fail(); // marks the current test as failed
bool has_failed();

inline bool contains(const std::string &text, const std::string &part) {
    return text.find(part) != std::string::npos;
}

struct Registration {
    Registration(const char *name, void (*run)()) { add(name, run); }
};

// What to print for a value. Without the second one, a small number would appear as a character.
template <typename T> const T &printable(const T &value) { return value; }
inline int                     printable(const uint8_t &value) { return value; }

template <typename A, typename B>
void check_equal(const A &actual, const B &expected, const char *expression, const char *file,
                 int line) {
    if (actual == expected) return;
    std::cout << file << ":" << line << ": " << expression << " is " << printable(actual) << ", expected "
              << printable(expected) << "\n";
    fail();
}

} // namespace test

#define TEST(name)                                                 \
    static void                     name();                        \
    static const test::Registration name##_registration(#name, name); \
    static void                     name()

#define CHECK(condition) CHECK_EQ(static_cast<bool>(condition), true)
#define CHECK_EQ(actual, expected) \
    test::check_equal(actual, expected, #actual, __FILE__, __LINE__)
