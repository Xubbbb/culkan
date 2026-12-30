#include "checks.h"

#include "common/error.h"
#include "test.h"

#include <iostream>

namespace test {

void expect_contains(const std::string &text, const std::string &part, std::source_location here) {
    if (contains(text, part)) return;
    std::cout << here.file_name() << ":" << here.line() << ": \"" << part << "\" is missing in \"" << text
              << "\"\n";
    fail();
}

void expect_error(const std::string &part, const std::function<void()> &action, std::source_location here) {
    try {
        action();
    } catch (const culkan::tool::Error &error) {
        expect_contains(error.what(), part, here);
        return;
    }
    std::cout << here.file_name() << ":" << here.line() << ": there was no error with \"" << part << "\"\n";
    fail();
}

} // namespace test
