// Checks for texts, and for the errors that the tools report.
#pragma once

#include <functional>
#include <source_location>
#include <string>

namespace test {

// Fails the test if the text does not contain this part.
void expect_contains(const std::string &text, const std::string &part,
                     std::source_location here = std::source_location::current());

// Fails the test if this does not throw a culkan::tool::Error with this part in its sentence.
void expect_error(const std::string &part, const std::function<void()> &action,
                  std::source_location here = std::source_location::current());

} // namespace test
