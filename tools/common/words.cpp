#include "common/words.h"

#include "common/error.h"

#include <charconv>

namespace culkan::tool {

std::string Words::take(const std::string &what) {
    if (left() == 0) throw UsageError(what + " is missing");
    return words_[next_++];
}

std::vector<std::string> Words::take_rest() {
    const auto first = words_.begin() + static_cast<std::ptrdiff_t>(next_);
    next_            = words_.size();
    return {first, words_.end()};
}

void Words::expect_end() const {
    if (left() > 0) throw UsageError("\"" + words_[next_] + "\" is one word too many");
}

int number(const std::string &what, const std::string &word, int smallest) {
    int         value    = 0;
    const char *word_end = word.data() + word.size();
    const auto [end, error] = std::from_chars(word.data(), word_end, value);
    if (error != std::errc() || end != word_end || value < smallest)
        throw UsageError(what + " has to be a number from " + std::to_string(smallest) + ", not \"" + word +
                         "\"");
    return value;
}

std::string one_of(const std::string &what, const std::string &word,
                   std::initializer_list<const char *> allowed) {
    std::string choices;
    for (const char *choice : allowed) {
        if (word == choice) return word;
        choices += (choices.empty() ? "" : ", ") + std::string(choice);
    }
    throw UsageError(what + " has to be one of " + choices + ", not \"" + word + "\"");
}

} // namespace culkan::tool
