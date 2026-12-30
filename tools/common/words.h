// The words of a command line, read from left to right.
#pragma once

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace culkan::tool {

class Words {
public:
    explicit Words(std::vector<std::string> words) : words_(std::move(words)) {}

    size_t left() const { return words_.size() - next_; }
    bool   next_is(const std::string &word) const { return left() > 0 && words_[next_] == word; }
    bool   next_is_option() const { return left() > 0 && words_[next_].starts_with('-'); }

    // Takes the next word. If there is none, the error says that `what` is missing.
    std::string take(const std::string &what);

    std::vector<std::string> take_rest();

    // Throws if there are more words.
    void expect_end() const;

private:
    std::vector<std::string> words_;
    size_t                   next_ = 0;
};

// Checks that `what` is a number of at least `smallest`.
int number(const std::string &what, const std::string &word, int smallest);

// Checks that `what` is one of the allowed words.
std::string one_of(const std::string &what, const std::string &word,
                   std::initializer_list<const char *> allowed);

} // namespace culkan::tool
