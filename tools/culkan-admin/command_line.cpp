#include "culkan-admin/command_line.h"

#include "common/error.h"

namespace culkan::admin {

std::optional<Options> parse(tool::Words words) {
    if (words.left() == 0 || words.next_is("--help")) return std::nullopt;

    Options           options{};
    const std::string task = words.take("a task");
    if (task == "verify") options.task = Options::Task::Verify;
    else if (task == "isolate") options.task = Options::Task::Isolate;
    else throw tool::UsageError("there is no task " + task);

    while (words.left() > 0) {
        const std::string option = words.take("an option");
        const auto        value  = [&] { return words.take("the value for " + option); };
        if (option == "--help")
            return std::nullopt;
        else if (option == "--gpu")
            options.gpu = value();
        else if (option == "--seconds")
            options.seconds = tool::number(option, value(), 1);
        else if (option == "--clear" && task == "isolate")
            options.task = Options::Task::Clear;
        else
            throw tool::UsageError("there is no option " + option + " for " + task);
    }
    return options;
}

} // namespace culkan::admin
