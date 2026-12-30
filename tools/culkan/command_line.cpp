#include "culkan/command_line.h"

#include "common/error.h"

namespace culkan::tool {

Run parse_run(Words words) {
    Run run;
    while (words.next_is_option()) {
        const std::string option = words.take("an option");
        const auto        value  = [&] { return words.take("the value for " + option); };
        if (option == "--") break;

        if (option == "--quota")
            run.settings["CULKAN_QUOTA"] = std::to_string(number(option, value(), 1));
        else if (option == "--cap")
            run.settings["CULKAN_CAP"] = one_of(option, value(), {"beside-graphics", "always"});
        else if (option == "--no-share")
            run.settings["CULKAN_SHARE"] = "0";
        else if (option == "--log")
            run.settings["CULKAN_LOG"] = one_of(option, value(), {"off", "error", "info", "debug"});
        else
            throw UsageError("there is no option " + option);
    }
    if (words.left() == 0) throw UsageError("the program to start is missing");
    run.program = words.take_rest();
    return run;
}

Talk parse_talk(const std::string &command, Words words) {
    Talk         talk;
    const size_t values = command == "status" ? 0 : 1;
    if (words.left() > values) talk.process = number("PID", words.take("PID"), 1);

    if (command == "set-quota")
        talk.request = "quota " + std::to_string(number("TPCS", words.take("the number of TPCs"), 1));
    if (command == "set-mode")
        talk.request = "mode " + one_of("the mode", words.take("the mode"), {"inter-sm", "intra-sm"});
    if (command == "set-cap")
        talk.request = "cap " + one_of("the cap", words.take("the cap"), {"beside-graphics", "always"});
    words.expect_end();
    return talk;
}

} // namespace culkan::tool
