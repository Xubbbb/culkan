// The library's end of the control socket, through which the culkan tool reads the status and changes
// the partition of a running program.
#pragma once

#include <string>

namespace culkan {

class Session;

// Starts a thread that answers requests for this session. `path` is the socket's path; %p in it stands
// for the number of this process. If the socket cannot be opened, this logs why and does nothing else.
//
// A process has at most one such socket. Its file is removed when the process exits.
void start_server(Session &session, const std::string &path);

} // namespace culkan
