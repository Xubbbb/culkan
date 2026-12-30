// What can be said over the control socket. A request is one line of text. The reply has one line for
// each value, in the form name=value:
//
//     Request                             Reply
//     status N                            every field of culkan_status_t, for GPU N
//     quota N                             quota=, the quota that will be used
//     mode intra-sm or mode inter-sm      mode=, the same word
//     cap beside-graphics or cap always   cap=, the same word
//     balanced N                          balanced=, the balanced quota for N. This changes nothing.
//     anything else                       error=, a sentence that says what is wrong
//
// The numbers mean the same as in culkan.h. Modes, caps and states are words, and reasons are sentences.
#pragma once

#include <string>
#include <string_view>

namespace culkan {

class Session;

// Does what a request asks for, and returns the reply.
std::string answer(Session &session, std::string_view request);

} // namespace culkan
