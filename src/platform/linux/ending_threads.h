// Hooks run in the threads of other people's programs. Such a thread can end in the middle of a hook, because
// somebody cancels it, or because a signal handler calls pthread_exit(). What is here keeps that from doing
// harm.
//
// Some programs even let a thread be cancelled at any moment (PTHREAD_CANCEL_ASYNCHRONOUS). If it is in a
// function that has objects with a destructor, C++ then ends the whole program. So such a function must only
// run while cancellation is forbidden, and the hook itself cannot be one.
#pragma once

namespace culkan {

// A library that has hooks must call this when it is loaded.
void prepare_runtime_for_ending_threads();

// Whether and when a thread can be cancelled.
struct Cancellation {
    int state, type;
};

// From now on, this thread cannot be cancelled. No program expects that of ioctl(), but a hook may use
// functions in which a cancelled thread ends. Returns what the program has chosen.
Cancellation forbid_cancellation();

// Allows it again. If somebody has cancelled the thread in the meantime, it may end right here.
void restore_cancellation(const Cancellation &before);

} // namespace culkan
