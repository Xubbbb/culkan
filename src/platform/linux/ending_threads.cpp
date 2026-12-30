#include "platform/linux/ending_threads.h"

#include <pthread.h>
#include <unwind.h>

namespace culkan {

// Culkan's libraries have their own copy of the C++ runtime. When a thread ends in one of our functions, the
// program's copy cleans up and calls ours to help. Ours would then end the whole program, unless it has been
// used before. So this uses it once.
void prepare_runtime_for_ending_threads() {
    _Unwind_Backtrace([](_Unwind_Context *, void *) { return _URC_END_OF_STACK; }, nullptr);
}

Cancellation forbid_cancellation() {
    Cancellation before;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &before.state);
    // A thread that can be cancelled at any moment needs this, too. Otherwise, a cancellation that is already
    // on its way still ends it. (In some versions of glibc, such as 2.39, it can even do that now, but only in a
    // function like open().)
    pthread_setcanceltype(PTHREAD_CANCEL_DEFERRED, &before.type);
    return before;
}

// If the thread was cancelled in the meantime, and if this can happen at any moment, it ends in the second
// call. In the other order it could end in the first one, and pthread_join() would not always say that it was
// cancelled.
void restore_cancellation(const Cancellation &before) {
    pthread_setcancelstate(before.state, nullptr);
    pthread_setcanceltype(before.type, nullptr);
}

} // namespace culkan
