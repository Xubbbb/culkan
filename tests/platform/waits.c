/* A library that starts a thread while it is being loaded, and waits until the thread has made a call.
 * The dynamic linker holds a lock during that time. */
#include <pthread.h>
#include <sys/ioctl.h>
#include <unistd.h>

int bytes_in_pipe = -1;

static void *make_calls(void *unused) {
    int ends[2];
    if (pipe(ends) != 0 || write(ends[1], "four", 4) != 4) return unused;
    ioctl(ends[0], FIONREAD, &bytes_in_pipe);
    close(ends[0]);
    close(ends[1]);
    return unused;
}

__attribute__((constructor)) static void on_load(void) {
    pthread_t thread;
    if (pthread_create(&thread, NULL, make_calls, NULL) == 0) pthread_join(thread, NULL);
}
