/* A program that uses the stand-in for NVIDIA's drivers in the ways that culkan-record has to cope with.
 * Its first argument says which. It prints what a library in between could have changed. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

#define RM_CALL(number, size) _IOC(_IOC_READ | _IOC_WRITE, 'F', number, size)

static int open_driver(void) { return open("/dev/null", O_RDWR); }

static void call(int file, unsigned long request, unsigned char *arguments, size_t size) {
    errno            = 77;
    const int result = ioctl(file, request, arguments);
    const int error  = errno;
    printf("file %d request %lx: %d, errno %d,", file, request, result, error);
    for (size_t i = 0; i < size; i++) printf(" %02x", arguments[i]);
    printf("\n");
}

/* A call that prints nothing. */
static void quiet_call(int driver, unsigned number) {
    unsigned char arguments[8] = {0};
    ioctl(driver, RM_CALL(number, sizeof arguments), arguments);
}

/* One call of each kind. */
static void make_calls(void) {
    unsigned char free_call[16] = {1, 2, 3, 4}, uvm_call[32] = {0xaa, 0xbb, 0xcc}, bind_call[24] = {9};
    unsigned char other_call[8]         = {0};
    uint32_t      device_parameters[14] = {7};
    struct {
        uint32_t client, parent, object, object_class;
        void    *parameters;
        uint64_t rest[3];
    } create = {.client = 1, .object_class = 0x80, .parameters = device_parameters};

    const int rm = open_driver(), uvm = open("/dev/zero", O_RDWR), group = open("/dev/full", O_RDWR);
    printf("files %d %d %d\n", rm, uvm, group);
    call(rm, RM_CALL(0x29, sizeof free_call), free_call, sizeof free_call);
    printf("create: %d\n", ioctl(rm, RM_CALL(0x2b, sizeof create), &create));
    call(uvm, 25, uvm_call, sizeof uvm_call);
    call(group, _IOC(_IOC_READ | _IOC_WRITE, 'T', 11, sizeof bind_call), bind_call, sizeof bind_call);
    call(rm, RM_CALL(0xc8, sizeof other_call), other_call, sizeof other_call);
    printf("close: %d %d\n", close(rm), close(uvm));
}

static void use_other_files(void) {
    unsigned char window[8] = {0};
    const int     file      = open("/proc/self/exe", O_RDONLY);
    call(file, TIOCGWINSZ, window, sizeof window);
    call(-1, TIOCGWINSZ, window, sizeof window);
    printf("close: %d\n", close(file));
    errno            = 0;
    const int result = close(file); /* It is closed already. */
    printf("close again: %d, errno %d\n", result, errno);
}

/* First this process makes a call (1), if it is asked to, then its child (2), and then this one again (3). */
static void use_a_child(int parent_is_first) {
    const int driver = open_driver();
    if (parent_is_first) quiet_call(driver, 1);
    if (fork() == 0) {
        quiet_call(driver, 2);
        close(driver);
        _exit(0);
    }
    wait(NULL);
    quiet_call(driver, 3);
    printf("parent is first: %d\n", parent_is_first);
}

/* Python closes all files in the child of a vfork(), for example. The child still uses our memory then. */
static void use_vfork(void) {
    const int driver = open_driver();
    quiet_call(driver, 1);
    if (vfork() == 0) {
        for (int file = 3; file < 100; file++) close(file);
        _exit(0);
    }
    wait(NULL);
    quiet_call(driver, 2);
    printf("still open: %d\n", fcntl(driver, F_GETFD) != -1);
}

static void *make_many_calls(void *driver) {
    unsigned char arguments[16] = {0};
    for (int i = 0; i < 100; i++) ioctl(*(int *)driver, RM_CALL(0x34, sizeof arguments), arguments);
    printf("%d calls\n", arguments[15]);
    return NULL;
}

static void use_threads(void) {
    int       driver = open_driver();
    pthread_t threads[4];
    for (int i = 0; i < 4; i++) pthread_create(&threads[i], NULL, make_many_calls, &driver);
    for (int i = 0; i < 4; i++) pthread_join(threads[i], NULL);
}

/* A thread that has been cancelled ends as soon as it calls certain functions. close() is one of them, but
 * ioctl() is not. */
static void *get_cancelled(void *driver) {
    pthread_cancel(pthread_self());
    quiet_call(*(int *)driver, 4);
    quiet_call(*(int *)driver, 4);
    close(*(int *)driver);
    return NULL;
}

static void cancel_a_thread(void) {
    int       driver = open_driver();
    pthread_t thread;
    void     *result = NULL;
    pthread_create(&thread, NULL, get_cancelled, &driver);
    pthread_join(thread, &result);
    printf("cancelled: %d\n", result == PTHREAD_CANCELED);
}

static atomic_int thread_is_running;

/* Some programs let a thread be cancelled at any moment, also in the middle of a call. */
static void *make_calls_until_cancelled(void *driver) {
    pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, NULL);
    thread_is_running = 1;
    for (;;) {
        quiet_call(*(int *)driver, 0x34);
        quiet_call(-1, 1);
        close(-1);
    }
    return driver;
}

static void cancel_threads_at_any_moment(void) {
    int driver = open_driver(), cancelled = 0;
    for (int i = 0; i < 300; i++) {
        pthread_t thread;
        void     *result  = NULL;
        thread_is_running = 0;
        pthread_create(&thread, NULL, make_calls_until_cancelled, &driver);
        while (!thread_is_running) sched_yield();
        usleep((useconds_t)i % 50);
        pthread_cancel(thread);
        pthread_join(thread, &result);
        cancelled += result == PTHREAD_CANCELED;
    }
    printf("cancelled: %d\n", cancelled);
}

static void end_thread(int number) {
    (void)number;
    pthread_exit(NULL);
}

static void *get_ended(void *driver) {
    quiet_call(*(int *)driver, 0x2f); /* During this call, the driver raises SIGUSR2. */
    return driver;
}

/* Some programs do this to get a thread out of a call that does not return. */
static void end_a_thread_with_a_signal(void) {
    int       driver = open_driver();
    pthread_t thread;
    void     *result = NULL;
    signal(SIGUSR2, end_thread);
    pthread_create(&thread, NULL, get_ended, &driver);
    pthread_join(thread, &result);
    quiet_call(driver, 1);
    printf("ended: %d\n", result == NULL);
}

static atomic_int calls_left = 300;

static void *send_signals(void *thread) {
    while (calls_left > 0) {
        pthread_kill(*(pthread_t *)thread, SIGUSR1);
        usleep(10);
    }
    return NULL;
}

/* Like a handler that asks for the size of the window, or closes a file. */
static void use_other_files_in_handler(int number) {
    (void)number;
    const int     error     = errno;
    unsigned char window[8] = {0};
    ioctl(-1, TIOCGWINSZ, window);
    close(-1);
    errno = error;
}

static int driver_for_handler;

/* Like a handler that calls exit(), after which NVIDIA's libraries clean up. */
static void use_driver_in_handler(int number) {
    (void)number;
    quiet_call(driver_for_handler, 5);
}

static void get_interrupted(void) {
    const int driver = driver_for_handler = open_driver();
    pthread_t self = pthread_self(), sender;
    signal(SIGUSR1, use_other_files_in_handler);
    signal(SIGUSR2, use_driver_in_handler);
    pthread_create(&sender, NULL, send_signals, &self); /* Its signals can arrive everywhere. */
    for (; calls_left > 0; calls_left--) quiet_call(driver, 0x34);
    pthread_join(sender, NULL);
    quiet_call(driver, 0x2f); /* During this call, the driver raises SIGUSR2. */
    printf("no calls left\n");
}

static void close_everything_first(void) {
    make_calls();
    for (int file = 3; file < 100; file++) close(file);
    make_calls();
}

int main(int argc, char **argv) {
    const char *task = argc > 1 ? argv[1] : "";
    alarm(10); /* This ends the program if it hangs. */
    if (!strcmp(task, "calls")) make_calls();
    if (!strcmp(task, "no-arguments")) call(open_driver(), RM_CALL(0x29, 16), NULL, 0);
    if (!strcmp(task, "other-files")) use_other_files();
    if (!strcmp(task, "parent-then-child")) use_a_child(1);
    if (!strcmp(task, "child-then-parent")) use_a_child(0);
    if (!strcmp(task, "vfork")) use_vfork();
    if (!strcmp(task, "threads")) use_threads();
    if (!strcmp(task, "cancelled")) cancel_a_thread();
    if (!strcmp(task, "cancelled-at-any-moment")) cancel_threads_at_any_moment();
    if (!strcmp(task, "ended-by-signal")) end_a_thread_with_a_signal();
    if (!strcmp(task, "signals")) get_interrupted();
    if (!strcmp(task, "library")) printf("loaded: %d\n", dlopen(argv[2], RTLD_NOW) != NULL);
    if (!strcmp(task, "close-everything")) close_everything_first();
    return 5;
}
