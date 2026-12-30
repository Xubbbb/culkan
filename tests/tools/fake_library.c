/* A library that is not ready before another thread has used the driver. The dynamic loader holds a lock
 * while a library gets ready. So this hangs if that thread has to wait for the lock. */
#include <fcntl.h>
#include <pthread.h>
#include <stddef.h>
#include <sys/ioctl.h>
#include <unistd.h>

static void *use_driver(void *unused) {
    unsigned char arguments[8] = {0};
    const int     driver       = open("/dev/null", O_RDWR);
    ioctl(driver, _IOC(_IOC_READ | _IOC_WRITE, 'F', 6, sizeof arguments), arguments);
    close(driver);
    return unused;
}

__attribute__((constructor)) static void get_ready(void) {
    pthread_t thread;
    pthread_create(&thread, NULL, use_driver, NULL);
    pthread_join(thread, NULL);
}
