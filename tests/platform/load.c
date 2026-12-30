/* Loads a library, and nothing else. So the calls that the library makes are the first ones that Culkan
 * sees in this process. */
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv) {
    alarm(20); /* in case it hangs */
    if (argc == 2 && dlopen(argv[1], RTLD_NOW)) return 0;
    printf("%s\n", dlerror());
    return 1;
}
