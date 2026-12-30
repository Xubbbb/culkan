/* Prints what a new process has: its threads, its open files and its environment. */
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern char **environ;

static int count(const char *directory) {
    int            entries = 0;
    DIR           *all     = opendir(directory);
    struct dirent *entry;
    while ((entry = readdir(all))) entries += entry->d_name[0] != '.';
    closedir(all);
    return entries;
}

int main(void) {
    printf("%d threads, %d files\n", count("/proc/self/task"), count("/proc/self/fd"));
    for (char **variable = environ; *variable; variable++)
        if (strncmp(*variable, "LD_PRELOAD=", 11) != 0) printf("%s\n", *variable);
    return 0;
}
