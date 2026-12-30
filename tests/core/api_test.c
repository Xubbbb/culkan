/* Uses the API the way a C program would. No driver backend is linked in, so no GPU is ever used. */
#include "culkan/culkan.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                              \
    do {                                                              \
        if (!(condition)) {                                           \
            printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
            return 1;                                                 \
        }                                                             \
    } while (0)

int main(void) {
    const int       partitioned = getenv("CULKAN_QUOTA") != NULL;
    const int       shared      = getenv("CULKAN_SHARE") == NULL;
    culkan_status_t status;

    CHECK(culkan_get_status(0, &status) == 0);
    CHECK(status.sharing == (shared ? CULKAN_WAITING : CULKAN_OFF));
    CHECK(status.partition == (partitioned ? CULKAN_WAITING : CULKAN_OFF));
    CHECK(culkan_get_status(1, &status) == -1);
    CHECK(culkan_get_status(0, NULL) == -1);

    CHECK(culkan_set_mode((culkan_mode_t)7) == -1);
    CHECK(culkan_set_cap((culkan_cap_t)7) == -1);
    CHECK(culkan_get_status(0, &status) == 0);
    CHECK(status.partition == (partitioned ? CULKAN_WAITING : CULKAN_OFF));
    CHECK(culkan_set_mode(CULKAN_INTER_SM) == 0);
    CHECK(culkan_set_quota(31) == 31);
    CHECK(culkan_set_cap(CULKAN_CAP_ALWAYS) == 0);
    CHECK(culkan_balanced_quota(31) == -1);

    CHECK(culkan_get_status(0, &status) == 0);
    CHECK(status.partition == CULKAN_WAITING);
    CHECK(status.mode == CULKAN_INTER_SM);
    CHECK(status.quota == 31);
    CHECK(status.cap == CULKAN_CAP_ALWAYS);

    for (int reason = CULKAN_NO_REASON; reason <= CULKAN_UNKNOWN_DRIVER; reason++)
        CHECK(strcmp(culkan_explain((culkan_reason_t)reason), "Unknown reason.") != 0);
    CHECK(strcmp(culkan_explain((culkan_reason_t)99), "Unknown reason.") == 0);
    return 0;
}
