/* Checks __work_interval_ctl() operations 6 to 8 (start, update and finish an
 * instance), which macOS 27 AppKit and SkyLight call. No privileges needed.
 * clang -O2 work_interval.c -o work_interval && ./work_interval
 * Expectations are what a Mac with macOS 27.2 answers.
 * Exit status: 0 all as expected, 1 something differs, 2 not supported. */
#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int __work_interval_ctl(uint32_t operation, uint64_t id, void *arg, size_t len);

struct create { uint64_t id; mach_port_name_t port; uint32_t flags; };
struct instance {
    uint64_t interval, id, start, finish, deadline, complexity;
    uint32_t flags, reserved;
    uint64_t telemetry[5];
};
_Static_assert(sizeof(struct instance) == 0x60, "libsystem_kernel passes 0x60 bytes");

enum { JOIN = 5, CREATE = 4, START = 6, UPDATE = 7, FINISH = 8 };
#define JOINABLE 1u
#define GROUP 2u
#define UNRESTRICTED 4u

static int checks, wrong;
static int ctl(uint32_t op, uint64_t id, void *arg, size_t len) {
    errno = 0;
    return __work_interval_ctl(op, id, arg, len) ? errno : 0;
}
static void check(const char *what, long long got, long long want) {
    checks++;
    if (got != want) wrong++;
    printf("%s %-34s %lld (expected %lld)\n", got == want ? "ok  " : "FAIL", what, got, want);
}

static struct create shared;
static void *other_thread(void *unused) {
    (void)unused;
    struct instance n = {.interval = shared.id, .start = mach_absolute_time(), .flags = shared.flags};
    check("start from a thread not joined", ctl(START, shared.id, &n, sizeof n), EINVAL);
    return NULL;
}

int main(int argc, char **argv) {
    /* AppKit's class of interval is for apps only. This one needs no privileges either. */
    shared.flags = JOINABLE | GROUP | UNRESTRICTED;
    if (argc > 1) shared.flags = (uint32_t)strtoul(argv[1], NULL, 0);
    int e = ctl(CREATE, 0, &shared, sizeof shared);
    check("create", e, 0);
    if (e) return 1;

    struct instance n = {.interval = shared.id, .start = mach_absolute_time(), .flags = shared.flags, .complexity = 7};
    n.deadline = n.start + 200000;
    check("start before joining", ctl(START, shared.id, &n, sizeof n), EINVAL);
    check("join", ctl(JOIN, shared.port, NULL, 0), 0);
    e = ctl(START, shared.id, &n, sizeof n);
    check("start", e, 0);
    if (e == ENOTSUP) {
        printf("RESULT: NOT SUPPORTED, start returns ENOTSUP (%d)\n", e);
        return 2;
    }
    printf("     instance ID %llu (0: no performance controller follows it)\n", n.id);
    check("other fields untouched", n.interval == shared.id && n.deadline > n.start && !n.finish &&
          n.flags == shared.flags && n.complexity == 7 && !n.telemetry[0] && !n.telemetry[4], 1);
    n.deadline += 1000;
    check("update", ctl(UPDATE, shared.id, &n, sizeof n), 0);
    n.finish = mach_absolute_time();
    check("finish", ctl(FINISH, shared.id, &n, sizeof n), 0);
    n.id = ~0ull;
    check("start again", ctl(START, shared.id, &n, sizeof n), 0);
    check("start sets the ID", n.id != ~0ull, 1);

    int failed = 0;
    for (int i = 0; i < 1000; i++) {
        n.start = mach_absolute_time(); n.finish = 0;
        failed += ctl(START, shared.id, &n, sizeof n) != 0;
        n.finish = mach_absolute_time();
        failed += ctl(FINISH, shared.id, &n, sizeof n) != 0;
    }
    check("1000 rounds, failed", failed, 0);

    struct instance none = n;
    none.id = 0;
    check("update without an instance", ctl(UPDATE, shared.id, &none, sizeof none), 0);
    check("finish without an instance", ctl(FINISH, shared.id, &none, sizeof none), 0);
    check("another interval", ctl(START, shared.id + 1000000, &n, sizeof n), EINVAL);
    check("interval 0", ctl(START, 0, &n, sizeof n), EINVAL);
    check("short buffer", ctl(START, shared.id, &n, sizeof n - 8), EINVAL);
    check("no buffer", ctl(START, shared.id, NULL, sizeof n), EINVAL);
    check("bad address", ctl(START, shared.id, (void *)0x1000, sizeof n), EFAULT);
    pthread_t thread;
    if (!pthread_create(&thread, NULL, other_thread, NULL)) pthread_join(thread, NULL);
    check("unknown operation 12", ctl(12, shared.id, &n, sizeof n), ENOTSUP);
    check("leave", ctl(JOIN, 0, NULL, 0), 0);
    check("start after leaving", ctl(START, shared.id, &n, sizeof n), EINVAL);
    mach_port_deallocate(mach_task_self(), shared.port);
    printf("RESULT: %s, %d checks, %d wrong\n", wrong ? "FAIL" : "PASS", checks, wrong);
    return wrong != 0;
}
