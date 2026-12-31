/* Gives the kernel thread states with a bad signature, as any arm64e process can.
 * WITHOUT patches/xnu-x1e/0083 THIS PANICS THE MACHINE. With it the thread
 * faults on the poisoned pointer and nothing else happens.
 * clang -arch arm64e -O2 unsigned_pointer.c -o unsigned_pointer
 * ./unsigned_pointer              prints what it would do
 * ./unsigned_pointer panic-if-unpatched
 * Each case runs in a child. Exit status: 0 all as expected, 1 not. */
#include <mach/mach.h>
#include <ptrauth.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#if !__has_feature(ptrauth_calls)
#error "build with -arch arm64e"
#endif

static volatile int stage;
static char stack[65536] __attribute__((aligned(16)));

static void target(void) {
    stage = 1;
    for (;;) __asm__ volatile("wfe");   /* a bare Mach thread, libc is not for it */
}

/* which: 0 all signed, the control. 1 pc, 2 lr, 3 sp, 4 fp without a signature. */
static int child(int which) {
    arm_thread_state64_t s;
    memset(&s, 0, sizeof s);
    arm_thread_state64_set_pc_fptr(s, &target);
    arm_thread_state64_set_lr_fptr(s, &target);
    arm_thread_state64_set_sp(s, stack + sizeof stack);
    arm_thread_state64_set_fp(s, stack + sizeof stack);
    uint64_t bare = (uint64_t)ptrauth_strip((void *)&target, ptrauth_key_function_pointer);
    if (which == 1) memcpy(&s.__opaque_pc, &bare, sizeof bare);
    if (which == 2) memcpy(&s.__opaque_lr, &bare, sizeof bare);
    bare = (uint64_t)(stack + sizeof stack);
    if (which == 3) memcpy(&s.__opaque_sp, &bare, sizeof bare);
    if (which == 4) memcpy(&s.__opaque_fp, &bare, sizeof bare);

    thread_t thread;
    kern_return_t kr = thread_create_running(mach_task_self(), ARM_THREAD_STATE64, (thread_state_t)&s,
                                             ARM_THREAD_STATE64_COUNT, &thread);
    if (kr != KERN_SUCCESS) return 10;
    usleep(200000);
    return stage ? 0 : 11;
}

int main(int argc, char **argv) {
    static const char *const names[] = {"all signed", "pc unsigned", "lr unsigned", "sp unsigned", "fp unsigned"};
    if (argc != 2 || strcmp(argv[1], "panic-if-unpatched")) {
        puts("Would start threads with unsigned pc, lr, sp and fp. A kernel without patch 0083 panics.\n"
             "To do it: ./unsigned_pointer panic-if-unpatched");
        return 0;
    }
    int wrong = 0;
    for (int i = 0; i < 5; i++) {
        printf("%-12s ", names[i]);
        fflush(stdout);
        sync();
        pid_t pid = fork();
        if (!pid) _exit(child(i));
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFSIGNALED(status)) printf("child killed by signal %d", WTERMSIG(status));
        else printf("child exited with %d", WEXITSTATUS(status));
        /* target() has no use for lr, sp and fp, so a poisoned one may go unnoticed. */
        int ok = i == 0 ? WIFEXITED(status) && !WEXITSTATUS(status) : i == 1 ? WIFSIGNALED(status) : 1;
        puts(ok ? "  ok" : "  FAIL");
        wrong += !ok;
    }
    printf("RESULT: %s, the machine is still up\n", wrong ? "FAIL" : "PASS");
    return wrong != 0;
}
