// SPDX-License-Identifier: MIT
// Samples the main thread of a program every 0.2 ms, to see where the driver spends CPU time. sample(1) is too slow for that
// and does not name the functions of a stripped candidate. Insert it after the loader:
//   PROF_OUT=/tmp/x.prof DYLD_INSERT_LIBRARIES=./loader.dylib:./cpuprof.dylib ./perfsuite draws
// Read the result with cpuprof.py. Build: clang -arch arm64 -arch arm64e -dynamiclib -O2 cpuprof.c -o cpuprof.dylib
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

enum { MAX = 60000, DEPTH = 40 };
static uint64_t (*stacks)[DEPTH];
static int count;
static thread_t target;
static uint64_t top, bottom;

static uint64_t strip(uint64_t p) { return p & 0x7fffffffffull; }

static void done(void) {
    FILE *f = fopen(getenv("PROF_OUT"), "w");
    if (!f) return;
    for (uint32_t i = 0; i < _dyld_image_count(); i++)
        fprintf(f, "I %p %s\n", (const void *)_dyld_get_image_header(i), _dyld_get_image_name(i));
    for (int i = 0; i < count; i++) {
        fputc('S', f);
        for (int d = 0; d < DEPTH && stacks[i][d]; d++) fprintf(f, " %llx", stacks[i][d]);
        fputc('\n', f);
        // Names of the system's functions, which only this process can look up.
        Dl_info d;
        if (dladdr((const void *)stacks[i][0], &d) && d.dli_sname) fprintf(f, "N %llx %s\n", stacks[i][0], d.dli_sname);
    }
    fclose(f);
}

static void *sampler(void *unused) {
    usleep((useconds_t)(atof(getenv("PROF_SKIP") ?: "1.5") * 1e6));
    const double end = atof(getenv("PROF_SECONDS") ?: "3") * 5000;
    for (int i = 0; i < end && count < MAX; i++, usleep(150)) {
        if (thread_suspend(target)) continue;
        arm_thread_state64_t s;
        mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
        if (!thread_get_state(target, ARM_THREAD_STATE64, (thread_state_t)&s, &n)) {
            uint64_t *out = stacks[count], fp = strip((uint64_t)arm_thread_state64_get_fp(s));
            int d = 0;
            out[d++] = strip((uint64_t)arm_thread_state64_get_pc(s));
            out[d++] = strip((uint64_t)arm_thread_state64_get_lr(s));
            while (d < DEPTH && fp >= bottom && fp + 16 <= top && !(fp & 7)) {
                const uint64_t *frame = (const uint64_t *)fp;
                out[d++] = strip(frame[1]);
                if (strip(frame[0]) <= fp) break;
                fp = strip(frame[0]);
            }
            count++;
        }
        thread_resume(target);
    }
    done();
    return NULL;
}

__attribute__((constructor)) static void begin(void) {
    if (!getenv("PROF_OUT")) return;
    stacks = calloc(MAX, sizeof *stacks);
    target = mach_thread_self();
    top = (uint64_t)pthread_get_stackaddr_np(pthread_self());
    bottom = top - pthread_get_stacksize_np(pthread_self());
    pthread_t t;
    pthread_create(&t, NULL, sampler, NULL);
}
