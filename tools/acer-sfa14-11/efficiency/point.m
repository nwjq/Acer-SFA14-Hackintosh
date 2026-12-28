// SPDX-License-Identifier: MIT
// One frequency, one workload. Keep controller activity off the measured machine.
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <err.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#define X "debug.x1e_"
#define GOV X "cpufreq_gov"
#define LOCK X "gpu_opp_lock"
static const int cpu[] = {710400,  806400,  998400,  1190400, 1440000, 1670400, 1920000,
                          2188800, 2515200, 2707200, 2976000, 3206400, 3417600};
static const int gpu[] = {0, 300, 390, 550, 687, 744, 800, 925, 1000, 1100, 1175, 1250};
static volatile sig_atomic_t interrupted;
static void interrupt(int sig) { interrupted = sig; }
static atomic_bool done, failed;
static atomic_ulong batches;
static double now(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }

static void readKey(const char *k, void *p, size_t n)
{
    size_t len = n;
    if (sysctlbyname(k, p, &len, NULL, 0) || !len || len != n)
        err(1, "%s", k);
}
static int get(const char *k)
{
    int v = 0;
    readKey(k, &v, sizeof v);
    return v;
}
static void set(const char *k, int v)
{
    if (sysctlbyname(k, NULL, 0, &v, sizeof v))
        err(1, "%s", k);
    if (get(k) != v)
        errx(1, "write mismatch %s", k);
}
static bool manual, locked, expanded;
// Always try all restorations, including after a partially successful setup.
static bool restoreKey(const char *key, int value)
{
    int rb = -1;
    size_t n = sizeof(rb);
    if (sysctlbyname(key, NULL, 0, &value, sizeof(value)) ||
        sysctlbyname(key, &rb, &n, NULL, 0) || rb != value) {
        warnx("check restoration of %s=%d", key, value);
        return false;
    }
    return true;
}

static void restore(void)
{
    done = true;
    if (expanded && restoreKey(X "core_span", 1))
        expanded = false;
    if (manual && restoreKey(GOV, 3))
        manual = false;
    if (locked && restoreKey(LOCK, 0))
        locked = false;
}

// Eight independent 4-lane FP32 recurrences. All results feed the next batch.
enum { iterations = 32768, width = 131072, steps = 1024 };
static void *neon(void *arg)
{
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    float32x4_t scale = {.9998f, .9997f, .9996f, .9995f};
    float32x4_t v[8];
    for (int j = 0; j < 8; j++)
        v[j] = vdupq_n_f32(j + 1);
    while (!done) {
        for (int i = 0; i < iterations; i++) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++)
                v[j] = vfmaq_f32(vdupq_n_f32(0.001f * (j + 1)), v[j], scale);
        }
        float sum = 0;
        for (int j = 0; j < 8; j++) {
            sum += vaddvq_f32(v[j]);
            v[j] = vmulq_n_f32(v[j], .25f);
        }
        // At equilibrium each lane tends to its addend divided by (1 - scale).
        if (!(sum > 450 && sum < 470)) {
            failed = true;
            break;
        }
        batches++;
    }
    return arg;
}

static id<MTLComputePipelineState> pipeline;
static id<MTLCommandQueue> queue;
static id<MTLBuffer> buffers[3];
static void setup(void)
{
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    NSError *e = nil;
    NSString *src =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"kernel void work(device float4 *out [[buffer(0)]], constant uint &n [[buffer(1)]],"
        @"                 uint i [[thread_position_in_grid]]) {"
        @"  float4 v=float4(float(i&255)/256.f);"
        @"  for(uint j=0;j<n;j++)"
        @"    v=fma(v,float4(.9998f,.9997f,.9996f,.9995f),float4(.001f,.002f,.003f,.004f));"
        @"  out[i]=v;"
        @"}";
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e];
    if (lib)
        pipeline = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"work"] error:&e];
    queue = [d newCommandQueue];
    if (!pipeline || !queue)
        errx(1, "Metal: %s", e.localizedDescription.UTF8String);
    for (int i = 0; i < 3; i++) {
        buffers[i] = [d newBufferWithLength:16 * width options:MTLResourceStorageModeShared];
        if (!buffers[i])
            errx(1, "Metal allocation");
    }
}
static void *metal(void *arg)
{
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    id<MTLCommandBuffer> cmds[3] = {nil};
    uint32_t n = steps;
    float32x4_t s = {.9998f, .9997f, .9996f, .9995f}, b = {.001f, .002f, .003f, .004f},
                ref = vdupq_n_f32(5.f / 256);
    for (int j = 0; j < steps; j++)
        ref = vfmaq_f32(b, ref, s);
    for (int i = 0;; i = (i + 1) % 3)
        @autoreleasepool {
            if (cmds[i]) {
                [cmds[i] waitUntilCompleted];
                float32x4_t got = ((float32x4_t *)buffers[i].contents)[5];
                if (cmds[i].status != MTLCommandBufferStatusCompleted ||
                    !(vmaxvq_f32(vabdq_f32(got, ref)) < .001f)) {
                    failed = true;
                    break;
                }
                batches++;
            }
            if (done)
                break;
            ((float32x4_t *)buffers[i].contents)[5] = vdupq_n_f32(0);
            id<MTLCommandBuffer> m = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [m computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:buffers[i] offset:0 atIndex:0];
            [enc setBytes:&n length:sizeof n atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(width / 128, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [m commit];
            cmds[i] = m;
        }
    for (int i = 0; i < 3; i++)
        [cmds[i] waitUntilCompleted];
    return arg;
}

typedef struct {
    uint32_t head;
    uint16_t q[128][20];
} Ring;
static int mhz(void)
{
    char buf[1024];
    size_t len = sizeof(buf);
    if (sysctlbyname(X "gpu_slumber_stats", buf, &len, NULL, 0) || !len)
        err(1, "gpu_slumber_stats");
    buf[len - 1] = 0;
    char *p = strstr(buf, "cur_mhz=");
    return p ? atoi(p + 8) : -1;
}
static int measure(int workers, int level, int seconds)
{
    bool graphics = workers < 0;
    int count = graphics ? 1 : workers;
    if (get(GOV) != 3 || get(LOCK) || get(X "gpu_oc_max_opp"))
        errx(1, "expected automatic DVFS and stock GPU limit");
    Ring r;
    readKey(X "power_ring", &r, sizeof r);
    if (graphics)
        setup();
    if (interrupted)
        return 1;
    int thermalLimit = get(X "thermal_limit_c");
    int limit = 1000 * MIN(90, thermalLimit - 3);
    if (graphics) {
        locked = true;
        set(LOCK, level);
    }
    // Switching to manual before enabling all cores freezes the idle 4-core mask.
    if (workers > 1 && get(X "core_span") == 1) {
        expanded = true;
        set(X "core_span", 0);
        usleep(300000);
    }
    if (workers > 0) {
        manual = true;
        set(GOV, 0);
        set(X "cpufreq_khz", cpu[level]);
    }
    pthread_t threads[12];
    for (int i = 0; i < count; i++)
        if (pthread_create(&threads[i], NULL, graphics ? metal : neon, NULL))
            errx(1, "pthread_create");
    double start = now(), prev = start, previousCPU = 0;
    unsigned long base = 0;
    uint32_t head = 0;
    int peak = 0, minFreq = INT_MAX, maxFreq = 0, rc = 0;
    for (int row = 0; row < seconds;) {
        usleep(20000);
        int t = get(X "tsens_max_mc");
        peak = MAX(peak, t);
        if (interrupted || failed || t <= 0 || now() - prev > 3.5) {
            rc = 1;
            break;
        }
        if (t >= limit) {
            rc = 2;
            break;
        }
        // Discard warmup and the partial firmware power interval at its end.
        if (now() - start < .75)
            continue;
        readKey(X "power_ring", &r, sizeof r);
        if (!head) {
            head = r.head;
            continue;
        }
        if (prev != start) {
            int freq = graphics ? mhz() * 1000 : get(X "cpufreq_c0_khz");
            minFreq = MIN(minFreq, freq);
            maxFreq = MAX(maxFreq, freq);
            if (workers > 0 && (get(X "cpufreq_c1_khz") != freq || get(X "cpufreq_c2_khz") != freq)) {
                rc = 1;
                break;
            }
        }
        if (r.head == head)
            continue;
        if (r.head != head + 1) {
            rc = 1;
            break;
        }
        head = r.head;
        double stamp = now(), cpuTime = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) * 1e-9;
        unsigned long units = batches;
        if (prev != start) {
            // X1EPowerMeter.h: 10 mW per count. Preserve even zero GPU readings.
            uint16_t *q = r.q[(head - 1) % 128];
            if (!q[12] || q[12] == 65535 || q[4] == 65535 || q[5] == 65535 || q[6] == 65535 ||
                q[7] == 65535 || (count && units == base)) {
                rc = 1;
                break;
            }
            double ops = graphics ? width * 8. * steps : iterations * 64.;
            printf("%u,%d,%d,%d,%d,%d,%d,%.6f,%.8f,%.2f,%.2f,%.2f,%.1f,%.3f\n", head, workers, level,
                   graphics ? gpu[level] * 1000 : (count ? cpu[level] : 0), row++, minFreq, maxFreq,
                   stamp - prev, (units - base) * ops * 1e-9, (q[4] + q[5] + q[6]) * .01, q[7] * .01,
                   q[12] * .01, peak * .001, (cpuTime - previousCPU) / (stamp - prev));
            fflush(stdout);
        }
        peak = 0;
        minFreq = INT_MAX;
        maxFreq = 0;
        prev = stamp;
        previousCPU = cpuTime;
        base = units;
    }
    done = true;
    restore();
    for (int i = 0; i < count; i++)
        pthread_join(threads[i], NULL);
    if (manual || expanded || locked || interrupted || failed)
        rc = 1;
    if (rc)
        fprintf(stderr, "stopped rc=%d peak=%d signal=%d failed=%d\n", rc, peak, interrupted,
                (int)failed);
    return rc;
}

static int integer(const char *s)
{
    char *end;
    long v = strtol(s, &end, 10);
    if (!*s || *end || v < -1 || v > 120)
        errx(1, "invalid number: %s", s);
    return (int)v;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc != 4)
            errx(1, "usage: point workers(-1=Metal,0=idle,1..12=CPU) opp seconds");
        int w = integer(argv[1]), l = integer(argv[2]), s = integer(argv[3]);
        if (w < -1 || w > 12 || l < 0 || l > 12 || (w < 0 && (l < 1 || l > 11)) || s < 1 || s > 120)
            errx(1, "invalid parameters");
        signal(SIGINT, interrupt);
        signal(SIGTERM, interrupt);
        signal(SIGHUP, interrupt);
        signal(SIGPIPE, interrupt);
        atexit(restore);
        return measure(w, l, s);
    }
}
