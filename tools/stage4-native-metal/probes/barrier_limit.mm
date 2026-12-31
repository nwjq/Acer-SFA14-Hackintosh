// SPDX-License-Identifier: MIT
// A compute shader with a barrier and deeply nested divergent branches keeps few waves resident. Compiling it
// for a fixed threadgroup size beyond that made Mesa exit(1) and take the application with it. Each case runs
// in its own process, so that an exit is a failed case. Results are computed on the CPU for comparison.
// The private array makes the driver compile again for the size given at dispatch, so a dispatch beyond the
// limit reaches the fatal check there. It must fail its command buffer instead.
// Run: nm.py run barrier_limit
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
extern char **environ;

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

static NSString *source(int depth) {
    NSMutableString *s = [NSMutableString stringWithString:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void k(device uint *out [[buffer(0)]], device atomic_uint *count [[buffer(1)]],\n"
         "              uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {\n"
         " threadgroup uint g[1024];\n uint x = t;\n"];
    [s appendString:@" uint a[512];\n for (uint k = 0; k < 512; k++) a[k] = k * t;\n"
                     " x += a[(t * 7u) % 512u];\n a[x % 512u] = t;\n x += a[(x * 3u) % 512u];\n"];
    for (int d = 0; d < depth; d++)
        [s appendFormat:@" if (t %% %du != %du) { x += %du; atomic_fetch_add_explicit(count + %d, 1u, memory_order_relaxed);\n",
                        d + 2, d % 2, d + 1, d];
    for (int d = 0; d < depth; d++)
        [s appendString:@" }"];
    [s appendString:@"\n g[t] = x;\n threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                     " uint sum = 0;\n for (uint k = 0; k < n; k++) sum += g[k] * (k + 1u);\n out[t] = sum;\n}\n"];
    return s;
}

static uint32_t expected(int depth, uint32_t n) {
    uint32_t sum = 0;
    for (uint32_t t = 0; t < n; t++) {
        uint32_t x = t;
        uint32_t a[512];
        for (uint32_t k = 0; k < 512; k++)
            a[k] = k * t;
        x += a[(t * 7u) % 512u];
        a[x % 512u] = t;
        x += a[(x * 3u) % 512u];
        for (int d = 0; d < depth && t % (d + 2u) != d % 2u; d++)
            x += d + 1;
        sum += x * (t + 1u);
    }
    return sum;
}

static id<MTLComputePipelineState> pipeline(int depth, NSError **error) {
    id<MTLLibrary> lib = [dev newLibraryWithSource:source(depth) options:nil error:error];
    return lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:error] : nil;
}

// Dispatches one threadgroup. Returns whether the result is right, or the command buffer error.
static std::string dispatch(id<MTLComputePipelineState> p, int depth, uint32_t n) {
    id<MTLBuffer> out = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> count = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:out offset:0 atIndex:0];
    [e setBuffer:count offset:0 atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error)
        return std::string("error: ") + cb.error.localizedDescription.UTF8String;
    const uint32_t want = expected(depth, n);
    for (uint32_t t = 0; t < n; t++)
        if (((uint32_t *)out.contents)[t] != want)
            return "thread " + std::to_string(t) + " wrote " + std::to_string(((uint32_t *)out.contents)[t]) +
                   ", want " + std::to_string(want);
    return "right";
}

static int failures;
static void check(const char *what, bool ok, const std::string &detail) {
    failures += !ok;
    printf("  %s %s: %s\n", ok ? "ok  " : "FAIL", what, detail.c_str());
    fflush(stdout);
}

// The pipeline must work up to the size it advertises and reject larger groups.
static void dispatchCase(int depth) {
    NSError *error = nil;
    id<MTLComputePipelineState> p = pipeline(depth, &error);
    if (!p) {
        check("pipeline", false, error.localizedDescription.UTF8String);
        return;
    }
    const uint32_t max = (uint32_t)p.maxTotalThreadsPerThreadgroup;
    check("limit", max >= 64 && max <= 1024, std::to_string(max) + " threads");
    std::string result = dispatch(p, depth, max);
    check("at the limit", result == "right", result);
    // The M1 keeps 1024 threads resident, so it has nothing to refuse.
    if (max < 1024) {
        result = dispatch(p, depth, 1024);
        check("above the limit", result.rfind("error: ", 0) == 0, result);
    }
    result = dispatch(p, depth, 64);
    check("afterwards", result == "right", result);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc > 2 && !strcmp(argv[1], "child")) {
            dev = MTLCreateSystemDefaultDevice();
            queue = [dev newCommandQueue];
            dispatchCase(atoi(argv[2]));
            return failures != 0;
        }
        int failed = 0;
        for (const char *depth : {"56", "70"}) {
            printf("depth %s\n", depth);
            fflush(stdout);
            const char *args[] = {argv[0], "child", depth, nullptr};
            pid_t pid = 0;
            int status = -1;
            if (posix_spawn(&pid, argv[0], nullptr, nullptr, (char *const *)args, environ) != 0 ||
                waitpid(pid, &status, 0) != pid || status != 0) {
                failed++;
                printf("  FAIL process %s %d\n", WIFEXITED(status) ? "exit status" : "signal",
                       WIFEXITED(status) ? WEXITSTATUS(status) : WTERMSIG(status));
            }
        }
        printf("%s: barrier_limit, %d of 2 cases failed\n", failed ? "FAIL" : "PASS", failed);
        return failed != 0;
    }
}
