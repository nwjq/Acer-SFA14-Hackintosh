// SPDX-License-Identifier: MIT
// Cold compile time of a batch of shaders through the asynchronous entry points (sqlsec NativeMetal 184), while
// the main thread submits a small dispatch every 8.33 ms. Argument: number of shaders. For a cold run with the
// compiler's module cache: nm.py run --keep-cache --env NATIVE_METAL_CACHE_DIR=/tmp/nm-storm compile_storm 96
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }
static double cpu() {
    rusage r;
    getrusage(RUSAGE_SELF, &r);
    return (r.ru_utime.tv_sec + r.ru_stime.tv_sec) * 1e3 + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) * 1e-3;
}

static NSString *source(int n, unsigned salt) {
    NSMutableString *s = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"];
    [s appendFormat:@"kernel void k(device float4 *out [[buffer(0)]], texture2d<float> t [[texture(0)]], "
                     "uint i [[thread_position_in_grid]]) {\n constexpr sampler s(filter::linear);\n"
                     " float4 a = float4(i, %d, %u, 1), b = a.wzyx;\n", n, salt];
    for (int j = 0; j < 40 + n % 40; j++) {
        [s appendFormat:@" a = fma(a, b, float4(%d.25)); b = sin(b.yzwx + a) * sqrt(abs(a) + %d.0);\n", j, n + j];
        if (j % 7 == 0)
            [s appendFormat:@" a += t.sample(s, b.xy, level(%d));\n", j % 3];
        if (j % 11 == 0)
            [s appendString:@" for (uint q = 0; q < (i & 7); q++) a = select(a, b, a > b) + float(q);\n"];
    }
    [s appendString:@" out[i] = a + b;\n}\n"];
    return s;
}

struct Frames {
    std::vector<double> latency, late;
    void report(const char *name) {
        std::sort(latency.begin(), latency.end());
        std::sort(late.begin(), late.end());
        auto at = [](std::vector<double> &v, double q) { return v.empty() ? 0.0 : v[size_t(q * (v.size() - 1))]; };
        size_t missed = 0;
        for (double v : late)
            missed += v > 8.33;
        printf("  %-10s frames %4zu: submit to completion p50 %.2f p99 %.2f max %.1f ms, wake-up late p99 %.2f max "
               "%.1f ms, %zu over a frame\n",
               name, latency.size(), at(latency, .5), at(latency, .99), at(latency, 1), at(late, .99), at(late, 1),
               missed);
    }
};

int main(int argc, char **argv) {
    @autoreleasepool {
        const int count = argc > 1 ? atoi(argv[1]) : 96;
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const unsigned salt = arc4random() % 100000;
        NSError *error = nil;
        id<MTLLibrary> small = [dev newLibraryWithSource:
            @"kernel void f(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i; }"
                                                options:nil error:&error];
        id<MTLComputePipelineState> frame =
            [dev newComputePipelineStateWithFunction:[small newFunctionWithName:@"f"] error:&error];
        id<MTLBuffer> buffer = [dev newBufferWithLength:4 << 16 options:MTLResourceStorageModePrivate];

        auto pace = [&](std::atomic<int> &left, int frames) {
            Frames f;
            double due = now();
            for (int i = 0; frames ? i < frames : left.load() > 0; i++) {
                @autoreleasepool {
                    due += 8.333;
                    const double wait = due - now();
                    if (wait > 0)
                        usleep(useconds_t(wait * 1000));
                    f.late.push_back(std::max(0.0, now() - due));
                    const double t = now();
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:frame];
                    [e setBuffer:buffer offset:0 atIndex:0];
                    [e dispatchThreads:MTLSizeMake(1 << 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    f.latency.push_back(now() - t);
                    if (now() > due + 8.333)
                        due = now();
                }
            }
            return f;
        };
        std::atomic<int> idle{0};
        pace(idle, 240).report("idle");

        NSMutableArray *libraries = [NSMutableArray array], *pipelines = [NSMutableArray array];
        for (int i = 0; i < count; i++)
            [libraries addObject:[NSNull null]], [pipelines addObject:[NSNull null]];
        std::atomic<int> left{count}, failed{0};
        std::atomic<int> *l = &left, *bad = &failed;
        double start = now(), used = cpu();
        for (int i = 0; i < count; i++)
            [dev newLibraryWithSource:source(i, salt) options:nil completionHandler:^(id<MTLLibrary> lib, NSError *) {
                if (lib)
                    @synchronized(libraries) { libraries[i] = lib; }
                else
                    ++*bad;
                --*l;
            }];
        Frames a = pace(left, 0);
        const double libraryMs = now() - start, libraryCpu = cpu() - used;
        a.report("libraries");
        left = count;
        start = now(), used = cpu();
        for (int i = 0; i < count; i++) {
            id<MTLFunction> fn = [libraries[i] newFunctionWithName:@"k"];
            [dev newComputePipelineStateWithFunction:fn
                                   completionHandler:^(id<MTLComputePipelineState> p, NSError *) {
                                       if (!p)
                                           ++*bad;
                                       --*l;
                                   }];
        }
        Frames b = pace(left, 0);
        const double pipelineMs = now() - start, pipelineCpu = cpu() - used;
        b.report("pipelines");
        printf("shaders %d failed %d: libraries %.0f ms (cpu %.0f), pipelines %.0f ms (cpu %.0f), total %.0f ms\n",
               count, failed.load(), libraryMs, libraryCpu, pipelineMs, pipelineCpu, libraryMs + pipelineMs);
        return failed ? 1 : 0;
    }
}
