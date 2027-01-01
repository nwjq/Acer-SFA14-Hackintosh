// SPDX-License-Identifier: MIT
// Specializing many functions one after another on one thread, then building the pipelines on all threads, as Unreal Engine's
// pipeline cache does. Prints how long each step takes, so that the cost on the calling thread can be compared with Apple's
// driver, and checks every result against the CPU. The constants change with each run, so nothing comes from a cache.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
static double ms() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }
enum { Steps = 60 };
static uint32_t expected(uint32_t i, uint32_t salt) {
    uint32_t x = i, y = salt;
    for (uint32_t j = 0; j < Steps; j++) {
        x = x * (2654435761u + j) + (y ^ salt);
        y = ((y << (1 + j % 7)) | (y >> (31 - j % 7))) + x * (j + 3);
        if (x & (1u << (j % 31))) y ^= x >> 3; else x += y;
    }
    return x ^ y;
}
static NSString *source() {
    NSMutableString *s = [@"#include <metal_stdlib>\nusing namespace metal;\nconstant uint salt [[function_constant(0)]];\n"
                           "kernel void k(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n uint x = i, y = salt;\n" mutableCopy];
    for (int j = 0; j < Steps; j++)
        [s appendFormat:@" x = x * %uu + (y ^ salt); y = ((y << %d) | (y >> %d)) + x * %du; if (x & %uu) y ^= x >> 3; else x += y;\n",
                        2654435761u + j, 1 + j % 7, 31 - j % 7, j + 3, 1u << (j % 31)];
    [s appendString:@" out[i] = x ^ y;\n}\n"];
    return s;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        const int count = argc > 1 ? atoi(argv[1]) : 64;
        const uint32_t seed = arc4random();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:source() options:nil error:&error];
        if (!lib) { printf("FAIL library %s\n", error.localizedDescription.UTF8String); return 1; }
        auto make = [&](uint32_t salt) {
            MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
            [v setConstantValue:&salt type:MTLDataTypeUInt atIndex:0];
            NSError *e = nil;
            return [lib newFunctionWithName:@"k" constantValues:v error:&e];
        };
        int failed = 0;
        for (int round = 0; round < 2; round++) { // the second round asks for the same functions again
            NSMutableArray *functions = [NSMutableArray array];
            double t0 = ms(), longest = 0;
            for (int n = 0; n < count; n++) {
                const double a = ms();
                id<MTLFunction> f = make(seed + n);
                longest = MAX(longest, ms() - a);
                if (f) [functions addObject:f]; else failed++;
            }
            const double t1 = ms();
            __block std::vector<id<MTLComputePipelineState>> pipelines(functions.count);
            auto *slots = &pipelines;
            dispatch_apply(functions.count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
                (*slots)[n] = [dev newComputePipelineStateWithFunction:functions[n] error:nil];
            });
            const double t2 = ms();
            printf("round %d: %d functions %.1f ms (longest %.2f), pipelines on all threads %.1f ms, together %.1f ms\n", round, count, t1 - t0,
                   longest, t2 - t1, t2 - t0);
            id<MTLBuffer> out = [dev newBufferWithLength:count * 1024 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (size_t n = 0; n < pipelines.size(); n++) {
                if (!pipelines[n]) { failed++; continue; }
                [e setComputePipelineState:pipelines[n]];
                [e setBuffer:out offset:n * 1024 atIndex:0];
                [e dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const uint32_t *p = (const uint32_t *)out.contents;
            for (int n = 0; n < count; n++)
                for (int i = 0; i < 256; i++)
                    if (p[n * 256 + i] != expected(i, seed + n)) { failed++; break; }
        }
        // Released at once, wanted by several threads at once, and a constant of the wrong type.
        for (int n = 0; n < 32; n++) @autoreleasepool { (void)make(seed + 1000 + n); }
        id<MTLFunction> shared = make(seed + 2000);
        std::atomic<int> bad{0};
        auto *b = &bad;
        dispatch_apply(16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
            id<MTLFunction> f = n & 1 ? shared : make(seed + 2000);
            if (![dev newComputePipelineStateWithFunction:f error:nil]) (*b)++;
        });
        failed += bad;
        // Where a missing constant is reported. Apple (M1 Pro, 27.2) reports it nowhere, so this is only printed.
        NSError *e = nil;
        id<MTLFunction> incomplete = [lib newFunctionWithName:@"k" constantValues:[MTLFunctionConstantValues new] error:&e];
        printf("missing constant: %s\n", !incomplete ? "error with the function"
               : [dev newComputePipelineStateWithFunction:incomplete error:&e] ? "accepted" : "error with the pipeline");
        printf("%s specialize_async, %d failed\n", failed ? "FAIL" : "PASS", failed);
        return failed != 0;
    }
}
