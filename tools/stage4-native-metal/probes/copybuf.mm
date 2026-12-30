// SPDX-License-Identifier: MIT
// Check input visibility for both CP copy paths, including the 64-byte
// threshold, unaligned starts, consecutive copies and multi-chunk copies.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> writer;

static bool test(unsigned count, bool gpu, bool chained, unsigned offset) {
    auto alloc = [&] { return [dev newBufferWithLength:(count + 32) * 4 options:MTLResourceStorageModeShared]; };
    auto a = alloc(), b = alloc(), c = chained ? alloc() : b;
    if (!a || !b || !c)
        return false;
    unsigned *src = (unsigned *)a.contents, *dst = (unsigned *)c.contents;
    for (unsigned phase = 0; phase < 3; phase++) {
        unsigned salt = phase * 77 + 0x123400u;
        memset(a.contents, 0xaa, a.length);
        memset(b.contents, 0xbb, b.length);
        memset(c.contents, 0xcc, c.length);
        auto cb = [queue commandBuffer];
        if (gpu) {
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:writer];
            [e setBuffer:a offset:0 atIndex:0];
            [e setBytes:&salt length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(count + 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding];
        } else {
            for (unsigned i = 0; i < count + 32; i++)
                src[i] = salt + 3 * i;
        }
        auto e = [cb blitCommandEncoder];
        [e copyFromBuffer:a sourceOffset:offset * 4 toBuffer:b destinationOffset:offset * 8 size:count * 4];
        if (chained)
            [e copyFromBuffer:b sourceOffset:offset * 8 toBuffer:c destinationOffset:offset * 12 size:count * 4];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"error %@", cb.error);
            return false;
        }
        unsigned start = offset * (chained ? 3 : 2);
        for (unsigned i = 0; i < count + 32; i++) {
            unsigned want = (i >= start && i < start + count) ? salt + 3 * (i - start + offset) : 0xcccccccc;
            if (dst[i] != want || src[i] != salt + 3 * i) {
                printf("phase=%u at %u got %08x want %08x src %08x ", phase, i, dst[i], want, src[i]);
                return false;
            }
        }
    }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
kernel void writeBuf(device uint *dst [[buffer(0)]],constant uint &salt [[buffer(1)]],uint i [[thread_position_in_grid]]) {dst[i]=salt+3*i;}
)" options:nil error:&error];
        writer = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"writeBuf"] error:&error];
        if (!writer) {
            NSLog(@"%@", error);
            return 2;
        }
        unsigned passed = 0, failed = 0;
        for (unsigned n : {1, 15, 16, 17, 160, 1024, 65537})
            for (unsigned off : {0, 1, 4})
                for (unsigned mode = 0; mode < 4; mode++)
                    @autoreleasepool {
                        bool ok = test(n, mode & 1, mode & 2, off);
                        printf("n=%u offset=%u gpu=%u chain=%u %s\n", n, off, mode & 1, mode >> 1,
                               ok ? "ok" : "FAIL");
                        passed += ok;
                        failed += !ok;
                    }
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
