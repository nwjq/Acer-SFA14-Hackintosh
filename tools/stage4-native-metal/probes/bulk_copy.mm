// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal bulk_copy.mm -o bulk_copy
// NM_GPU_TIMESTAMPS=1 ./bulk_copy checks every byte of small and large buffer copies and prints their bandwidth.
// NM_GPU_TIMESTAMPS=1 ./bulk_copy 4 also fails if the median 32 MiB copy is slower than 4 GB/s of GPU time.
// NM_V2_DISABLE_BULK_COPY=1 selects the old command processor copy on X1E for comparison.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> writer, bump;
static int failures, checks;
static constexpr size_t KiB = 1024, MiB = 1024 * KiB, guard = 256;

static void report(const char *name, bool pass) {
    printf("%s %s\n", pass ? "PASS" : "FAIL", name);
    ++checks;
    failures += !pass;
}
static bool done(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    NSLog(@"Command buffer failed %@", cb.error);
    return false;
}
static id<MTLBuffer> shared(size_t bytes) {
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}
static uint32_t word(size_t i, uint32_t salt) { return uint32_t(i) * 2654435761u + salt; }
static void fill(id<MTLBuffer> b, uint32_t salt) {
    auto p = (uint32_t *)b.contents;
    for (size_t i = 0; i < b.length / 4; i++)
        p[i] = word(i, salt);
}
static bool filled(const void *bytes, size_t n, uint8_t value) {
    auto p = (const uint8_t *)bytes;
    return std::all_of(p, p + n, [=](uint8_t v) { return v == value; });
}

// Returns the median GPU bandwidth in GB/s, 0 without GPU times, negative on failure.
static double copy(size_t size, size_t srcOff, size_t dstOff, unsigned runs) {
    auto src = shared(srcOff + size + guard), dst = shared(dstOff + size + guard);
    if (!src || !dst)
        return -1;
    std::vector<double> gpu, wall, encode;
    bool ok = true;
    for (unsigned run = 0; run < runs && ok; run++) {
        fill(src, run);
        memset(dst.contents, 0xa5, dst.length);
        auto cb = [queue commandBuffer];
        auto e = [cb blitCommandEncoder];
        const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [e copyFromBuffer:src sourceOffset:srcOff toBuffer:dst destinationOffset:dstOff size:size];
        [e endEncoding];
        const uint64_t t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        encode.push_back(double(t - start));
        if (runs == 1 && size == 256 * KiB)
            printf("Encode first 256 KiB %.1fus\n", encode.back() / 1000);
        ok = done(cb);
        wall.push_back(double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t));
        gpu.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
        auto s = (const uint32_t *)src.contents;
        for (size_t i = 0; i < src.length / 4; i++)
            ok &= s[i] == word(i, run);
        auto d = (const uint8_t *)dst.contents;
        ok &= !memcmp(d + dstOff, (const uint8_t *)src.contents + srcOff, size);
        ok &= filled(d, dstOff, 0xa5) && filled(d + dstOff + size, guard, 0xa5);
    }
    std::sort(encode.begin(), encode.end());
    std::sort(gpu.begin(), gpu.end());
    std::sort(wall.begin(), wall.end());
    const double g = gpu[gpu.size() / 2], w = wall[wall.size() / 2];
    const double rate = g > 0 ? size / g : 0;
    printf(
        "  %9zu bytes +%zu -> +%zu: gpu %.1fus %.2f GB/s, encode %.1fus, commit to completion %.1fus %.2f GB/s\n",
        size, srcOff, dstOff, g / 1e3, rate, encode[encode.size() / 2] / 1e3, w / 1e3, size / w);
    return ok ? rate : -1;
}

static void run(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pipe, id<MTLBuffer> b, uint32_t salt) {
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setBuffer:b offset:0 atIndex:0];
    [e setBytes:&salt length:4 atIndex:1];
    [e dispatchThreads:MTLSizeMake(b.length / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
}
// Shader write, large copy, small copy and fill into its result, large copy, shader read and write.
static void ordering() {
    constexpr size_t size = 4 * MiB, at = MiB, small = 64;
    auto a = shared(size), patch = shared(small), out = shared(size);
    memset(a.contents, 0, size);
    memset(out.contents, 0, size);
    memset(patch.contents, 0x3c, small);
    bool ok = true;
    for (uint32_t salt = 1; salt < 4 && ok; salt++) {
        id<MTLCommandBuffer> cb;
        @autoreleasepool { // the command buffer alone keeps the private buffer alive
            auto mid = [dev newBufferWithLength:size options:MTLResourceStorageModePrivate];
            cb = [queue commandBuffer];
            run(cb, writer, a, salt);
            auto e = [cb blitCommandEncoder];
            [e copyFromBuffer:a sourceOffset:0 toBuffer:mid destinationOffset:0 size:size];
            [e copyFromBuffer:patch sourceOffset:0 toBuffer:mid destinationOffset:at size:small];
            [e fillBuffer:mid range:NSMakeRange(at + small, small) value:0x5a];
            [e copyFromBuffer:mid sourceOffset:0 toBuffer:out destinationOffset:0 size:size];
            [e endEncoding];
            run(cb, bump, out, salt);
        }
        ok = done(cb);
        auto p = (const uint32_t *)out.contents;
        for (size_t i = 0; i < size / 4 && ok; i++) {
            uint32_t want = word(i, salt);
            if (i >= at / 4 && i < (at + 2 * small) / 4)
                want = i < (at + small) / 4 ? 0x3c3c3c3cu : 0x5a5a5a5au;
            want += salt;
            if (p[i] == want)
                continue;
            printf("  salt %u word %zu got %08x want %08x\n", salt, i, p[i], want);
            ok = false;
        }
    }
    report("order with shader writes, small copy and fill", ok);
}
static void sameMemory() {
    constexpr size_t half = MiB;
    auto b = shared(2 * half);
    fill(b, 7);
    auto cb = [queue commandBuffer];
    auto e = [cb blitCommandEncoder];
    [e copyFromBuffer:b sourceOffset:0 toBuffer:b destinationOffset:half size:half];
    [e endEncoding];
    bool ok = done(cb);
    auto p = (const uint32_t *)b.contents;
    for (size_t i = 0; i < 2 * half / 4; i++)
        ok &= p[i] == word(i % (half / 4), 7);
    report("disjoint halves of one buffer", ok);

    void *mem = mmap(nullptr, 2 * half, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (mem == MAP_FAILED)
        return report("two buffers over the same pages", false);
    @autoreleasepool {
        auto wrap = [&] {
            return [dev newBufferWithBytesNoCopy:mem
                                          length:2 * half
                                         options:MTLResourceStorageModeShared
                                     deallocator:nil];
        };
        auto x = wrap(), y = wrap();
        ok = x && y;
        if (ok) {
            fill(x, 9);
            cb = [queue commandBuffer];
            e = [cb blitCommandEncoder];
            [e copyFromBuffer:x sourceOffset:half toBuffer:y destinationOffset:0 size:half];
            [e endEncoding];
            ok = done(cb);
            p = (const uint32_t *)mem;
            for (size_t i = 0; i < 2 * half / 4; i++)
                ok &= p[i] == word(i % (half / 4) + half / 4, 9);
        }
        report("two buffers over the same pages", ok);
        cb = nil;
        e = nil;
    }
    // The mapping stays until exit: the driver may release its import later.
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const double floor = argc > 1 ? atof(argv[1]) : 0;
        if (argc > 2 || (argc == 2 && !(floor > 0))) {
            fprintf(stderr, "usage: bulk_copy [minimum GB/s]\n");
            return 2;
        }
        dev = MTLCreateSystemDefaultDevice();
        if (!dev)
            return 2;
        queue = [dev newCommandQueue];
        printf("GPU %s\n", dev.name.UTF8String);
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
kernel void writeWords(device uint *b [[buffer(0)]], constant uint &salt [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    b[i] = i * 2654435761u + salt;
}
kernel void bumpWords(device uint *b [[buffer(0)]], constant uint &salt [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    b[i] += salt;
}
)" options:nil error:&error];
        auto pipeline = [&](NSString *name) -> id<MTLComputePipelineState> {
            auto fn = [lib newFunctionWithName:name];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        };
        writer = pipeline(@"writeWords");
        bump = pipeline(@"bumpWords");
        if (!writer || !bump) {
            NSLog(@"setup %@", error);
            return 2;
        }

        // Around the 256 KiB switch, sizes that are not a multiple of 16 or 64 bytes, and more than one 64 MiB
        // part.
        struct Case {
            size_t size, src, dst;
            unsigned runs;
        };
        // Measure the cold blit separately from steady-state copies.
        // Only the probe pauses to let asynchronous compilation finish.
        bool exact = copy(256 * KiB, 0, 0, 1) >= 0;
        usleep(500000);
        double large = 0;
        for (const Case &c : std::initializer_list<Case>{{4 * KiB, 0, 0, 5},
                                                         {64 * KiB, 0, 0, 5},
                                                         {256 * KiB - 4, 4, 12, 3},
                                                         {256 * KiB, 0, 0, 5},
                                                         {256 * KiB + 4, 4, 8, 3},
                                                         {MiB, 0, 0, 5},
                                                         {MiB + 60, 20, 36, 3},
                                                         {8 * MiB, 0, 0, 5},
                                                         {32 * MiB, 0, 0, 5},
                                                         {32 * MiB, 4, 8, 3},
                                                         {128 * MiB + 4, 0, 4, 1}}) {
            @autoreleasepool {
                const double rate = copy(c.size, c.src, c.dst, c.runs);
                if (rate < 0)
                    printf("  FAIL at %zu bytes\n", c.size);
                exact &= rate >= 0;
                if (c.size == 32 * MiB && !c.src)
                    large = rate;
            }
        }
        report("copied bytes, guards and source", exact);
        ordering();
        sameMemory();
        if (floor > 0)
            report("32 MiB bandwidth", large >= floor);
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
