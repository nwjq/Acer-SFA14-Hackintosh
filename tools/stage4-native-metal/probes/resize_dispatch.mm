// SPDX-License-Identifier: MIT
// ./resize_dispatch [widths]
//
// A kernel that divides by a width in its constants is compiled again with that width. Resizing a window or an image
// must not wait for this. Every kernel runs with many widths, a few times each, and the program prints how long the
// encoder took for a dispatch. Then one size stays, as in a video, and gets faster once its code is ready. All bytes are
// compared with the first dispatch of the same width and the integer kernels with the CPU as well: neither the time nor
// the code that runs may show in the results.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <unistd.h>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct P { uint w, h, salt; };
kernel void cells(device uint *d [[buffer(0)]], constant P &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const uint x = i % p.w, y = i / p.w % p.h;
    d[i] = (x * 7 + y * 13) ^ (i % p.h) * 3 ^ p.salt;
}
kernel void divide(device uint *d [[buffer(0)]], constant P &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint v = i * 2654435761u + p.salt;
    for (uint k = 0; k < 64; k++) v = (v / p.w + v % p.h) * 2654435761u + k;
    d[i] = v;
}
kernel void blur(device float *d [[buffer(0)]], constant P &p [[buffer(1)]], device const float *s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const int w = p.w, h = p.h, x = i % p.w, y = i / p.w % p.h;
    float sum = 0;
    for (int k = -4; k <= 4; k++) sum += s[(clamp(y + k, 0, h - 1) * w + clamp(x + k, 0, w - 1)) & 65535] * (1.0f / (1 + k * k));
    const float2 uv = (float2(x, y) + 0.5f) / float2(p.w, p.h);
    d[i] = sum * uv.x + sqrt(uv.y) / float(p.w - 1) + sin(float(p.h) * 0.01f) + pow(uv.x, 1.7f);
})";
static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }
static double at(std::vector<double> v, double q) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(q * v.size()))]; }

int main(int argc, char **argv) {
    @autoreleasepool {
        const unsigned widths = argc > 1 ? atoi(argv[1]) : 64;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&err];
        if (!lib) return printf("%s\n", err.localizedDescription.UTF8String), 2;
        const uint32_t items = 65536;
        id<MTLBuffer> src = [dev newBufferWithLength:items * 4 options:MTLResourceStorageModeShared];
        for (uint32_t i = 0; i < items; i++) ((float *)src.contents)[i] = float((i * 2654435761u) >> 8) / (1 << 24);
        long wrong = 0, unstable = 0;
        for (NSString *name in @[ @"cells", @"divide", @"blur" ]) {
            const int kind = [name isEqual:@"cells"] ? 0 : [name isEqual:@"divide"] ? 1 : 2;
            id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!pipe) return printf("%s\n", err.localizedDescription.UTF8String), 2;
            std::vector<double> encode;
            // Returns the output, and optionally the GPU time.
            auto frame = [&](uint32_t w, uint32_t h, double *gpu) {
                id<MTLBuffer> out = [dev newBufferWithLength:items * 4 options:MTLResourceStorageModeShared];
                const uint32_t p[3] = {w, h, 77};
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pipe];
                [e setBuffer:out offset:0 atIndex:0];
                [e setBytes:p length:sizeof p atIndex:1];
                [e setBuffer:src offset:0 atIndex:2];
                const double t = now();
                [e dispatchThreadgroups:MTLSizeMake(items / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                encode.push_back(now() - t);
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) printf("%s\n", cb.error.localizedDescription.UTF8String), exit(3);
                if (gpu) *gpu = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                return out;
            };
            auto check = [&](id<MTLBuffer> out, uint32_t w, uint32_t h) {
                const auto *d = (const uint32_t *)out.contents;
                for (uint32_t i = 0; i < items && kind < 2; i++) {
                    uint32_t v = i * 2654435761u + 77;
                    for (uint32_t k = 0; k < 64 && kind; k++) v = (v / w + v % h) * 2654435761u + k;
                    wrong += d[i] != (kind ? v : ((i % w) * 7 + i / w % h * 13) ^ (i % h) * 3 ^ 77);
                }
            };
            for (int i = 0; i < 3; i++) frame(300, 200, nullptr); // the first use of the kernel itself
            encode.clear();
            for (uint32_t n = 0; n < widths; n++) @autoreleasepool {
                const uint32_t w = 301 + n * 3, h = 201 + n;
                id<MTLBuffer> first = frame(w, h, nullptr);
                check(first, w, h);
                for (int k = 0; k < 2; k++) unstable += memcmp(first.contents, frame(w, h, nullptr).contents, items * 4) != 0;
            }
            printf("%-6s %u widths, dispatch call ms: median %.3f  P99 %.3f  max %.3f\n", name.UTF8String, widths, at(encode, .5), at(encode, .99), at(encode, 1));
            // Sizes that stay. The last ones come after more sizes than the driver keeps.
            for (uint32_t w : {777u, 1001u, 1919u}) {
                const uint32_t h = w / 2;
                std::vector<double> early, late;
                id<MTLBuffer> first = nil;
                encode.clear();
                uint32_t differs = 0;
                for (int k = 0; k < 300; k++) @autoreleasepool {
                    double gpu = 0;
                    id<MTLBuffer> out = frame(w, h, &gpu);
                    if (!first) first = out, check(out, w, h);
                    differs += memcmp(first.contents, out.contents, items * 4) != 0;
                    (k < 6 ? early : late).push_back(gpu);
                    if (k == 100) usleep(300000);
                }
                late.erase(late.begin(), late.begin() + 200);
                unstable += differs;
                printf("%-6s width %u stays, GPU ms: first %.3f  later %.3f, dispatch call max %.3f, %u of 300 differ\n", name.UTF8String, w,
                       at(early, .5), at(late, .5), at(encode, 1), differs);
            }
        }
        printf("%s: %ld words wrong, %ld outputs changed\n", dev.name.UTF8String, wrong, unstable);
        return wrong || unstable;
    }
}
