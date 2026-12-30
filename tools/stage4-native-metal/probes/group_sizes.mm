// SPDX-License-Identifier: MIT
// Verify actual vs nominal workgroup dimensions and local numbering at all grid edges.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void inspect(device uint4 *out [[buffer(0)]],
    uint3 id [[thread_position_in_grid]],uint3 full [[threads_per_grid]],
    uint3 nominal [[dispatch_threads_per_threadgroup]], uint3 actual [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]],uint simds [[simdgroups_per_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
    uint quads [[quadgroups_per_threadgroup]],uint quad [[quadgroup_index_in_threadgroup]],
    uint qlane [[thread_index_in_quadgroup]],uint width [[threads_per_simdgroup]]) {
    uint offset=5*(id.x+full.x*(id.y+id.z*full.y));
    out[offset]=uint4(nominal,width);
    out[offset+1]=uint4(actual,index);
    out[offset+2]=uint4(simds,simd,lane,quads);
    out[offset+3]=uint4(quad,qlane,full.xy);
    out[offset+4]=uint4(simd_sum(uint(1)),simd_min(index),simd_max(index),quad_sum(uint(1)));
}
)";
struct Extent {
    uint32_t x, y, z;
};
static bool run(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> p, Extent g, Extent l) {
    NSUInteger bytes = 80 * g.x * g.y * g.z;
    auto buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf)
        return false;
    memset(buf.contents, 0xcd, bytes);
    auto cb = [queue commandBuffer];
    auto cs = [cb computeCommandEncoder];
    [cs setComputePipelineState:p];
    [cs setBuffer:buf offset:0 atIndex:0];
    [cs dispatchThreads:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(l.x, l.y, l.z)];
    [cs endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"dispatch %@", cb.error);
        return false;
    }
    auto data = (uint32_t *)buf.contents;
    for (unsigned z = 0; z < g.z; z++)
        for (unsigned y = 0; y < g.y; y++)
            for (unsigned x = 0; x < g.x; x++, data += 20) {
                unsigned w = std::min(l.x, g.x - x / l.x * l.x), h = std::min(l.y, g.y - y / l.y * l.y),
                         d = std::min(l.z, g.z - z / l.z * l.z);
                unsigned index = x % l.x + w * (y % l.y + h * (z % l.z)), n = w * h * d;
                unsigned width = data[3];
                if (width != 32 && width != 64 && width != 128)
                    return false;
                uint32_t values[] = {l.x,
                                     l.y,
                                     l.z,
                                     width,
                                     w,
                                     h,
                                     d,
                                     index,
                                     (n + width - 1) / width,
                                     index / width,
                                     index % width,
                                     (n + 3) / 4,
                                     index / 4,
                                     index % 4,
                                     g.x,
                                     g.y,
                                     std::min(width, n - index / width * width),
                                     index / width * width,
                                     std::min(n, (index / width + 1) * width) - 1,
                                     std::min(4u, n - index / 4 * 4)};
                for (unsigned i = 0; i < 20; i++)
                    if (values[i] != data[i]) {
                        fprintf(stderr, "%u,%u,%u at %u,%u,%u check=%u expected=%u actual=%u width=%u\n", l.x, l.y,
                                l.z, x, y, z, i, values[i], data[i], width);
                        return false;
                    }
            }
    return true;
}
int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&error];
        if (!lib) {
            NSLog(@"library %@", error);
            return 1;
        }
        auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inspect"] error:&error];
        if (!p) {
            NSLog(@"compute %@", error);
            return 1;
        }
        unsigned passed = 0, failed = 0;
        Extent sizes[] = {{8, 4, 1},  {13, 5, 3},  {32, 4, 2}, {1, 64, 1},
                          {64, 1, 1}, {128, 1, 1}, {5, 4, 5},  {16, 8, 1}};
        for (Extent s : sizes)
            for (unsigned i = 0; i < 4; i++)
                @autoreleasepool {
                    Extent grid[] = {{s.x * 2, s.y * 2, s.z * 2},
                                     {s.x + 1, s.y + 2, s.z + 1},
                                     {s.x * 3 - 1, s.y * 3 - 1, s.z * 3 - 1},
                                     {1, 1, 1}};
                    if (run(dev, queue, p, grid[i], s))
                        passed++;
                    else
                        failed++;
                }
        printf("Passed %u failed %u\n", passed, failed);
        return failed ? 1 : 0;
    }
}
