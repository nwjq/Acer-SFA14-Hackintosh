// SPDX-License-Identifier: MIT
// Use Apple's MPS client to exercise library loading and matrix dispatch.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cstdio>
#include <cstring>
#include <array>
using U = unsigned;
static id<MTLDevice> d;
static id<MTLCommandQueue> q;
template <typename T> static bool test(U m, U n, U k, bool ta, bool tb) {
    const auto type = sizeof(T) == 4 ? MPSDataTypeFloat32 : MPSDataTypeFloat16;
    auto make = [&](U rows, U cols) {
        size_t pitch = [MPSMatrixDescriptor rowBytesFromColumns:cols dataType:type];
        auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:pitch dataType:type];
        auto b = [d newBufferWithLength:pitch * rows options:MTLResourceStorageModeShared];
        if (b)
            memset(b.contents, 0, b.length);
        return [[MPSMatrix alloc] initWithBuffer:b descriptor:desc];
    };
    auto a = make(ta ? k : m, ta ? m : k), b = make(tb ? n : k, tb ? k : n), c = make(m, n);
    if (!a || !b || !c)
        return false;
    auto cell = [](MPSMatrix *p, U i, U j, bool tr) -> T & {
        return ((T *)p.data.contents)[(tr ? j : i) * (p.rowBytes / sizeof(T)) + (tr ? i : j)];
    };
    for (U i = 0; i < m; i++)
        for (U h = 0; h < k; h++)
            cell(a, i, h, ta) = T(int((i * 7 + h * 11) % 9) - 4);
    for (U h = 0; h < k; h++)
        for (U j = 0; j < n; j++)
            cell(b, h, j, tb) = T(int((j * 13 + h * 17) % 11) - 5);
    for (U i = 0; i < m; i++)
        for (U j = 0; j < n; j++)
            cell(c, i, j, false) = T(2);
    auto op = [[MPSMatrixMultiplication alloc] initWithDevice:d
                                                transposeLeft:ta
                                               transposeRight:tb
                                                   resultRows:m
                                                resultColumns:n
                                              interiorColumns:k
                                                        alpha:1
                                                         beta:.5];
    auto cb = [q commandBuffer];
    [op encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:c];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"execution %@", cb.error);
        return false;
    }
    for (U i = 0; i < m; i++)
        for (U j = 0; j < n; j++) {
            float v = 1;
            for (U h = 0; h < k; h++)
                v += (int((i * 7 + h * 11) % 9) - 4) * (int((j * 13 + h * 17) % 11) - 5);
            auto got = float(cell(c, i, j, false));
            if (got != v) {
                fprintf(stderr, "%u %u %u tr=%d%d bytes=%zu (%u,%u) got %g expected %g\n", m, n, k, ta, tb,
                        sizeof(T), i, j, got, v);
                return false;
            }
        }
    return true;
}
int main() {
    @autoreleasepool {
        d = MTLCreateSystemDefaultDevice();
        q = [d newCommandQueue];
        if (!MPSSupportsMTLDevice(d)) {
            fprintf(stderr, "MPS unavailable\n");
            return 2;
        }
        U failed = 0, passed = 0;
        for (auto size : {std::array<U, 3>{8, 8, 8}, {31, 65, 17}, {128, 64, 96}})
            for (U f = 0; f < 8; f++)
                @autoreleasepool {
                    auto [m, n, k] = size;
                    bool ok = f & 4 ? test<__fp16>(m, n, k, f & 1, f & 2) : test<float>(m, n, k, f & 1, f & 2);
                    if (ok)
                        passed++;
                    else
                        failed++;
                }
        printf("Passed %u failed %u\n", passed, failed);
        return !!failed;
    }
}
