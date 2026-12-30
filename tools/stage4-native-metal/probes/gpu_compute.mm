// SPDX-License-Identifier: MIT
// Check GPU-authored workgroup geometry against independently enumerated threads.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
static NSString *const msl = @R"(
#include <metal_stdlib>
using namespace metal;
struct Table {command_buffer list [[id(0)]];};
struct Spec {uint4 size; uint4 local;};
kernel void writeList(constant Table &t [[buffer(0)]],device const Spec *s [[buffer(1)]],
                      device uint *range [[buffer(2)]], constant uint2 &selection [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if(i==0){range[4]=selection.x;range[5]=selection.y;}
    compute_command cmd(t.list,i);
    cmd.reset();
    uint4 grid=s[i].size;
    if(grid.w==1)cmd.concurrent_dispatch_threadgroups(grid.xyz,s[i].local.xyz);
    if(grid.w==2)cmd.concurrent_dispatch_threads(grid.xyz,s[i].local.xyz);
}
kernel void histogram(device atomic_uint *bins [[buffer(0)]],constant uint &salt [[buffer(1)]],
                      uint3 id [[thread_position_in_grid]],uint3 tg [[threadgroup_position_in_grid]],
                      uint3 tid [[thread_position_in_threadgroup]],uint3 threads [[threads_per_grid]],
                      uint3 groups [[threadgroups_per_grid]],uint3 nominal [[dispatch_threads_per_threadgroup]],
                      uint3 actual [[threads_per_threadgroup]],uint index [[thread_index_in_threadgroup]]) {
    uint bucket = id.x + id.y*19 + id.z*137 + tg.x*17 + tg.y*67 + tg.z*89 + tid.x*11 + tid.y*13 + tid.z*59 + salt;
    uint value = 1 + threads.x*3 + threads.y*7 + threads.z*23 + groups.x*97 + groups.y*31 + groups.z*53 +
                 nominal.x*103 + nominal.y*127 + nominal.z*149 + actual.x*151+actual.y*157+actual.z*163 + index*167;
    atomic_fetch_add_explicit(&bins[bucket&2047],value,memory_order_relaxed);
}
)";
struct Spec {
    unsigned x, y, z, mode, a, b, c, pad;
};
using Bins = std::array<uint32_t, 2048>;
static void add(Bins &bins, Spec s, unsigned salt) {
    if (!s.mode)
        return;
    auto [x, y, z, mode, a, b, c, _] = s;
    if (mode == 1) {
        x *= a;
        y *= b;
        z *= c;
    }
    unsigned value = 1 + x * 3 + y * 7 + z * 23 + ((x + a - 1) / a) * 97 + ((y + b - 1) / b) * 31 +
                     ((z + c - 1) / c) * 53 + a * 103 + b * 127 + c * 149;
    for (unsigned k = 0; k < z; k++)
        for (unsigned j = 0; j < y; j++)
            for (unsigned i = 0; i < x; i++) {
                unsigned bucket = i + j * 19 + k * 137 + (i / a) * 17 + (j / b) * 67 + (k / c) * 89 + (i % a) * 11 +
                                  (j % b) * 13 + (k % c) * 59 + salt;
                unsigned w = std::min(a, x - (i / a) * a), h = std::min(b, y - (j / b) * b),
                         d = std::min(c, z - (k / c) * c);
                unsigned index = i % a + w * (j % b + h * (k % c));
                bins[bucket & 2047] += value + w * 151 + h * 157 + d * 163 + index * 167;
            }
}
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> writer, reader;
static id<MTLFunction> fn;
static bool test(unsigned mode, bool copy, bool indirect, bool separate, bool twice) {
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.inheritPipelineState = YES;
    d.inheritBuffers = YES;
    d.commandTypes = MTLIndirectCommandType(0);
    if (mode & 1)
        d.commandTypes |= MTLIndirectCommandTypeConcurrentDispatch;
    if (mode & 2)
        d.commandTypes |= MTLIndirectCommandTypeConcurrentDispatchThreads;
    auto make = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:9
                                                   options:MTLResourceStorageModePrivate];
    };
    auto list = make(), dest = copy ? make() : list;
    auto ab = [fn newArgumentEncoderWithBufferIndex:0];
    if (!list || !dest || !ab.encodedLength)
        return false;
    auto table = [dev newBufferWithLength:ab.encodedLength options:MTLResourceStorageModeShared];
    [ab setArgumentBuffer:table offset:0];
    [ab setIndirectCommandBuffer:list atIndex:0];
    auto range = [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    auto out = [dev newBufferWithLength:sizeof(Bins) options:MTLResourceStorageModeShared];
    if (!table || !range || !out)
        return false;
    auto finish = [](id<MTLCommandBuffer> cb) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusCompleted)
            return true;
        NSLog(@"grid %@", cb.error);
        return false;
    };
    for (unsigned frame = 0; frame < 2; frame++) {
        Spec specs[] = {{2, 2, 1, 0, 2, 1, 1},  {3, 2, 1, 0, 7, 3, 1},  {5, 4, 3, 0, 4, 2, 2},
                        {11, 2, 1, 0, 5, 3, 1}, {2, 1, 1, 0, 64, 1, 1}, {17, 1, 2, 0, 8, 2, 3},
                        {3, 3, 2, 0, 4, 1, 2},  {1, 1, 1, 0, 2, 1, 1}};
        for (unsigned j = 0; j < 8; j++) {
            specs[j].mode = j == frame + 2 ? 0 : mode == 3 ? (j + frame) % 2 + 1 : mode;
            specs[j].x += frame;
        }
        unsigned base = unsigned(copy);
        uint32_t selection[] = {base + frame, 7 - frame};
        auto data = [dev newBufferWithBytes:specs length:sizeof(specs) options:MTLResourceStorageModeShared];
        memset(out.contents, 0, sizeof(Bins));
        auto cb = [queue commandBuffer];
        auto cs = [cb computeCommandEncoder];
        [cs setComputePipelineState:writer];
        [cs setBuffer:table offset:0 atIndex:0];
        [cs setBuffer:data offset:0 atIndex:1];
        [cs setBuffer:range offset:0 atIndex:2];
        [cs setBytes:selection length:sizeof(selection) atIndex:3];
        [cs useResource:list usage:MTLResourceUsageWrite];
        [cs dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        [cs endEncoding];
        if (copy || frame) {
            auto b = [cb blitCommandEncoder];
            if (copy)
                [b copyIndirectCommandBuffer:list
                                 sourceRange:NSMakeRange(0, 8)
                                 destination:dest
                            destinationIndex:base];
            if (frame)
                [b resetCommandsInBuffer:dest withRange:NSMakeRange(base + 5, 1)];
            [b endEncoding];
        }
        if (separate) {
            if (!finish(cb))
                return false;
            cb = [queue commandBuffer];
        }
        cs = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [cs setComputePipelineState:reader];
        [cs setBuffer:out offset:0 atIndex:0];
        uint32_t salt = 175 + frame;
        [cs setBytes:&salt length:4 atIndex:1];
        Bins ref{};
        for (unsigned pass = 0; pass < (twice ? 2u : 1u); pass++) {
            if (indirect)
                [cs executeCommandsInBuffer:dest indirectBuffer:range indirectBufferOffset:16];
            else
                [cs executeCommandsInBuffer:dest withRange:NSMakeRange(selection[0], selection[1])];
            for (unsigned j = frame; j < 7; j++)
                if (!frame || j != 5)
                    add(ref, specs[j], salt);
        }
        [cs dispatchThreadgroups:MTLSizeMake(3, 2, 1) threadsPerThreadgroup:MTLSizeMake(2, 3, 1)];
        add(ref, {3, 2, 1, 1, 2, 3, 1}, salt);
        [cs endEncoding];
        if (!finish(cb))
            return false;
        auto actual = static_cast<uint32_t *>(out.contents);
        for (unsigned j = 0; j < ref.size(); j++)
            if (ref[j] != actual[j]) {
                fprintf(stderr,
                        "mode=%u copy=%d indirect=%d separate=%d twice=%d frame=%u bin=%u expected=%u got=%u\n",
                        mode, copy, indirect, separate, twice, frame, j, ref[j], actual[j]);
                return false;
            }
    }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib) {
            NSLog(@"compile %@", err);
            return 1;
        }
        fn = [lib newFunctionWithName:@"writeList"];
        writer = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!writer) {
            NSLog(@"writer %@", err);
            return 1;
        }
        auto p = [MTLComputePipelineDescriptor new];
        p.computeFunction = [lib newFunctionWithName:@"histogram"];
        p.supportIndirectCommandBuffers = YES;
        reader = [dev newComputePipelineStateWithDescriptor:p
                                                    options:MTLPipelineOptionNone
                                                 reflection:nullptr
                                                      error:&err];
        if (!reader) {
            NSLog(@"reader %@", err);
            return 1;
        }
        unsigned passed = 0, failed = 0;
        for (unsigned mode = 1; mode <= 3; mode++)
            for (unsigned flags = 0; flags < 16; flags++)
                @autoreleasepool {
                    if (test(mode, flags & 1, flags & 2, flags & 4, flags & 8))
                        passed++;
                    else
                        failed++;
                }
        printf("Passed %u failed %u\n", passed, failed);
        return failed ? 1 : 0;
    }
}
