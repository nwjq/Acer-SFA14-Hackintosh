// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation declared_writes.mm -o declared_writes
// A serial compute encoder writes buffers that the shader only reaches through an argument buffer or an address,
// declared with useResource:. Every dispatch has to see what the one before wrote.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <initializer_list>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct Table { device uint *from; device uint *to; };
// Elements are visited far apart and take a while, so that dispatches that overlap lose steps.
static uint slow(uint v) {
    float x = float(v & 7);
    for (int i = 0; i < 64; ++i) x = fma(x, 0.999f, 0.001f);
    return v + (x > -1 ? 1 : 0);
}
kernel void step_table(constant Table &t [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    t.to[i] = slow(t.from[i]);
}
kernel void step_slots(const device uint *from [[buffer(0)]], device uint *to [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    to[i] = slow(from[i]);
}
)";

struct Table { uint64_t from, to; };
enum Mode { kSameTable, kTwoTables, kDeclareEach, kBytes, kThenSlots, kPingPong, kIndirect, kTwoPipelines, kModes, kControl = kModes };
static const char *const kNames[] = {"one argument buffer", "two argument buffers in turn", "declared before each dispatch",
    "addresses in setBytes", "written through the table, read from a slot", "ping-pong between two buffers",
    "indirect dispatches", "two pipelines",
    "control: concurrent encoder without barriers"};

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        id<MTLComputePipelineState> table = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"step_table"] error:&error];
        id<MTLComputePipelineState> again = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"step_table"] error:&error];
        id<MTLComputePipelineState> slots = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"step_slots"] error:&error];
        if (!table || !slots || !again) {
            printf("cannot build the shaders: %s\n", error.localizedDescription.UTF8String ?: "?");
            return 2;
        }
        int failures = 0;
        const unsigned steps = 24;
        for (unsigned count : {64u, 4096u, 262144u})
            for (int mode = 0; mode <= kControl; ++mode)
                @autoreleasepool {
                    const NSUInteger length = count * 4;
                    id<MTLBuffer> a = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
                    memset(a.contents, 0, length);
                    memset(b.contents, 0, length);
                    const bool pingPong = mode == kPingPong;
                    Table forward{a.gpuAddress, pingPong ? b.gpuAddress : a.gpuAddress};
                    Table back{pingPong ? b.gpuAddress : a.gpuAddress, a.gpuAddress};
                    id<MTLBuffer> first = [device newBufferWithBytes:&forward length:sizeof forward options:MTLResourceStorageModeShared];
                    id<MTLBuffer> second = [device newBufferWithBytes:&back length:sizeof back options:MTLResourceStorageModeShared];
                    const uint32_t groups[3] = {(count + 63) / 64, 1, 1};
                    id<MTLBuffer> indirect = [device newBufferWithBytes:groups length:sizeof groups options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> commands = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> encoder = mode == kControl
                        ? [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                        : [commands computeCommandEncoder];
                    const MTLResourceUsage usage = MTLResourceUsageRead | MTLResourceUsageWrite;
                    [encoder useResource:a usage:usage];
                    [encoder useResource:b usage:usage];
                    for (unsigned step = 0; step < steps; ++step) {
                        const bool odd = step & 1;
                        if (mode == kDeclareEach) {
                            [encoder useResource:a usage:usage];
                            [encoder useResource:b usage:usage];
                        }
                        [encoder setComputePipelineState:mode == kTwoPipelines && odd ? again : table];
                        if (mode == kBytes)
                            [encoder setBytes:&forward length:sizeof forward atIndex:0];
                        else if (mode == kTwoTables || mode == kPingPong)
                            [encoder setBuffer:odd ? second : first offset:0 atIndex:0];
                        else
                            [encoder setBuffer:first offset:0 atIndex:0];
                        if (mode == kThenSlots && odd) {
                            [encoder setComputePipelineState:slots];
                            [encoder setBuffer:a offset:0 atIndex:0];
                            [encoder setBuffer:a offset:0 atIndex:1];
                        }
                        if (mode == kIndirect)
                            [encoder dispatchThreadgroupsWithIndirectBuffer:indirect indirectBufferOffset:0
                                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        else
                            [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    [encoder endEncoding];
                    [commands commit];
                    [commands waitUntilCompleted];
                    const uint32_t *out = (const uint32_t *)a.contents;
                    unsigned wrong = 0, lowest = steps;
                    for (unsigned i = 0; i < count; ++i)
                        if (out[i] != steps) ++wrong, lowest = out[i] < lowest ? out[i] : lowest;
                    const bool ok = commands.status == MTLCommandBufferStatusCompleted && !wrong;
                    // The control shows whether dispatches that nothing orders do overlap. It is not a failure either way.
                    if (mode == kControl) {
                        printf("note %u elements, %s: %u wrong, lowest %u of %u\n", count, kNames[mode], wrong, lowest, steps);
                        continue;
                    }
                    failures += !ok;
                    if (ok) printf("PASS %u elements, %s\n", count, kNames[mode]);
                    else printf("FAIL %u elements, %s: %u wrong, lowest %u of %u\n", count, kNames[mode], wrong, lowest, steps);
                }
        printf("failures=%d\n", failures);
        return failures ? 1 : 0;
    }
}
