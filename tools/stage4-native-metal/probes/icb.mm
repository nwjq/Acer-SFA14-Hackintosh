// SPDX-License-Identifier: MIT
// CPU-encoded indirect commands. Reuse each list after resetting a middle
// slot. Direct commands following the list check restoration of encoder state.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 cover(uint i [[vertex_id]]) {
    return float4(i==1 ? 3 : -1, i==2 ? 3 : -1, 0, 1);
}
fragment float4 paint(constant float4 &v [[buffer(0)]]) { return v; }
kernel void selectRange(device uint *out [[buffer(0)]],constant uint2 &input [[buffer(1)]]){
    out[4]=input.x;
    out[5]=input.y;
}
kernel void work(device uint *dest [[buffer(0)]], constant uint &bias [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) { dest[i]=bias+3*i; }
kernel void other(device uint *dest [[buffer(0)]],constant uint &bias [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { dest[i]=bias+7*i; }
vertex void vs(device uint *dest [[buffer(0)]],constant uint &bias [[buffer(1)]],
               uint i [[vertex_id]],uint n [[instance_id]]) { dest[n*16+i]=bias+3*i+n; }
vertex void vs2(device uint *dest [[buffer(0)]],constant uint &bias [[buffer(1)]],
                uint i [[vertex_id]],uint n [[instance_id]]) { dest[n*16+i]=bias+7*i+n; }
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> comp[2], selectRange;
static id<MTLRenderPipelineState> render[2], paint;
static bool setup() {
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
    NSError *error = nil;
    auto lib = [dev newLibraryWithSource:source options:nil error:&error];
    if (!lib) {
        NSLog(@"compile %@", error);
        return false;
    }
    selectRange = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"selectRange"] error:&error];
    if (!selectRange)
        return false;
    for (unsigned i = 0; i < 2; i++) {
        auto cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = [lib newFunctionWithName:i ? @"other" : @"work"];
        cd.supportIndirectCommandBuffers = YES;
        comp[i] = [dev newComputePipelineStateWithDescriptor:cd
                                                     options:MTLPipelineOptionNone
                                                  reflection:nil
                                                       error:&error];
        if (!comp[i]) {
            NSLog(@"compute %@", error);
            return false;
        }
        auto rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = [lib newFunctionWithName:i ? @"vs2" : @"vs"];
        rd.rasterizationEnabled = NO;
        rd.supportIndirectCommandBuffers = YES;
        rd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        render[i] = [dev newRenderPipelineStateWithDescriptor:rd error:&error];
        if (!render[i]) {
            NSLog(@"render %@", error);
            return false;
        }
        if (!comp[i].supportIndirectCommandBuffers || !render[i].supportIndirectCommandBuffers) {
            puts("missing PSO property");
            return false;
        }
    }
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"cover"];
    pd.fragmentFunction = [lib newFunctionWithName:@"paint"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    pd.supportIndirectCommandBuffers = YES;
    paint = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
    if (!paint)
        NSLog(@"paint %@", error);
    return paint != nil;
}
static constexpr unsigned page = 256;
static bool run(bool graphics, bool indexed, bool inheritPSO, bool inheritBuffers, bool copy, bool gpu,
                bool publish = false) {
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = graphics ? (indexed ? MTLIndirectCommandTypeDrawIndexed : MTLIndirectCommandTypeDraw)
                              : (indexed ? MTLIndirectCommandTypeConcurrentDispatchThreads
                                         : MTLIndirectCommandTypeConcurrentDispatch);
    d.inheritPipelineState = inheritPSO;
    d.inheritBuffers = inheritBuffers;
    if (!inheritBuffers) {
        if (graphics)
            d.maxVertexBufferBindCount = 2;
        else
            d.maxKernelBufferBindCount = 2;
    }
    auto make = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:7
                                                   options:MTLResourceStorageModeShared];
    };
    auto list = make();
    auto dest = copy ? make() : list;
    if (!list || !dest || list.size != 7 || (publish && !list.gpuResourceID._impl))
        return false;
    auto data = [dev newBufferWithLength:6 * page options:MTLResourceStorageModeShared];
    auto bias = [dev newBufferWithLength:6 * page options:MTLResourceStorageModeShared];
    const uint16_t indices[] = {7, 7, 2, 4, 7};
    auto ib = [dev newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
    if (!ib || !data || !bias)
        return false;
    for (unsigned i = 0; i < 6; i++)
        ((uint32_t *)bias.contents)[64 * i] = 31 + i * 137;
    for (unsigned i : {0u, 1u, 2u, 4u, 5u}) {
        if (!graphics && inheritBuffers && i != 2)
            continue;
        if (graphics) {
            auto cmd = [list indirectRenderCommandAtIndex:i];
            if (!cmd)
                return false;
            if (!inheritPSO)
                [cmd setRenderPipelineState:render[i % 2]];
            if (!inheritBuffers) {
                [cmd setVertexBuffer:data offset:page * i atIndex:0];
                [cmd setVertexBuffer:bias offset:page * i atIndex:1];
            }
            if (indexed)
                [cmd drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                indexCount:3
                                 indexType:MTLIndexTypeUInt16
                               indexBuffer:ib
                         indexBufferOffset:4
                             instanceCount:1
                                baseVertex:1
                              baseInstance:inheritBuffers ? (i + 3) % 4 : 1];
            else
                [cmd drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:1
                        vertexCount:3
                      instanceCount:1
                       baseInstance:inheritBuffers ? (i + 3) % 4 : 1];
        } else {
            auto cmd = [list indirectComputeCommandAtIndex:i];
            if (!cmd)
                return false;
            if (!inheritPSO)
                [cmd setComputePipelineState:comp[i % 2]];
            if (!inheritBuffers) {
                [cmd setKernelBuffer:data offset:page * i atIndex:0];
                [cmd setKernelBuffer:bias offset:page * i atIndex:1];
            }
            if (i == 2)
                [cmd setBarrier];
            if (indexed)
                [cmd concurrentDispatchThreads:MTLSizeMake(11, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
            else
                [cmd concurrentDispatchThreadgroups:MTLSizeMake(2, 1, 1)
                              threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        }
    }
    for (unsigned phase = 0; phase < 4; phase++) {
        if (phase == 2) {
            // Releasing an uncommitted blit must not empty the list.
            @autoreleasepool {
                auto pending = [queue commandBuffer];
                auto edit = [pending blitCommandEncoder];
                [edit resetCommandsInBuffer:dest withRange:NSMakeRange(0, dest.size)];
                [edit endEncoding];
            }
        }
        memset(data.contents, 0xcd, data.length);
        auto cb = [queue commandBuffer];
        if (copy && phase < 2) {
            auto e = [cb blitCommandEncoder];
            [e copyIndirectCommandBuffer:list sourceRange:NSMakeRange(0, 6) destination:dest destinationIndex:1];
            if (phase)
                [e resetCommandsInBuffer:dest withRange:NSMakeRange(3, 1)];
            [e optimizeIndirectCommandBuffer:dest withRange:NSMakeRange(1, 6)];
            [e endEncoding];
        } else if (phase == 1)
            [dest resetWithRange:NSMakeRange(2, 1)];
        NSRange range = NSMakeRange(copy ? 2 : 1, 4);
        if (phase == 2)
            range.length = 1;
        if (phase == 3) {
            range.location += 1;
            range.length = 2;
        }
        id<MTLBuffer> ranges = nil;
        if (gpu) {
            ranges = [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
            if (!ranges)
                return false;
            auto c = [cb computeCommandEncoder];
            unsigned words[] = {(unsigned)range.location, (unsigned)range.length};
            [c setComputePipelineState:selectRange];
            [c setBuffer:ranges offset:0 atIndex:0];
            [c setBytes:words length:sizeof(words) atIndex:1];
            [c dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [c endEncoding];
        }
        if (graphics) {
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.renderTargetWidth = 8;
            rp.renderTargetHeight = 8;
            rp.defaultRasterSampleCount = 1;
            auto e = [cb renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:render[0]];
            [e setVertexBuffer:data offset:page * 5 atIndex:0];
            [e setVertexBuffer:bias offset:page * 5 atIndex:1];
            [e useResource:data usage:MTLResourceUsageWrite stages:MTLRenderStageVertex];
            [e useResource:bias usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
            if (indexed)
                [e useResource:ib usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
            if (gpu)
                [e executeCommandsInBuffer:dest indirectBuffer:ranges indirectBufferOffset:16];
            else
                [e executeCommandsInBuffer:dest withRange:range];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:10 vertexCount:3];
            [e endEncoding];
        } else {
            auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [e setComputePipelineState:comp[0]];
            [e setBuffer:data offset:page * 5 atIndex:0];
            [e setBuffer:bias offset:page * 5 atIndex:1];
            [e useResource:data usage:MTLResourceUsageWrite];
            [e useResource:bias usage:MTLResourceUsageRead];
            if (gpu)
                [e executeCommandsInBuffer:dest indirectBuffer:ranges indirectBufferOffset:16];
            else
                [e executeCommandsInBuffer:dest withRange:range];
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [e setBufferOffset:page * 5 + 128 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
            [e endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"GPU %@", cb.error);
            return false;
        }
        unsigned expected[6 * 64];
        memset(expected, 0xcd, sizeof(expected));
        for (unsigned i : {1u, 2u, 4u}) {
            if (!NSLocationInRange(i + unsigned(copy), range) || (phase && i == 2) ||
                (!graphics && inheritBuffers && i != 2))
                continue;
            unsigned slot = inheritBuffers ? 5 : i, b = 31 + 137 * slot, step = (!inheritPSO && (i % 2)) ? 7 : 3;
            auto p = expected + 64 * slot;
            if (graphics) {
                unsigned n = inheritBuffers ? i - 1 : 1;
                for (unsigned j = 0; j < 3; j++) {
                    unsigned v = indexed ? indices[j + 2] + 1 : 1 + j;
                    p[n * 16 + v] = b + step * v + n;
                }
            } else
                for (unsigned j = 0; j < (indexed ? 11 : 16); j++)
                    p[j] = b + step * j;
        }
        for (unsigned j = 0; j < (graphics ? 3 : 8); j++)
            expected[5 * 64 + (graphics ? 10 : 32) + j] = 31 + 137 * 5 + 3 * (graphics ? 10 + j : j);
        for (unsigned i = 0; i < 6 * 64; i++) {
            unsigned got = ((uint32_t *)data.contents)[i];
            if (got != expected[i]) {
                printf("phase %u at %u got %08x expected %08x ", phase, i, got, expected[i]);
                return false;
            }
        }
    }
    return true;
}
// The ICB overrides the parent's inline color. A subsequent scissored
// direct draw must recover that color even through parallel render replay.
static bool colors(bool parallel, bool gpu) {
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeDraw;
    d.inheritPipelineState = YES;
    d.inheritBuffers = NO;
    d.maxFragmentBufferBindCount = 1;
    auto list = [dev newIndirectCommandBufferWithDescriptor:d
                                            maxCommandCount:2
                                                    options:MTLResourceStorageModeShared];
    auto color = [dev newBufferWithLength:2 * page options:MTLResourceStorageModeShared];
    const float red[] = {1, 0, 0, 1}, blue[] = {0, 0, 1, 1};
    if (!list || !color)
        return false;
    memcpy((uint8_t *)color.contents + page, red, sizeof(red));
    auto cmd = [list indirectRenderCommandAtIndex:1];
    [cmd setFragmentBuffer:color offset:page atIndex:0];
    [cmd drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:8
                                                                height:8
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto target = [dev newTextureWithDescriptor:td];
    if (!target)
        return false;
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = target;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto cb = [queue commandBuffer];
    auto pe = parallel ? [cb parallelRenderCommandEncoderWithDescriptor:rp] : nil;
    auto e = parallel ? [pe renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:paint];
    [e setFragmentBytes:blue length:sizeof(blue) atIndex:0];
    [e useResource:color usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
    if (gpu) {
        uint32_t words[] = {1, 1};
        auto ranges = [dev newBufferWithBytes:words length:sizeof(words) options:MTLResourceStorageModeShared];
        [e executeCommandsInBuffer:list indirectBuffer:ranges indirectBufferOffset:0];
    } else
        [e executeCommandsInBuffer:list withRange:NSMakeRange(1, 1)];
    [e setScissorRect:MTLScissorRect{4, 0, 4, 8}];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    [pe endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"GPU %@", cb.error);
        return false;
    }
    uint32_t pixels[64] = {};
    [target getBytes:pixels bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
    for (unsigned i = 0; i < 64; i++)
        if (pixels[i] != (i % 8 < 4 ? 0xff0000ff : 0xffff0000)) {
            printf("pixel %u got %08x ", i, pixels[i]);
            return false;
        }
    return true;
}
int main() {
    @autoreleasepool {
        if (!setup())
            return 2;
        unsigned fail = 0;
        for (unsigned mask = 0; mask < 64; mask++)
            @autoreleasepool {
                printf("case %02u ", mask);
                fflush(stdout);
                bool ok = run(mask & 1, mask & 2, mask & 4, mask & 8, mask & 16, mask & 32);
                puts(ok ? "ok" : "FAIL");
                fail += !ok;
            }
        for (unsigned mask = 0; mask < 4; mask++)
            @autoreleasepool {
                bool ok = colors(mask & 1, mask & 2);
                printf("colors %u %s\n", mask, ok ? "ok" : "FAIL");
                fail += !ok;
            }
        // Expose a GPU handle before recording on the CPU. The list must
        // remain usable through both host updates and GPU copies.
        for (unsigned mask = 0; mask < 32; mask++)
            @autoreleasepool {
                bool ok = run(false, mask & 1, mask & 2, mask & 4, mask & 8, mask & 16, true);
                printf("shared compute %u %s\n", mask, ok ? "ok" : "FAIL");
                fail += !ok;
            }
        printf("Passed %u failed %u\n", 100 - fail, fail);
        return fail != 0;
    }
}
