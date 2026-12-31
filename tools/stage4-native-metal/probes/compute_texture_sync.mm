// SPDX-License-Identifier: MIT
// A compute shader writes a texture that another shader samples right after (NativeMetal ec29141). Every round
// writes new texels, then a compute, fragment or vertex shader reads the whole texture, so the reader's cache holds
// the previous round's lines. One command buffer holds several rounds. Each read must see its own round. The
// texture is also taken from a private heap, or left untracked with an explicit barrier in one encoder.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static constexpr int kRounds = 8, kFrames = 12;

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
static float4 pattern(uint2 p, uint seed) {
    const uint v = p.x * 7 + p.y * 13 + seed * 31;
    return float4(uint4(v, v + 5, v + 11, v + 17) % 251) / 255.0;
}
static uint score(float4 got, uint2 p, uint seed, uint channels) {
    const float4 d = abs(got - pattern(p, seed));
    float worst = d.x;
    for (uint i = 1; i < channels; i++) worst = max(worst, d[i]);
    return worst > 0.6 / 255.0;
}
kernel void produce(texture2d<float, access::write> t [[texture(0)]], constant uint &seed [[buffer(0)]],
                    uint2 p [[thread_position_in_grid]]) {
    t.write(pattern(p, seed), p);
}
struct Args { uint seed, channels, width, mode; };
kernel void consume(texture2d<float> t [[texture(0)]], constant Args &a [[buffer(0)]], device atomic_uint *bad [[buffer(1)]],
                    uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(coord::pixel, filter::nearest);
    const float4 got = a.mode ? t.sample(s, float2(p) + 0.5) : t.read(p);
    atomic_fetch_add_explicit(bad, score(got, p, a.seed, a.channels), memory_order_relaxed);
}
struct V { float4 position [[position]]; };
vertex V full(uint i [[vertex_id]]) { return {float4(float2((i << 1) & 2, i & 2) * 2.0 - 1.0, 0, 1)}; }
fragment void inFragment(V in [[stage_in]], texture2d<float> t [[texture(0)]], constant Args &a [[buffer(0)]],
                         device atomic_uint *bad [[buffer(1)]]) {
    constexpr sampler s(coord::pixel, filter::nearest);
    const uint2 p = uint2(in.position.xy);
    atomic_fetch_add_explicit(bad, score(t.sample(s, float2(p) + 0.5), p, a.seed, a.channels), memory_order_relaxed);
}
vertex void inVertex(uint i [[vertex_id]], texture2d<float> t [[texture(0)]], constant Args &a [[buffer(0)]],
                     device atomic_uint *bad [[buffer(1)]]) {
    const uint2 p = uint2(i % a.width, i / a.width);
    atomic_fetch_add_explicit(bad, score(t.read(p), p, a.seed, a.channels), memory_order_relaxed);
}
)" options:nil error:&error];
        auto compute = [&](NSString *name) {
            return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        };
        id<MTLComputePipelineState> produce = compute(@"produce"), consume = compute(@"consume");
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"full"];
        pd.fragmentFunction = [lib newFunctionWithName:@"inFragment"];
        id<MTLRenderPipelineState> fragment = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
        pd.vertexFunction = [lib newFunctionWithName:@"inVertex"];
        pd.fragmentFunction = nil;
        pd.rasterizationEnabled = NO;
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
        id<MTLRenderPipelineState> vertex = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
        if (!produce || !consume || !fragment || !vertex) {
            printf("setup: %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const struct { MTLPixelFormat format; uint32_t channels; const char *name; } formats[] = {
            {MTLPixelFormatR8Unorm, 1, "r8"},          {MTLPixelFormatRGBA8Unorm, 4, "rgba8"},
            {MTLPixelFormatBGRA8Unorm, 4, "bgra8"},    {MTLPixelFormatRGBA16Float, 4, "rgba16f"},
            {MTLPixelFormatR32Float, 1, "r32f"}};
        const char *readers[] = {"read", "sample", "fragment", "vertex"};
        int failures = 0, checks = 0;
        for (auto &f : formats)
            for (NSUInteger size : {16, 64, 256, 512})
                for (int mips : {1, 2})
                    for (int encoders : {0, 1})
                        for (int reader = 0; reader < 4; reader++)
                        for (int backing = 0; backing < 3; backing++) {
                            // Graphics readers always need their own encoder.
                            if (reader >= 2 && !encoders)
                                continue;
                            if (backing == 2 && (encoders || reader >= 2))
                                continue;
                            @autoreleasepool {
                                MTLTextureDescriptor *td =
                                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.format width:size
                                                                                      height:size mipmapped:NO];
                                td.mipmapLevelCount = mips;
                                td.storageMode = MTLStorageModePrivate;
                                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                                if (backing == 2)
                                    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                                id<MTLHeap> heap = nil;
                                if (backing == 1) {
                                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                                    hd.storageMode = MTLStorageModePrivate;
                                    hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
                                    hd.size = 8 << 20;
                                    heap = [dev newHeapWithDescriptor:hd];
                                    td.hazardTrackingMode = MTLHazardTrackingModeTracked;
                                }
                                id<MTLTexture> tex = heap ? [heap newTextureWithDescriptor:td]
                                                          : [dev newTextureWithDescriptor:td];
                                id<MTLBuffer> bad = [dev newBufferWithLength:kRounds * 4
                                                                     options:MTLResourceStorageModeShared];
                                unsigned long wrong = 0;
                                for (int frame = 0; frame < kFrames; frame++) {
                                    memset(bad.contents, 0, bad.length);
                                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                                    id<MTLComputeCommandEncoder> c = encoders ? nil : [cb computeCommandEncoder];
                                    for (int round = 0; round < kRounds; round++) {
                                        const uint32_t seed = uint32_t(frame * kRounds + round + 1);
                                        const struct { uint32_t seed, channels, width, mode; } args = {
                                            seed, f.channels, uint32_t(size), uint32_t(reader == 1)};
                                        const MTLSize grid = MTLSizeMake(size, size, 1), group = MTLSizeMake(8, 8, 1);
                                        if (encoders)
                                            c = [cb computeCommandEncoder];
                                        [c setComputePipelineState:produce];
                                        [c setTexture:tex atIndex:0];
                                        [c setBytes:&seed length:4 atIndex:0];
                                        [c dispatchThreads:grid threadsPerThreadgroup:group];
                                        if (backing == 2)
                                            [c memoryBarrierWithScope:MTLBarrierScopeTextures];
                                        if (reader < 2) {
                                            if (encoders) {
                                                [c endEncoding];
                                                c = [cb computeCommandEncoder];
                                                [c setTexture:tex atIndex:0];
                                            }
                                            [c setComputePipelineState:consume];
                                            [c setBytes:&args length:sizeof(args) atIndex:0];
                                            [c setBuffer:bad offset:round * 4 atIndex:1];
                                            [c dispatchThreads:grid threadsPerThreadgroup:group];
                                            if (backing == 2)
                                                [c memoryBarrierWithScope:MTLBarrierScopeTextures |
                                                                          MTLBarrierScopeBuffers];
                                            if (encoders)
                                                [c endEncoding];
                                            continue;
                                        }
                                        [c endEncoding];
                                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                                        rp.renderTargetWidth = size;
                                        rp.renderTargetHeight = size;
                                        rp.defaultRasterSampleCount = 1;
                                        id<MTLTexture> dummy = nil;
                                        if (reader == 3) {
                                            MTLTextureDescriptor *dd = [MTLTextureDescriptor
                                                texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:size
                                                                            height:size mipmapped:NO];
                                            dd.usage = MTLTextureUsageRenderTarget;
                                            dummy = [dev newTextureWithDescriptor:dd];
                                            rp.colorAttachments[0].texture = dummy;
                                        }
                                        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                                        if (reader == 2) {
                                            [e setRenderPipelineState:fragment];
                                            [e setFragmentTexture:tex atIndex:0];
                                            [e setFragmentBytes:&args length:sizeof(args) atIndex:0];
                                            [e setFragmentBuffer:bad offset:round * 4 atIndex:1];
                                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                        } else {
                                            [e setRenderPipelineState:vertex];
                                            [e setVertexTexture:tex atIndex:0];
                                            [e setVertexBytes:&args length:sizeof(args) atIndex:0];
                                            [e setVertexBuffer:bad offset:round * 4 atIndex:1];
                                            [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0
                                                  vertexCount:size * size];
                                        }
                                        [e endEncoding];
                                        c = nil;
                                    }
                                    if (!encoders)
                                        [c endEncoding];
                                    [cb commit];
                                    [cb waitUntilCompleted];
                                    if (cb.status != MTLCommandBufferStatusCompleted) {
                                        printf("  %s\n", cb.error.localizedDescription.UTF8String);
                                        wrong += 1;
                                    }
                                    for (int round = 0; round < kRounds; round++)
                                        wrong += ((uint32_t *)bad.contents)[round];
                                }
                                checks++;
                                failures += wrong != 0;
                                if (wrong)
                                    printf("FAIL %-7s %3lu mips %d backing %d %-8s %s: %lu wrong reads\n", f.name,
                                           (unsigned long)size, mips, backing, readers[reader],
                                           encoders ? "separate" : "one encoder", wrong);
                            }
                        }
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
