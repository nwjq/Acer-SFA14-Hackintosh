// SPDX-License-Identifier: MIT
// Verify attachmentless passes through buffer writes in each graphics stage.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>
@interface NSObject (WithoutTargets)
- (BOOL)supportsRenderPassWithoutRenderTarget;
@end
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib;
static NSString *const msl = @R"(
#include <metal_stdlib>
using namespace metal;
struct V {float4 pos [[position]]; uint layer [[render_target_array_index]];};
vertex V vs(uint i [[vertex_id]],uint k [[instance_id]]){
    return V{float4(i==1?3:-1,i==2?3:-1,.5,1),k};
}
vertex void transform(uint i [[vertex_id]],uint k [[instance_id]], device uint *out [[buffer(0)]]) {
    out[k*64+i] = 17+3*i+97*k;
}
fragment void fs(V v [[stage_in]],uint s [[sample_id]], device uint *out [[buffer(0)]]) {
    uint x=uint(v.pos.x),y=uint(v.pos.y);
    out[((v.layer*29+y)*53+x)*4+s]=0x47000000u|(x<<16)|(y<<8)|(v.layer<<4)|s;
}
)";
constexpr unsigned W = 53, H = 29;
static bool run(unsigned samples, unsigned layers, bool clip, bool vertex, bool indirect) {
    NSError *err = nil;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:vertex ? @"transform" : @"vs"];
    if (!vertex)
        d.fragmentFunction = [lib newFunctionWithName:@"fs"];
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    d.rasterizationEnabled = !vertex;
    d.rasterSampleCount = samples;
    auto p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) {
        printf("pipeline %s ", err.localizedDescription.UTF8String);
        return false;
    }
    const unsigned count = vertex ? layers * 64 : W * H * 4 * layers;
    auto data = [dev newBufferWithLength:count * 4 options:MTLResourceStorageModeShared];
    if (!data)
        return false;
    memset(data.contents, 0xcd, data.length);
    auto cb = [q commandBuffer];
    auto desc = [MTLRenderPassDescriptor renderPassDescriptor];
    desc.renderTargetWidth = W;
    desc.renderTargetHeight = H;
    desc.renderTargetArrayLength = layers;
    desc.defaultRasterSampleCount = samples;
    // Exercise both the basic pass and the visibility-enabled encoder.
    id<MTLBuffer> vis = nil;
    if (!vertex && indirect) {
        vis = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (!vis)
            return false;
        memset(vis.contents, 0xab, 16);
        desc.visibilityResultBuffer = vis;
    }
    auto e = [cb renderCommandEncoderWithDescriptor:desc];
    if (!e) {
        printf("pass %s ", cb.error.localizedDescription.UTF8String);
        return false;
    }
    [e setRenderPipelineState:p];
    if (vis)
        [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
    if (vertex)
        [e setVertexBuffer:data offset:0 atIndex:0];
    else
        [e setFragmentBuffer:data offset:0 atIndex:0];
    if (clip)
        [e setScissorRect:MTLScissorRect{4, 2, W - 12, H - 7}];
    const unsigned start = vertex ? 7 : 0, n = vertex ? 42 : 3;
    if (indirect) {
        MTLDrawPrimitivesIndirectArguments args = {n, layers, start, 0};
        auto b = [dev newBufferWithBytes:&args length:sizeof(args) options:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:b indirectBufferOffset:0];
    } else
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:start vertexCount:n instanceCount:layers];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("GPU %s ", cb.error.localizedDescription.UTF8String);
        return false;
    }
    auto a = (const unsigned *)data.contents;
    unsigned bad = 0;
    for (unsigned i = 0; i < count; i++) {
        unsigned want = 0xcdcdcdcd;
        if (vertex) {
            unsigned k = i / 64, j = i % 64;
            if (j >= start && j < start + n)
                want = 17 + 3 * j + 97 * k;
        } else {
            unsigned x = i / 4 % W, y = i / 4 / W % H, k = i / (4 * W * H), j = i % 4;
            if (j < samples && (!clip || (x >= 4 && x < W - 8 && y >= 2 && y < H - 5)))
                want = 0x47000000 | (x << 16) | (y << 8) | (k << 4) | j;
        }
        if (a[i] != want && !bad++)
            printf("i=%u got=%08x want=%08x ", i, a[i], want);
    }
    if (vis) {
        uint64_t expected = (clip ? (W - 12) * (H - 7) : W * H) * layers * samples;
        uint64_t got = ((uint64_t *)vis.contents)[1];
        if (got != expected) {
            printf("visibility=%llu expected=%llu ", got, expected);
            bad++;
        }
    }
    if (bad)
        printf("%u wrong ", bad);
    return !bad;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib || !q) {
            NSLog(@"library %@", err);
            return 2;
        }
        if (![(id)dev supportsRenderPassWithoutRenderTarget])
            return 2;
        unsigned total = 0, failed = 0;
        for (bool vertex : {false, true})
            for (unsigned samples : {1u, 2u, 4u})
                for (unsigned layers : {1u, 3u})
                    for (bool clip : {false, true})
                        for (bool indirect : {false, true})
                            @autoreleasepool {
                                if (vertex && (clip || samples > 1))
                                    continue;
                                bool ok = run(samples, layers, clip, vertex, indirect);
                                failed += !ok;
                                total++;
                                if (!ok)
                                    printf("FAIL n=%u layers=%u clip=%d vertex=%d indirect=%d\n", samples, layers,
                                           clip, vertex, indirect);
                                fflush(stdout);
                            }
        printf("%u cases %u failed\n", total, failed);
        return failed ? 1 : 0;
    }
}
