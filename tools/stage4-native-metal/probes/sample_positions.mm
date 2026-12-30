// SPDX-License-Identifier: MIT
// Raster coverage at every 1/16-pixel step and shader-visible sample positions.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <array>
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
struct V {float4 pos [[position]]; float2 uv;};
struct F {float4 pos [[position]]; interpolant<float2,interpolation::no_perspective> uv;};
vertex V vs(uint i [[vertex_id]],uint cell [[instance_id]],constant uint &full [[buffer(0)]]){
    float2 p=float2(cell%16,cell/16);
    constexpr float2 corner[]={{0,0},{1,0},{0,1},{1,0},{1,1},{0,1}};
    float2 xy=p+corner[i]*(full?float2(1):(p+.5f)/16.f);
    return V{float4(xy/8.f*float2(1,-1)+float2(-1,1),(xy.x+.5f*xy.y)/32.f,1),xy};
}
fragment float4 fs(F in [[stage_in]],uint s [[sample_id]]){
    return float4(get_sample_position(s),in.uv.interpolate_at_sample(s)-floor(in.pos.xy));
}
kernel void copyMS(texture2d_ms<float,access::read> tex [[texture(0)]],
    depth2d_ms<float,access::read> z [[texture(1)]], device float4 *out [[buffer(0)]],
    device float *depth [[buffer(1)]],uint2 p [[thread_position_in_grid]]){
    for(uint i=0;i<tex.get_num_samples();i++) {
        out[(p.y*16+p.x)*4+i]=tex.read(p,i);
        depth[(p.y*16+p.x)*4+i]=z.read(p,i);
    }
}
)";
// Start and end with default positions on the same pipeline. Exercise
// every grid coordinate on each axis for every sample, including zero.
static constexpr auto XY = [] {
    std::array<unsigned, 18> patterns{};
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned x = (i + j * 3) & 15u, y = (i * 5 + j * 7) & 15u;
            patterns[i + 1] |= (x | (y << 4)) << (8 * j);
        }
    return patterns;
}();
static bool run(unsigned n, unsigned full) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                 width:16
                                                                height:16
                                                             mipmapped:NO];
    td.textureType = MTLTextureType2DMultisample;
    td.storageMode = MTLStorageModePrivate;
    td.sampleCount = n;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    auto t = [dev newTextureWithDescriptor:td];
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vs"];
    d.fragmentFunction = [lib newFunctionWithName:@"fs"];
    d.colorAttachments[0].pixelFormat = td.pixelFormat;
    d.rasterSampleCount = n;
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    td.pixelFormat = d.depthAttachmentPixelFormat;
    auto z = [dev newTextureWithDescriptor:td];
    auto depthState = [MTLDepthStencilDescriptor new];
    depthState.depthCompareFunction = MTLCompareFunctionAlways;
    depthState.depthWriteEnabled = YES;
    auto ds = [dev newDepthStencilStateWithDescriptor:depthState];
    NSError *error = nil;
    auto pipe = [dev newRenderPipelineStateWithDescriptor:d error:&error];
    auto read = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"copyMS"] error:&error];
    if (!t || !z || !ds || !pipe || !read) {
        NSLog(@"setup %@", error);
        return false;
    }
    constexpr unsigned stride = 16 * 16 * 4 * 16;
    auto results = [dev newBufferWithLength:stride * std::size(XY) options:0];
    auto depth = [dev newBufferWithLength:stride / 4 * std::size(XY) options:0];
    if (!results || !depth)
        return false;
    memset(results.contents, 0xff, results.length);
    memset(depth.contents, 0xff, depth.length);
    auto cb = [queue commandBuffer];
    MTLSamplePosition pts[std::size(XY)][4]{};
    for (unsigned k = 0; k < std::size(XY); k++) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.depthAttachment.texture = z;
        pass.depthAttachment.clearDepth = 1;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        const bool custom = k != 0 && k + 1 != XY.size();
        const bool deferred = custom && k % 3 == 0;
        auto action = custom && k % 2 ? MTLStoreActionCustomSampleDepthStore : MTLStoreActionStore;
        pass.depthAttachment.storeAction = deferred ? MTLStoreActionUnknown : action;
        auto a = pass.colorAttachments[0];
        a.texture = t;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(-1, -1, -1, -1);
        if (custom) {
            for (unsigned j = 0; j < n; j++) {
                unsigned xy = XY[k] >> (8 * j);
                pts[k][j] = MTLSamplePositionMake((xy & 15) / 16.f, ((xy >> 4) & 15) / 16.f);
            }
            [pass setSamplePositions:pts[k] count:n];
        } else {
            [dev getDefaultSamplePositions:pts[k] count:n];
            [pass setSamplePositions:nullptr count:0];
        }
        auto e = [cb renderCommandEncoderWithDescriptor:pass];
        if (!e) {
            NSLog(@"pass %@", cb.error);
            return false;
        }
        [e setRenderPipelineState:pipe];
        [e setDepthStencilState:ds];
        [e setVertexBytes:&full length:sizeof(full) atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:256];
        if (deferred)
            [e setDepthStoreAction:action];
        [e endEncoding];
        auto c = [cb computeCommandEncoder];
        [c setComputePipelineState:read];
        [c setTexture:t atIndex:0];
        [c setTexture:z atIndex:1];
        [c setBuffer:depth offset:k * stride / 4 atIndex:1];
        [c setBuffer:results offset:k * stride atIndex:0];
        [c dispatchThreads:MTLSizeMake(16, 16, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [c endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"GPU %@", cb.error);
        return false;
    }
    bool ok = true;
    for (unsigned k = 0; k < std::size(XY); k++) {
        unsigned bad = 0, wrongPos = 0, wrongPull = 0, wrongZ = 0;
        // Each partial rectangle ends half a grid step after (x,y).
        // A covered sample must satisfy both independent thresholds.
        for (unsigned y = 0; y < 16; y++)
            for (unsigned x = 0; x < 16; x++)
                for (unsigned i = 0; i < n; i++) {
                    const float *v =
                        (const float *)((char *)results.contents + k * stride) + ((y * 16 + x) * 4 + i) * 4;
                    auto p = pts[k][i];
                    bool hit = full || (p.x * 16 <= x && p.y * 16 <= y);
                    const float actualZ = ((const float *)depth.contents)[k * 16 * 16 * 4 + (y * 16 + x) * 4 + i];
                    const float expectZ = hit ? ((x + p.x) + .5f * (y + p.y)) / 32.f : 1.f;
                    if (!(fabsf(actualZ - expectZ) < 1e-5f)) {
                        if (!wrongZ++)
                            printf("depth=%f want=%f ", actualZ, expectZ);
                    }
                    if (hit != (v[0] != -1)) {
                        if (!bad++)
                            printf("edge=(%u,%u) sid=%u hit=%d ", x, y, i, hit);
                        continue;
                    }
                    if (hit) {
                        if (v[0] != p.x || v[1] != p.y) {
                            if (!wrongPos++)
                                printf("pos=(%.4f,%.4f) want=(%.4f,%.4f) ", v[0], v[1], p.x, p.y);
                        }
                        if (!(fabsf(v[2] - p.x) < .003f && fabsf(v[3] - p.y) < .003f)) {
                            if (!wrongPull++)
                                printf("uv=(%.4f,%.4f) want=(%.4f,%.4f) ", v[2], v[3], p.x, p.y);
                        }
                    }
                }
        if (bad || wrongPos || wrongPull || wrongZ) {
            printf("wrong depth=%u ", wrongZ);
            printf("FAIL %ux full=%d pattern=%u coverage=%u pos=%u pull=%u\n", n, full, k, bad, wrongPos,
                   wrongPull);
            ok = false;
        }
    }
    return ok;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        if (!dev.areProgrammableSamplePositionsSupported || !queue)
            return 2;
        lib = [dev newLibraryWithSource:shader options:nil error:&err];
        if (!lib) {
            NSLog(@"MSL %@", err);
            return 2;
        }
        int bad = 0;
        for (unsigned n : {2u, 4u})
            for (unsigned full : {1u, 0u})
                @autoreleasepool {
                    bad += !run(n, full);
                }
        printf("4 cases %d failed\n", bad);
        return bad ? 1 : 0;
    }
}
