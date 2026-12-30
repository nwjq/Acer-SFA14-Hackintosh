// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -O2 -fobjc-arc barycentric.mm -framework Foundation -framework Metal -o barycentric
// Compare the fragment built-in with interpolation of the three basis vectors.
// Run with NATIVE_METAL_SINGLE_SAMPLE=0 on X1E to exercise hardware MSAA.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <array>
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static int failures, count;

static bool done(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    NSLog(@"Command buffer failed %@", cb.error);
    return false;
}
static id<MTLLibrary> library(NSString *source) {
    static NSMutableDictionary *libs = [NSMutableDictionary dictionary];
    if (libs[source])
        return libs[source];
    NSError *error = nil;
    auto opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_1;
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:opts error:&error];
    if (!lib)
        NSLog(@"MSL %@", error);
    if (lib)
        libs[source] = lib;
    return lib;
}

constexpr unsigned W = 64;
using Image = std::array<uint8_t, W * W * 4>;
static id<MTLTexture> target(unsigned samples) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                width:W
                                                               height:W
                                                            mipmapped:NO];
    d.storageMode = samples == 1 ? MTLStorageModeShared : MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget;
    if (samples > 1) {
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = samples;
    }
    return [dev newTextureWithDescriptor:d];
}
static bool test(NSString *interp, unsigned samples, unsigned shape) {
    auto code = [NSString
        stringWithFormat:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "struct V {float4 pos [[position]]; float3 weights [[%@]];};\n"
             "struct I {float3 weights [[%@]]; float3 b [[barycentric_coord, %@]];};\n"
             "struct O {float4 got [[color(0)]];float4 expected [[color(1)]];};\n"
             "vertex V vs(uint i [[vertex_id]], constant uint& shape [[buffer(0)]]){"
             "float2 xy[]={float2(-.75,-.75),float2(.875,-.625),float2(-.375,.875)};"
             "float2 p=xy[i]; if(shape==1)p.x=-p.x;if(shape==2)p*=1.75;if(shape==5)p=p.yx;"
             "float w=shape>=4?1.:0.75+float(i)*0.5;return V{float4(p*w,0.5*w,w),float3(i==0,i==1,i==2)};}"
             "fragment O fsBarycentric(I f [[stage_in]]){return O{float4(f.b,1),float4(f.weights%@,1)};}",
            interp, interp, interp,
            shape == 3   ? @".zxy"
            : shape == 5 ? @".yxz"
                         : @""];
    auto lib = library(code);
    if (!lib)
        return false;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vs"];
    d.fragmentFunction = [lib newFunctionWithName:@"fsBarycentric"];
    if (!d.vertexFunction || !d.fragmentFunction)
        return false;
    d.rasterSampleCount = samples;
    for (unsigned i = 0; i < 2; i++)
        d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError *err = nil;
    auto p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) {
        NSLog(@"PSO %@", err);
        return false;
    }
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    id<MTLTexture> textures[] = {target(1), target(1)};
    for (unsigned i = 0; i < 2; i++) {
        auto a = pass.colorAttachments[i];
        a.texture = samples == 1 ? textures[i] : target(samples);
        a.loadAction = MTLLoadActionClear;
        a.clearColor = MTLClearColorMake(0, 0, 0, 0);
        a.storeAction = samples == 1 ? MTLStoreActionStore : MTLStoreActionMultisampleResolve;
        if (samples > 1)
            a.resolveTexture = textures[i];
    }
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [e setVertexBytes:&shape length:4 atIndex:0];
    if (shape == 3 || shape == 5) {
        uint16_t order[] = {2, 0, 1};
        if (shape == 5) {
            order[0] = 1;
            order[2] = 2;
        }
        auto idx = [dev newBufferWithBytes:order length:sizeof(order) options:MTLResourceStorageModeShared];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                      indexCount:3
                       indexType:MTLIndexTypeUInt16
                     indexBuffer:idx
               indexBufferOffset:0];
    } else
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    if (!done(cb))
        return false;
    Image im[2] = {};
    for (unsigned i = 0; i < 2; i++)
        [textures[i] getBytes:im[i].data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, W) mipmapLevel:0];
    unsigned bad = 0, mx = 0, lit = 0;
    unsigned partial = 0;
    for (size_t k = 3; k < im[0].size(); k += 4)
        partial += im[0][k] > 0 && im[0][k] < 255;
    printf("partial=%u ", partial);
    for (size_t i = 0; i < im[0].size(); i++) {
        unsigned diff = std::abs(int(im[0][i]) - int(im[1][i]));
        // Compare interiors within one UNorm step. Centroid and sample
        // interpolation near a primitive boundary can differ even on M1 Pro.
        unsigned x = (i / 4) % W, y = i / (W * 4);
        bool edge = false;
        if (samples > 1 && ![interp hasPrefix:@"center_"]) {
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    unsigned u = x + dx, v = y + dy;
                    if (u < W && v < W && im[0][4 * (u + v * W) + 3] != 255)
                        edge = true;
                }
        }
        bad += diff > (edge ? 3 : 1);
        mx = std::max(mx, diff);
        lit += (i % 4 == 3 && im[0][i] == 255);
    }
    auto a = &im[0][4 * (40 * W + 31)], b = &im[1][4 * (40 * W + 31)];
    printf("%s x%u shape=%u lit=%u delta=%u bad=%u got=%u,%u,%u expected=%u,%u,%u\n", interp.UTF8String, samples,
           shape, lit, mx, bad, a[0], a[1], a[2], b[0], b[1], b[2]);
    fflush(stdout);
    return lit > 1000 && !bad && (samples == 1 ? partial == 0 : partial > 0);
}
// No user-defined varyings. Check both triangles in a strip against
// their ordered analytic weights, including pixels on the shared diagonal.
static bool strip() {
    auto lib = library(@"#include <metal_stdlib>\nusing namespace metal;"
                        "vertex float4 square(uint i [[vertex_id]]){float2 "
                        "p[]={float2(-1,-1),float2(1,-1),float2(-1,1),float2(1,1)};return float4(p[i],0.5,1);}"
                        "fragment float4 weights(float3 b [[barycentric_coord]]) {return float4(b,1);}");
    if (!lib)
        return false;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"square"];
    d.fragmentFunction = [lib newFunctionWithName:@"weights"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError *err = nil;
    auto pipe = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!pipe) {
        NSLog(@"strip %@", err);
        return false;
    }
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto out = target(1);
    auto a = pass.colorAttachments[0];
    a.texture = out;
    a.loadAction = MTLLoadActionClear;
    a.storeAction = MTLStoreActionStore;
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipe];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [e endEncoding];
    if (!done(cb))
        return false;
    Image im = {};
    [out getBytes:im.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, W) mipmapLevel:0];
    unsigned bad = 0;
    for (unsigned y = 0; y < W; y++)
        for (unsigned x = 0; x < W; x++) {
            double u = (x + 0.5) / W, v = 1 - (y + 0.5) / W;
            double expected[] = {x < y ? 1 - u - v : 1 - v, x < y ? u : u + v - 1, x < y ? v : 1 - u, 1};
            for (unsigned k = 0; k < 4; k++)
                bad += std::abs(im[4 * (y * W + x) + k] - std::round(255 * expected[k])) > 1;
        }
    printf("strip bad=%u\n", bad);
    return bad == 0;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        if (!queue)
            return 2;
        ++count;
        if (!strip())
            ++failures;
        for (NSString *mode in @[
                 @"center_perspective", @"center_no_perspective", @"centroid_perspective",
                 @"centroid_no_perspective", @"sample_perspective", @"sample_no_perspective"
             ])
            for (unsigned s : {1u, 2u, 4u})
                if ([dev supportsTextureSampleCount:s])
                    for (unsigned shape = 0; shape < 6; shape++)
                        @autoreleasepool {
                            ++count;
                            if (!test(mode, s, shape))
                                failures++;
                        }
        printf("%d cases, %d failed\n", count, failures);
        return failures ? 1 : 0;
    }
}
