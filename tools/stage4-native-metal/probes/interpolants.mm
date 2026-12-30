// SPDX-License-Identifier: MIT
// Compare pull-model results to analytic interpolation on a clipped triangle.
// clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation interpolants.mm -o interpolants
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
constexpr unsigned W = 16;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
// Verify both smooth and screen-linear pull interpolation.
struct V { float4 p [[position]]; float2 a; float2 b; };
struct F { float4 p [[position]];
    interpolant<float2,interpolation::perspective> a;
    interpolant<float2,interpolation::no_perspective> b;
};
vertex V vs(uint i [[vertex_id]]) {
    float2 xy[] = {{0,0},{1,0},{0,1}};
    float w[] = {1.f,.5f,.25f};
    return V{float4(xy[i]*float2(4,-4)+float2(-1,1),.5f,1)*w[i],xy[i],xy[i]};
}
struct Params {float2 offset;uint sid;};
fragment float4 evaluateInterpolants(F in [[stage_in]],constant Params& p [[buffer(0)]]) {
    return float4(in.a.OP,in.b.OP);
}
)";
static id<MTLTexture> target(unsigned n) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                 width:W
                                                                height:W
                                                             mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = n == 1 ? MTLStorageModeShared : MTLStorageModePrivate;
    if (n > 1) {
        td.textureType = MTLTextureType2DMultisample;
        td.sampleCount = n;
    }
    return [dev newTextureWithDescriptor:td];
}
static unsigned failures, total;
struct Params {
    float x, y;
    uint32_t sid, pad;
};
static id<MTLRenderPipelineState> pipeline(NSString *source, unsigned n) {
    // The same MTLFunction must support several pipelines with different sample counts.
    static NSMutableDictionary<NSString *, MTLRenderPipelineDescriptor *> *descs = [NSMutableDictionary dictionary];
    auto d = descs[source];
    NSError *err = nil;
    if (!d) {
        auto opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        auto lib = [dev newLibraryWithSource:source options:opts error:&err];
        if (!lib) {
            NSLog(@"lib %@", err);
            return nil;
        }
        d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"vs"];
        d.fragmentFunction = [lib newFunctionWithName:@"evaluateInterpolants"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        descs[source] = d;
    }
    d.rasterSampleCount = n;
    auto pso = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!pso)
        NSLog(@"pipeline %@", err);
    return pso;
}
static bool render(id<MTLRenderPipelineState> pso, unsigned n, const Params *params, _Float16 *pix) {
    auto src = target(n), dst = n == 1 ? src : target(1);
    if (!pso || !src || !dst)
        return false;
    auto cb = [queue commandBuffer];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto a = pass.colorAttachments[0];
    a.texture = src;
    a.loadAction = MTLLoadActionClear;
    a.clearColor = MTLClearColorMake(0, 0, 0, 0);
    a.storeAction = n == 1 ? MTLStoreActionStore : MTLStoreActionMultisampleResolve;
    if (n > 1)
        a.resolveTexture = dst;
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pso];
    if (params)
        [e setFragmentBytes:params length:sizeof(*params) atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"cb %@", cb.error);
        return false;
    }
    [dst getBytes:pix bytesPerRow:W * 8 fromRegion:MTLRegionMake2D(0, 0, W, W) mipmapLevel:0];
    return true;
}
static bool check(unsigned n, NSString *op) {
    auto pso = pipeline([shader stringByReplacingOccurrencesOfString:@"OP" withString:op], n);
    bool sample = [op containsString:@"sample"], offset = [op containsString:@"offset"];
    MTLSamplePosition pts[4] = {{.5f, .5f}, {.75f, .25f}, {.125f, .875f}, {.8125f, .5625f}};
    if (sample)
        [dev getDefaultSamplePositions:pts count:n];
    for (unsigned i = 0; i < (sample ? n : offset ? 4 : 1); i++) {
        Params params = {pts[i].x, pts[i].y, i, 0};
        _Float16 pix[W * W * 4] = {};
        if (!render(pso, n, &params, pix))
            return false;
        // Unnormalized smooth weights use 1/W = {1,2,4}. The last two channels stay linear.
        float delta[4] = {};
        unsigned bad = 0;
        for (unsigned y = 0; y < W; y++)
            for (unsigned x = 0; x < W; x++) {
                float u = (x + pts[i].x) / (2 * W), v = (y + pts[i].y) / (2 * W), q = 1 + u + 3 * v;
                float want[] = {2 * u / q, 4 * v / q, u, v};
                for (unsigned j = 0; j < 4; j++) {
                    float error = fabsf(pix[(y * W + x) * 4 + j] - want[j]);
                    delta[j] = std::max(delta[j], error);
                    bad += !(error < .001f);
                }
            }
        printf("%s %s x%u i=%u at=%.4f,%.4f first=%g,%g,%g,%g delta=%g,%g,%g,%g bad=%u\n", bad ? "FAIL" : "PASS",
               op.UTF8String, n, i, pts[i].x, pts[i].y, (double)pix[0], (double)pix[1], (double)pix[2],
               (double)pix[3], delta[0], delta[1], delta[2], delta[3], bad);
        fflush(stdout);
        failures += bad != 0;
        total++;
    }
    return true;
}
// Clip two edges and leave one diagonal edge partially covered. Compare
// pull-model and regular interpolation on exactly the same samples.
static NSString *const edgeShader = @R"(
#include <metal_stdlib>
using namespace metal;
// Verify both smooth and screen-linear pull interpolation.
struct V { float4 p [[position]]; float a; half3 b; float c; half3 d; };
struct F { float4 p [[position]];
    interpolant<float,interpolation::perspective> a;
    interpolant<half3,interpolation::no_perspective> b;
    float c [[MODE_perspective]];
    half3 d [[MODE_no_perspective]];
};
vertex V vs(uint i [[vertex_id]]) {
    float2 xy[]={{-1.4f,-1},{1,-.85f},{-.88f,1.3f}};
    float w[]={1.f,.333f,1.5f};
    float a=float(i)*.5f;
    half3 b=half3(i==0,i==1,i==2);
    return V{float4(xy[i]*w[i],.5f*w[i],w[i]),a,b,a,b};
}
fragment float4 evaluateInterpolants(F in [[stage_in]] SAMPLE_ID) {
    float f=abs(in.a.OP-in.c);
    float3 h=abs(float3(in.b.OP)-float3(in.d));
    return float4(f,max(h.x,max(h.y,h.z)),0.0f,1.0f);
}
)";
static bool edge(unsigned n, NSString *mode) {
    bool sample = [mode isEqualToString:@"sample"];
    auto code = [edgeShader stringByReplacingOccurrencesOfString:@"MODE" withString:mode];
    code = [code stringByReplacingOccurrencesOfString:@"SAMPLE_ID"
                                           withString:sample ? @",uint sid [[sample_id]]" : @""];
    code = [code stringByReplacingOccurrencesOfString:@"OP"
                                           withString:[NSString stringWithFormat:@"interpolate_at_%@(%@)", mode,
                                                                                 sample ? @"sid" : @""]];
    _Float16 pix[W * W * 4] = {};
    if (!render(pipeline(code, n), n, nullptr, pix))
        return false;
    unsigned partial = 0, lit = 0, bad = 0;
    float f = 0, h = 0;
    for (unsigned i = 0; i < W * W; i++) {
        float alpha = pix[4 * i + 3];
        lit += alpha > 0;
        partial += alpha > 0 && alpha < 1;
        f = std::max(f, (float)pix[4 * i]);
        h = std::max(h, (float)pix[4 * i + 1]);
        bad += !(pix[4 * i] <= .0001f && pix[4 * i + 1] <= .001f);
    }
    bad += lit < 90 || lit >= 200 || (n > 1 && !partial);
    printf("%s edge %s x%u partial=%u lit=%u f=%g h=%g bad=%u\n", bad ? "FAIL" : "PASS", mode.UTF8String, n,
           partial, lit, f, h, bad);
    fflush(stdout);
    failures += bad != 0;
    total++;
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        for (NSString *op in @[
                 @"interpolate_at_center()", @"interpolate_at_centroid()", @"interpolate_at_offset(p.offset)",
                 @"interpolate_at_sample(p.sid)", @"interpolate_at_offset(get_sample_position(p.sid))"
             ])
            for (unsigned n : {1u, 2u, 4u})
                if (!check(n, op))
                    return 2;
        for (NSString *mode in @[ @"center", @"centroid", @"sample" ])
            for (unsigned n : {1u, 2u, 4u})
                if (!edge(n, mode))
                    return 2;
        printf("%u cases %u failed\n", total, failures);
        return failures ? 1 : 0;
    }
}
