// SPDX-License-Identifier: MIT
// The passes of a WebGL page: 600 small turning discs with depth and stencil, as local web test pages draw them, and the ways
// ANGLE ends such a frame. GPU time against one sample, and a checksum of the picture. Arguments: [frames] [name].
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
struct U { float4 u; float a; };
struct Out { float4 pos [[position]]; float3 v; };
vertex Out vs(uint i [[vertex_id]], constant U &u [[buffer(19)]]) {
    float f = float(i / 3) / 24. * 6.2831853, k = float(i % 3);
    float2 q = k < .5 ? float2(0) : float2(cos(f + (k - 1.) * .2618), sin(f + (k - 1.) * .2618));
    float s = sin(u.a), o = cos(u.a);
    q = float2x2(float2(o, s), float2(-s, o)) * q;
    return {float4(u.u.xy + q * float2(0.6, 1) * u.u.w, u.u.z * 0.5 + 0.5, 1), .5 + .5 * cos(u.u.z * float3(9, 13, 17) + k)};
}
fragment float4 fs(Out in [[stage_in]]) { return float4(in.v, 1); }
)msl";
struct U { float u[4], a, pad[3]; };
enum End { Resolve, KeepAndResolve, SecondPass, SplitDepthKept, ThreePasses };
int main(int argc, char **argv) {
    @autoreleasepool {
        const int frames = argc > 1 ? atoi(argv[1]) : 4;
        const char *only = argc > 2 ? argv[2] : "";
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(source) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const struct { const char *name; End end; MTLPixelFormat depth; } cases[] = {
            {"resolve", Resolve, MTLPixelFormatDepth32Float},
            {"resolve-d32s8", Resolve, MTLPixelFormatDepth32Float_Stencil8},
            {"keep-resolve-d32s8", KeepAndResolve, MTLPixelFormatDepth32Float_Stencil8},
            {"second-pass-d32s8", SecondPass, MTLPixelFormatDepth32Float_Stencil8},
            {"depth-kept-d32s8", SplitDepthKept, MTLPixelFormatDepth32Float_Stencil8},
            // Maps: the scene, a few more draws in a pass of their own, then an empty pass that resolves.
            {"three-passes-d32s8", ThreePasses, MTLPixelFormatDepth32Float_Stencil8},
            {"three-passes-fences", ThreePasses, MTLPixelFormatDepth32Float_Stencil8},
        };
        const int w = 2880, h = 1704;
        id<MTLFence> fence = [dev newFence];
        for (auto &c : cases) {
            if (!strstr(c.name, only)) continue;
            const bool stencil = c.depth == MTLPixelFormatDepth32Float_Stencil8;
            const bool fences = strstr(c.name, "fences") != nullptr;
            double one = 0;
            for (int samples : {1, 4}) {
                auto pd = [MTLRenderPipelineDescriptor new];
                pd.vertexFunction = [lib newFunctionWithName:@"vs"];
                pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
                pd.rasterSampleCount = samples;
                pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
                pd.depthAttachmentPixelFormat = c.depth;
                if (stencil) pd.stencilAttachmentPixelFormat = c.depth;
                id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
                auto dd = [MTLDepthStencilDescriptor new];
                dd.depthCompareFunction = MTLCompareFunctionLess; dd.depthWriteEnabled = YES;
                id<MTLDepthStencilState> ds = [dev newDepthStencilStateWithDescriptor:dd];
                auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
                td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; td.storageMode = MTLStorageModePrivate;
                id<MTLTexture> target = [dev newTextureWithDescriptor:td], color = target;
                if (samples > 1) { td.textureType = MTLTextureType2DMultisample; td.sampleCount = samples; color = [dev newTextureWithDescriptor:td]; }
                td.pixelFormat = c.depth; td.usage = MTLTextureUsageRenderTarget;
                id<MTLTexture> zs = [dev newTextureWithDescriptor:td];
                id<MTLBuffer> out = [dev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
                std::vector<double> ms;
                for (int f = 0; f < frames; ++f) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    const bool split = samples > 1 && c.end >= SecondPass;
                    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    auto a = rp.colorAttachments[0];
                    a.texture = color; a.loadAction = MTLLoadActionClear; a.clearColor = MTLClearColorMake(.05, .05, .08, 1);
                    a.storeAction = samples == 1 || split ? MTLStoreActionStore
                        : c.end == Resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStoreAndMultisampleResolve;
                    if (samples > 1 && !split) a.resolveTexture = target;
                    auto keep = c.end == Resolve ? MTLStoreActionDontCare : MTLStoreActionStore;
                    rp.depthAttachment.texture = zs; rp.depthAttachment.loadAction = MTLLoadActionClear; rp.depthAttachment.clearDepth = 1;
                    rp.depthAttachment.storeAction = keep;
                    if (stencil) { rp.stencilAttachment.texture = zs; rp.stencilAttachment.loadAction = MTLLoadActionClear; rp.stencilAttachment.storeAction = keep; }
                    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                    [e setRenderPipelineState:pso]; [e setDepthStencilState:ds];
                    auto R = [](double i) { double x = sin(i * 127.1) * 43758.5453; return x - floor(x); };
                    for (int i = 0; i < 600; ++i) {
                        if (i == 595 && split && c.end == ThreePasses) {
                            if (fences) [e updateFence:fence afterStages:MTLRenderStageFragment];
                            [e endEncoding];
                            MTLRenderPassDescriptor *r3 = [rp copy];
                            r3.colorAttachments[0].loadAction = MTLLoadActionLoad;
                            r3.depthAttachment.loadAction = MTLLoadActionLoad;
                            r3.stencilAttachment.loadAction = MTLLoadActionLoad;
                            e = [cb renderCommandEncoderWithDescriptor:r3];
                            if (fences) [e waitForFence:fence beforeStages:MTLRenderStageVertex];
                            [e setRenderPipelineState:pso]; [e setDepthStencilState:ds];
                        }
                        U u{{float(R(i) * 2 - 1), float(R(i + 999) * 2 - 1), float(R(i + 5555) * 1.8 - .9), float(.05 + .12 * R(i + 77))}, float(i)};
                        [e setVertexBytes:&u length:sizeof(u) atIndex:19];
                        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:72];
                    }
                    if (split && fences) [e updateFence:fence afterStages:MTLRenderStageFragment];
                    [e endEncoding];
                    if (split) {
                        auto r2 = [MTLRenderPassDescriptor renderPassDescriptor];
                        r2.colorAttachments[0].texture = color; r2.colorAttachments[0].resolveTexture = target;
                        r2.colorAttachments[0].loadAction = MTLLoadActionLoad;
                        r2.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
                        if (c.end >= SplitDepthKept) {
                            r2.depthAttachment.texture = zs; r2.depthAttachment.loadAction = MTLLoadActionLoad; r2.depthAttachment.storeAction = MTLStoreActionStore;
                            r2.stencilAttachment.texture = zs; r2.stencilAttachment.loadAction = MTLLoadActionLoad; r2.stencilAttachment.storeAction = MTLStoreActionStore;
                        }
                        e = [cb renderCommandEncoderWithDescriptor:r2];
                        if (fences) { [e waitForFence:fence beforeStages:MTLRenderStageVertex]; [e updateFence:fence afterStages:MTLRenderStageFragment]; }
                        [e endEncoding];
                    }
                    [cb commit]; [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 3; }
                    ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
                [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                          toBuffer:out destinationOffset:0 destinationBytesPerRow:w * 4 destinationBytesPerImage:w * h * 4];
                [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
                uint64_t sum = 1469598103934665603ull;
                for (int i = 0; i < w * h; ++i) sum = (sum ^ ((const uint32_t *)out.contents)[i]) * 1099511628211ull;
                std::sort(ms.begin(), ms.end());
                const double mid = ms[ms.size() / 2];
                if (samples == 1) one = mid;
                printf("%-20s %dx %6.2f ms (min %.2f) x%.2f sum %016llx\n", c.name, samples, mid, ms[0], mid / one, sum);
                fflush(stdout);
            }
        }
    }
}
