// SPDX-License-Identifier: MIT
// GPU time of single-sample passes in the shapes that apps draw, with a checksum. Run it with NATIVE_METAL_TILE_SINGLE=0, 1
// and 2 to compare system memory, the driver's choice and GMEM. Arguments: [frames] [name].
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
struct D { float4 rect; float4 color; float z; };
struct Out { float4 pos [[position]]; float4 color; float2 uv; };
vertex Out rects(uint i [[vertex_id]], constant D &d [[buffer(0)]]) {
    const float2 c(i & 1, (i >> 1) & 1);
    return {float4(mix(d.rect.xy, d.rect.zw, c), d.z, 1), d.color, c};
}
vertex Out disc(uint i [[vertex_id]], constant D &d [[buffer(0)]]) {
    const float a = float(i / 3 + (i % 3 == 2)) / 24. * 6.2831853;
    const float2 c = i % 3 ? float2(cos(a), sin(a)) : float2(0);
    return {float4(d.rect.xy + c * d.rect.zw, d.z, 1), d.color * (0.5 + 0.5 * float(i % 3) / 2), c};
}
kernel void ruler(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint h = i;
    for (uint k = 0; k < 600; ++k) h = h * 1664525u + (h >> 7) + 1013904223u;
    out[i & 255] = h;
}
fragment float4 paint(Out in [[stage_in]]) { return in.color; }
fragment float4 heavy(Out in [[stage_in]]) {
    float4 c = in.color;
    for (int i = 0; i < 24; ++i) c = fract(c * 1.37f + c.yzwx * 0.61f + 0.013f);
    return c;
}
fragment float4 textured(Out in [[stage_in]], texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::repeat);
    return in.color * t.sample(s, in.uv);
}
)msl";
struct D { float rect[4], color[4], z, pad[3]; };
struct Shape { const char *name; int w, h; MTLPixelFormat color, depth; int full, partial, rects, discs; bool load, blend, tex; };
int main(int argc, char **argv) {
    @autoreleasepool {
        const int frames = argc > 1 ? atoi(argv[1]) : 6;
        const char *only = argc > 2 ? argv[2] : "";
        const auto b8 = MTLPixelFormatBGRA8Unorm, f16 = MTLPixelFormatRGBA16Float, none = MTLPixelFormatInvalid,
                   z32 = MTLPixelFormatDepth32Float, z32s8 = MTLPixelFormatDepth32Float_Stencil8;
        const Shape shapes[] = {
            {"layers-3", 2560, 1600, b8, none, 3, 0, 0, 0, false, true, false},
            {"layers-8", 2560, 1600, b8, none, 8, 0, 0, 0, false, true, false},
            {"layers-16", 2560, 1600, b8, none, 16, 0, 0, 0, false, true, false},
            {"layers-8-load", 2560, 1600, b8, none, 8, 0, 0, 0, true, true, false},
            {"layers-8-tex", 2560, 1600, b8, none, 8, 0, 0, 0, false, true, true},
            {"layers-8-hdr", 2560, 1600, f16, none, 8, 0, 0, 0, false, true, false},
            {"layers-3-hdr", 2560, 1600, f16, none, 3, 0, 0, 0, false, true, false},
            {"layers-4k-8", 3840, 2160, b8, none, 8, 0, 0, 0, false, true, false},
            {"opaque-8", 2560, 1600, b8, none, 8, 0, 0, 0, false, false, false},
            {"quarter-16", 2560, 1600, b8, none, 0, 16, 0, 0, false, true, false},
            {"quarter-16-load", 2560, 1600, b8, none, 0, 16, 0, 0, true, true, false},
            {"discs-600", 2560, 1600, b8, z32, 0, 0, 0, 600, false, false, false},
            {"discs-600-s8", 2560, 1600, b8, z32s8, 0, 0, 0, 600, false, false, false},
            {"discs-600-blend", 2560, 1600, b8, none, 0, 0, 0, 600, false, true, false},
            {"depth-only-clear", 2560, 1600, b8, z32, 0, 0, 1, 0, false, false, false},
            {"depth-only-clear-s8", 2560, 1600, b8, z32s8, 0, 0, 1, 0, false, false, false},
            {"big-discs-200-s8", 2560, 1600, b8, z32s8, 0, 0, 0, -200, false, false, false},
            {"big-discs-200", 2560, 1600, b8, z32, 0, 0, 0, -200, false, false, false},
            {"big-discs-200-blend", 2560, 1600, b8, z32, 0, 0, 0, -200, false, true, false},
            {"ui-150-load", 2560, 1600, b8, none, 0, 0, 150, 0, true, true, true},
            {"ui-150-clear", 2560, 1600, b8, none, 0, 0, 150, 0, false, true, true},
            {"ui-page", 2560, 1600, b8, none, 2, 0, 150, 0, false, true, true},
            {"mesh-1m", 2560, 1600, b8, z32, 0, 0, 0, 14000, false, false, false},
            {"mesh-200k", 2560, 1600, b8, z32, 0, 0, 0, 2800, false, false, false},
            {"mesh-1m-load", 2560, 1600, b8, z32, 0, 0, 0, 14000, true, false, false},
            {"few-3-clear", 2560, 1600, b8, none, 0, 0, 3, 0, false, true, true},
            {"few-3-hdr", 2560, 1600, f16, none, 0, 0, 3, 0, false, true, true},
            {"ui-150-hdr", 2560, 1600, f16, none, 0, 0, 150, 0, false, true, true},
            {"ui-1500-load", 2560, 1600, b8, none, 0, 0, 1500, 0, true, true, true},
            {"window-1600", 1600, 1200, b8, none, 1, 0, 40, 0, false, true, true},
            {"window-1600-hdr", 1600, 1200, f16, none, 1, 0, 40, 0, false, true, true},
            {"window-1100-hdr", 1100, 800, f16, none, 1, 0, 40, 0, false, true, true},
            {"front-200", 2560, 1600, b8, z32, 0, 0, 0, -200, false, false, false},
            {"back-200", 2560, 1600, b8, z32, 0, 0, 0, -200, false, false, false},
            {"front-200-heavy", 2560, 1600, b8, z32, 0, 0, 0, -200, false, false, false},
            {"back-200-heavy", 2560, 1600, b8, z32, 0, 0, 0, -200, false, false, false},
            {"4x-back-200", 2560, 1600, b8, z32s8, 0, 0, 0, -200, false, false, false},
            {"4x-big-discs-200", 2560, 1600, b8, z32s8, 0, 0, 0, -200, false, false, false},
            {"4x-big-discs-heavy", 2560, 1600, b8, z32s8, 0, 0, 0, -200, false, false, false},
            {"4x-discs-600", 2560, 1600, b8, z32s8, 0, 0, 0, 600, false, false, false},
            {"4x-discs-600-blend", 2560, 1600, b8, z32s8, 0, 0, 0, 600, false, true, false},
            {"small-target", 800, 600, b8, none, 8, 0, 0, 0, false, true, false},
        };
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(source) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        auto pt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:256 height:256 mipmapped:NO];
        id<MTLTexture> pattern = [dev newTextureWithDescriptor:pt];
        std::vector<uint32_t> px(256 * 256);
        for (size_t i = 0; i < px.size(); ++i) px[i] = 0xFF808080u + uint32_t(i * 2654435761u % 64) * 0x010101u;
        [pattern replaceRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0 withBytes:px.data() bytesPerRow:1024];
        // A kernel of fixed work before each frame measures the clock, which changes by a factor of two. Times are scaled to 1 GHz
        // or so: the clock at which the kernel takes 0.4 ms.
        id<MTLComputePipelineState> ruler = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ruler"] error:nil];
        id<MTLBuffer> scratch = [dev newBufferWithLength:1024 options:MTLResourceStorageModePrivate];
        for (const Shape &s : shapes) {
            if (!strstr(s.name, only)) continue;
            const bool multi = !strncmp(s.name, "4x-", 3); // four samples, resolved
            id<MTLRenderPipelineState> pso[2];
            for (int k = 0; k < 2; ++k) {
                auto pd = [MTLRenderPipelineDescriptor new];
                pd.vertexFunction = [lib newFunctionWithName:k ? @"disc" : @"rects"];
                pd.fragmentFunction = [lib newFunctionWithName:s.tex ? @"textured" : strstr(s.name, "heavy") ? @"heavy" : @"paint"];
                auto ca = pd.colorAttachments[0];
                ca.pixelFormat = s.color;
                if (s.blend) {
                    ca.blendingEnabled = YES;
                    ca.sourceRGBBlendFactor = ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
                    ca.destinationRGBBlendFactor = ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                }
                pd.depthAttachmentPixelFormat = s.depth;
                pd.rasterSampleCount = multi ? 4 : 1;
                if (s.depth == z32s8) pd.stencilAttachmentPixelFormat = s.depth;
                pso[k] = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
                if (!pso[k]) { NSLog(@"%@", error); return 2; }
            }
            auto dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionLess; dd.depthWriteEnabled = !s.blend;
            id<MTLDepthStencilState> ds = [dev newDepthStencilStateWithDescriptor:dd];
            auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:s.color width:s.w height:s.h mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; td.storageMode = MTLStorageModePrivate;
            id<MTLTexture> target = [dev newTextureWithDescriptor:td], zs = nil;
            if (s.depth != none) { td.pixelFormat = s.depth; td.usage = MTLTextureUsageRenderTarget; zs = [dev newTextureWithDescriptor:td]; }
            id<MTLTexture> samples = nil;
            if (multi) {
                td.textureType = MTLTextureType2DMultisample; td.sampleCount = 4; td.usage = MTLTextureUsageRenderTarget;
                zs = [dev newTextureWithDescriptor:td];
                td.pixelFormat = s.color;
                samples = [dev newTextureWithDescriptor:td];
            }
            const NSUInteger row = s.w * (s.color == f16 ? 8 : 4);
            id<MTLBuffer> out = [dev newBufferWithLength:row * s.h options:MTLResourceStorageModeShared];
            std::vector<double> ms;
            NSMutableArray<id<MTLCommandBuffer>> *sent = [NSMutableArray array]; // back to back, so that the clock stays up
            for (int f = -2; f < frames; ++f) {
                id<MTLCommandBuffer> tick = [queue commandBuffer];
                id<MTLComputeCommandEncoder> c = [tick computeCommandEncoder];
                [c setComputePipelineState:ruler]; [c setBuffer:scratch offset:0 atIndex:0];
                [c dispatchThreads:MTLSizeMake(262144, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [c endEncoding]; [tick commit]; [sent addObject:tick];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                auto a = rp.colorAttachments[0];
                a.texture = target; a.loadAction = s.load && f > -2 ? MTLLoadActionLoad : MTLLoadActionClear;
                a.clearColor = MTLClearColorMake(0.2, 0.3, 0.4, 1); a.storeAction = MTLStoreActionStore;
                if (multi) { a.texture = samples; a.resolveTexture = target; a.storeAction = MTLStoreActionMultisampleResolve; }
                if (zs) {
                    rp.depthAttachment.texture = zs; rp.depthAttachment.loadAction = MTLLoadActionClear; rp.depthAttachment.clearDepth = 1;
                    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
                    if (s.depth == z32s8) { rp.stencilAttachment.texture = zs; rp.stencilAttachment.loadAction = MTLLoadActionClear; rp.stencilAttachment.storeAction = MTLStoreActionDontCare; }
                }
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                if (zs) [e setDepthStencilState:ds];
                [e setFragmentTexture:pattern atIndex:0];
                uint32_t seed = 9;
                auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return float(seed >> 8) / float(1 << 24); };
                float order = 0; // the nearest first, or last
                auto draw = [&](float x0, float y0, float x1, float y1, bool round) {
                    const float alpha = s.blend ? 0.3f : 1.0f;
                    D d{{x0, y0, x1, y1}, {rnd() * alpha, rnd() * alpha, rnd() * alpha, alpha}, order ? order : rnd() * 0.9f + 0.05f};
                    [e setVertexBytes:&d length:sizeof d atIndex:0];
                    if (round) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:72];
                    else [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                };
                [e setRenderPipelineState:pso[0]];
                for (int i = 0; i < s.full; ++i) draw(-1, -1, 1, 1, false);
                for (int i = 0; i < s.partial; ++i) draw(-0.5f, -0.5f, 0.5f, 0.5f, false);
                for (int i = 0; i < s.rects; ++i) { // rows of labels and icons, a tenth of the target
                    const float x = rnd() * 1.8f - 1, y = rnd() * 1.9f - 1;
                    draw(x, y, x + 0.02f + rnd() * 0.12f, y + 0.02f + rnd() * 0.04f, false);
                }
                if (s.discs) [e setRenderPipelineState:pso[1]];
                for (int i = 0; i < abs(s.discs); ++i) {
                    if (!strncmp(s.name, "front", 5)) order = 0.05f + i * 0.004f;
                    if (strstr(s.name, "back")) order = 0.95f - i * 0.004f;
                    const float size = s.discs < 0 ? 0.3f + rnd() * 0.4f : 0.03f + rnd() * 0.09f;
                    draw(rnd() * 2 - 1, rnd() * 2 - 1, size * 0.625f, size, true);
                }
                [e endEncoding];
                [cb commit];
                [sent addObject:cb];
                if (f < 0) [cb waitUntilCompleted];
            }
            double before = 0, tick = 0, raw = 0; // time from one end to the next: no queueing in it
            for (NSUInteger i = 0; i < sent.count; ++i) {
                id<MTLCommandBuffer> cb = sent[i];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%s %@", s.name, cb.error); return 3; }
                const double t = (cb.GPUEndTime - std::max(before, cb.GPUStartTime)) * 1e3;
                before = cb.GPUEndTime;
                if (i % 2 == 0) { tick = t; continue; }
                if (i >= 4) { ms.push_back(t / tick * 0.4); raw += t; }
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(s.w, s.h, 1)
                      toBuffer:out destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * s.h];
            [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint64_t sum = 1469598103934665603ull;
            for (NSUInteger i = 0; i < row / 4 * s.h; ++i) sum = (sum ^ ((const uint32_t *)out.contents)[i]) * 1099511628211ull;
            std::sort(ms.begin(), ms.end());
            printf("%-20s %7.3f ms (min %.3f) sum %016llx raw %.3f\n", s.name, ms[ms.size() / 2], ms[0], sum, raw / ms.size());
            fflush(stdout);
        }
    }
}
