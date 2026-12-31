// SPDX-License-Identifier: MIT
// Random depth, stencil, blend and discard state in passes that are large enough for tiles. Prints a checksum of every target of
// every case: runs with NATIVE_METAL_GMEM_LRZ=0 and 1, or in system memory (NATIVE_METAL_TILE_SINGLE=0), have to agree.
// Arguments: [first seed] [count] [samples: 1, 4, or 0 for both].
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
static const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
struct D { float4 a, b, c, color; float cut; float shift; };
struct Out { float4 pos [[position]]; float4 color; float2 uv; };
vertex Out v(uint i [[vertex_id]], constant D &d [[buffer(0)]]) {
    const float4 p = i == 0 ? d.a : i == 1 ? d.b : i == 2 ? d.c : float4(d.b.xyz + d.c.xyz - d.a.xyz, 1);
    return {float4(p.xyz, 1), d.color, float2(i & 1, i >> 1)};
}
struct F1 { float4 c0 [[color(0)]]; };
struct F2 { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
struct FZ { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float z [[depth(any)]]; };
fragment F2 plain(Out in [[stage_in]]) { return {in.color, in.color.yzxw}; }
fragment F1 one(Out in [[stage_in]]) { return {in.color}; }
fragment F2 cut(Out in [[stage_in]], constant D &d [[buffer(0)]]) {
    if (fract(in.uv.x * 7) + fract(in.uv.y * 5) < d.cut) discard_fragment();
    return {in.color, in.color.zxyw};
}
fragment FZ deep(Out in [[stage_in]], constant D &d [[buffer(0)]]) { return {in.color, in.color.zyxw, in.pos.z + d.shift}; }
)msl";
struct D { float a[4], b[4], c[4], color[4], cut, shift, pad[2]; };
struct Rng {
    uint64_t s;
    uint32_t n() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s >> 16); }
    int r(int a, int b) { return a + int(n() % uint32_t(b - a + 1)); }
    bool p(int pct) { return int(n() % 100) < pct; }
    float f(float a, float b) { return a + (b - a) * float(n() & 0xFFFF) / 65535.f; }
};
int main(int argc, char **argv) {
    @autoreleasepool {
        const int first = argc > 1 ? atoi(argv[1]) : 1, count = argc > 2 ? atoi(argv[2]) : 30, only = argc > 3 ? atoi(argv[3]) : 0;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(source) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        std::map<uint32_t, id<MTLRenderPipelineState>> made;
        const MTLPixelFormat color = MTLPixelFormatRGBA8Unorm;
        uint64_t all = 0;
        for (int seed = first; seed < first + count; ++seed) @autoreleasepool {
            Rng R{uint64_t(seed) * 0x9E3779B97F4A7C15ull | 1};
            for (int k = 0; k < 8; ++k) R.n();
            const int samples = only ? only : R.p(50) ? 4 : 1;
            const bool s8 = R.p(60), kept = R.p(50), up = R.p(25);
            const int w = samples == 4 ? 1400 : 2200, h = samples == 4 ? 900 : 1500, draws = R.r(6, 70);
            const MTLPixelFormat zf = s8 ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatDepth32Float;
            auto texture = [&](MTLPixelFormat f, int n) {
                auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
                d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; d.storageMode = MTLStorageModePrivate;
                if (n > 1) { d.textureType = MTLTextureType2DMultisample; d.sampleCount = n; }
                return [dev newTextureWithDescriptor:d];
            };
            id<MTLTexture> c[2] = {texture(color, 1), texture(color, 1)}, m[2] = {nil, nil}, z = texture(zf, samples);
            if (samples > 1) { m[0] = texture(color, samples); m[1] = texture(color, samples); }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            for (int k = 0; k < 2; ++k) {
                auto a = rp.colorAttachments[k];
                a.texture = samples > 1 ? m[k] : c[k]; a.loadAction = MTLLoadActionClear; a.clearColor = MTLClearColorMake(0.1, 0.2, 0.3, 1);
                a.storeAction = samples > 1 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
                if (samples > 1) a.resolveTexture = c[k];
            }
            const auto keep = kept && samples == 1 ? MTLStoreActionStore : MTLStoreActionDontCare;
            rp.depthAttachment.texture = z; rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.clearDepth = up ? 0 : 1; rp.depthAttachment.storeAction = keep;
            if (s8) { rp.stencilAttachment.texture = z; rp.stencilAttachment.loadAction = MTLLoadActionClear; rp.stencilAttachment.clearStencil = 3; rp.stencilAttachment.storeAction = keep; }
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
            const int odd = R.p(50) ? 3 : 15; // half of the cases seldom leave the plain state, so that LRZ lasts
            for (int i = 0; i < draws; ++i) {
                const int shader = R.p(odd) ? R.r(1, 3) : 0;
                const bool blend = R.p(odd), coverage = samples > 1 && R.p(odd / 2);
                const int mask = R.p(odd) ? R.r(0, 3) : 3; // which halves of the targets are written
                const uint32_t key = shader | blend << 2 | mask << 3 | s8 << 5 | (samples > 1) << 6 | coverage << 7;
                if (!made[key]) {
                    auto pd = [MTLRenderPipelineDescriptor new];
                    static const char *const names[] = {"plain", "one", "cut", "deep"};
                    pd.vertexFunction = [lib newFunctionWithName:@"v"]; pd.fragmentFunction = [lib newFunctionWithName:@(names[shader])];
                    pd.rasterSampleCount = samples; pd.alphaToCoverageEnabled = coverage;
                    pd.depthAttachmentPixelFormat = zf; if (s8) pd.stencilAttachmentPixelFormat = zf;
                    for (int k = 0; k < 2; ++k) {
                        auto a = pd.colorAttachments[k];
                        a.pixelFormat = color;
                        a.writeMask = shader == 1 && k == 1 ? MTLColorWriteMaskNone : mask == 3 ? MTLColorWriteMaskAll : mask == 0 ? MTLColorWriteMaskNone
                                    : mask == 1 ? MTLColorWriteMaskRed | MTLColorWriteMaskGreen : k ? MTLColorWriteMaskNone : MTLColorWriteMaskAll;
                        a.blendingEnabled = blend;
                        a.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha; a.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    }
                    made[key] = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
                    if (!made[key]) { NSLog(@"%@", error); return 2; }
                }
                [e setRenderPipelineState:made[key]];
                auto dd = [MTLDepthStencilDescriptor new];
                static const MTLCompareFunction less[] = {MTLCompareFunctionLess, MTLCompareFunctionLessEqual}, more[] = {MTLCompareFunctionGreater, MTLCompareFunctionGreaterEqual};
                dd.depthCompareFunction = R.p(odd) ? MTLCompareFunction(R.r(0, 7)) : (up ? more : less)[R.r(0, 1)];
                dd.depthWriteEnabled = !R.p(20);
                if (s8 && R.p(odd * 2)) {
                    for (int side = 0; side < 2; ++side) {
                        auto s = [MTLStencilDescriptor new];
                        s.stencilCompareFunction = R.p(50) ? MTLCompareFunctionAlways : MTLCompareFunction(R.r(0, 7));
                        s.stencilFailureOperation = R.p(70) ? MTLStencilOperationKeep : MTLStencilOperation(R.r(0, 7));
                        s.depthFailureOperation = R.p(70) ? MTLStencilOperationKeep : MTLStencilOperation(R.r(0, 7));
                        s.depthStencilPassOperation = MTLStencilOperation(R.r(0, 7));
                        if (side) dd.backFaceStencil = s; else dd.frontFaceStencil = s;
                    }
                    [e setStencilReferenceValue:R.r(0, 6)];
                }
                [e setDepthStencilState:[dev newDepthStencilStateWithDescriptor:dd]];
                if (R.p(odd)) [e setDepthBias:R.f(-4000, 4000) slopeScale:R.f(-2, 2) clamp:0]; else [e setDepthBias:0 slopeScale:0 clamp:0];
                if (R.p(20)) {
                    const int x = R.r(0, w - 40), y = R.r(0, h - 40);
                    [e setScissorRect:MTLScissorRect{NSUInteger(x), NSUInteger(y), NSUInteger(R.r(20, w - x)), NSUInteger(R.r(20, h - y))}];
                } else [e setScissorRect:MTLScissorRect{0, 0, NSUInteger(w), NSUInteger(h)}];
                D d{};
                const float x = R.f(-1.2f, 0.8f), y = R.f(-1.2f, 0.8f), size = R.p(60) ? R.f(0.4f, 1.6f) : R.f(0.02f, 0.3f), tilt = R.p(60) ? 0.f : 0.4f;
                const float p[3][2] = {{x, y}, {x + size, y + R.f(-0.2f, 0.2f)}, {x + R.f(-0.2f, 0.2f), y + size}};
                const float base = R.f(0.05f, 0.95f);
                float *corner[3] = {d.a, d.b, d.c};
                for (int k = 0; k < 3; ++k) { corner[k][0] = p[k][0]; corner[k][1] = p[k][1]; corner[k][2] = std::min(0.98f, std::max(0.02f, base + R.f(-tilt, tilt))); corner[k][3] = 1; }
                for (float &v : d.color) v = R.f(0, 1);
                d.cut = R.f(0.2f, 1.2f); d.shift = R.f(-0.2f, 0.2f);
                [e setVertexBytes:&d length:sizeof d atIndex:0]; [e setFragmentBytes:&d length:sizeof d atIndex:0];
                [e drawPrimitives:R.p(70) ? MTLPrimitiveTypeTriangleStrip : MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:R.p(50) ? 4 : 3];
            }
            [e endEncoding];
            const NSUInteger row = (w * 4 + 255) & ~255;
            const bool depth = keep == MTLStoreActionStore;
            id<MTLBuffer> out[4] = {};
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            for (int k = 0; k < 4; ++k) {
                if (k >= 2 && (!depth || (k == 3 && !s8))) continue;
                out[k] = [dev newBufferWithLength:row * h options:MTLResourceStorageModeShared];
                [b copyFromTexture:k < 2 ? c[k] : z sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                          toBuffer:out[k] destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h
                           options:k < 2 ? MTLBlitOptionNone : k == 2 && s8 ? MTLBlitOptionDepthFromDepthStencil : k == 3 ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionNone];
            }
            [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"seed %d %@", seed, cb.error); return 3; }
            printf("seed %d x%d%s draws %d", seed, samples, s8 ? " s8" : "", draws);
            for (int k = 0; k < 4; ++k) if (out[k]) {
                uint64_t sum = 1469598103934665603ull;
                for (int y = 0; y < h; ++y) {
                    const uint8_t *line = (const uint8_t *)out[k].contents + y * row;
                    for (int x = 0; x < w * (k == 3 ? 1 : 4); x += 4) sum = (sum ^ *(const uint32_t *)(line + x)) * 1099511628211ull;
                }
                printf(" %016llx", sum); all = all * 31 + sum;
            }
            printf("\n"); fflush(stdout);
        }
        printf("sum %016llx\n", all);
    }
}
