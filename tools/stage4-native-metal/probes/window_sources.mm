// SPDX-License-Identifier: MIT
// What a compositor pays for window pictures that are linear IOSurfaces against compressed textures, what a compressed copy
// costs, and after how many frames it has paid for itself. Also whether the seed of a surface shows that the GPU has drawn it.
// Times are GPU milliseconds at the highest clock seen, by a kernel of fixed work between the frames. Arguments: [frames] [name].
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static NSString *const source = @R"msl(
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float2 uv; };
vertex V corner(uint i [[vertex_id]], constant float4 &r [[buffer(0)]]) {
    const float2 c(i & 1, i >> 1);
    const float2 p = mix(r.xy, r.zw, c) * 2 - 1;
    return {float4(p.x, -p.y, 0, 1), c};
}
fragment float4 image(V v [[stage_in]], texture2d<float> t [[texture(0)]], constant float &a [[buffer(0)]]) {
    constexpr sampler s(filter::linear);
    return t.sample(s, v.uv) * a;
}
kernel void ruler(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint h = i;
    for (uint k = 0; k < 600; ++k) h = h * 1664525u + (h >> 7) + 1013904223u;
    out[i & 255] = h;
}
)msl";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> ruler;
static id<MTLBuffer> scratch;
static int frames = 12;
static double fastest = 1e9;
static IOSurfaceRef newSurface(int w, int h) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @(h),
        (id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfacePixelFormat : @((unsigned)'BGRA')});
}
static id<MTLTexture> texture(int w, int h, IOSurfaceRef surface) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = surface ? MTLStorageModeShared : MTLStorageModePrivate;
    return surface ? [dev newTextureWithDescriptor:d iosurface:surface plane:0] : [dev newTextureWithDescriptor:d];
}
static void copy(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to) {
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:from toTexture:to];
    [b endEncoding];
}
static double measure(void (^body)(id<MTLCommandBuffer>)) {
    NSMutableArray<id<MTLCommandBuffer>> *sent = [NSMutableArray array];
    for (int f = 0; f < frames + 3; ++f) {
        id<MTLCommandBuffer> tick = [queue commandBuffer];
        id<MTLComputeCommandEncoder> c = [tick computeCommandEncoder];
        [c setComputePipelineState:ruler]; [c setBuffer:scratch offset:0 atIndex:0];
        [c dispatchThreads:MTLSizeMake(262144, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [c endEncoding]; [tick commit]; [sent addObject:tick];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        body(cb); [cb commit]; [sent addObject:cb];
    }
    std::vector<double> ratio;
    double before = 0, tick = 0;
    for (NSUInteger i = 0; i < sent.count; ++i) {
        [sent[i] waitUntilCompleted];
        if (sent[i].status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", sent[i].error); exit(3); }
        const double t = (sent[i].GPUEndTime - std::max(before, sent[i].GPUStartTime)) * 1e3;
        before = sent[i].GPUEndTime;
        if (i % 2 == 0) { tick = t; if (i > 4) fastest = std::min(fastest, t); }
        else if (i > 5) ratio.push_back(t / tick);
    }
    std::sort(ratio.begin(), ratio.end());
    return ratio[ratio.size() / 2];
}
struct Case { const char *name; int w, h, count; float size; bool blend; }; // `size`: of the target, 0 is one to one
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc > 1) frames = atoi(argv[1]);
        const char *only = argc > 2 ? argv[2] : "";
        dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue];
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&e];
        if (!lib) { NSLog(@"%@", e); return 1; }
        ruler = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ruler"] error:&e];
        scratch = [dev newBufferWithLength:1024 options:MTLResourceStorageModePrivate];
        id<MTLRenderPipelineState> pso[2];
        for (int k = 0; k < 2; ++k) {
            auto pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:@"corner"]; pd.fragmentFunction = [lib newFunctionWithName:@"image"];
            auto a = pd.colorAttachments[0];
            a.pixelFormat = MTLPixelFormatBGRA8Unorm; a.blendingEnabled = k;
            a.destinationRGBBlendFactor = a.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            pso[k] = [dev newRenderPipelineStateWithDescriptor:pd error:&e];
        }
        // The seed after a CPU write, a GPU draw and a GPU copy
        IOSurfaceRef probe = newSurface(512, 512);
        id<MTLTexture> on = texture(512, 512, probe), off = texture(512, 512, nil);
        const uint32_t s0 = IOSurfaceGetSeed(probe);
        IOSurfaceLock(probe, 0, nullptr); memset(IOSurfaceGetBaseAddress(probe), 1, 64); IOSurfaceUnlock(probe, 0, nullptr);
        const uint32_t s1 = IOSurfaceGetSeed(probe);
        uint32_t s2, s3;
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = on; rp.colorAttachments[0].loadAction = MTLLoadActionClear; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
            [cb commit]; [cb waitUntilCompleted]; s2 = IOSurfaceGetSeed(probe);
            cb = [queue commandBuffer]; copy(cb, off, on); [cb commit]; [cb waitUntilCompleted]; s3 = IOSurfaceGetSeed(probe);
        }
        printf("seed: start %u, CPU write %u, GPU draw %u, GPU copy %u\n", s0, s1, s2, s3);
        const int W = 2944, H = 1840;
        id<MTLTexture> target = texture(W, H, nil);
        const Case cases[] = {
            {"full-1to1", W, H, 1, 0, false}, {"half-1to1", W / 2, H, 1, 0, false}, {"small-1to1", 800, 600, 1, 0, false},
            {"full-blend-1to1", W, H, 1, 0, true}, {"six-full-blend", W, H, 6, 0, true}, {"mission-8of-half", 1400, 1600, 8, 0.24f, true},
            {"mission-6of-full", W, H, 6, 0.32f, true}, {"full-to-quarter", W, H, 1, 0.25f, false}, {"small-shrunk", 800, 600, 1, 0.1f, true},
        };
        struct Row { const char *name; int noise; double linear, packed, copied; size_t bytes; };
        std::vector<Row> rows;
        for (const Case &c : cases) for (int noise = 0; noise < 2; ++noise) {
            if (!strstr(c.name, only)) continue;
            @autoreleasepool {
                std::vector<IOSurfaceRef> surfaces;
                NSMutableArray<id<MTLTexture>> *linear = [NSMutableArray array], *packed = [NSMutableArray array];
                for (int k = 0; k < c.count; ++k) {
                    IOSurfaceRef s = newSurface(c.w, c.h); surfaces.push_back(s);
                    IOSurfaceLock(s, 0, nullptr);
                    uint32_t seed = k + 1;
                    for (int y = 0; y < c.h; ++y) {
                        uint32_t *line = (uint32_t *)((char *)IOSurfaceGetBaseAddress(s) + y * IOSurfaceGetBytesPerRow(s));
                        for (int x = 0; x < c.w; ++x) {
                            uint32_t v = y < 80 ? 0xffd8d8dc : x < 480 ? 0xffe8e8ee : 0xfffafafa; // a page of text, or a photo
                            if (y > 100 && y % 36 < 18 && x % 700 > 40 && x % 700 < 560 && ((x * 7 + y * 13) % 11) < 4) v = 0xff303034;
                            if (noise) { seed = seed * 1664525u + 1013904223u; v = 0xff000000u | ((x / 9 + (seed >> 28)) & 255) << 16 | ((y / 7 + (seed >> 24 & 15)) & 255) << 8 | ((x + y) / 13 + (seed >> 20 & 15) & 255); }
                            line[x] = v;
                        }
                    }
                    IOSurfaceUnlock(s, 0, nullptr);
                    [linear addObject:texture(c.w, c.h, s)]; [packed addObject:texture(c.w, c.h, nil)];
                }
                auto draw = [&](NSArray<id<MTLTexture>> *from) {
                    return measure(^(id<MTLCommandBuffer> cb) {
                        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = target; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
                        id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
                        [r setRenderPipelineState:pso[c.blend]];
                        const float alpha = 0.9f, w = c.size ? c.size : float(c.w) / W, h = c.size ? c.size * c.h / c.w * W / H : float(c.h) / H;
                        for (int k = 0; k < c.count; ++k) {
                            const float x = c.size ? 0.01f + (k % 4) * 0.25f * (c.count == 6 ? 1.3f : 1) : 0, y = c.size ? 0.01f + (k / 4) * 0.5f : 0;
                            const float rect[4] = {x, y, x + w, y + h};
                            [r setVertexBytes:rect length:16 atIndex:0]; [r setFragmentBytes:&alpha length:4 atIndex:0];
                            [r setFragmentTexture:from[k] atIndex:0];
                            [r drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                        }
                        [r endEncoding];
                    });
                };
                const double copied = measure(^(id<MTLCommandBuffer> cb) { for (int k = 0; k < c.count; ++k) copy(cb, linear[k], packed[k]); });
                const double a = draw(linear), b = draw(packed);
                rows.push_back({c.name, noise, a, b, copied, size_t(c.w) * c.h * 4 * c.count});
                linear = packed = nil;
                for (IOSurfaceRef s : surfaces) CFRelease(s);
            }
        }
        printf("clock ruler %.3f ms\n", fastest);
        for (const Row &r : rows)
            printf("%-18s %-5s linear %6.3f  compressed %6.3f  saves %6.3f ms  copy %6.3f ms  pays after %5.1f frames  %5.1f MiB\n", r.name, r.noise ? "photo" : "text",
                   r.linear * fastest, r.packed * fastest, (r.linear - r.packed) * fastest, r.copied * fastest, r.linear > r.packed ? r.copied / (r.linear - r.packed) : -1.0, r.bytes / 1048576.);
    }
}
