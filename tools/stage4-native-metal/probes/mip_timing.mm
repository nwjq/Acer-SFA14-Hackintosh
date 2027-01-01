// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation mip_timing.mm -o mip_timing
// GPU time of private textures with one level and with all levels: blending into them, sampling them in 12 draws over
// 2048x2048, uploading and generating their levels. Lowest and median of the frames, CPU time and time until done.  mip_timing [frames] [only cases with this text, or ""] [heap]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <tuple>
#include <vector>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 position [[position]]; float2 uv; };
vertex Vertex cover(uint i [[vertex_id]]) {
    const float2 p = float2((i << 1) & 2, i & 2);
    return {float4(p * 2 - 1, 0, 1), float2(p.x, 1 - p.y)};
}
fragment float4 layer(Vertex in [[stage_in]], constant float4 &color [[buffer(0)]]) {
    return float4(color.rgb * (0.5 + 0.5 * in.uv.x), color.a);
}
// a: rotation and scale of the coordinates
fragment float4 sampled(Vertex in [[stage_in]], texture2d<float> t [[texture(0)]], constant float4 &a [[buffer(0)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    return t.sample(s, float2(dot(in.uv, a.xy), dot(in.uv, a.zw)));
}
fragment float4 sampled_array(Vertex in [[stage_in]], texture2d_array<float> t [[texture(0)]], constant float4 &a [[buffer(0)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    return t.sample(s, float2(dot(in.uv, a.xy), dot(in.uv, a.zw)), 1);
}
fragment float4 sampled_cube(Vertex in [[stage_in]], texturecube<float> t [[texture(0)]], constant float4 &a [[buffer(0)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear);
    return t.sample(s, float3(float2(dot(in.uv, a.xy), dot(in.uv, a.zw)) * 2 - 1, 1));
}
)";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static int frames = 12;
static const char *only;

static void measure(const char *name, const std::function<void(id<MTLCommandBuffer>)> &encode) {
    if (only && !strstr(name, only)) return;
    std::vector<double> gpu, cpu, wall;
    for (int i = 0; i < frames + 2; ++i) @autoreleasepool {
        id<MTLCommandBuffer> c = [queue commandBuffer];
        const double start = CFAbsoluteTimeGetCurrent();
        encode(c);
        [c commit];
        const double done = CFAbsoluteTimeGetCurrent();
        [c waitUntilCompleted];
        if (c.error) { printf("FAIL %s: %s\n", name, c.error.localizedDescription.UTF8String); exit(1); }
        if (i >= 2) gpu.push_back((c.GPUEndTime - c.GPUStartTime) * 1e3), cpu.push_back((done - start) * 1e3), wall.push_back((CFAbsoluteTimeGetCurrent() - start) * 1e3);
    }
    std::sort(gpu.begin(), gpu.end()); std::sort(cpu.begin(), cpu.end()); std::sort(wall.begin(), wall.end());
    printf("%-44s %7.3f %7.3f ms gpu  %6.3f ms cpu %6.3f ms wall\n", name, gpu[0], gpu[gpu.size() / 2], cpu[cpu.size() / 2], wall[wall.size() / 2]);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc > 1) frames = std::max(1, atoi(argv[1]));
        if (argc > 2 && argv[2][0]) only = argv[2];
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        // In a heap that is just large enough, like a game places its targets.
        const bool heaps = argc > 3 && !strcmp(argv[3], "heap");
        size_t in_heaps = 0;
        auto make = [&](MTLTextureDescriptor *d) -> id<MTLTexture> {
            if (!heaps) return [device newTextureWithDescriptor:d];
            MTLHeapDescriptor *h = [MTLHeapDescriptor new];
            h.type = MTLHeapTypePlacement; h.storageMode = MTLStorageModePrivate; h.hazardTrackingMode = MTLHazardTrackingModeTracked;
            d.hazardTrackingMode = MTLHazardTrackingModeTracked;
            h.size = [device heapTextureSizeAndAlignWithDescriptor:d].size;
            in_heaps = h.size;
            return [[device newHeapWithDescriptor:h] newTextureWithDescriptor:d offset:0];
        };
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:nil];
        auto pipeline = [&](NSString *fragment, bool blend) {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [library newFunctionWithName:@"cover"];
            d.fragmentFunction = [library newFunctionWithName:fragment];
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            d.colorAttachments[0].blendingEnabled = blend;
            d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            return [device newRenderPipelineStateWithDescriptor:d error:nil];
        };
        id<MTLRenderPipelineState> layer = pipeline(@"layer", true), sampled = pipeline(@"sampled", false);
        auto texture = [&](MTLPixelFormat format, int size, bool mips, bool target) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:size height:size mipmapped:mips];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageShaderRead | (target ? MTLTextureUsageRenderTarget : 0);
            return make(d);
        };
        // A picture with smooth and noisy parts.
        auto pixels = [&](MTLPixelFormat format, int size, bool tight) {
            const bool blocks = format == MTLPixelFormatBC7_RGBAUnorm;
            size_t bytes = 0;
            for (int s = size; s; s >>= 1) { const size_t n = blocks ? (s + 3) / 4 : s, row = n * (blocks ? 16 : 4); bytes += (tight ? row : (row + 63) & ~size_t(63)) * n; }
            id<MTLBuffer> b = [device newBufferWithLength:bytes + 4096 options:MTLResourceStorageModeShared];
            auto p = (uint32_t *)b.contents;
            for (size_t i = 0; i < bytes / 4; ++i) p[i] = blocks ? (i % 4 ? arc4random() : 0x40u) : (i >> 13 & 1) ? uint32_t(i >> 4) * 0x00010101u | 0xff000000u : arc4random();
            return b;
        };
        auto upload = [&](id<MTLBlitCommandEncoder> e, id<MTLBuffer> b, id<MTLTexture> t, bool tight) {
            size_t at = 0; const bool blocks = t.pixelFormat == MTLPixelFormatBC7_RGBAUnorm;
            for (NSUInteger l = 0; l < t.mipmapLevelCount; ++l) {
                const size_t s = std::max<size_t>(1, t.width >> l), n = blocks ? (s + 3) / 4 : s, row = n * (blocks ? 16 : 4);
                const size_t pitch = tight ? row : (row + 63) & ~size_t(63);
                [e copyFromBuffer:b sourceOffset:at sourceBytesPerRow:pitch sourceBytesPerImage:pitch * n sourceSize:MTLSizeMake(s, s, 1)
                        toTexture:t destinationSlice:0 destinationLevel:l destinationOrigin:MTLOriginMake(0, 0, 0)];
                at += pitch * n;
            }
        };
        id<MTLTexture> screen = texture(MTLPixelFormatRGBA8Unorm, 2048, false, true);
        char name[96];
        for (int mips = 0; mips < 2; ++mips) {
            id<MTLTexture> t = texture(MTLPixelFormatRGBA8Unorm, 2048, mips, true);
            snprintf(name, sizeof name, "blend 12 layers 2048 %s", mips ? "mips" : "single");
            measure(name, [&](id<MTLCommandBuffer> c) {
                MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
                p.colorAttachments[0].texture = t;
                p.colorAttachments[0].loadAction = MTLLoadActionClear;
                p.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:p];
                [e setRenderPipelineState:layer];
                for (int i = 0; i < 12; ++i) {
                    const float color[4] = {i / 12.0f, 1 - i / 12.0f, 0.5f, 0.3f};
                    [e setFragmentBytes:color length:16 atIndex:0];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [e endEncoding];
            });
        }
        // One layer of an array and one face of a cube, 1024 texels wide. The cube has levels, the array has none.
        for (int cube = 0; cube < 2; ++cube) {
            const char *kind = cube ? "cube" : "array";
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1024 height:1024 mipmapped:cube];
            d.textureType = cube ? MTLTextureTypeCube : MTLTextureType2DArray;
            d.arrayLength = cube ? 1 : 6;
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            id<MTLTexture> t = make(d);
            auto into = [&](id<MTLCommandBuffer> c, int slice) {
                MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
                p.colorAttachments[0].texture = t;
                p.colorAttachments[0].slice = slice;
                p.colorAttachments[0].loadAction = MTLLoadActionClear;
                p.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:p];
                [e setRenderPipelineState:layer];
                for (int i = 0; i < 12; ++i) {
                    const float color[4] = {i / 12.0f, 1 - i / 12.0f, 0.5f, 0.3f};
                    [e setFragmentBytes:color length:16 atIndex:0];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [e endEncoding];
            };
            snprintf(name, sizeof name, "%s 1024 blend 12 layers in 6 slices", kind);
            measure(name, [&](id<MTLCommandBuffer> c) { for (int n = 0; n < 6; ++n) into(c, n); });
            id<MTLRenderPipelineState> look = pipeline(cube ? @"sampled_cube" : @"sampled_array", false);
            for (int turned = 0; turned < 2; ++turned) {
                snprintf(name, sizeof name, "%s 1024 %s", kind, turned ? "turned 90" : "upright");
                measure(name, [&](id<MTLCommandBuffer> c) {
                    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
                    p.colorAttachments[0].texture = screen;
                    p.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    p.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:p];
                    [e setRenderPipelineState:look];
                    [e setFragmentTexture:t atIndex:0];
                    for (int i = 0; i < 12; ++i) {
                        const float k = 1 - i * 1e-3f, a[4] = {turned ? 0 : k, turned ? k : 0, turned ? k : 0, turned ? 0 : k};
                        [e setFragmentBytes:a length:16 atIndex:0];
                        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    }
                    [e endEncoding];
                });
            }
        }
        struct Look { const char *name; float a[4]; };
        for (const auto &[label, format, target] : {std::tuple<const char *, MTLPixelFormat, bool>{"target", MTLPixelFormatRGBA8Unorm, true},
                                                    {"read-only", MTLPixelFormatRGBA8Unorm, false}, {"bc7", MTLPixelFormatBC7_RGBAUnorm, false}}) {
            for (int size : {2048, 1024, 512, 256, 64}) for (int mips = 0; mips < 2; ++mips) {
                if (size != 2048 && size != 256 && size != 64 && !only) continue;
                id<MTLTexture> t = texture(format, size, mips, target);
                id<MTLBuffer> b = pixels(format, size, false);
                id<MTLCommandBuffer> fill = [queue commandBuffer];
                id<MTLBlitCommandEncoder> e = [fill blitCommandEncoder];
                upload(e, b, t, false);
                [e endEncoding]; [fill commit]; [fill waitUntilCompleted];
                if (heaps) printf("%s %d %s takes %zu KiB\n", label, size, mips ? "mips" : "single", in_heaps >> 10);
                const float k = 2048.0f / size;
                for (const Look &look : {Look{"upright", {k, 0, 0, k}}, Look{"turned 90", {0, k, k, 0}}, Look{"quarter size", {k * 4, 0, 0, k * 4}},
                                         Look{"turned 30 at 0.7", {k * 1.24f, k * 0.71f, k * -0.71f, k * 1.24f}}}) {
                    snprintf(name, sizeof name, "%s %d %s, %s", label, size, mips ? "mips" : "single", look.name);
                    measure(name, [&](id<MTLCommandBuffer> c) {
                        MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
                        p.colorAttachments[0].texture = screen;
                        p.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                        p.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:p];
                        [e setRenderPipelineState:sampled];
                        [e setFragmentTexture:t atIndex:0];
                        for (int i = 0; i < 12; ++i) { // so that sampling outweighs the pass
                            float a[4]; for (int n = 0; n < 4; ++n) a[n] = look.a[n] * (1 + i * 1e-3f);
                            [e setFragmentBytes:a length:16 atIndex:0];
                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        }
                        [e endEncoding];
                    });
                }
                if (!mips) continue;
                for (int tight = 0; tight < 2; ++tight) {
                    snprintf(name, sizeof name, "%s %d upload all levels%s", label, size, tight ? ", tight rows" : "");
                    id<MTLBuffer> source = pixels(format, size, tight);
                    measure(name, [&](id<MTLCommandBuffer> c) { id<MTLBlitCommandEncoder> e = [c blitCommandEncoder]; upload(e, source, t, tight); [e endEncoding]; });
                }
                if (format == MTLPixelFormatRGBA8Unorm) {
                    snprintf(name, sizeof name, "%s %d generate mipmaps", label, size);
                    measure(name, [&](id<MTLCommandBuffer> c) { id<MTLBlitCommandEncoder> e = [c blitCommandEncoder]; [e generateMipmapsForTexture:t]; [e endEncoding]; });
                }
                snprintf(name, sizeof name, "%s %d create", label, size);
                measure(name, [&](id<MTLCommandBuffer> c) { for (int i = 0; i < 4; ++i) (void)texture(format, size, true, target); (void)c; });
            }
        }
        printf("PASS mip_timing\n");
        return 0;
    }
}
