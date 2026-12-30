// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal -framework IOSurface video422.mm -o video422
// Packed 4:2:2 against the analytic result: (Cr, Y, Cb, 1) texels with centered chroma reconstruction, then
// clamp-to-edge filtering. Takes no arguments. Run it on the reference Mac too, which checks the model itself.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static NSString *const msl = @R"(
#include <metal_stdlib>
using namespace metal;
struct Args { texture2d<float> t [[id(0)]]; };
constant float2 offsets[4] = {{.5f,.5f},{1.f,.5f},{1.f,1.f},{0.f,.25f}};
inline void sampleAll(texture2d<float> t, device float4 *out, uint2 p) {
    constexpr sampler n(coord::normalized,filter::nearest,address::clamp_to_edge);
    constexpr sampler l(coord::normalized,filter::linear,address::clamp_to_edge);
    uint2 size = uint2(t.get_width(), t.get_height());
    uint i = p.y * size.x + p.x, count = size.x * size.y;
    out[i] = t.read(p);
    out[i + count] = t.sample(n, (float2(p) + .5f) / float2(size));
    for (uint k = 0; k < 4; k++)
        out[i + (k + 2) * count] = t.sample(l, (float2(p) + offsets[k]) / float2(size));
}
kernel void direct(texture2d<float> t [[texture(0)]], device float4 *out [[buffer(0)]],
                   uint2 p [[thread_position_in_grid]]) { sampleAll(t, out, p); }
kernel void indirect(constant Args &a [[buffer(1)]], device float4 *out [[buffer(0)]],
                     uint2 p [[thread_position_in_grid]]) { sampleAll(a.t, out, p); }
vertex float4 vs(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
fragment void fs(float4 p [[position]], texture2d<float> t [[texture(0)]], device float4 *out [[buffer(0)]]) {
    sampleAll(t, out, uint2(p.xy));
}
)";
constexpr float offsets[4][2] = {{.5f, .5f}, {1, .5f}, {1, 1}, {0, .25f}};
constexpr unsigned modes = 6;
enum Path { Compute, Fragment, Argument };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> direct, indirect;
static id<MTLRenderPipelineState> render;
static id<MTLArgumentEncoder> argEncoder;
static int passed, failed;

struct Image {
    MTLPixelFormat format;
    unsigned w, h, pitch;
    std::vector<uint8_t> bytes; // the row padding is noise too, so a wrong pitch shows up
    Image(MTLPixelFormat f, unsigned width, unsigned height, unsigned rowBytes, uint32_t seed)
        : format(f), w(width), h(height), pitch(rowBytes), bytes(rowBytes * height) {
        for (auto &b : bytes) {
            seed = seed * 1664525u + 1013904223u;
            b = seed >> 24;
        }
    }
    std::array<float, 4> texel(int x, int y) const {
        x = std::clamp(x, 0, int(w) - 1);
        y = std::clamp(y, 0, int(h) - 1);
        const uint8_t *pair = &bytes[y * pitch + (x & ~1) * 2];
        const unsigned luma = format == MTLPixelFormatBGRG422;
        const int prev = (x & 1) ? std::min(x + 2, int(w) - 1) : std::max(x - 2, 0);
        const uint8_t *neighbor = &bytes[y * pitch + (prev & ~1) * 2];
        auto c = [&](int i) { return float((3 * pair[i] + neighbor[i] + 2) / 4); };
        return {c(3 - luma), float(pair[(x & 1) * 2 + luma]), c(1 - luma), 255.f};
    }
    std::array<float, 4> expected(unsigned mode, int x, int y) const {
        if (mode < 2)
            return texel(x, y);
        const float sx = x + offsets[mode - 2][0] - .5f, sy = y + offsets[mode - 2][1] - .5f;
        const int x0 = int(floorf(sx)), y0 = int(floorf(sy));
        const float fx = sx - x0, fy = sy - y0;
        std::array<float, 4> r{};
        for (int j = 0; j < 2; j++)
            for (int i = 0; i < 2; i++) {
                auto c = texel(x0 + i, y0 + j);
                for (int k = 0; k < 4; k++)
                    r[k] += c[k] * (i ? fx : 1 - fx) * (j ? fy : 1 - fy);
            }
        return r;
    }
};

static void report(const char *name, const Image &im, bool ok) {
    printf("%s fmt=%lu %ux%u %s\n", ok ? "PASS" : "FAIL", (unsigned long)im.format, im.w, im.h, name);
    (ok ? passed : failed)++;
}

static id<MTLBuffer> encode(id<MTLCommandBuffer> cb, id<MTLTexture> t, Path path) {
    const NSUInteger w = t.width, h = t.height;
    auto out = [dev newBufferWithLength:w * h * modes * 16 options:MTLResourceStorageModeShared];
    memset(out.contents, 0xff, out.length); // NaN, never a valid result
    if (path == Fragment) {
        auto d = [MTLRenderPassDescriptor renderPassDescriptor];
        d.renderTargetWidth = w;
        d.renderTargetHeight = h;
        d.defaultRasterSampleCount = 1;
        auto e = [cb renderCommandEncoderWithDescriptor:d];
        [e setRenderPipelineState:render];
        [e setFragmentTexture:t atIndex:0];
        [e setFragmentBuffer:out offset:0 atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        return out;
    }
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:path == Argument ? indirect : direct];
    [e setBuffer:out offset:0 atIndex:0];
    if (path == Argument) {
        auto args = [dev newBufferWithLength:argEncoder.encodedLength options:MTLResourceStorageModeShared];
        [argEncoder setArgumentBuffer:args offset:0];
        [argEncoder setTexture:t atIndex:0];
        [e setBuffer:args offset:0 atIndex:1];
        [e useResource:t usage:MTLResourceUsageRead];
    } else
        [e setTexture:t atIndex:0];
    [e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    return out;
}

static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    NSLog(@"GPU %@", cb.error);
    return false;
}

static void verify(const char *name, const Image &im, id<MTLBuffer> out, bool completed, bool swapped = false) {
    const float *got = (const float *)out.contents;
    unsigned bad = 0;
    float worst[2] = {};
    for (unsigned mode = 0; mode < modes && completed; mode++)
        for (unsigned y = 0; y < im.h; y++)
            for (unsigned x = 0; x < im.w; x++, got += 4) {
                auto want = im.expected(mode, x, y);
                if (swapped)
                    std::swap(want[0], want[2]);
                for (unsigned c = 0; c < 4; c++) {
                    const float delta = fabsf(got[c] * 255 - want[c]);
                    worst[mode > 1] = std::max(worst[mode > 1], delta);
                    // Exact codes without filtering. Filter weights have limited precision.
                    if (!(delta <= (mode > 1 ? 1.5f : .01f)) && !bad++)
                        printf("first mode=%u (%u,%u)[%u] got %.3f want %.3f\n", mode, x, y, c, got[c] * 255,
                               want[c]);
                }
            }
    printf("bad=%u max exact=%.3f linear=%.3f codes\n", bad, worst[0], worst[1]);
    report(name, im, completed && !bad);
}

static void check(const char *name, const Image &im, id<MTLTexture> t, Path path, bool swapped = false) {
    auto cb = [queue commandBuffer];
    auto out = encode(cb, t, path);
    verify(name, im, out, finish(cb), swapped);
}

static id<MTLTexture> texture(const Image &im, MTLStorageMode storage) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:im.format
                                                                width:im.w
                                                               height:im.h
                                                            mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    d.storageMode = storage;
    return [dev newTextureWithDescriptor:d];
}

static void uploads(MTLPixelFormat f, unsigned w, unsigned h) {
    Image im(f, w, h, 2 * w + 12, 17 * w + h);
    auto t = texture(im, MTLStorageModeShared);
    if (!t)
        return report("shared texture", im, false);
    [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:im.bytes.data() bytesPerRow:im.pitch];
    check("compute", im, t, Compute);
    check("fragment", im, t, Fragment);
    check("argument buffer", im, t, Argument);

    // Replace the lower right part only, starting at a pair boundary.
    const Image next(f, w, h, im.pitch, 91 * w + h);
    const unsigned x = (w / 2) & ~1u, y = h / 2;
    for (unsigned r = y; r < h; r++)
        memcpy(&im.bytes[r * im.pitch + 2 * x], &next.bytes[r * im.pitch + 2 * x], 2 * (w - x));
    [t replaceRegion:MTLRegionMake2D(x, y, w - x, h - y)
         mipmapLevel:0
           withBytes:&next.bytes[y * im.pitch + 2 * x]
         bytesPerRow:im.pitch];
    check("updated compute", im, t, Compute);
    check("updated fragment", im, t, Fragment);
    check("updated argument buffer", im, t, Argument);

    std::vector<uint8_t> back(2 * w * h);
    [t getBytes:back.data() bytesPerRow:2 * w fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    bool same = true;
    for (unsigned r = 0; r < h; r++)
        same &= !memcmp(&back[r * 2 * w], &im.bytes[r * im.pitch], 2 * w);
    report("getBytes keeps packed data", im, same);

    auto view = [t
        newTextureViewWithPixelFormat:f
                          textureType:MTLTextureType2D
                               levels:NSMakeRange(0, 1)
                               slices:NSMakeRange(0, 1)
                              swizzle:MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleGreen,
                                                                    MTLTextureSwizzleRed, MTLTextureSwizzleAlpha)];
    if (view)
        check("swizzled view", im, view, Compute, true);
    else
        report("swizzled view", im, false);
}

// Two frames through one private texture in one command buffer.
static void blits(MTLPixelFormat f, unsigned w, unsigned h) {
    const unsigned pitch = (2 * w + 255) & ~255u;
    const Image frames[] = {{f, w, h, pitch, 5 * w + h}, {f, w, h, pitch, 7 * w + h}};
    auto t = texture(frames[0], MTLStorageModePrivate);
    if (!t)
        return report("private texture", frames[0], false);
    auto cb = [queue commandBuffer];
    id<MTLBuffer> out[2][3];
    for (unsigned i = 0; i < 2; i++) {
        auto staging = [dev newBufferWithBytes:frames[i].bytes.data()
                                        length:frames[i].bytes.size()
                                       options:MTLResourceStorageModeShared];
        auto b = [cb blitCommandEncoder];
        [b copyFromBuffer:staging
                   sourceOffset:0
              sourceBytesPerRow:pitch
            sourceBytesPerImage:pitch * h
                     sourceSize:MTLSizeMake(w, h, 1)
                      toTexture:t
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
        [b endEncoding];
        for (Path p : {Fragment, Compute, Argument})
            out[i][p] = encode(cb, t, p);
    }
    const bool ok = finish(cb);
    const char *names[2][3] = {{"blit 1 compute", "blit 1 fragment", "blit 1 argument buffer"},
                               {"blit 2 compute", "blit 2 fragment", "blit 2 argument buffer"}};
    for (unsigned i = 0; i < 2; i++)
        for (Path p : {Compute, Fragment, Argument})
            verify(names[i][p], frames[i], out[i][p], ok);
}

// A reused video surface, changed between command buffers.
static void surfaces(MTLPixelFormat f, unsigned w, unsigned h) {
    const size_t pitch = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, 2 * w);
    NSDictionary *props = @{
        (id)kIOSurfaceWidth : @(w),
        (id)kIOSurfaceHeight : @(h),
        (id)kIOSurfaceBytesPerElement : @2,
        (id)kIOSurfaceBytesPerRow : @(pitch),
        (id)kIOSurfacePixelFormat : @(uint32_t(f == MTLPixelFormatBGRG422 ? '2vuy' : 'yuvs'))
    };
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    id<MTLTexture> t = nil;
    for (unsigned frame = 0; frame < 2; frame++) {
        const Image im(f, w, h, unsigned(pitch), 3 * w + h + frame);
        if (s && !IOSurfaceLock(s, 0, nullptr)) {
            memcpy(IOSurfaceGetBaseAddress(s), im.bytes.data(), im.bytes.size());
            IOSurfaceUnlock(s, 0, nullptr);
            if (!t) {
                auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
                d.usage = MTLTextureUsageShaderRead;
                d.storageMode = MTLStorageModeShared;
                t = [dev newTextureWithDescriptor:d iosurface:s plane:0];
            }
        }
        if (t) {
            check("IOSurface compute", im, t, Compute);
            check("IOSurface fragment", im, t, Fragment);
        } else
            report("IOSurface texture", im, false);
    }
    if (s)
        CFRelease(s);
}

int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:msl options:nil error:&error];
        auto fn = [lib newFunctionWithName:@"indirect"];
        auto d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"vs"];
        d.fragmentFunction = [lib newFunctionWithName:@"fs"];
        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        if (lib) {
            direct = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"direct"] error:&error];
            indirect = [dev newComputePipelineStateWithFunction:fn error:&error];
            render = [dev newRenderPipelineStateWithDescriptor:d error:&error];
            argEncoder = [fn newArgumentEncoderWithBufferIndex:1];
        }
        if (!queue || !direct || !indirect || !render || !argEncoder) {
            NSLog(@"setup %@", error);
            return 2;
        }
        printf("GPU %s\n", dev.name.UTF8String);
        constexpr unsigned sizes[][2] = {{2, 1}, {6, 5}, {74, 21}, {130, 9}};
        for (auto f : {MTLPixelFormatGBGR422, MTLPixelFormatBGRG422})
            for (auto &s : sizes)
                @autoreleasepool {
                    uploads(f, s[0], s[1]);
                    blits(f, s[0], s[1]);
                    surfaces(f, s[0], s[1]);
                }
        printf("Passed %d failed %d\n", passed, failed);
        return failed ? 1 : 0;
    }
}
