// SPDX-License-Identifier: MIT
// Rasterization rate maps. Every expected value follows from the mapping that the map itself returns,
// so the program holds for any granularity: rate_map [test...], or rate_map timing
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

static NSString *const msl = @R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 screen; float4 value [[flat]]; };
struct Quad { float4 rect; float4 value; float2 depth; float2 pad; }; // rect in pixels, depth at left and right
vertex V quadVS(uint v [[vertex_id]], uint i [[instance_id]], constant float2 &size [[buffer(0)]],
                device const Quad *quads [[buffer(1)]]) {
    device const Quad &q = quads[i];
    float2 c = float2(v == 1 || v == 2 || v == 4, v == 2 || v == 4 || v == 5);
    float2 p = mix(q.rect.xy, q.rect.zw, c);
    return V{float4(p / size * float2(2, -2) + float2(-1, 1), mix(q.depth.x, q.depth.y, c.x), 1), p, q.value};
}
struct VP { float4 pos [[position]]; float4 value [[flat]]; uint vp [[viewport_array_index]]; };
vertex VP viewportVS(uint v [[vertex_id]], uint i [[instance_id]]) {
    return VP{float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0.5, 1), float4(i + 1), i};
}
struct P { float4 pos [[position]]; float size [[point_size]]; };
vertex P pointVS() { return P{float4(0, 0, 0.5, 1), 8}; }
fragment float4 coordFS(V v [[stage_in]]) { return float4(v.pos.xy, v.screen); }
fragment float4 valueFS(V v [[stage_in]]) { return v.value; }
fragment float4 viewportFS(VP v [[stage_in]]) { return v.value; }
fragment float4 slowFS(V v [[stage_in]]) {
    float2 z = v.screen / 1000;
    for (int i = 0; i < 60; ++i) z = float2(z.x * z.x - z.y * z.y, 2 * z.x * z.y) * 0.5 + sin(z.yx) * 0.3;
    return float4(z, 0, 1) * v.value;
}
fragment float4 whiteFS() { return 1; }
fragment float4 fetchFS(V v [[stage_in]], float4 before [[color(0)]]) { return before * 2 + v.value; }
fragment float4 writeFS(V v [[stage_in]], device atomic_uint &n [[buffer(0)]]) {
    atomic_fetch_add_explicit(&n, 1, memory_order_relaxed);
    return v.value;
}
struct Many { float4 a [[color(0)]]; float2 b [[color(1)]]; uint c [[color(2)]]; };
fragment Many manyFS(V v [[stage_in]]) { return Many{float4(v.pos.xy, v.screen), v.screen, uint(v.pos.x) * 65536 + uint(v.pos.y)}; }
struct Bytes { float4 a [[color(0)]]; float b [[color(1)]]; };
fragment Bytes bytesFS(V v [[stage_in]]) { return Bytes{float4(v.pos.xy, v.screen), v.value.x}; }
vertex float4 fullVS(uint v [[vertex_id]]) { return float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0.5, 1); }
fragment float4 restoreFS(float4 p [[position]], texture2d<float> t [[texture(0)]],
                          constant rasterization_rate_map_data &data [[buffer(0)]], constant float2 &physical [[buffer(1)]]) {
    constexpr sampler s(coord::pixel, filter::linear, address::clamp_to_edge);
    rasterization_rate_map_decoder map(data);
    return t.sample(s, clamp(map.map_screen_to_physical_coordinates(p.xy), 0.5, physical - 0.5));
}
kernel void decode(constant rasterization_rate_map_data &data [[buffer(0)]], device const float2 *in [[buffer(1)]],
                   device float4 *f [[buffer(2)]], device uint2 *u [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder map(data);
    f[i] = float4(map.map_screen_to_physical_coordinates(in[i]), map.map_physical_to_screen_coordinates(in[i]));
    u[i] = map.map_screen_to_physical_coordinates(uint2(in[i]));
}
#if __METAL_VERSION__ >= 230
kernel void tileCS(uint2 p [[thread_position_in_grid]]) {}
#endif
fragment float4 orderedFS(V v [[stage_in]], float4 before [[color(0), raster_order_group(0)]]) { return before + v.value; }
fragment float4 ownFS(V v [[stage_in]], texture2d<float> t [[texture(0)]]) { return t.read(uint2(v.pos.xy)) + v.value; }
#if __METAL_VERSION__ >= 300
using Tri = metal::mesh<V, void, 3, 1, metal::topology::triangle>;
[[mesh]] void fullMS(Tri out, constant float2 &size [[buffer(0)]], device const uint *in [[buffer(1)]]) {
    const float4 value = in[0];
    for (uint i = 0; i < 3; ++i) {
        const float2 p = float2(i == 1 ? 2 : 0, i == 2 ? 2 : 0) * size;
        out.set_vertex(i, V{float4(p / size * float2(2, -2) + float2(-1, 1), 0.5, 1), p, value});
        out.set_index(i, i);
    }
    out.set_primitive_count(1);
}
#endif
)";

struct Quad {
    simd_float4 rect, value;
    simd_float2 depth, pad;
};
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static unsigned failures;
static bool apple;
using Map = id<MTLRasterizationRateMap>;

static bool check(bool ok, const char *format, ...) {
    va_list args;
    va_start(args, format);
    if (!ok) {
        ++failures;
        printf("FAIL ");
        vprintf(format, args);
        printf("\n");
    }
    va_end(args);
    return ok;
}
static Map makeMap(unsigned w, unsigned h, std::vector<float> x, std::vector<float> y) {
    auto layer = [[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(x.size(), y.size(), 0)
                                                                       horizontal:x.data()
                                                                         vertical:y.data()];
    auto d = [MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(w, h, 1) layer:layer];
    Map map = [dev newRasterizationRateMapWithDescriptor:d];
    check(map != nil, "no map for %ux%u", w, h);
    return map;
}
static MTLCoordinate2D toScreen(Map m, double x, double y) {
    return [m mapPhysicalToScreenCoordinates:MTLCoordinate2DMake(float(x), float(y)) forLayer:0];
}
static MTLCoordinate2D toPhysical(Map m, double x, double y) {
    return [m mapScreenToPhysicalCoordinates:MTLCoordinate2DMake(float(x), float(y)) forLayer:0];
}
static id<MTLTexture> makeTexture(MTLPixelFormat format, unsigned w, unsigned h, unsigned samples = 1, unsigned layers = 1) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.textureType = samples > 1 ? MTLTextureType2DMultisample : layers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
    d.sampleCount = samples;
    d.arrayLength = layers;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:d];
}
static id<MTLRenderPipelineState> makePipeline(NSString *vs, NSString *fs, std::vector<MTLPixelFormat> colors,
                                               MTLPixelFormat depth = MTLPixelFormatInvalid, bool blend = false,
                                               unsigned samples = 1, bool stencil = false) {
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:vs];
    d.fragmentFunction = [lib newFunctionWithName:fs];
    for (size_t i = 0; i < colors.size(); ++i) d.colorAttachments[i].pixelFormat = colors[i];
    d.depthAttachmentPixelFormat = depth;
    if (stencil) d.stencilAttachmentPixelFormat = depth;
    d.rasterSampleCount = samples;
    d.inputPrimitiveTopology = [vs isEqual:@"pointVS"] ? MTLPrimitiveTopologyClassPoint : MTLPrimitiveTopologyClassTriangle;
    if (blend) {
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    }
    NSError *error = nil;
    auto pso = [dev newRenderPipelineStateWithDescriptor:d error:&error];
    if (!check(pso != nil, "pipeline %s: %s", fs.UTF8String, error.description.UTF8String)) exit(1);
    return pso;
}
static MTLRenderPassDescriptor *makePass(Map map, std::vector<id<MTLTexture>> colors, id<MTLTexture> depth = nil) {
    auto rp = [MTLRenderPassDescriptor new];
    rp.rasterizationRateMap = map;
    for (size_t i = 0; i < colors.size(); ++i) {
        rp.colorAttachments[i].texture = colors[i];
        rp.colorAttachments[i].loadAction = MTLLoadActionClear;
        rp.colorAttachments[i].clearColor = MTLClearColorMake(0, 0, 0, 0);
        rp.colorAttachments[i].storeAction = MTLStoreActionStore;
    }
    if (depth) {
        rp.depthAttachment.texture = depth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = 1;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
    }
    return rp;
}
static bool finish(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit];
    [cb waitUntilCompleted];
    if (check(cb.status == MTLCommandBufferStatusCompleted, "%s: %s", what, cb.error.localizedDescription.UTF8String)) return true;
    // Do not send more work after a hang.
    printf("RATE_MAP stopped\n");
    exit(1);
}
template <typename T> static std::vector<T> read(id<MTLTexture> t) {
    const size_t row = (t.width * sizeof(T) + 255) & ~size_t(255);
    auto buffer = [dev newBufferWithLength:row * t.height options:MTLResourceStorageModeShared];
    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(t.width, t.height, 1) toBuffer:buffer destinationOffset:0
        destinationBytesPerRow:row destinationBytesPerImage:row * t.height];
    [blit endEncoding];
    finish(cb, "read back");
    std::vector<T> out(t.width * t.height);
    for (size_t y = 0; y < t.height; ++y) memcpy(&out[y * t.width], (const char *)buffer.contents + y * row, t.width * sizeof(T));
    return out;
}
static void drawQuads(id<MTLRenderCommandEncoder> enc, float w, float h, const std::vector<Quad> &quads) {
    const float size[2] = {w, h};
    [enc setVertexBytes:size length:8 atIndex:0];
    [enc setVertexBuffer:[dev newBufferWithBytes:quads.data() length:quads.size() * sizeof(Quad) options:0] offset:0 atIndex:1];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:quads.size()];
}
static Quad whole(float w, float h, simd_float4 value = {}, simd_float2 depth = {.5f, .5f}) {
    return Quad{simd_make_float4(0, 0, w, h), value, depth, {}};
}

struct Case {
    const char *name;
    unsigned w, h;
    std::vector<float> x, y;
};
static const std::vector<Case> cases = {
    {"half", 1024, 768, {.5f}, {.5f}},
    {"quarter", 1536, 1024, {.25f}, {.25f}},
    {"steps", 1920, 1080, {.25f, .25f, 1, 1}, {1, 1, .25f, .25f}},
    {"center", 1920, 1080, {.2f, .3f, 1, 1, .3f, .2f}, {.2f, .3f, 1, 1, .3f, .2f}},
    {"edges", 1920, 1200, {1, 1, .2f, .2f, .2f, 1, 1}, {1, .2f, .2f, 1}},
    {"odd", 1021, 677, {.1f, .4f, 1}, {1, .4f, .1f}},
    {"small", 37, 21, {.5f}, {.25f}},
};

// The rate function, its inverse, its rounding and the packed size.
static void testMapping() {
    printf("%s: layers 1:%d 2:%d\n", dev.name.UTF8String, [dev supportsRasterizationRateMapWithLayerCount:1],
           [dev supportsRasterizationRateMapWithLayerCount:2]);
    check([dev supportsRasterizationRateMapWithLayerCount:1], "one layer is not supported");
    check(![dev supportsRasterizationRateMapWithLayerCount:0], "zero layers reported as supported");
    for (const auto &c : cases) {
        Map m = makeMap(c.w, c.h, c.x, c.y);
        const MTLSize size = [m physicalSizeForLayer:0], grain = m.physicalGranularity;
        printf("%s: screen %ux%u, physical %lux%lu, granularity %lux%lu\n", c.name, c.w, c.h, size.width, size.height,
               grain.width, grain.height);
        check(m.screenSize.width == c.w && m.screenSize.height == c.h && m.layerCount == 1 && m.device == dev,
              "%s: wrong properties", c.name);
        for (int axis = 0; axis < 2; ++axis) {
            const unsigned screen = axis ? c.h : c.w, physical = unsigned(axis ? size.height : size.width);
            const unsigned step = unsigned(axis ? grain.height : grain.width);
            const auto &q = axis ? c.y : c.x;
            auto s2p = [&](double v) { auto r = toPhysical(m, v, v); return double(axis ? r.y : r.x); };
            auto p2s = [&](double v) { auto r = toScreen(m, v, v); return double(axis ? r.y : r.x); };
            auto wanted = [&](double v) {
                if (q.size() == 1) return double(q[0]);
                const double t = std::clamp(v / screen, 0., 1.) * double(q.size() - 1);
                const size_t i = std::min(size_t(t), q.size() - 2);
                return q[i] + (q[i + 1] - q[i]) * (t - double(i));
            };
            check(s2p(0) == 0 && fabs(s2p(screen) - physical) < .5, "%s axis %d: end maps to %f of %u", c.name, axis, s2p(screen), physical);
            double inverse = 0, low = 1, slope = 0;
            unsigned changes = 0;
            for (unsigned p = 0; p < physical; ++p) {
                const double a = p2s(p), b = p2s(p + 1);
                inverse = std::max(inverse, fabs(s2p(p2s(p + .5)) - (p + .5)));
                for (double v : {a, b}) low = std::min(low, 1 / (b - a) - wanted(v));
                check(b - a >= 1 - (apple ? .01 : 1e-3), "%s axis %d: pixel %u is finer than the screen", c.name, axis, p);
                // Apple GPUs interpolate the rate inside a tile, so only the X1E can hold it exactly constant.
                if (!apple && p && fabs(b - a - slope) > 1e-3) {
                    ++changes;
                    check(p % step == 0, "%s axis %d: rate changes at pixel %u", c.name, axis, p);
                }
                slope = b - a;
            }
            for (unsigned v = 0; v <= screen; ++v) inverse = std::max(inverse, fabs(p2s(s2p(v)) - v));
            check(inverse < (apple ? .02 : 2e-3), "%s axis %d: round trip is off by %f", c.name, axis, inverse);
            check(low > (apple ? -.02 : -1e-3), "%s axis %d: quality is %f below the request", c.name, axis, -low);
            if (!apple) printf("  axis %d: rate changes %u, round trip %g, lowest margin %g\n", axis, changes, inverse, low);
        }
    }
    auto empty = [MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(64, 64, 1)];
    if (!apple) check([dev newRasterizationRateMapWithDescriptor:empty] == nil, "map without layers");
}

// The parameter buffer gives a shader the same mapping.
static void testDecoder() {
    NSError *error = nil;
    auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"decode"] error:&error];
    if (!check(pso != nil, "decode: %s", error.description.UTF8String)) return;
    for (const auto &c : cases) {
        Map m = makeMap(c.w, c.h, c.x, c.y);
        const auto layout = m.parameterBufferSizeAndAlign;
        const NSUInteger offset = (256 + layout.align - 1) / layout.align * layout.align;
        auto data = [dev newBufferWithLength:offset + layout.size options:MTLResourceStorageModeShared];
        [m copyParameterDataToBuffer:data offset:offset];
        const MTLSize size = [m physicalSizeForLayer:0];
        std::vector<simd_float2> in;
        // Points inside the physical size are valid for both directions.
        for (unsigned i = 0; i < 2000; ++i)
            in.push_back(simd_make_float2(i * 7919 % (size.width * 8) / 8.f, i * 104729 % (size.height * 8) / 8.f));
        auto src = [dev newBufferWithBytes:in.data() length:in.size() * 8 options:0];
        auto f = [dev newBufferWithLength:in.size() * 16 options:MTLResourceStorageModeShared];
        auto u = [dev newBufferWithLength:in.size() * 8 options:MTLResourceStorageModeShared];
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:data offset:offset atIndex:0];
        [enc setBuffer:src offset:0 atIndex:1];
        [enc setBuffer:f offset:0 atIndex:2];
        [enc setBuffer:u offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(in.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        if (!finish(cb, "decode")) return;
        double worst = 0;
        unsigned wrong = 0;
        for (size_t i = 0; i < in.size(); ++i) {
            const auto a = toPhysical(m, in[i].x, in[i].y), b = toScreen(m, in[i].x, in[i].y);
            const auto r = ((const simd_float4 *)f.contents)[i];
            worst = std::max<double>({worst, fabs(r.x - a.x), fabs(r.y - a.y), fabs(r.z - b.x), fabs(r.w - b.y)});
            // An integer names a pixel: the result is the pixel that contains its center.
            const auto n = toPhysical(m, floorf(in[i].x) + .5, floorf(in[i].y) + .5);
            const auto g = ((const simd_uint2 *)u.contents)[i];
            auto other = [](float v, uint32_t got) { return fabsf(v - roundf(v)) > .01 && uint32_t(v) != got; };
            wrong += other(n.x, g.x) || other(n.y, g.y);
        }
        check(worst < (apple ? .05 : 2e-3) && !wrong, "decode %s: off by %f, %u wrong integers", c.name, worst, wrong);
    }
}

// Every physical pixel reports its own position and the screen position the map gives for its center.
static unsigned compareCoordinates(Map m, const std::vector<simd_float4> &got, size_t stride, const char *name) {
    const MTLSize size = [m physicalSizeForLayer:0];
    unsigned position = 0, screen = 0;
    double worst = 0;
    for (unsigned y = 0; y < size.height; ++y) {
        for (unsigned x = 0; x < size.width; ++x) {
            const auto p = got[y * stride + x];
            const auto want = toScreen(m, x + .5, y + .5);
            position += p.x != x + .5f || p.y != y + .5f;
            const double error = std::max(fabs(p.z - want.x), fabs(p.w - want.y));
            worst = std::max(worst, error);
            screen += !(error < 1. / 32);
        }
    }
    check(!position && !screen, "%s: %u positions and %u screen coordinates wrong, up to %f", name, position, screen, worst);
    return position + screen;
}
static void testCoordinates(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    auto t = makeTexture(MTLPixelFormatRGBA32Float, unsigned(size.width), unsigned(size.height));
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {t})];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"coordFS", {t.pixelFormat})];
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    [enc endEncoding];
    if (finish(cb, c.name)) compareCoordinates(m, read<simd_float4>(t), size.width, c.name);
}

// Small quads whose edges avoid all pixel centers: each pixel shows the quad at its center.
static void testCells(const Case &c, unsigned cellW, unsigned cellH) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    auto t = makeTexture(MTLPixelFormatR32Float, unsigned(size.width), unsigned(size.height));
    std::vector<Quad> quads;
    const unsigned nx = c.w / cellW + 2, ny = c.h / cellH + 2;
    auto edge = [](unsigned i, unsigned n) { return float(int(i * n) - 1) + .28125f; };
    for (unsigned y = 0; y < ny; ++y)
        for (unsigned x = 0; x < nx; ++x)
            quads.push_back(Quad{simd_make_float4(edge(x, cellW), edge(y, cellH), edge(x + 1, cellW), edge(y + 1, cellH)),
                                 simd_make_float4(float(1 + y * nx + x), 0, 0, 0), simd_make_float2(.5f, .5f), {}});
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {t})];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"valueFS", {t.pixelFormat})];
    drawQuads(enc, c.w, c.h, quads);
    [enc endEncoding];
    if (!finish(cb, c.name)) return;
    const auto got = read<float>(t);
    unsigned wrong = 0, skipped = 0;
    for (unsigned y = 0; y < size.height; ++y) {
        for (unsigned x = 0; x < size.width; ++x) {
            const auto s = toScreen(m, x + .5, y + .5);
            const double cx = (s.x + 1 - .28125) / cellW, cy = (s.y + 1 - .28125) / cellH;
            if (fabs(cx - round(cx)) * cellW < .02 || fabs(cy - round(cy)) * cellH < .02) { // only with fractional rates
                ++skipped;
                continue;
            }
            wrong += got[y * size.width + x] != 1 + floor(cy) * nx + floor(cx);
        }
    }
    check(!wrong && (apple || !skipped), "%s cells: %u of %lu pixels wrong, %u skipped", c.name, wrong, size.width * size.height, skipped);
}

// A linear surface without padding rows, as window and video surfaces are.
static void testSurface(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    const size_t row = (size.width * 4 + 63) & ~size_t(63);
    id surface = (__bridge_transfer id)IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth: @(size.width), (id)kIOSurfaceHeight: @(size.height), (id)kIOSurfaceBytesPerElement: @4,
        (id)kIOSurfaceBytesPerRow: @(row), (id)kIOSurfacePixelFormat: @(uint32_t('BGRA'))});
    auto ref = (__bridge IOSurfaceRef)surface;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:size.width height:size.height mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModeShared;
    auto t = [dev newTextureWithDescriptor:d iosurface:ref plane:0];
    if (!check(t != nil, "%s: no texture for the surface", c.name)) return;
    std::vector<Quad> quads;
    const unsigned cell = 47, nx = c.w / cell + 1, ny = c.h / cell + 1;
    for (unsigned i = 0; i < nx * ny; ++i) {
        const float x = float(i % nx * cell) + .28125f, y = float(i / nx * cell) + .28125f;
        const unsigned id = i + 1;
        quads.push_back(Quad{simd_make_float4(x, y, x + cell, y + cell),
                             simd_make_float4(float(id >> 16), float(id >> 8 & 255), float(id & 255), 255) / 255, simd_make_float2(.5f, .5f), {}});
    }
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {t})];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"valueFS", {t.pixelFormat})];
    drawQuads(enc, c.w, c.h, quads);
    [enc endEncoding];
    if (!finish(cb, "surface")) return;
    IOSurfaceLock(ref, kIOSurfaceLockReadOnly, nullptr);
    unsigned wrong = 0;
    for (unsigned y = 0; y < size.height; ++y) {
        const auto *line = (const uint32_t *)((const char *)IOSurfaceGetBaseAddress(ref) + y * IOSurfaceGetBytesPerRow(ref));
        for (unsigned x = 0; x < size.width; ++x) {
            const auto s = toScreen(m, x + .5, y + .5);
            const double cx = (s.x - .28125) / cell, cy = (s.y - .28125) / cell;
            if (apple && (fabs(cx - round(cx)) * cell < .02 || fabs(cy - round(cy)) * cell < .02)) continue;
            const uint32_t want = cx < 0 || cy < 0 ? 0 : 0xff000000u | unsigned(1 + floor(cy) * nx + floor(cx));
            wrong += line[x] != want;
        }
    }
    IOSurfaceUnlock(ref, kIOSurfaceLockReadOnly, nullptr);
    check(!wrong, "%s surface: %u of %lu pixels wrong", c.name, wrong, size.width * size.height);
}

// Full rate everywhere is the plain rendering, bit for bit.
static void testUniform(unsigned w, unsigned h) {
    std::vector<Quad> quads;
    for (unsigned i = 0; i < 200; ++i) {
        const float x = float(i * 7919 % w), y = float(i * 104729 % h);
        quads.push_back(Quad{simd_make_float4(x, y, x + 3.3f + i, y + 5.7f + i * .5f),
                             simd_make_float4(i / 255.f, 1 - i / 255.f, .25f, .1f), simd_make_float2(i / 200.f, 1 - i / 200.f), {}});
    }
    Map m = makeMap(w, h, {1}, {1});
    check([m physicalSizeForLayer:0].width == w && [m physicalSizeForLayer:0].height == h, "full rate is not 1:1");
    std::vector<uint32_t> images[2];
    auto pso = makePipeline(@"quadVS", @"valueFS", {MTLPixelFormatRGBA8Unorm}, MTLPixelFormatDepth32Float, true);
    auto dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    dd.depthWriteEnabled = YES;
    auto ds = [dev newDepthStencilStateWithDescriptor:dd];
    for (int i = 0; i < 2; ++i) {
        auto t = makeTexture(MTLPixelFormatRGBA8Unorm, w, h);
        auto cb = [queue commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:makePass(i ? m : nil, {t}, makeTexture(MTLPixelFormatDepth32Float, w, h))];
        [enc setRenderPipelineState:pso];
        [enc setDepthStencilState:ds];
        drawQuads(enc, w, h, quads);
        [enc endEncoding];
        if (!finish(cb, "uniform")) return;
        images[i] = read<uint32_t>(t);
    }
    unsigned wrong = 0;
    for (size_t i = 0; i < images[0].size(); ++i) wrong += images[0][i] != images[1][i];
    check(!wrong, "uniform %ux%u: %u pixels differ from plain rendering", w, h, wrong);
}

// Two slopes that cross: the depth test decides per pixel, and the stored depth is that of the center.
static void testDepth(const Case &c, bool memoryless, bool stencil) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    const auto format = stencil ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatDepth32Float;
    auto t = makeTexture(MTLPixelFormatR32Float, unsigned(size.width), unsigned(size.height));
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:size.width height:size.height mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | (memoryless ? 0 : MTLTextureUsageShaderRead);
    td.storageMode = memoryless ? MTLStorageModeMemoryless : MTLStorageModePrivate;
    auto z = [dev newTextureWithDescriptor:td];
    auto rp = makePass(m, {t}, z);
    if (memoryless) rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    auto dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    dd.depthWriteEnabled = YES;
    if (stencil) {
        rp.stencilAttachment.texture = z;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        auto s = [MTLStencilDescriptor new];
        s.stencilCompareFunction = MTLCompareFunctionEqual;
        s.depthStencilPassOperation = MTLStencilOperationIncrementClamp;
        dd.frontFaceStencil = dd.backFaceStencil = s;
    }
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"valueFS", {t.pixelFormat}, format, false, 1, stencil)];
    [enc setDepthStencilState:[dev newDepthStencilStateWithDescriptor:dd]];
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h, simd_make_float4(1, 0, 0, 0), simd_make_float2(.1f, .9f)),
                              whole(c.w, c.h, simd_make_float4(2, 0, 0, 0), simd_make_float2(.7f, .2f))});
    [enc endEncoding];
    if (!finish(cb, "depth")) return;
    const auto color = read<float>(t);
    std::vector<float> depth;
    if (!memoryless && !stencil) depth = read<float>(z);
    unsigned wrong = 0, wrongDepth = 0;
    for (unsigned y = 0; y < size.height; ++y) {
        for (unsigned x = 0; x < size.width; ++x) {
            const double u = toScreen(m, x + .5, y + .5).x / c.w, a = .1 + .8 * u, b = .7 - .5 * u;
            // With the stencil test only the first quad passes.
            if (fabs(a - b) > 1e-4) wrong += color[y * size.width + x] != (stencil || a < b ? 1 : 2);
            if (!depth.empty()) wrongDepth += fabs(depth[y * size.width + x] - std::min(a, b)) > 1e-4;
        }
    }
    check(!wrong && !wrongDepth, "%s depth%s%s: %u colors and %u depths wrong", c.name, memoryless ? " memoryless" : "",
          stencil ? " with stencil" : "", wrong, wrongDepth);
}

static void testAttachments(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    const unsigned w = unsigned(size.width), h = unsigned(size.height);
    auto a = makeTexture(MTLPixelFormatRGBA32Float, w, h), b = makeTexture(MTLPixelFormatRG16Float, w, h);
    auto n = makeTexture(MTLPixelFormatR32Uint, w, h);
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {a, b, n}, makeTexture(MTLPixelFormatDepth32Float, w, h))];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"manyFS", {a.pixelFormat, b.pixelFormat, n.pixelFormat}, MTLPixelFormatDepth32Float)];
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    [enc endEncoding];
    if (!finish(cb, "attachments")) return;
    compareCoordinates(m, read<simd_float4>(a), w, "first of three attachments");
    const auto half = read<simd_half2>(b);
    const auto ints = read<uint32_t>(n);
    unsigned wrong = 0;
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            const auto s = toScreen(m, x + .5, y + .5);
            wrong += fabs(half[y * w + x].x - s.x) > .1 + s.x / 1024 || fabs(half[y * w + x].y - s.y) > .1 + s.y / 1024 || ints[y * w + x] != x * 65536 + y;
        }
    }
    check(!wrong, "%s attachments: %u pixels wrong", c.name, wrong);
}

// A one-byte format has another GMEM alignment.
static void testBytes(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    const unsigned w = unsigned(size.width), h = unsigned(size.height);
    auto a = makeTexture(MTLPixelFormatRGBA32Float, w, h), b = makeTexture(MTLPixelFormatR8Unorm, w, h);
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {a, b})];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"bytesFS", {a.pixelFormat, b.pixelFormat})];
    const float third = c.w / 3 + .28125f;
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h, simd_make_float4(51 / 255.f, 0, 0, 0)),
                              Quad{simd_make_float4(third, 0, c.w, c.h), simd_make_float4(204 / 255.f, 0, 0, 0), simd_make_float2(.5f, .5f), {}}});
    [enc endEncoding];
    if (!finish(cb, "bytes")) return;
    compareCoordinates(m, read<simd_float4>(a), w, "beside bytes");
    const auto got = read<uint8_t>(b);
    unsigned wrong = 0;
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) wrong += got[y * w + x] != (toScreen(m, x + .5, y + .5).x < third ? 51 : 204);
    check(!wrong, "%s bytes: %u pixels wrong", c.name, wrong);
}

// Viewports and scissors are given in screen pixels.
static void testScissors(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    struct Setup {
        MTLViewport vp;
        MTLScissorRect sc;
    };
    const double w = c.w, h = c.h;
    const std::vector<Setup> setups = {
        {{0, 0, w, h, 0, 1}, {101, 67, 333, 251}},
        {{0, 0, w, h, 0, 1}, {c.w / 2, c.h / 2, c.w - c.w / 2, c.h - c.h / 2}},
        {{0, 0, w, h, 0, 1}, {c.w - 3, 0, 1, c.h}},
        {{64, 32, w / 2, h / 2, 0, 1}, {0, 0, c.w, c.h}},
        {{-100, -50, w * 2, h * 2, 0, 1}, {7, 9, c.w - 20, c.h - 30}},
        {{w / 4, h / 4, w / 2, h / 2, 0, 1}, {c.w / 3, c.h / 3, c.w / 3, c.h / 3}},
    };
    auto t = makeTexture(MTLPixelFormatRGBA32Float, unsigned(size.width), unsigned(size.height));
    auto pso = makePipeline(@"quadVS", @"coordFS", {t.pixelFormat});
    for (size_t i = 0; i < setups.size(); ++i) {
        const auto &s = setups[i];
        auto cb = [queue commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {t})];
        [enc setRenderPipelineState:pso];
        [enc setViewport:s.vp];
        [enc setScissorRect:s.sc];
        drawQuads(enc, float(s.vp.width), float(s.vp.height), {whole(float(s.vp.width), float(s.vp.height))});
        [enc endEncoding];
        if (!finish(cb, "scissor")) return;
        const auto got = read<simd_float4>(t);
        const double x0 = std::max<double>(s.sc.x, s.vp.originX), x1 = std::min<double>(s.sc.x + s.sc.width, s.vp.originX + s.vp.width);
        const double y0 = std::max<double>(s.sc.y, s.vp.originY), y1 = std::min<double>(s.sc.y + s.sc.height, s.vp.originY + s.vp.height);
        unsigned wrong = 0, covered = 0;
        for (unsigned y = 0; y < size.height; ++y) {
            for (unsigned x = 0; x < size.width; ++x) {
                const auto p = toScreen(m, x + .5, y + .5);
                const double nearest = std::min({fabs(p.x - x0), fabs(p.x - x1), fabs(p.y - y0), fabs(p.y - y1)});
                const auto g = got[y * size.width + x];
                // A center exactly on an edge belongs to the pixel right of or below it.
                if (apple ? nearest < .02 : false) continue;
                const bool in = p.x >= x0 && p.x < x1 && p.y >= y0 && p.y < y1;
                covered += in;
                wrong += in ? g.x != x + .5f || g.y != y + .5f || fabs(g.z + s.vp.originX - p.x) > .04 || fabs(g.w + s.vp.originY - p.y) > .04
                            : g.x != 0 || g.w != 0;
            }
        }
        check(!wrong, "%s viewport and scissor %zu: %u pixels wrong, %u covered", c.name, i, wrong, covered);
    }
}

static void testViewportArray(const Case &c, unsigned count) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    auto t = makeTexture(MTLPixelFormatR32Float, unsigned(size.width), unsigned(size.height));
    std::vector<MTLViewport> vps;
    std::vector<MTLScissorRect> scs;
    const unsigned step = c.w / count / 4 * 4;
    for (unsigned i = 0; i < count; ++i) {
        vps.push_back({double(i * step), 0, double(step), double(c.h), 0, 1});
        scs.push_back({i * step, i * 4, step, c.h - i * 4});
    }
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {t})];
    [enc setRenderPipelineState:makePipeline(@"viewportVS", @"viewportFS", {t.pixelFormat})];
    [enc setViewports:vps.data() count:count];
    [enc setScissorRects:scs.data() count:count];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:count];
    [enc endEncoding];
    if (!finish(cb, "viewport array")) return;
    const auto got = read<float>(t);
    unsigned wrong = 0;
    for (unsigned y = 0; y < size.height; ++y) {
        for (unsigned x = 0; x < size.width; ++x) {
            const auto p = toScreen(m, x + .5, y + .5);
            const unsigned i = unsigned(p.x / step);
            if (apple && (fabs(p.x / step - round(p.x / step)) * step < .02 || fabs(p.y - i * 4) < .02)) continue;
            wrong += got[y * size.width + x] != (i < count && p.y >= i * 4 ? i + 1 : 0);
        }
    }
    check(!wrong, "%s with %u viewports: %u pixels wrong", c.name, count, wrong);
}

// Blending, framebuffer fetch, several pipelines and queries in one pass.
static void testPassState(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    auto t = makeTexture(MTLPixelFormatRGBA32Float, unsigned(size.width), unsigned(size.height));
    auto query = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    auto rp = makePass(m, {t});
    rp.visibilityResultBuffer = query;
    const float mid = c.w / 2 + .28125f;
    const Quad right{simd_make_float4(mid, 0, c.w, c.h), simd_make_float4(3, 5, 7, 9), simd_make_float2(.5f, .5f), {}};
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"coordFS", {t.pixelFormat})];
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    [enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"fetchFS", {t.pixelFormat})];
    drawQuads(enc, c.w, c.h, {right});
    [enc setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"valueFS", {t.pixelFormat}, MTLPixelFormatInvalid, true)];
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h, simd_make_float4(1, 1, 1, 1))});
    [enc endEncoding];
    if (!finish(cb, "pass state")) return;
    auto got = read<simd_float4>(t);
    uint64_t covered = 0;
    for (unsigned y = 0; y < size.height; ++y) {
        for (unsigned x = 0; x < size.width; ++x) {
            auto &p = got[y * size.width + x];
            p -= 1;
            if (toScreen(m, x + .5, y + .5).x < mid) continue;
            ++covered;
            p = (p - right.value) / 2;
        }
    }
    compareCoordinates(m, got, size.width, "blending and framebuffer fetch");
    const uint64_t counted = ((const uint64_t *)query.contents)[1];
    check(counted == covered, "query counted %llu of %llu physical pixels", counted, covered);
}

// A target larger than the packed image keeps its other pixels, and a plain pass after it is not affected.
static void testSurroundings(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    const unsigned w = unsigned(size.width) + 101, h = unsigned(size.height) + 75;
    auto t = makeTexture(MTLPixelFormatRGBA32Float, w, h), after = makeTexture(MTLPixelFormatRGBA32Float, c.w, c.h);
    auto pso = makePipeline(@"quadVS", @"coordFS", {t.pixelFormat}), fill = makePipeline(@"quadVS", @"valueFS", {t.pixelFormat});
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(nil, {t})];
    [enc setRenderPipelineState:fill];
    drawQuads(enc, w, h, {whole(w, h, simd_make_float4(-1, -2, -3, -4))});
    [enc endEncoding];
    enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {t})];
    [enc setRenderPipelineState:pso];
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    [enc endEncoding];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:c.w height:c.h mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeMemoryless;
    auto rp = makePass(nil, {after}, [dev newTextureWithDescriptor:td]);
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"coordFS", {t.pixelFormat}, MTLPixelFormatDepth32Float)];
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    [enc endEncoding];
    if (!finish(cb, "surroundings")) return;
    const auto got = read<simd_float4>(t), plain = read<simd_float4>(after);
    compareCoordinates(m, got, w, "larger target");
    unsigned outside = 0, wrong = 0;
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            // Clearing may extend to the next tile; Apple GPUs use 32 pixels.
            const unsigned slack = apple ? 32 : 0;
            if (x < size.width + slack && y < size.height + slack) continue;
            outside += !simd_all(got[y * w + x] == simd_make_float4(-1, -2, -3, -4));
        }
    }
    for (unsigned y = 0; y < c.h; ++y)
        for (unsigned x = 0; x < c.w; ++x) {
            const auto p = plain[y * c.w + x];
            wrong += p.x != x + .5f || p.y != y + .5f || fabs(p.z - p.x) > .01 || fabs(p.w - p.y) > .01;
        }
    check(!outside, "%s: %u pixels outside the packed image changed", c.name, outside);
    check(!wrong, "%s: %u pixels of the next plain pass wrong", c.name, wrong);
}

// Render a gradient at variable rate, then restore the screen from the parameter buffer.
static void testRestore(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    auto packed = makeTexture(MTLPixelFormatRGBA32Float, unsigned(size.width), unsigned(size.height));
    if (![dev supports32BitFloatFiltering]) packed = makeTexture(MTLPixelFormatRGBA16Float, unsigned(size.width), unsigned(size.height));
    auto screen = makeTexture(MTLPixelFormatRGBA32Float, c.w, c.h);
    auto data = [dev newBufferWithLength:m.parameterBufferSizeAndAlign.size options:MTLResourceStorageModeShared];
    [m copyParameterDataToBuffer:data offset:0];
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {packed})];
    [enc setRenderPipelineState:makePipeline(@"quadVS", @"coordFS", {packed.pixelFormat})];
    drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    [enc endEncoding];
    enc = [cb renderCommandEncoderWithDescriptor:makePass(nil, {screen})];
    [enc setRenderPipelineState:makePipeline(@"fullVS", @"restoreFS", {screen.pixelFormat})];
    const float limit[2] = {float(size.width), float(size.height)};
    [enc setFragmentTexture:packed atIndex:0];
    [enc setFragmentBuffer:data offset:0 atIndex:0];
    [enc setFragmentBytes:limit length:8 atIndex:1];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    if (!finish(cb, "restore")) return;
    const auto got = read<simd_float4>(screen);
    unsigned wrong = 0;
    double worst = 0;
    for (unsigned y = 0; y < c.h; ++y) {
        for (unsigned x = 0; x < c.w; ++x) {
            const auto g = got[y * c.w + x];
            // Exact inside a zone. Between two rates, and at the border, at most one coarse pixel apart.
            auto step = [&](double p, bool vertical) {
                const auto a = toScreen(m, p - 1, p - 1), b = toScreen(m, p + 1, p + 1);
                return vertical ? b.y - a.y : b.x - a.x;
            };
            const auto p = toPhysical(m, x + .5, y + .5);
            const double ex = fabs(g.z - (x + .5)), ey = fabs(g.w - (y + .5));
            worst = std::max({worst, ex, ey});
            wrong += ex > step(p.x, false) / 2 + .1 || ey > step(p.y, true) / 2 + .1;
        }
    }
    check(!wrong, "%s restored: %u pixels wrong, up to %f", c.name, wrong, worst);
    printf("%s restored: largest error %.2f screen pixels\n", c.name, worst);
}

static id<MTLRenderPipelineState> makeMeshPipeline(NSString *fs, MTLPixelFormat format) {
    auto d = [MTLMeshRenderPipelineDescriptor new];
    d.meshFunction = [lib newFunctionWithName:@"fullMS"];
    d.fragmentFunction = [lib newFunctionWithName:fs];
    d.colorAttachments[0].pixelFormat = format;
    NSError *error = nil;
    auto pso = [dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
    if (!check(pso != nil, "mesh pipeline: %s", error.description.UTF8String)) exit(1);
    return pso;
}
static void drawMesh(id<MTLRenderCommandEncoder> enc, id<MTLRenderPipelineState> pso, unsigned w, unsigned h, id<MTLBuffer> in) {
    const float size[2] = {float(w), float(h)};
    [enc setRenderPipelineState:pso];
    [enc setMeshBytes:size length:8 atIndex:0];
    [enc setMeshBuffer:in offset:0 atIndex:1];
    [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
        threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
}
// A mesh draw is scaled like any other.
static void testMesh(const Case &c) {
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    auto t = makeTexture(MTLPixelFormatRGBA32Float, unsigned(size.width), unsigned(size.height));
    auto other = [dev newBufferWithLength:4 options:0];
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {t})];
    drawMesh(enc, makeMeshPipeline(@"coordFS", t.pixelFormat), c.w, c.h, other);
    [enc endEncoding];
    if (finish(cb, "mesh")) compareCoordinates(m, read<simd_float4>(t), size.width, "mesh");
}

// What the X1E does not support has to fail with an explanation, never render without the map.
static void testRefusals() {
    if (apple) return;
    const Case &c = cases[0];
    Map m = makeMap(c.w, c.h, c.x, c.y);
    const MTLSize size = [m physicalSizeForLayer:0];
    const unsigned w = unsigned(size.width), h = unsigned(size.height);
    const auto format = MTLPixelFormatRGBA8Unorm;
    auto plain = makePipeline(@"quadVS", @"valueFS", {format});
    auto draw = [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:plain];
        drawQuads(enc, c.w, c.h, {whole(c.w, c.h, simd_make_float4(1, 1, 1, 1))});
    };
    auto refuse = [&](const char *name, MTLRenderPassDescriptor *rp, std::function<void(id<MTLRenderCommandEncoder>)> body) {
        auto cb = [queue commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (enc) body(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const char *text = cb.error.localizedDescription.UTF8String;
        check(cb.status == MTLCommandBufferStatusError, "%s was not refused", name);
        check(text && (strstr(text, "rasterizationRateMap") || strstr(text, "rasterization rate map")), "%s: no explanation", name);
        printf("%s: %s\n", name, text ?: "-");
    };
    auto rp = makePass(m, {makeTexture(format, w, h)});
    rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    refuse("load", rp, draw);
    refuse("small target", makePass(m, {makeTexture(format, w - 1, h)}), draw);
    rp = makePass(m, {makeTexture(format, w, h, 1, 2)});
    rp.renderTargetArrayLength = 2;
    refuse("two layers", rp, draw);
    rp = makePass(m, {makeTexture(format, w, h, 4)});
    refuse("four samples", rp, [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:makePipeline(@"quadVS", @"valueFS", {format}, MTLPixelFormatInvalid, false, 4)];
        drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    });
    // Points are drawn at their place, but keep their size in physical pixels.
    auto target = makeTexture(format, w, h);
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:makePass(m, {target})];
    [enc setRenderPipelineState:makePipeline(@"pointVS", @"whiteFS", {format})];
    [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:1];
    [enc endEncoding];
    if (finish(cb, "points")) {
        const auto pixels = read<simd_uchar4>(target);
        const auto at = [m mapScreenToPhysicalCoordinates:MTLCoordinate2DMake(c.w / 2.0f, c.h / 2.0f) forLayer:0];
        size_t lit = 0;
        for (auto &v : pixels) lit += v.x == 255;
        check(pixels[size_t(at.y) * w + size_t(at.x)].x == 255, "no point at %.1f %.1f", at.x, at.y);
        check(lit >= 49 && lit <= 81, "a point of 8 pixels covers %zu", lit);
        printf("points: %zu pixels\n", lit);
    }
    auto counter = [dev newBufferWithLength:4 options:0];
    refuse("storage writes", makePass(m, {makeTexture(format, w, h)}), [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:makePipeline(@"quadVS", @"writeFS", {format})];
        [enc setFragmentBuffer:counter offset:0 atIndex:0];
        drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    });
    refuse("memory barrier", makePass(m, {makeTexture(format, w, h)}), [&](id<MTLRenderCommandEncoder> enc) {
        draw(enc);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageVertex];
        draw(enc);
    });
    for (int plane = 0; plane < 2; ++plane) {
        const auto depthFormat = MTLPixelFormatDepth32Float_Stencil8;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depthFormat width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModePrivate;
        auto z = [dev newTextureWithDescriptor:td];
        rp = makePass(m, {makeTexture(format, w, h)}, z);
        rp.stencilAttachment.texture = z;
        rp.stencilAttachment.loadAction = plane ? MTLLoadActionLoad : MTLLoadActionClear;
        if (!plane) rp.depthAttachment.loadAction = MTLLoadActionLoad;
        refuse(plane ? "stencil load" : "depth load", rp, [](id<MTLRenderCommandEncoder>) {});
    }
    NSError *error = nil;
    auto td = [MTLTileRenderPipelineDescriptor new];
    td.tileFunction = [lib newFunctionWithName:@"tileCS"];
    td.colorAttachments[0].pixelFormat = format;
    auto tile = [dev newRenderPipelineStateWithTileDescriptor:td options:MTLPipelineOptionNone reflection:nil error:&error];
    if (check(tile != nil, "tile pipeline: %s", error.description.UTF8String)) {
        refuse("tile shader", makePass(m, {makeTexture(format, w, h)}), [&](id<MTLRenderCommandEncoder> enc) {
            draw(enc);
            [enc setRenderPipelineState:tile];
            [enc dispatchThreadsPerTile:MTLSizeMake(32, 32, 1)];
        });
    }
    refuse("tile memory", makePass(m, {makeTexture(format, w, h)}), [&](id<MTLRenderCommandEncoder> enc) {
        [enc setThreadgroupMemoryLength:256 offset:0 atIndex:0];
        draw(enc);
    });
    refuse("raster order group", makePass(m, {makeTexture(format, w, h)}), [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:makePipeline(@"quadVS", @"orderedFS", {format})];
        drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    });
    auto own = makeTexture(format, w, h);
    refuse("reading the target", makePass(m, {own}), [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:makePipeline(@"quadVS", @"ownFS", {format})];
        [enc setFragmentTexture:own atIndex:0];
        drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
    });
    // The mesh stage has to see what the draw wrote, so the pass would be split and continued with a load.
    refuse("mesh reading a draw's write", makePass(m, {makeTexture(format, w, h)}), [&](id<MTLRenderCommandEncoder> enc) {
        [enc setRenderPipelineState:makePipeline(@"quadVS", @"writeFS", {format})];
        [enc setFragmentBuffer:counter offset:0 atIndex:0];
        drawQuads(enc, c.w, c.h, {whole(c.w, c.h)});
        auto pso = makeMeshPipeline(@"valueFS", format);
        [enc setRenderPipelineState:pso];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageFragment
                       beforeStages:MTLRenderStageMesh];
        drawMesh(enc, pso, c.w, c.h, counter);
    });
    // An accepted pass still works afterwards.
    testCells(c, 41, 23);
    float one = 1;
    auto layer = [[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(1, 1, 0) horizontal:&one vertical:&one];
    MTLRasterizationRateLayerDescriptor *const layers[] = {layer, layer};
    check([dev newRasterizationRateMapWithDescriptor:[MTLRasterizationRateMapDescriptor
              rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(64, 64, 1) layerCount:2 layers:layers]] == nil,
          "map with two layers");
}

// Not part of the default run: GPU and CPU time with and without a map.
static void timing() {
    const unsigned w = 2560, h = 1440;
    std::vector<Quad> quads;
    for (unsigned i = 0; i < 300; ++i)
        quads.push_back(Quad{simd_make_float4(float(i * 7919 % w), float(i * 104729 % h), float(i * 7919 % w + 200), float(i * 104729 % h + 150)),
                             simd_make_float4(1, i / 300.f, 0, 1), simd_make_float2(.5f, .5f), {}});
    const bool supported = [dev supportsRasterizationRateMapWithLayerCount:1];
    Map full = supported ? makeMap(w, h, {1}, {1}) : nil;
    Map center = supported ? makeMap(w, h, {.25f, .25f, 1, .25f, .25f}, {.25f, .25f, 1, .25f, .25f}) : nil;
    for (NSString *fs in @[@"valueFS", @"slowFS"]) {
        auto pso = makePipeline(@"quadVS", fs, {MTLPixelFormatBGRA8Unorm}, MTLPixelFormatDepth32Float);
        for (int mode = 0; mode < (supported ? 3 : 1); ++mode) {
            Map m = mode == 0 ? nil : mode == 1 ? full : center;
            const MTLSize size = m ? [m physicalSizeForLayer:0] : MTLSizeMake(w, h, 1);
            auto t = makeTexture(MTLPixelFormatBGRA8Unorm, unsigned(size.width), unsigned(size.height));
            auto z = makeTexture(MTLPixelFormatDepth32Float, unsigned(size.width), unsigned(size.height));
            std::vector<double> gpu, cpu;
            for (int i = 0; i < 80; ++i) {
                @autoreleasepool {
                    auto rp = makePass(m, {t}, z);
                    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
                    const double start = CFAbsoluteTimeGetCurrent();
                    auto cb = [queue commandBuffer];
                    auto enc = [cb renderCommandEncoderWithDescriptor:rp];
                    [enc setRenderPipelineState:pso];
                    const float dims[2] = {w, h};
                    [enc setVertexBytes:dims length:8 atIndex:0];
                    for (unsigned q = 0; q < quads.size(); q += 20) {
                        [enc setVertexBytes:&quads[q] length:20 * sizeof(Quad) atIndex:1];
                        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:20];
                    }
                    [enc endEncoding];
                    [cb commit];
                    const double end = CFAbsoluteTimeGetCurrent();
                    [cb waitUntilCompleted];
                    if (i < 10) continue;
                    gpu.push_back(cb.GPUEndTime - cb.GPUStartTime);
                    cpu.push_back(end - start);
                }
            }
            std::sort(gpu.begin(), gpu.end());
            std::sort(cpu.begin(), cpu.end());
            printf("%s %-12s %4lux%-4lu GPU %.3f ms, encode and commit %.3f ms (medians)\n", fs.UTF8String,
                   mode == 0 ? "no map" : mode == 1 ? "full rate" : "center", size.width, size.height, gpu[gpu.size() / 2] * 1e3, cpu[cpu.size() / 2] * 1e3);
        }
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        apple = [dev supportsFamily:MTLGPUFamilyApple7] && [dev.name hasPrefix:@"Apple"];
        NSError *error = nil;
        lib = [dev newLibraryWithSource:msl options:nil error:&error];
        if (!lib) {
            printf("FAIL library: %s\n", error.description.UTF8String);
            return 1;
        }
        if (argc > 1 && !strcmp(argv[1], "timing")) {
            timing();
            return 0;
        }
        auto each = [&](std::function<void(const Case &)> body) {
            for (const auto &c : cases) body(c);
        };
        const Case big = {"4K", 3840, 2160, {.2f, .5f, 1, 1, .5f, .2f}, {.2f, .5f, 1, 1, .5f, .2f}};
        const std::vector<std::pair<const char *, std::function<void()>>> tests = {
            {"mapping", testMapping},
            {"decoder", testDecoder},
            {"uniform", [] { testUniform(1024, 768); testUniform(1021, 677); testUniform(3000, 1900); }},
            {"half", [] { testCoordinates(cases[0]); }},
            {"steps", [] { testCoordinates(cases[2]); }},
            {"coordinates", [&] { each(testCoordinates); }},
            {"cells", [&] { each([](const Case &c) { testCells(c, 41, 23); testCells(c, 9, 7); }); }},
            {"depth", [&] { each([](const Case &c) { testDepth(c, false, false); testDepth(c, true, false); }); }},
            {"attachments", [&] { each(testAttachments); }},
            {"scissors", [&] { each([](const Case &c) { if (c.w > 500) testScissors(c); }); }},
            {"viewports", [&] { each([](const Case &c) { if (c.w > 500) { testViewportArray(c, 5); testViewportArray(c, 9); } }); }},
            {"state", [&] { each(testPassState); }},
            {"surroundings", [&] { each(testSurroundings); }},
            {"restore", [&] { each(testRestore); }},
            {"large", [&] { testCoordinates(big); testAttachments(big); testDepth(big, true, false); testCells(big, 41, 23); }},
            {"surface", [&] { each(testSurface); }},
            {"bytes", [&] { each(testBytes); }},
            {"stencil", [&] { each([](const Case &c) { testDepth(c, false, true); testDepth(c, true, true); }); }},
            {"mesh", [&] { each(testMesh); }},
            {"refusals", testRefusals},
        };
        unsigned ran = 0;
        for (const auto &[name, body] : tests) {
            if (argc > 1 && std::none_of(argv + 1, argv + argc, [&, n = name](const char *a) { return !strcmp(a, n); })) continue;
            @autoreleasepool {
                const unsigned before = failures;
                body();
                printf("%s %s\n", failures == before ? "PASS" : "FAILED", name);
            }
            ++ran;
        }
        printf("RATE_MAP %u tests, %u failures\n", ran, failures);
        return failures || !ran;
    }
}
