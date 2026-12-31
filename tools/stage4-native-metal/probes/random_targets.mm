// SPDX-License-Identifier: MIT
// clang++ -O2 -std=c++20 -fobjc-arc random_targets.mm -framework Foundation -framework Metal -o random_targets
// ./random_targets [first seed] [count] [features] [operation limit]
//
// Random render passes on levels, slices, cube faces and multisampled targets, compared with an exact CPU model.
// random_passes covers plain 2D targets; this one covers what they leave out.
// Features: d depth and stencil (D16, D32, D32S8, S8 next to a depth buffer), a sample other subresources, m
// multisampled targets with color, depth and stencil resolves, l levels and slices, y layered passes, 2 a second color
// target, t memoryless attachments, k discard, z depth from the shader, f framebuffer fetch, i tile kernels, w color
// write masks, b copies and uploads, c compute writes, n untracked textures with fences, q several command buffers, x different actions
// for the attachments of a multisampled pass (not on an M1, see below).
// LOG=1 lists the operations, SKIP=mask leaves operations out, SKIP_DRAWS=mask leaves draws of the last one out.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Rng {
    uint64_t s;
    uint32_t n() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t)(s >> 16);
    }
    int r(int a, int b) { return a + (int)(n() % (uint32_t)(b - a + 1)); }
    bool p(int pct) { return (int)(n() % 100) < pct; }
};
static Rng sub(uint64_t seed, int a, int b) {
    const uint64_t x = (seed * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(a + 1) * 0xD1B54A32D192ED03ull) ^
                       ((uint64_t)(b + 7) * 0x94D049BB133111EBull);
    Rng r{x | 1};
    for (int i = 0; i < 5; i++) r.n();
    return r;
}
struct Box { int x0, y0, x1, y1; };

// One level of one slice. Pixels are stored per sample, a color as RGBA8 in every format.
struct Sub {
    int w, h;
    bool known, knownStencil;
    std::vector<uint32_t> color;
    std::vector<float> depth;
    std::vector<uint8_t> stencil;
};
struct Image {
    id<MTLTexture> t;
    MTLPixelFormat format;
    int samples, levels, slices;
    bool hasDepth, hasStencil, writable;
    std::vector<Sub> subs;
    Sub &at(int level, int slice) { return subs[slice * levels + level]; }
    bool isColor() const { return !hasDepth && !hasStencil; }
};
struct Ref {
    int image = -1, level = 0, slice = 0;
    explicit operator bool() const { return image >= 0; }
};
// Modes: 1 sample a color, 2 discard in a pattern, 4 sample a depth.
struct Args {
    float box[4], color[4];
    int off[2];
    float z, shaderZ;
    int mode, layer, lod, slice;
    uint32_t mask, pad[3];
};
static const char *kSource = R"(#include <metal_stdlib>
using namespace metal;
struct Args { float4 box, color; int2 off; float z, shaderZ; int mode, layer, lod, slice; uint mask; uint pad[3]; };
struct Flat { float4 p [[position]]; };
struct Layered { float4 p [[position]]; uint layer [[render_target_array_index]]; };
static float4 corner(uint i, constant Args &a) { return float4(mix(a.box.xy, a.box.zw, float2(i & 1, i >> 1)), a.z, 1); }
vertex Flat vs(uint i [[vertex_id]], constant Args &a [[buffer(0)]]) { return {corner(i, a)}; }
vertex Layered vs_layered(uint i [[vertex_id]], constant Args &a [[buffer(0)]]) { return {corner(i, a), uint(a.layer)}; }
struct Two { float4 a [[color(0)]], b [[color(1)]]; };
static float4 shade(float4 p, constant Args &a, texture2d_array<float> x, depth2d_array<float> d) {
    constexpr sampler s(filter::nearest, mip_filter::nearest, address::clamp_to_edge);
    const uint2 at = uint2(clamp(int2(p.xy) + a.off, int2(0), a.mode & 4 ? int2(d.get_width(a.lod), d.get_height(a.lod)) - 1
                                                                        : int2(x.get_width(a.lod), x.get_height(a.lod)) - 1));
    if (a.mode & 4) return float4(float3(d.read(at, a.slice, a.lod)), 1);
    const float2 size = float2(x.get_width(a.lod), x.get_height(a.lod));
    if (a.mode & 1) return x.sample(s, (float2(at) + 0.5) / size, a.slice, level(a.lod));
    return a.color;
}
static bool hole(float4 p) { return ((uint(p.x) >> 1) ^ (uint(p.y) >> 2)) & 1; }
#define IN constant Args &a [[buffer(0)]], texture2d_array<float> x [[texture(0)]], depth2d_array<float> d [[texture(1)]]
fragment Two plain(float4 p [[position]], IN) { const float4 c = shade(p, a, x, d); return {c, c.gbra}; }
fragment Two holes(float4 p [[position]], IN) {
    if (hole(p)) discard_fragment();
    const float4 c = shade(p, a, x, d);
    return {c, c.gbra};
}
struct Masked { float4 a [[color(0)]], b [[color(1)]]; uint mask [[sample_mask]]; };
fragment Masked masked(float4 p [[position]], IN) { const float4 c = shade(p, a, x, d); return {c, c.gbra, a.mask}; }
struct Deep { float4 a [[color(0)]], b [[color(1)]]; float z [[depth(any)]]; };
fragment Deep deep(float4 p [[position]], IN) { const float4 c = shade(p, a, x, d); return {c, c.gbra, a.shaderZ}; }
fragment float4 invert(float4 old [[color(0)]]) { return float4(1 - old.rgb, 1); }
fragment void nothing() {}
struct Block { float4 c [[color(0)]]; };
kernel void tile_invert(imageblock<Block> b, ushort2 p [[thread_position_in_threadgroup]]) {
    Block v = b.read(p);
    v.c = float4(1 - v.c.rgb, 1);
    b.write(v, p);
}
kernel void fill(texture2d_array<float, access::write> x [[texture(0)]], constant Args &a [[buffer(0)]],
                 uint2 g [[thread_position_in_grid]]) { x.write(a.color, uint2(int2(g) + a.off), a.slice); }
struct At { uint level, slice, sample, width; };
kernel void read_color(texture2d_array<float> t [[texture(0)]], constant At &a [[buffer(0)]], device uint *o [[buffer(1)]],
                       uint2 p [[thread_position_in_grid]]) {
    const uint4 c = uint4(round(saturate(t.read(p, a.slice, a.level)) * 255));
    o[p.y * a.width + p.x] = c.r | c.g << 8 | c.b << 16 | c.a << 24;
}
kernel void read_color_ms(texture2d_ms<float> t [[texture(0)]], constant At &a [[buffer(0)]], device uint *o [[buffer(1)]],
                          uint2 p [[thread_position_in_grid]]) {
    const uint4 c = uint4(round(saturate(t.read(p, a.sample)) * 255));
    o[p.y * a.width + p.x] = c.r | c.g << 8 | c.b << 16 | c.a << 24;
}
kernel void read_depth(depth2d_array<float> t [[texture(0)]], constant At &a [[buffer(0)]], device uint *o [[buffer(1)]],
                       uint2 p [[thread_position_in_grid]]) { o[p.y * a.width + p.x] = as_type<uint>(t.read(p, a.slice, a.level)); }
kernel void read_depth_ms(depth2d_ms<float> t [[texture(0)]], constant At &a [[buffer(0)]], device uint *o [[buffer(1)]],
                          uint2 p [[thread_position_in_grid]]) { o[p.y * a.width + p.x] = as_type<uint>(t.read(p, a.sample)); }
kernel void read_stencil(texture2d_array<uint> t [[texture(0)]], constant At &a [[buffer(0)]], device uint *o [[buffer(1)]],
                         uint2 p [[thread_position_in_grid]]) { o[p.y * a.width + p.x] = t.read(p, a.slice, a.level).r; }
kernel void read_stencil_ms(texture2d_ms<uint> t [[texture(0)]], constant At &a [[buffer(0)]], device uint *o [[buffer(1)]],
                            uint2 p [[thread_position_in_grid]]) { o[p.y * a.width + p.x] = t.read(p, a.sample).r; }
)";

static id<MTLDevice> D;
static id<MTLLibrary> L;
static std::string gFeatures;
static uint32_t bits(const char *name) { return getenv(name) ? (uint32_t)strtoul(getenv(name), 0, 0) : 0; }
static const bool gLog = getenv("LOG");
static const uint32_t gSkip = bits("SKIP"), gSkipDraws = bits("SKIP_DRAWS");
static bool on(char c) { return gFeatures.find(c) != std::string::npos; }
#define LOG(...) do { if (gLog) printf(__VA_ARGS__); } while (0)

static id<MTLComputePipelineState> kernelNamed(const char *name) {
    static std::map<std::string, id<MTLComputePipelineState>> all;
    auto &k = all[name];
    if (!k) {
        NSError *e = nil;
        k = [D newComputePipelineStateWithFunction:[L newFunctionWithName:@(name)] error:&e];
        if (!k) { printf("%s: %s\n", name, e.description.UTF8String); exit(2); }
    }
    return k;
}
struct Shape { MTLPixelFormat c0, c1, depth, stencil; int samples; bool layered; };
static id<MTLRenderPipelineState> pipeline(const Shape &s, const char *fragment, int writeMask) {
    static std::map<std::string, id<MTLRenderPipelineState>> all;
    char key[128];
    snprintf(key, sizeof key, "%d %d %d %d %d %d %s %d", (int)s.c0, (int)s.c1, (int)s.depth, (int)s.stencil, s.samples,
             s.layered, fragment, writeMask);
    auto &p = all[key];
    if (p) return p;
    NSError *e = nil;
    if (!strcmp(fragment, "tile_invert")) {
        MTLTileRenderPipelineDescriptor *d = [MTLTileRenderPipelineDescriptor new];
        d.tileFunction = [L newFunctionWithName:@"tile_invert"];
        d.colorAttachments[0].pixelFormat = s.c0;
        if (s.c1) d.colorAttachments[1].pixelFormat = s.c1;
        d.rasterSampleCount = s.samples;
        d.threadgroupSizeMatchesTileSize = YES;
        p = [D newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&e];
    } else {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [L newFunctionWithName:s.layered ? @"vs_layered" : @"vs"];
        d.fragmentFunction = [L newFunctionWithName:s.c0 ? @(fragment) : @"nothing"];
        d.colorAttachments[0].pixelFormat = s.c0;
        d.colorAttachments[1].pixelFormat = s.c1;
        if (s.c0) d.colorAttachments[0].writeMask = (MTLColorWriteMask)writeMask;
        d.depthAttachmentPixelFormat = s.depth;
        d.stencilAttachmentPixelFormat = s.stencil;
        d.rasterSampleCount = s.samples;
        if (s.layered) d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        p = [D newRenderPipelineStateWithDescriptor:d error:&e];
    }
    if (!p) { printf("pipeline %s: %s\n", key, e.description.UTF8String); exit(2); }
    return p;
}
struct DepthTest {
    int fn;
    bool write;
    int sfn, fail, zfail, pass;
    uint8_t readMask, writeMask;
};
static id<MTLDepthStencilState> depthState(const DepthTest &t) {
    static std::map<std::string, id<MTLDepthStencilState>> all;
    char key[96];
    snprintf(key, sizeof key, "%d %d %d %d %d %d %d %d", t.fn, t.write, t.sfn, t.fail, t.zfail, t.pass, t.readMask, t.writeMask);
    auto &p = all[key];
    if (p) return p;
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = (MTLCompareFunction)t.fn;
    d.depthWriteEnabled = t.write;
    if (t.sfn >= 0) {
        MTLStencilDescriptor *s = [MTLStencilDescriptor new];
        s.stencilCompareFunction = (MTLCompareFunction)t.sfn;
        s.stencilFailureOperation = (MTLStencilOperation)t.fail;
        s.depthFailureOperation = (MTLStencilOperation)t.zfail;
        s.depthStencilPassOperation = (MTLStencilOperation)t.pass;
        s.readMask = t.readMask;
        s.writeMask = t.writeMask;
        d.frontFaceStencil = d.backFaceStencil = s;
    }
    return p = [D newDepthStencilStateWithDescriptor:d];
}
template <class T> static bool compare(int fn, T a, T b) {
    return ((fn & 1) && a < b) || ((fn & 2) && a == b) || ((fn & 4) && a > b);
}
static uint8_t stencilOp(int op, uint8_t old, uint8_t ref, uint8_t mask) {
    uint8_t v = old;
    switch (op) {
    case MTLStencilOperationZero: v = 0; break;
    case MTLStencilOperationReplace: v = ref; break;
    case MTLStencilOperationIncrementClamp: v = old == 255 ? 255 : old + 1; break;
    case MTLStencilOperationDecrementClamp: v = old ? old - 1 : 0; break;
    case MTLStencilOperationInvert: v = ~old; break;
    case MTLStencilOperationIncrementWrap: v = old + 1; break;
    case MTLStencilOperationDecrementWrap: v = old - 1; break;
    }
    return (old & ~mask) | (v & mask);
}
static uint32_t rgba(int r, int g, int b, int a) { return r | g << 8 | b << 16 | (uint32_t)a << 24; }
static uint32_t stored(MTLPixelFormat f, uint32_t c) { return f == MTLPixelFormatR8Unorm ? (c & 255) | 0xff000000u : c; }
static float stored(MTLPixelFormat f, float z) { return f == MTLPixelFormatDepth16Unorm ? roundf(z * 65535) / 65535 : z; }
static uint32_t gbra(uint32_t c) { return (c >> 8 & 255) | (c >> 16 & 255) << 8 | (c & 255) << 16 | (c & 0xff000000u); }
static uint32_t inverse(uint32_t c) { return (~c & 0xffffffu) | 0xff000000u; }
static Box region(Rng &R, int w, int h) {
    const int k = R.r(0, 9);
    if (k < 2) return {0, 0, w, h};
    const int rw = R.r(1, w), rh = R.r(1, h), x = R.r(0, w - rw), y = R.r(0, h - rh);
    return {x, y, x + rw, y + rh};
}
static const char *formatName(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatRGBA8Unorm: return "rgba8";
    case MTLPixelFormatBGRA8Unorm: return "bgra8";
    case MTLPixelFormatR8Unorm: return "r8";
    case MTLPixelFormatRGBA16Float: return "rgba16f";
    case MTLPixelFormatRGB10A2Unorm: return "rgb10a2";
    case MTLPixelFormatDepth16Unorm: return "d16";
    case MTLPixelFormatDepth32Float: return "d32";
    case MTLPixelFormatDepth32Float_Stencil8: return "d32s8";
    case MTLPixelFormatStencil8: return "s8";
    default: return "?";
    }
}

static int run(uint64_t seed, int limit) {
    Rng R{seed * 0x9E3779B97F4A7C15ull + 12345};
    for (int i = 0; i < 4; i++) R.n();
    id<MTLCommandQueue> queue = [D newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    bool fences = on('n') && R.p(30);
    id<MTLFence> fence = nil;
    std::vector<Image> images;
    auto add = [&](MTLPixelFormat format, int w, int h, int levels, int slices, int samples, bool cube, bool temporary) {
        Image m{};
        m.format = format;
        m.samples = samples;
        m.levels = levels;
        m.slices = cube ? 6 : slices;
        m.hasDepth = format == MTLPixelFormatDepth16Unorm || format == MTLPixelFormatDepth32Float ||
                     format == MTLPixelFormatDepth32Float_Stencil8;
        m.hasStencil = format == MTLPixelFormatDepth32Float_Stencil8 || format == MTLPixelFormatStencil8;
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = samples > 1 ? (slices > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample)
                        : cube      ? MTLTextureTypeCube
                        : slices > 1 ? MTLTextureType2DArray
                                     : MTLTextureType2D;
        d.pixelFormat = format;
        d.width = w;
        d.height = h;
        d.mipmapLevelCount = levels;
        d.arrayLength = cube ? 1 : slices;
        d.sampleCount = samples;
        d.storageMode = temporary ? MTLStorageModeMemoryless : MTLStorageModePrivate;
        d.usage = MTLTextureUsageRenderTarget;
        if (!temporary) {
            d.usage |= MTLTextureUsageShaderRead;
            m.writable = m.isColor() && samples == 1 && on('c') && R.p(30);
            if (m.writable) d.usage |= MTLTextureUsageShaderWrite;
            if (m.hasStencil || R.p(20)) d.usage |= MTLTextureUsagePixelFormatView;
            if (fences) d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        }
        m.t = [D newTextureWithDescriptor:d];
        if (!m.t) { printf("cannot create %s %dx%d\n", formatName(format), w, h); exit(2); }
        for (int s = 0; s < m.slices; s++)
            for (int l = 0; l < levels; l++) {
                Sub u{};
                u.w = std::max(1, w >> l);
                u.h = std::max(1, h >> l);
                const size_t n = (size_t)u.w * u.h * samples;
                if (m.isColor()) u.color.assign(n, 0);
                if (m.hasDepth) u.depth.assign(n, 0);
                if (m.hasStencil) u.stencil.assign(n, 0);
                m.subs.push_back(std::move(u));
            }
        images.push_back(std::move(m));
        return (int)images.size() - 1;
    };
    static const int sizes[] = {16, 20, 32, 40, 48, 64, 72, 96, 100, 128, 200, 256, 300, 400, 512, 640};
    const int bw = sizes[R.r(0, R.p(70) ? 11 : 15)], bh = R.p(35) ? bw : sizes[R.r(0, R.p(70) ? 11 : 15)];
    static const MTLPixelFormat colors[] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm,
                                            MTLPixelFormatRGBA16Float, MTLPixelFormatRGB10A2Unorm, MTLPixelFormatR8Unorm};
    static const MTLPixelFormat depths[] = {MTLPixelFormatDepth32Float, MTLPixelFormatDepth32Float_Stencil8,
                                            MTLPixelFormatDepth32Float_Stencil8, MTLPixelFormatDepth16Unorm,
                                            MTLPixelFormatStencil8};
    // Two color formats per case, so that copies and resolves find partners.
    const MTLPixelFormat cf[2] = {colors[R.r(0, 5)], colors[R.r(0, 5)]};
    const int msaa = on('m') && R.p(60) ? (R.p(70) ? 4 : 2) : 1;
    // On an M1 a fence does not wait for the resolve of an untracked texture: a pass that only clears and resolves (seed
    // 2778), then a compute encoder that waits for its fence, reads the texture as it was before.
    fences &= msaa == 1 || on('x');
    if (fences) fence = [D newFence];
    const int full = std::min(4, 1 + (int)log2(std::min(bw, bh)));
    const int nc = R.r(3, 5), nd = on('d') ? R.r(2, 4) : 0;
    for (int i = 0; i < nc + nd; i++) {
        const bool half = R.p(25) && std::min(bw, bh) >= 32;
        const int w = half ? bw / 2 : bw, h = half ? bh / 2 : bh;
        const bool ms = msaa > 1 && i != 0 && i != nc && R.p(50);
        const int kind = !on('l') || ms ? 0 : R.r(0, 4);
        const int levels = kind && R.p(60) ? R.r(2, std::max(2, full - half)) : 1;
        const int slices = kind >= 2 ? R.r(2, 4) : 1;
        const MTLPixelFormat f = i < nc ? cf[R.p(65) ? 0 : 1] : depths[R.r(0, 4)];
        add(f, w, h, levels, slices, ms ? msaa : 1, kind == 1 && w == h, false);
    }
    const int permanent = (int)images.size();
    if (gLog)
        for (int i = 0; i < permanent; i++) {
            const Image &m = images[i];
            printf("I%d %s %lux%lu levels %d slices %d type %lu samples %d usage %lx\n", i, formatName(m.format), m.t.width,
                   m.t.height, m.levels, m.slices, (unsigned long)m.t.textureType, m.samples, (unsigned long)m.t.usage);
        }
    auto wholeView = [&](const Image &m, Ref r, bool single, MTLPixelFormat format) {
        return [m.t newTextureViewWithPixelFormat:format
                                      textureType:MTLTextureType2DArray
                                           levels:single ? NSMakeRange(r.level, 1) : NSMakeRange(0, m.levels)
                                           slices:single ? NSMakeRange(r.slice, 1) : NSMakeRange(0, m.slices)];
    };
    auto pick = [&](Rng &R, auto &&fits) {
        std::vector<Ref> all;
        for (int i = 0; i < permanent; i++)
            for (int s = 0; s < images[i].slices; s++)
                for (int l = 0; l < images[i].levels; l++)
                    if (fits(images[i], images[i].at(l, s), i)) all.push_back({i, l, s});
        const uint32_t k = R.n();
        return all.empty() ? Ref{} : all[k % all.size()];
    };
    auto subOf = [&](Ref r) -> Sub & { return images[r.image].at(r.level, r.slice); };

    auto render = [&](Rng &R, int o) {
        const bool depthOnly = on('d') && R.p(8);
        Ref c0 = pick(R, [&](Image &m, Sub &, int) { return depthOnly ? !m.isColor() : m.isColor(); });
        if (!c0) return;
        const int w = subOf(c0).w, h = subOf(c0).h, samples = images[c0.image].samples;
        int layers = 0;
        if (on('y') && !depthOnly && samples == 1 && images[c0.image].slices > 1 && R.p(45)) layers = images[c0.image].slices;
        if (layers) c0.slice = 0;
        auto matches = [&](Image &m, Sub &s) { return s.w == w && s.h == h && m.samples == samples; };
        Ref c1, z, st;
        if (depthOnly) {
            if (images[c0.image].hasDepth) z = c0; else st = c0;
            c0 = {};
        } else if (on('2') && !layers && R.p(25)) {
            c1 = pick(R, [&](Image &m, Sub &s, int i) { return m.isColor() && matches(m, s) && i != c0.image; });
        }
        const bool wantDepth = on('d') && R.p(65), temporary = on('t') && R.p(35);
        if (!depthOnly && wantDepth && temporary) {
            const MTLPixelFormat f = depths[R.r(0, 3)];
            z = {add(f, w, h, 1, layers ? layers : 1, samples, false, true)};
        } else if (!depthOnly && wantDepth) {
            z = pick(R, [&](Image &m, Sub &s, int) { return m.hasDepth && matches(m, s) && (!layers || m.slices >= layers); });
            if (layers) z.slice = 0;
        }
        if (z && images[z.image].hasStencil) st = R.p(85) ? z : Ref{};
        else if (!depthOnly && on('d') && !layers && R.p(40))
            st = pick(R, [&](Image &m, Sub &s, int) { return m.format == MTLPixelFormatStencil8 && matches(m, s); });

        const int count = layers ? layers : 1;
        auto layerSub = [&](Ref r, int layer) -> Sub & { return images[r.image].at(r.level, r.slice + layer); };
        MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
        if (layers) p.renderTargetArrayLength = layers;
        // An M1 loses contents if the attachments of a multisampled pass are not all resolved, or not all loaded or
        // cleared: 14 of 1000 cases. In 1716 the depth is right once the stencil is not resolved, which must not matter.
        // Without x such a pass treats all attachments alike. Bits of `even`: 1 clear, 2 resolve, 4 and store.
        int even = -1;
        std::vector<Ref> evenTargets;
        if (samples > 1 && !on('x')) {
            bool clear = R.p(40), all = true;
            std::vector<int> taken;
            for (Ref r : {c0, c1, z, st})
                if (r) taken.push_back(r.image);
            int slot = 0;
            for (Ref r : {c0, c1, z, st}) {
                const bool stencil = slot++ == 3;
                Ref to;
                if (r) {
                    clear |= stencil ? !subOf(r).knownStencil : !subOf(r).known;
                    const MTLPixelFormat f = images[r.image].format;
                    if (stencil && z && st.image == z.image) to = evenTargets[2];
                    else if (r.image < permanent)
                        to = pick(R, [&](Image &m, Sub &s, int i) {
                            return m.format == f && m.samples == 1 && s.w == w && s.h == h &&
                                   std::find(taken.begin(), taken.end(), i) == taken.end();
                        });
                    all &= bool(to);
                    if (to) taken.push_back(to.image);
                }
                evenTargets.push_back(to);
            }
            even = clear | (all && R.p(75) ? 2 : 0) | (R.p(60) ? 4 : 0);
        }
        // An attachment whose contents are unknown must be cleared.
        auto attach = [&](MTLRenderPassAttachmentDescriptor *a, Ref r, bool known, const char *what) {
            a.texture = images[r.image].t;
            a.level = r.level;
            if (!layers) a.slice = r.slice;
            const bool clear = !known || (even >= 0 ? even & 1 : R.p(40));
            a.loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
            a.storeAction = r.image >= permanent ? MTLStoreActionDontCare : MTLStoreActionStore;
            LOG("  %s I%d level %d slice %d %s", what, r.image, r.level, r.slice, clear ? "clear" : "load");
            return clear;
        };
        auto drop = [&](MTLRenderPassAttachmentDescriptor *a, Ref r) {
            if (r.image < permanent && (even < 0 || !(even & 2)) && R.p(6)) a.storeAction = MTLStoreActionDontCare;
            return a.storeAction == MTLStoreActionDontCare;
        };
        struct Resolve { Ref from, to; int filter; bool stencil; };
        std::vector<Resolve> resolves;
        std::vector<Ref> busy;
        for (Ref r : {c0, c1, z, st})
            if (r) busy.push_back(r);
        auto isBusy = [&](int i) { return std::any_of(busy.begin(), busy.end(), [&](Ref r) { return r.image == i; }); };
        auto resolve = [&](MTLRenderPassAttachmentDescriptor *a, Ref r, int slot) {
            if (samples == 1 || r.image >= permanent) return Ref{};
            Ref to;
            bool keep;
            if (even >= 0) {
                if (!(even & 2)) return Ref{};
                to = evenTargets[slot];
                keep = even & 4;
            } else {
                if (!R.p(60)) return Ref{};
                const MTLPixelFormat f = images[r.image].format;
                to = pick(R, [&](Image &m, Sub &s, int i) {
                    return m.format == f && m.samples == 1 && s.w == w && s.h == h && !isBusy(i);
                });
                if (!to) return Ref{};
                keep = a.storeAction == MTLStoreActionStore && R.p(60);
            }
            busy.push_back(to);
            a.resolveTexture = images[to.image].t;
            a.resolveLevel = to.level;
            a.resolveSlice = to.slice;
            a.storeAction = keep ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionMultisampleResolve;
            LOG(" resolve to I%d level %d slice %d%s", to.image, to.level, to.slice, keep ? " and store" : "");
            return to;
        };
        std::vector<std::pair<Ref, bool>> dropped; // attachment, stencil plane
        LOG(" %dx%d samples %d layers %d\n", w, h, samples, layers);
        auto color = [&](Ref r, int index) {
            const uint32_t v = rgba(R.r(0, 255), R.r(0, 255), R.r(0, 255), 255);
            MTLRenderPassColorAttachmentDescriptor *a = p.colorAttachments[index];
            bool known = true;
            for (int i = 0; i < count; i++) known &= layerSub(r, i).known;
            const bool clear = attach(a, r, known, index ? "color1" : "color0");
            a.clearColor = MTLClearColorMake((v & 255) / 255., (v >> 8 & 255) / 255., (v >> 16 & 255) / 255., 1);
            if (clear)
                for (int i = 0; i < count; i++) {
                    Sub &s = layerSub(r, i);
                    std::fill(s.color.begin(), s.color.end(), stored(images[r.image].format, v));
                    s.known = true;
                }
            const bool gone = drop(a, r);
            if (Ref to = resolve(a, r, index)) resolves.push_back({r, to, 0, false});
            if (gone || a.storeAction == MTLStoreActionMultisampleResolve) dropped.push_back({r, false});
            LOG(" store %d\n", (int)a.storeAction);
        };
        if (c0) color(c0, 0);
        if (c1) color(c1, 1);
        if (z) {
            const float v = R.p(60) ? 1.f : R.r(0, 16) / 16.f;
            bool known = true;
            for (int i = 0; i < count; i++) known &= layerSub(z, i).known;
            const bool clear = attach(p.depthAttachment, z, known, "depth");
            p.depthAttachment.clearDepth = v;
            if (clear)
                for (int i = 0; i < count; i++) {
                    Sub &s = layerSub(z, i);
                    std::fill(s.depth.begin(), s.depth.end(), stored(images[z.image].format, v));
                    s.known = true;
                }
            const bool gone = drop(p.depthAttachment, z);
            if (Ref to = resolve(p.depthAttachment, z, 2)) {
                const int filter = R.r(0, 2);
                p.depthAttachment.depthResolveFilter = (MTLMultisampleDepthResolveFilter)filter;
                resolves.push_back({z, to, filter, false});
                LOG(" filter %d", filter);
            }
            if (gone || p.depthAttachment.storeAction == MTLStoreActionMultisampleResolve) dropped.push_back({z, false});
            LOG(" value %g store %d\n", v, (int)p.depthAttachment.storeAction);
        }
        if (st) {
            const uint8_t v = R.p(50) ? 0 : R.r(0, 255);
            bool known = true;
            for (int i = 0; i < count; i++) known &= layerSub(st, i).knownStencil;
            const bool clear = attach(p.stencilAttachment, st, known, "stencil");
            p.stencilAttachment.clearStencil = v;
            if (clear)
                for (int i = 0; i < count; i++) {
                    Sub &s = layerSub(st, i);
                    std::fill(s.stencil.begin(), s.stencil.end(), v);
                    s.knownStencil = true;
                }
            const bool gone = drop(p.stencilAttachment, st);
            if (Ref to = resolve(p.stencilAttachment, st, 3)) resolves.push_back({st, to, 0, true});
            if (gone || p.stencilAttachment.storeAction == MTLStoreActionMultisampleResolve) dropped.push_back({st, true});
            LOG(" value %d store %d\n", v, (int)p.stencilAttachment.storeAction);
        }
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
        if (fences) [e waitForFence:fence beforeStages:MTLRenderStageVertex | MTLRenderStageFragment];
        const Shape shape{c0 ? images[c0.image].format : MTLPixelFormatInvalid,
                          c1 ? images[c1.image].format : MTLPixelFormatInvalid,
                          z ? images[z.image].format : MTLPixelFormatInvalid,
                          st ? images[st.image].format : MTLPixelFormatInvalid, samples, layers > 0};
        const int draws = R.r(0, 8);
        for (int j = 0; j < draws; j++) {
            Rng R = sub(seed, o, j + 1);
            if (o == limit - 1 && j < 32 && (gSkipDraws >> j & 1)) continue;
            const int special = R.r(0, 99);
            if (special < 12 && on('i') && c0 && samples == 1 && !layers) {
                LOG("  draw %d: tile kernel\n", j);
                id<MTLRenderPipelineState> tile = pipeline({shape.c0, shape.c1, {}, {}, samples, false}, "tile_invert", 15);
                [e setRenderPipelineState:tile];
                [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
                for (auto &v : subOf(c0).color) v = stored(shape.c0, inverse(v));
                continue;
            }
            const Box b = region(R, w, h), s = R.p(30) ? region(R, w, h) : Box{0, 0, w, h};
            Args a{};
            a.box[0] = 2.f * b.x0 / w - 1;
            a.box[1] = 1 - 2.f * b.y0 / h;
            a.box[2] = 2.f * b.x1 / w - 1;
            a.box[3] = 1 - 2.f * b.y1 / h;
            const uint32_t flat = rgba(R.r(0, 255), R.r(0, 255), R.r(0, 255), 255);
            for (int q = 0; q < 4; q++) a.color[q] = (flat >> q * 8 & 255) / 255.f;
            a.z = R.r(0, 16) / 16.f;
            a.shaderZ = R.r(0, 16) / 16.f;
            // Whether a test sees a D16 value before or after rounding differs between GPUs, so there are no equal ones.
            if (z && images[z.image].format == MTLPixelFormatDepth16Unorm) {
                const float own = (2 * (o * 9 + j) + 1) / 8192.f;
                a.z = a.z * 0.9375f + own;
                a.shaderZ = a.shaderZ * 0.9375f + own;
            }
            a.layer = layers ? R.r(0, layers - 1) : 0;
            a.mask = samples > 1 ? R.r(1, (1 << samples) - 1) : 1;
            const int kind = R.r(0, 99);
            const char *fragment = "plain";
            if (kind < 15 && on('k')) fragment = "holes";
            else if (kind < 30 && on('z') && z && c0) fragment = "deep";
            else if (kind < 42 && on('f') && c0 && !c1 && samples == 1) fragment = "invert";
            else if (kind < 75 && samples > 1) fragment = "masked";
            if (!c0) fragment = "nothing";
            const int write = on('w') && c0 && R.p(15) ? (int[]){0, 8, 5, 10}[R.r(0, 3)] : 15; // red is bit 3
            Ref src;
            bool fromDepth = false;
            id<MTLTexture> view = nil;
            if (on('a') && c0 && R.p(45)) {
                // Another level or slice of an attached image is fine through a view of just that part.
                src = pick(R, [&](Image &m, Sub &q, int i) {
                    if (m.samples > 1 || m.format == MTLPixelFormatStencil8 || !q.known) return false;
                    for (Ref r : busy)
                        if (r.image == i && (layers || &images[r.image].at(r.level, r.slice) == &q)) return false;
                    return true;
                });
                if (src) {
                    fromDepth = images[src.image].hasDepth;
                    const bool single = isBusy(src.image) || R.p(40);
                    view = wholeView(images[src.image], src, single, images[src.image].format);
                    a.lod = single ? 0 : src.level;
                    a.slice = single ? 0 : src.slice;
                    a.mode = fromDepth ? 4 : 1;
                    a.off[0] = R.r(0, subOf(src).w - 1) - b.x0;
                    a.off[1] = R.r(0, subOf(src).h - 1) - b.y0;
                }
            }
            DepthTest t{};
            t.fn = z ? (int[]){7, 1, 3, 4, 6, 2, 5}[R.r(0, 6)] : 7;
            t.write = z && R.p(70);
            t.sfn = st && R.p(75) ? (int[]){7, 7, 2, 5, 1, 6, 0}[R.r(0, 6)] : -1;
            t.fail = R.r(0, 7);
            t.zfail = R.r(0, 7);
            t.pass = R.r(0, 7);
            t.readMask = R.p(70) ? 255 : R.r(0, 255);
            t.writeMask = R.p(70) ? 255 : R.r(0, 255);
            const uint8_t ref = R.p(50) ? R.r(0, 3) : R.r(0, 255);
            LOG("  draw %d: %s %d,%d..%d,%d scissor %d,%d..%d,%d z %g/%g fn %d write %d stencil %d %d%d%d ref %d masks %02x %02x "
                "src I%d.%d.%d layer %d samples %x write %d\n", j, fragment, b.x0, b.y0, b.x1, b.y1, s.x0, s.y0, s.x1, s.y1, a.z,
                a.shaderZ, t.fn, t.write, t.sfn, t.fail, t.zfail, t.pass, ref, t.readMask, t.writeMask, src.image, src.level,
                src.slice, a.layer, a.mask, write);
            [e setRenderPipelineState:pipeline(shape, fragment, write)];
            [e setDepthStencilState:depthState(t)];
            [e setStencilReferenceValue:ref];
            [e setScissorRect:MTLScissorRect{(NSUInteger)s.x0, (NSUInteger)s.y0, (NSUInteger)(s.x1 - s.x0),
                                             (NSUInteger)(s.y1 - s.y0)}];
            [e setVertexBytes:&a length:sizeof a atIndex:0];
            [e setFragmentBytes:&a length:sizeof a atIndex:0];
            [e setFragmentTexture:view && !fromDepth ? view : nil atIndex:0];
            [e setFragmentTexture:fromDepth ? view : nil atIndex:1];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

            Sub *C0 = c0 ? &layerSub(c0, a.layer) : 0, *C1 = c1 ? &subOf(c1) : 0, *Z = z ? &layerSub(z, a.layer) : 0,
                *S = st ? &layerSub(st, a.layer) : 0;
            const float fz = Z ? stored(images[z.image].format, !strcmp(fragment, "deep") ? a.shaderZ : a.z) : 0;
            const uint32_t channels = (write & 8 ? 0xffu : 0) | (write & 4 ? 0xff00u : 0) | (write & 2 ? 0xff0000u : 0) |
                                      (write & 1 ? 0xff000000u : 0);
            for (int y = std::max(b.y0, s.y0); y < std::min(b.y1, s.y1); y++)
                for (int x = std::max(b.x0, s.x0); x < std::min(b.x1, s.x1); x++) {
                    if (!strcmp(fragment, "holes") && (((x >> 1) ^ (y >> 2)) & 1)) continue;
                    uint32_t c = flat;
                    if (src) {
                        const Sub &q = subOf(src);
                        const size_t at = (size_t)std::clamp(y + a.off[1], 0, q.h - 1) * q.w + std::clamp(x + a.off[0], 0, q.w - 1);
                        if (fromDepth) { const int g = (int)roundf(q.depth[at] * 255); c = rgba(g, g, g, 255); }
                        else c = q.color[at];
                    }
                    for (int k = 0; k < samples; k++) {
                        if (!strcmp(fragment, "masked") && !(a.mask >> k & 1)) continue;
                        const size_t at = ((size_t)y * w + x) * samples + k;
                        const bool sok = !S || t.sfn < 0 || compare<int>(t.sfn, ref & t.readMask, S->stencil[at] & t.readMask);
                        const bool zok = !Z || compare(t.fn, fz, Z->depth[at]);
                        if (S && t.sfn >= 0)
                            S->stencil[at] = stencilOp(!sok ? t.fail : !zok ? t.zfail : t.pass, S->stencil[at], ref, t.writeMask);
                        if (!sok || !zok) continue;
                        if (Z && t.write) Z->depth[at] = fz;
                        if (C0) {
                            uint32_t &v = C0->color[at];
                            const uint32_t n = !strcmp(fragment, "invert") ? inverse(v) : c;
                            v = stored(shape.c0, (v & ~channels) | (n & channels));
                        }
                        if (C1) C1->color[at] = stored(shape.c1, gbra(c));
                    }
                }
        }
        if (fences) [e updateFence:fence afterStages:MTLRenderStageFragment];
        [e endEncoding];
        for (const auto &r : resolves) {
            Sub &from = subOf(r.from), &to = subOf(r.to);
            const bool isDepth = images[r.from.image].hasDepth && !r.stencil;
            for (size_t i = 0; i < (size_t)w * h; i++) {
                if (r.stencil) { to.stencil[i] = from.stencil[i * samples]; continue; }
                if (isDepth) {
                    const float *v = &from.depth[i * samples];
                    to.depth[i] = r.filter == 0 ? v[0] : r.filter == 1 ? *std::min_element(v, v + samples) : *std::max_element(v, v + samples);
                    continue;
                }
                uint32_t out = 0;
                for (int q = 0; q < 4; q++) {
                    int sum = 0;
                    for (int k = 0; k < samples; k++) sum += from.color[i * samples + k] >> q * 8 & 255;
                    out |= (uint32_t)((sum + samples / 2) / samples) << q * 8;
                }
                to.color[i] = out;
            }
            (r.stencil ? to.knownStencil : to.known) = true;
        }
        for (auto &[r, stencil] : dropped)
            for (int i = 0; i < count; i++) (stencil ? layerSub(r, i).knownStencil : layerSub(r, i).known) = false;
    };
    auto copy = [&](Rng &R, int o) {
        const bool upload = R.p(40);
        Ref to = pick(R, [&](Image &m, Sub &s, int) { return upload ? m.isColor() && m.samples == 1 && s.known && m.format != MTLPixelFormatRGBA16Float &&
                                                             m.format != MTLPixelFormatRGB10A2Unorm : true; });
        if (!to) return;
        Image &T = images[to.image];
        Sub &t = subOf(to);
        id<MTLBlitCommandEncoder> e = nil;
        auto begin = [&] {
            e = [cb blitCommandEncoder];
            if (fences) [e waitForFence:fence];
        };
        if (upload) {
            const Box b = region(R, t.w, t.h);
            const int w = b.x1 - b.x0, h = b.y1 - b.y0, bpp = T.format == MTLPixelFormatR8Unorm ? 1 : 4, row = (w * bpp + 255) & ~255;
            id<MTLBuffer> from = [D newBufferWithLength:row * h options:MTLResourceStorageModeShared];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    const uint32_t c = rgba((x * 7 + o * 31) & 255, (y * 11 + o) & 255, (x + y) & 255, 255);
                    uint8_t *q = (uint8_t *)from.contents + y * row + x * bpp;
                    if (bpp == 1) *q = c & 255;
                    else for (int k = 0; k < 4; k++) q[k] = c >> (T.format == MTLPixelFormatBGRA8Unorm && k < 3 ? 2 - k : k) * 8;
                    t.color[(size_t)(b.y0 + y) * t.w + b.x0 + x] = stored(T.format, c);
                }
            begin();
            [e copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * h sourceSize:MTLSizeMake(w, h, 1)
                    toTexture:T.t destinationSlice:to.slice destinationLevel:to.level destinationOrigin:MTLOriginMake(b.x0, b.y0, 0)];
            LOG(" upload I%d level %d slice %d %d,%d..%d,%d\n", to.image, to.level, to.slice, b.x0, b.y0, b.x1, b.y1);
        } else {
            Ref from = pick(R, [&](Image &m, Sub &s, int i) {
                return i != to.image && m.format == T.format && m.samples == T.samples && (m.format == MTLPixelFormatStencil8 || s.known) &&
                       (!m.hasStencil || s.knownStencil) && (T.samples == 1 || (s.w == t.w && s.h == t.h));
            });
            if (!from) return;
            const Sub &s = subOf(from);
            const bool complete = !((T.isColor() || T.hasDepth) && !t.known) && !(T.hasStencil && !t.knownStencil);
            int w = std::min(s.w, t.w), h = std::min(s.h, t.h);
            if ((w != t.w || h != t.h) && !complete) return;
            if (complete && T.samples == 1 && R.p(60)) { w = R.r(1, w); h = R.r(1, h); }
            const int sx = R.r(0, s.w - w), sy = R.r(0, s.h - h), dx = R.r(0, t.w - w), dy = R.r(0, t.h - h);
            begin();
            [e copyFromTexture:images[from.image].t sourceSlice:from.slice sourceLevel:from.level sourceOrigin:MTLOriginMake(sx, sy, 0)
                    sourceSize:MTLSizeMake(w, h, 1) toTexture:T.t destinationSlice:to.slice destinationLevel:to.level
             destinationOrigin:MTLOriginMake(dx, dy, 0)];
            LOG(" copy I%d.%d.%d %d,%d to I%d.%d.%d %d,%d size %dx%d\n", from.image, from.level, from.slice, sx, sy, to.image, to.level,
                to.slice, dx, dy, w, h);
            const int n = T.samples;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w * n; x++) {
                    const size_t a = (size_t)((dy + y) * t.w + dx) * n + x, b = (size_t)((sy + y) * s.w + sx) * n + x;
                    if (T.isColor()) t.color[a] = s.color[b];
                    if (T.hasDepth) t.depth[a] = s.depth[b];
                    if (T.hasStencil) t.stencil[a] = s.stencil[b];
                }
            t.known = T.format != MTLPixelFormatStencil8;
            t.knownStencil = T.hasStencil;
        }
        if (fences) [e updateFence:fence];
        [e endEncoding];
    };
    auto compute = [&](Rng &R) {
        const Ref to = pick(R, [&](Image &m, Sub &s, int) { return m.writable && s.known; });
        if (!to) return;
        Sub &t = subOf(to);
        const Box b = region(R, t.w, t.h);
        const uint32_t c = rgba(R.r(0, 255), R.r(0, 255), R.r(0, 255), 255);
        Args a{};
        for (int q = 0; q < 4; q++) a.color[q] = (c >> q * 8 & 255) / 255.f;
        a.off[0] = b.x0;
        a.off[1] = b.y0;
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (fences) [e waitForFence:fence];
        [e setComputePipelineState:kernelNamed("fill")];
        [e setTexture:wholeView(images[to.image], to, true, images[to.image].format) atIndex:0];
        [e setBytes:&a length:sizeof a atIndex:0];
        [e dispatchThreads:MTLSizeMake(b.x1 - b.x0, b.y1 - b.y0, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        if (fences) [e updateFence:fence];
        [e endEncoding];
        LOG(" compute I%d.%d.%d %d,%d..%d,%d\n", to.image, to.level, to.slice, b.x0, b.y0, b.x1, b.y1);
        for (int y = b.y0; y < b.y1; y++)
            for (int x = b.x0; x < b.x1; x++) t.color[(size_t)y * t.w + x] = stored(images[to.image].format, c);
    };

    const int ops = std::min(limit, R.r(6, 18));
    for (int o = 0; o < ops; o++) {
        Rng R = sub(seed, o, 0);
        if (o < 32 && (gSkip >> o & 1)) continue;
        const int kind = R.r(0, 99);
        LOG("op %d", o);
        if (kind < 70) render(R, o);
        else if (kind < 90 && on('b')) copy(R, o);
        else if (on('c')) compute(R);
        LOG("\n");
        if (on('q') && R.p(25)) {
            LOG("commit\n");
            [cb commit];
            if (R.p(20)) [cb waitUntilCompleted];
            cb = [queue commandBuffer];
        }
    }
    struct Check { Ref r; int plane, sample; id<MTLBuffer> out; };
    std::vector<Check> checks;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (fences) [e waitForFence:fence];
    for (int i = 0; i < permanent; i++) {
        Image &m = images[i];
        for (int s = 0; s < m.slices; s++)
            for (int l = 0; l < m.levels; l++)
                for (int plane = 0; plane < 2; plane++) {
                    Sub &u = m.at(l, s);
                    if (plane ? !m.hasStencil || !u.knownStencil : m.format == MTLPixelFormatStencil8 || !u.known) continue;
                    std::string name = plane ? "read_stencil" : m.hasDepth ? "read_depth" : "read_color";
                    MTLPixelFormat f = plane && m.hasDepth ? MTLPixelFormatX32_Stencil8 : m.format;
                    id<MTLTexture> view = m.samples > 1 ? (f == m.format ? m.t : [m.t newTextureViewWithPixelFormat:f])
                                                        : wholeView(m, {}, false, f);
                    if (m.samples > 1) name += "_ms";
                    for (int k = 0; k < m.samples; k++) {
                        id<MTLBuffer> out = [D newBufferWithLength:(NSUInteger)u.w * u.h * 4 options:MTLResourceStorageModeShared];
                        const uint32_t at[4] = {(uint32_t)l, (uint32_t)s, (uint32_t)k, (uint32_t)u.w};
                        [e setComputePipelineState:kernelNamed(name.c_str())];
                        [e setTexture:view atIndex:0];
                        [e setBytes:at length:sizeof at atIndex:0];
                        [e setBuffer:out offset:0 atIndex:1];
                        [e dispatchThreads:MTLSizeMake(u.w, u.h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        checks.push_back({{i, l, s}, plane, k, out});
                    }
                }
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    int bad = 0;
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("seed %llu: command buffer error %s\n", seed, cb.error.description.UTF8String);
        bad = 1;
    }
    for (const auto &c : checks) {
        Image &m = images[c.r.image];
        const Sub &u = subOf(c.r);
        const uint32_t *g = (const uint32_t *)c.out.contents;
        int n = 0;
        Box q{u.w, u.h, 0, 0};
        char got[32] = "", want[32] = "";
        for (int y = 0; y < u.h; y++)
            for (int x = 0; x < u.w; x++) {
                const uint32_t v = g[y * u.w + x];
                const size_t at = ((size_t)y * u.w + x) * m.samples + c.sample;
                bool ok = true;
                if (c.plane) ok = v == u.stencil[at];
                else if (m.hasDepth) { float f; memcpy(&f, &v, 4); ok = fabsf(f - u.depth[at]) <= 2.f / 65535; }
                else for (int k = 0; k < 4; k++) ok &= abs((int)(v >> k * 8 & 255) - (int)(u.color[at] >> k * 8 & 255)) <= 2;
                if (ok) continue;
                if (!n++) {
                    float f;
                    memcpy(&f, &v, 4);
                    if (c.plane) snprintf(got, 32, "%d", v), snprintf(want, 32, "%d", u.stencil[at]);
                    else if (m.hasDepth) snprintf(got, 32, "%g", f), snprintf(want, 32, "%g", u.depth[at]);
                    else snprintf(got, 32, "%08x", v), snprintf(want, 32, "%08x", u.color[at]);
                }
                q = {std::min(q.x0, x), std::min(q.y0, y), std::max(q.x1, x), std::max(q.y1, y)};
            }
        if (n) {
            bad++;
            printf("seed %llu I%d %s%s level %d slice %d sample %d/%d %dx%d: %d wrong in %d,%d..%d,%d first got %s want %s\n", seed,
                   c.r.image, formatName(m.format), c.plane ? " stencil" : "", c.r.level, c.r.slice, c.sample, m.samples, u.w, u.h, n,
                   q.x0, q.y0, q.x1, q.y1, got, want);
        }
    }
    return bad;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, 0, _IONBF, 0);
        const uint64_t s0 = argc > 1 ? strtoull(argv[1], 0, 10) : 1;
        const int n = argc > 2 ? atoi(argv[2]) : 200, limit = argc > 4 ? atoi(argv[4]) : 1000;
        gFeatures = argc > 3 ? argv[3] : "damly2tkzfiwbcnq";
        D = MTLCreateSystemDefaultDevice();
        NSError *e = nil;
        L = [D newLibraryWithSource:@(kSource) options:nil error:&e];
        if (!L) {
            printf("%s\n", e.description.UTF8String);
            return 2;
        }
        int bad = 0;
        for (int i = 0; i < n; i++)
            @autoreleasepool { bad += run(s0 + i, limit) != 0; }
        printf("%s, features %s: %d of %d cases wrong\n", D.name.UTF8String, gFeatures.c_str(), bad, n);
        return bad != 0;
    }
}
