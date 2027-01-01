// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation mip_layouts.mm -o mip_layouts
// Private color textures with several levels or layers, which the driver may store tiled and compressed. Random copies, passes,
// shader writes, resolves, mipmap generation and views work on random levels and rectangles. The CPU keeps the expected
// bytes of every texel of every level of every layer and compares all of them after each command buffer, through blits and shaders.
// Finds levels at a wrong place (they overwrite each other, or units disagree) and compression flags that were not
// set up (texels nobody wrote then read as something else than zero).
//   mip_layouts [--seed n] [--rounds n] [--only format] [--read-only] [--single] [--arrays] [--flat] [--mipmaps] [--targets]
//               [--shared] [--heap] [--aliased] [--garbage] [--thin] [--verbose] [--heap-views] [--heap-sync]
// --single gives the textures one level, --arrays several layers or six faces, --flat one layer. --thin one to four rows. --targets only draws, most often
// into first levels. --shared and --heap change where the textures live.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct Args { uint2 origin, size; uint level, pitch, layer; };
constexpr sampler nearest_texel(coord::normalized, filter::nearest, mip_filter::nearest, address::clamp_to_edge);
kernel void dump(texture2d<float> t [[texture(0)]], constant Args &a [[buffer(0)]], device float4 *out [[buffer(1)]],
                 uint2 at [[thread_position_in_grid]]) {
    out[at.y * a.pitch + at.x] = t.read(at, a.level);
}
kernel void dump_sampled(texture2d<float> t [[texture(0)]], constant Args &a [[buffer(0)]], device float4 *out [[buffer(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    out[at.y * a.pitch + at.x] = t.sample(nearest_texel, (float2(at) + 0.5) / float2(a.size), level(float(a.level)));
}
kernel void dump_uint(texture2d<uint> t [[texture(0)]], constant Args &a [[buffer(0)]], device uint4 *out [[buffer(1)]],
                      uint2 at [[thread_position_in_grid]]) {
    out[at.y * a.pitch + at.x] = t.read(at, a.level);
}
kernel void store(texture2d<float, access::write> t [[texture(0)]], constant Args &a [[buffer(0)]],
                  constant float4 &color [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    t.write(color, at + a.origin, a.level);
}
kernel void store_uint(texture2d<uint, access::write> t [[texture(0)]], constant Args &a [[buffer(0)]],
                       constant uint4 &color [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    t.write(color, at + a.origin, a.level);
}
kernel void dump_array(texture2d_array<float> t [[texture(0)]], constant Args &a [[buffer(0)]], device float4 *out [[buffer(1)]],
                       uint2 at [[thread_position_in_grid]]) {
    out[at.y * a.pitch + at.x] = t.read(at, a.layer, a.level);
}
kernel void dump_array_sampled(texture2d_array<float> t [[texture(0)]], constant Args &a [[buffer(0)]], device float4 *out [[buffer(1)]],
                               uint2 at [[thread_position_in_grid]]) {
    out[at.y * a.pitch + at.x] = t.sample(nearest_texel, (float2(at) + 0.5) / float2(a.size), a.layer, level(float(a.level)));
}
kernel void dump_array_uint(texture2d_array<uint> t [[texture(0)]], constant Args &a [[buffer(0)]], device uint4 *out [[buffer(1)]],
                            uint2 at [[thread_position_in_grid]]) {
    out[at.y * a.pitch + at.x] = t.read(at, a.layer, a.level);
}
static float3 direction(float2 uv, uint face) {
    const float2 p = uv * 2 - 1;
    switch (face) {
        case 0: return float3(1, -p.y, -p.x);
        case 1: return float3(-1, -p.y, p.x);
        case 2: return float3(p.x, 1, p.y);
        case 3: return float3(p.x, -1, -p.y);
        case 4: return float3(p.x, -p.y, 1);
        default: return float3(-p.x, -p.y, -1);
    }
}
kernel void dump_cube(texturecube<float> t [[texture(0)]], constant Args &a [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint2 at [[thread_position_in_grid]]) {
    out[at.y * a.pitch + at.x] = t.sample(nearest_texel, direction((float2(at) + 0.5) / float2(a.size), a.layer), level(float(a.level)));
}
// The same filtered samples from two textures, many of them across the edges of the faces.
constexpr sampler smooth(filter::linear, mip_filter::linear);
kernel void compare_cubes(texturecube<float> t [[texture(0)]], texturecube<float> u [[texture(1)]], constant Args &a [[buffer(0)]],
                          device atomic_uint &bad [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    const float3 d = direction((float2(at) + 0.5) / 64, a.layer);
    for (uint l = 0; l < 2 * a.level; ++l) {
        const float4 x = t.sample(smooth, d, level(l * 0.5)), y = u.sample(smooth, d, level(l * 0.5));
        if (any(abs(x - y) > 1e-5 * max(1.0, abs(y)))) atomic_fetch_add_explicit(&bad, 1, memory_order_relaxed);
    }
}
kernel void store_array(texture2d_array<float, access::write> t [[texture(0)]], constant Args &a [[buffer(0)]],
                        constant float4 &color [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    t.write(color, at + a.origin, a.layer, a.level);
}
kernel void store_array_uint(texture2d_array<uint, access::write> t [[texture(0)]], constant Args &a [[buffer(0)]],
                             constant uint4 &color [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    t.write(color, at + a.origin, a.layer, a.level);
}
struct Layered { float4 position [[position]]; float4 color [[flat]]; uint4 value [[flat]]; uint layer [[render_target_array_index]]; };
vertex Layered cover_layers(uint i [[vertex_id]], uint n [[instance_id]], constant float4 *color [[buffer(0)]], constant uint4 *value [[buffer(1)]]) {
    return {float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1), color[n], value[n], n};
}
fragment float4 paint_layers(Layered in [[stage_in]]) { return in.color; }
fragment uint4 paint_layers_uint(Layered in [[stage_in]]) { return in.value; }
struct Vertex { float4 position [[position]]; };
vertex Vertex cover(uint i [[vertex_id]]) { return {float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1)}; }
fragment float4 paint(constant float4 &color [[buffer(0)]]) { return color; }
fragment uint4 paint_uint(constant uint4 &color [[buffer(0)]]) { return color; }
)";

static NSString *const kHeapSource = @R"(
struct WriteTable { texture2d<float, access::write> t [[id(0)]]; };
struct ReadTable { texture2d<float> t [[id(0)]]; };
kernel void put_level(constant WriteTable &table [[buffer(0)]], constant uint &m [[buffer(1)]],
                      uint2 p [[thread_position_in_grid]]) {
    table.t.write(float4(float(m & 1), float((m >> 1) & 1), float(m < 256), 1.0), p, m & 255);
}
kernel void read_heap(constant ReadTable &table [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint2 p [[thread_position_in_grid]]) {
    out[p.y * 256 + p.x] = table.t.read(p);
}
)";

enum Kind { Unorm, Srgb, Half, Float, Uint, Packed10, Packed11, Packed565, Block };
struct Format {
    const char *name; MTLPixelFormat mtl; Kind kind; int bytes, channels, block; bool bgr; MTLPixelFormat swapped, foreign;
};
static const Format kFormats[] = {
    {"rgba8", MTLPixelFormatRGBA8Unorm, Unorm, 4, 4, 1, false, MTLPixelFormatBGRA8Unorm, MTLPixelFormatR32Uint},
    {"bgra8", MTLPixelFormatBGRA8Unorm, Unorm, 4, 4, 1, true, MTLPixelFormatRGBA8Unorm, MTLPixelFormatR32Uint},
    {"rgba8s", MTLPixelFormatRGBA8Unorm_sRGB, Srgb, 4, 4, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"rg8", MTLPixelFormatRG8Unorm, Unorm, 2, 2, 1, false, MTLPixelFormatInvalid, MTLPixelFormatR16Uint},
    {"r8", MTLPixelFormatR8Unorm, Unorm, 1, 1, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"r16f", MTLPixelFormatR16Float, Half, 2, 1, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"rgba16f", MTLPixelFormatRGBA16Float, Half, 8, 4, 1, false, MTLPixelFormatInvalid, MTLPixelFormatRG32Uint},
    {"rgba32f", MTLPixelFormatRGBA32Float, Float, 16, 4, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"r32u", MTLPixelFormatR32Uint, Uint, 4, 1, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"rgb10a2", MTLPixelFormatRGB10A2Unorm, Packed10, 4, 4, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"rg11b10", MTLPixelFormatRG11B10Float, Packed11, 4, 3, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"b5g6r5", MTLPixelFormatB5G6R5Unorm, Packed565, 2, 3, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"bc1", MTLPixelFormatBC1_RGBA, Block, 8, 4, 4, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"bc7", MTLPixelFormatBC7_RGBAUnorm, Block, 16, 4, 4, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"astc4", MTLPixelFormatASTC_4x4_LDR, Block, 16, 4, 4, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
    {"astc8", MTLPixelFormatASTC_8x8_LDR, Block, 16, 4, 8, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
};

static std::mt19937 rng;
static int pick(int lo, int hi) { return lo + int(rng() % unsigned(hi - lo + 1)); }
static bool chance(int percent) { return pick(1, 100) <= percent; }
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSMutableDictionary *pipelines;
static bool verbose, single, arrays, flat, only_mipmaps, shared, heaps, only_targets, aliased, garbage, thin;
struct Args { uint32_t origin[2], size[2], level, pitch, layer, pad; };
static int failures, checks;
static std::string history;

static void note(const char *text) { history += text; if (verbose) printf("    %s\n", text); history += '\n'; }
#define NOTE(...) do { char line_[256]; snprintf(line_, sizeof line_, __VA_ARGS__); note(line_); } while (0)

static id<MTLComputePipelineState> compute(NSString *name) {
    if (!pipelines[name]) pipelines[name] = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:nil];
    return pipelines[name];
}
static id<MTLRenderPipelineState> painter(MTLPixelFormat format, bool uint_, int samples) {
    NSString *key = [NSString stringWithFormat:@"%lu.%d", (unsigned long)format, samples];
    if (!pipelines[key]) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [library newFunctionWithName:@"cover"];
        d.fragmentFunction = [library newFunctionWithName:uint_ ? @"paint_uint" : @"paint"];
        d.colorAttachments[0].pixelFormat = format;
        d.rasterSampleCount = samples;
        pipelines[key] = [device newRenderPipelineStateWithDescriptor:d error:nil];
    }
    return pipelines[key];
}

static float half_value(uint16_t h) { __fp16 f; memcpy(&f, &h, 2); return f; }
static float small_float(uint32_t bits, int mantissa) { // unsigned, 5 bits of exponent
    const int e = bits >> mantissa, m = bits & ((1 << mantissa) - 1);
    return e ? ldexpf(1 + m / float(1 << mantissa), e - 15) : ldexpf(m / float(1 << mantissa), -14);
}
static float linear(float v) { return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f); }

static void decode(const Format &f, const uint8_t *p, float out[4]) {
    out[0] = out[1] = out[2] = 0; out[3] = 1;
    uint32_t w = 0; memcpy(&w, p, std::min(4, f.bytes));
    switch (f.kind) {
        case Unorm: case Srgb:
            for (int c = 0; c < f.channels; ++c) out[c] = p[c] / 255.0f;
            if (f.bgr) std::swap(out[0], out[2]);
            if (f.kind == Srgb) for (int c = 0; c < 3; ++c) out[c] = linear(out[c]);
            break;
        case Half: for (int c = 0; c < f.channels; ++c) { uint16_t h; memcpy(&h, p + 2 * c, 2); out[c] = half_value(h); } break;
        case Float: memcpy(out, p, 16); break;
        case Packed10: for (int c = 0; c < 3; ++c) out[c] = (w >> 10 * c & 1023) / 1023.0f; out[3] = (w >> 30) / 3.0f; break;
        case Packed11: out[0] = small_float(w & 2047, 6); out[1] = small_float(w >> 11 & 2047, 6); out[2] = small_float(w >> 22, 5); break;
        case Packed565: out[2] = (w & 31) / 31.0f; out[1] = (w >> 5 & 63) / 63.0f; out[0] = (w >> 11 & 31) / 31.0f; break;
        default: break;
    }
}
// Only for channels of 0 or 1, which every format holds exactly.
static void encode(const Format &f, const float in[4], uint8_t *p) {
    uint32_t w = 0;
    switch (f.kind) {
        case Unorm: case Srgb: {
            float v[4] = {in[0], in[1], in[2], in[3]};
            if (f.bgr) std::swap(v[0], v[2]);
            for (int c = 0; c < f.channels; ++c) p[c] = v[c] ? 255 : 0;
            break;
        }
        case Half: for (int c = 0; c < f.channels; ++c) { const uint16_t h = in[c] ? 0x3c00 : 0; memcpy(p + 2 * c, &h, 2); } break;
        case Float: memcpy(p, in, 16); break;
        case Packed10: for (int c = 0; c < 3; ++c) w |= (in[c] ? 1023u : 0u) << 10 * c; w |= (in[3] ? 3u : 0u) << 30; memcpy(p, &w, 4); break;
        case Packed11: w = (in[0] ? 0x3c0u : 0) | (in[1] ? 0x3c0u : 0) << 11 | (in[2] ? 0x1e0u : 0) << 22; memcpy(p, &w, 4); break;
        case Packed565: w = (in[2] ? 31u : 0) | (in[1] ? 63u : 0) << 5 | (in[0] ? 31u : 0) << 11; memcpy(p, &w, 2); break;
        default: break;
    }
}
// Bytes that keep their value through any path: no NaN and no denormal.
static void random_texel(const Format &f, uint8_t *p) {
    for (int i = 0; i < f.bytes; ++i) p[i] = uint8_t(rng());
    if (f.kind == Half) for (int c = 0; c < f.channels; ++c) { const uint16_t h = uint16_t(0x3000 + rng() % 0x1000); memcpy(p + 2 * c, &h, 2); }
    if (f.kind == Float) for (int c = 0; c < 4; ++c) { const float v = pick(-4096, 4096) / 16.0f; memcpy(p + 4 * c, &v, 4); }
    if (f.kind == Packed11) {
        const uint32_t w = (0x300 + rng() % 0x100) | (0x300 + rng() % 0x100) << 11 | (0x180 + rng() % 0x80) << 22;
        memcpy(p, &w, 4);
    }
}

struct Level { int w, h, bw, bh; std::vector<uint8_t> bytes, known; }; // bw, bh: in blocks
struct Texture {
    const Format *f; id<MTLTexture> t; std::vector<Level> levels; bool writable; // the levels of layer after layer
    int mips, layers; bool cube; size_t at = 0, size = 0; // in a heap
    bool lost = false; // another texture was written there since the last write to this one
    int mip(int l) const { return l % mips; }
    int layer(int l) const { return l / mips; }
};
struct Area { int x, y, w, h; }; // in blocks

static void fail(const Texture &t, int l, int x, int y, const char *how, const char *detail);
static Texture make(const Format &f, int w, int h, int mips, bool writable, int layers, bool cube, id<MTLHeap> heap = nil, size_t at = 0) {
    Texture r{&f, nil, {}, writable, mips, layers, cube};
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.mtl width:w height:h mipmapped:YES];
    d.mipmapLevelCount = mips;
    if (cube) d.textureType = layers > 6 ? MTLTextureTypeCubeArray : MTLTextureTypeCube, d.arrayLength = layers / 6;
    else if (layers > 1) d.textureType = MTLTextureType2DArray, d.arrayLength = layers;
    d.storageMode = shared ? MTLStorageModeShared : MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | (writable ? MTLTextureUsageRenderTarget : 0) |
              (writable && f.kind != Srgb && f.kind != Packed565 ? MTLTextureUsageShaderWrite : 0) |
              (f.swapped || f.foreign ? MTLTextureUsagePixelFormatView : 0);
    if (heap) {
        const MTLSizeAndAlign need = [device heapTextureSizeAndAlignWithDescriptor:d];
        if (heap.type == MTLHeapTypeAutomatic) at = [heap maxAvailableSizeWithAlignment:need.align] < need.size ? SIZE_MAX : 0;
        else if (at + need.size > heap.size) at = SIZE_MAX;
        d.hazardTrackingMode = MTLHazardTrackingModeTracked;
        if (at != SIZE_MAX) r.t = heap.type == MTLHeapTypePlacement ? [heap newTextureWithDescriptor:d offset:at] : [heap newTextureWithDescriptor:d];
        if (at != SIZE_MAX && !r.t) { r.levels.push_back({w, h, w, h, {}, {}}); fail(r, 0, 0, 0, "heap", "no texture where its size fits"); }
        if (!r.t) return r;
        r.at = r.t.heapOffset; r.size = need.size;
    } else if (heaps) {
        const MTLSizeAndAlign need = [device heapTextureSizeAndAlignWithDescriptor:d];
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.size = need.size + need.align; hd.storageMode = d.storageMode; hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
        d.hazardTrackingMode = MTLHazardTrackingModeTracked;
        r.t = [[device newHeapWithDescriptor:hd] newTextureWithDescriptor:d];
    } else r.t = [device newTextureWithDescriptor:d];
    for (int n = 0; n < mips * layers; ++n) {
        const int l = n % mips;
        Level v{std::max(1, w >> l), std::max(1, h >> l), 0, 0, {}, {}};
        v.bw = (v.w + f.block - 1) / f.block; v.bh = (v.h + f.block - 1) / f.block;
        v.bytes.resize(size_t(v.bw) * v.bh * f.bytes); v.known.assign(size_t(v.bw) * v.bh, !heaps && !heap); // new memory reads as zero, but not in a heap
        r.levels.push_back(std::move(v));
    }
    return r;
}
static Area some_rect(int w, int h) {
    if (chance(30)) return {0, 0, w, h};
    Area r{pick(0, w - 1), pick(0, h - 1), 0, 0};
    r.w = pick(1, w - r.x); r.h = pick(1, h - r.y);
    return r;
}
static MTLSize pixels_of(const Texture &t, int l, Area r) { // a rectangle at the edge ends where the level ends
    const int b = t.f->block; const Level &v = t.levels[l];
    return MTLSizeMake(std::min(r.w * b, v.w - r.x * b), std::min(r.h * b, v.h - r.y * b), 1);
}
static void put(Texture &t, int l, Area r, const uint8_t *src, size_t pitch) {
    Level &v = t.levels[l]; const int n = t.f->bytes;
    for (int y = 0; y < r.h; ++y) {
        memcpy(&v.bytes[size_t((r.y + y) * v.bw + r.x) * n], src + y * pitch, size_t(r.w) * n);
        memset(&v.known[size_t(r.y + y) * v.bw + r.x], 1, r.w);
    }
}
static void fill(Texture &t, int l, Area r, const uint8_t *texel) {
    const int n = t.f->bytes; std::vector<uint8_t> row(size_t(r.w) * n);
    for (int x = 0; x < r.w; ++x) memcpy(&row[size_t(x) * n], texel, n);
    put(t, l, r, row.data(), 0);
}

static void fail(const Texture &t, int l, int x, int y, const char *how, const char *detail) {
    ++failures;
    const Level &v = t.levels[l];
    printf("  FAIL %s %dx%d %d levels %d layers%s, layer %d level %d (%dx%d) at %d,%d by %s: %s\n", t.f->name, t.levels[0].w,
           t.levels[0].h, t.mips, t.layers, t.cube ? " cube" : "", t.layer(l), t.mip(l), v.w, v.h, x, y, how, detail);
}
static bool finish(id<MTLCommandBuffer> commands, const Texture &t) {
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status == MTLCommandBufferStatusCompleted) return true;
    fail(t, 0, 0, 0, "command buffer", commands.error.localizedDescription.UTF8String ?: "failed");
    return false;
}
static bool compare(Texture &t, int l, Area r, const uint8_t *got, size_t pitch, const char *how) {
    const Level &v = t.levels[l]; const int n = t.f->bytes; int bad = 0, bx = 0, by = 0; ++checks;
    for (int y = 0; y < r.h; ++y) for (int x = 0; x < r.w; ++x) {
        const size_t i = size_t(r.y + y) * v.bw + r.x + x;
        if (v.known[i] && memcmp(&v.bytes[i * n], got + y * pitch + size_t(x) * n, n) && !bad++) bx = x, by = y;
    }
    if (!bad) return true;
    char text[256]; int at = snprintf(text, sizeof text, "%d of %d wrong, got ", bad, r.w * r.h);
    for (int i = 0; i < std::min(n, 8); ++i) at += snprintf(text + at, sizeof text - at, "%02x", got[by * pitch + size_t(bx) * n + i]);
    at += snprintf(text + at, sizeof text - at, " want ");
    for (int i = 0; i < std::min(n, 8); ++i)
        at += snprintf(text + at, sizeof text - at, "%02x", v.bytes[(size_t(r.y + by) * v.bw + r.x + bx) * n + i]);
    fail(t, l, r.x + bx, r.y + by, how, text);
    return false;
}

// A random row pitch, often one that hardware blits cannot take.
static size_t some_pitch(const Format &f, int w) {
    const size_t row = size_t(w) * f.bytes;
    return chance(40) ? row : chance(50) ? (row + 255) & ~size_t(255) : row + size_t(pick(1, 40)) * f.bytes;
}
static void upload(id<MTLCommandBuffer> c, Texture &t, int l, Area r, bool cpu) {
    const Format &f = *t.f; const size_t pitch = some_pitch(f, r.w), start = cpu ? 0 : size_t(pick(0, 9)) * f.bytes * 4;
    id<MTLBuffer> b = [device newBufferWithLength:start + pitch * r.h options:MTLResourceStorageModeShared];
    auto p = (uint8_t *)b.contents + start;
    const bool flat = chance(40); // compresses
    uint8_t one[16]; random_texel(f, one);
    for (int y = 0; y < r.h; ++y) for (int x = 0; x < r.w; ++x) {
        if (flat) memcpy(p + y * pitch + size_t(x) * f.bytes, one, f.bytes); else random_texel(f, p + y * pitch + size_t(x) * f.bytes);
    }
    const MTLSize size = pixels_of(t, l, r);
    const MTLOrigin origin = MTLOriginMake(r.x * f.block, r.y * f.block, 0);
    NOTE("%s level %d %d,%d %dx%d pitch %zu start %zu", cpu ? "replaceRegion" : "upload", l, r.x, r.y, r.w, r.h, pitch, start);
    if (cpu) {
        [t.t replaceRegion:MTLRegion{origin, size} mipmapLevel:t.mip(l) slice:t.layer(l) withBytes:p bytesPerRow:pitch bytesPerImage:0];
    } else {
        id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
        [e copyFromBuffer:b sourceOffset:start sourceBytesPerRow:pitch sourceBytesPerImage:pitch * r.h sourceSize:size
                toTexture:t.t destinationSlice:t.layer(l) destinationLevel:t.mip(l) destinationOrigin:origin];
        [e endEncoding];
    }
    put(t, l, r, p, pitch);
}
static id<MTLTexture> level_view(const Texture &t, int first, int count) {
    return [t.t newTextureViewWithPixelFormat:t.f->mtl textureType:MTLTextureType2D levels:NSMakeRange(t.mip(first), count)
                                             slices:NSMakeRange(t.layer(first), 1)];
}
static void random_color(float color[4]) { for (int c = 0; c < 4; ++c) color[c] = float(pick(0, 1)); }

static void paint(id<MTLCommandBuffer> c, Texture &t, int l, bool resolve) {
    const Format &f = *t.f; Level &v = t.levels[l];
    float clear[4], color[4]; random_color(clear); random_color(color);
    uint32_t value[4] = {rng(), 0, 0, 1};
    const bool swapped = f.swapped && !resolve && chance(25), clears = resolve || chance(50), draws = chance(70), viewed = chance(40);
    NOTE("%s level %d%s%s%s%s", resolve ? "resolve" : "pass", l, clears ? " clear" : "", draws ? " draw" : "", swapped ? " swapped" : "", viewed ? " view" : "");
    const MTLPixelFormat format = swapped ? f.swapped : f.mtl;
    id<MTLTexture> target = t.t; int first = 0;
    if (swapped || viewed) {
        first = viewed ? l : l - pick(0, t.mip(l));
        target = [t.t newTextureViewWithPixelFormat:format textureType:MTLTextureType2D
                                             levels:NSMakeRange(t.mip(first), l - first + 1) slices:NSMakeRange(t.layer(l), 1)];
        if (!target) { fail(t, l, 0, 0, "pass", "no view"); return; }
    }
    MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
    MTLRenderPassColorAttachmentDescriptor *a = d.colorAttachments[0];
    const int into = target == t.t ? t.mip(l) : l - first, slice = target == t.t ? t.layer(l) : 0;
    a.texture = target; a.level = into; a.slice = slice;
    a.loadAction = clears ? MTLLoadActionClear : MTLLoadActionLoad;
    a.storeAction = MTLStoreActionStore;
    if (resolve) {
        MTLTextureDescriptor *m = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:v.w height:v.h mipmapped:NO];
        m.textureType = MTLTextureType2DMultisample; m.sampleCount = 4; m.storageMode = MTLStorageModePrivate; m.usage = MTLTextureUsageRenderTarget;
        a.texture = [device newTextureWithDescriptor:m]; a.level = 0; a.slice = 0;
        a.resolveTexture = target; a.resolveLevel = into; a.resolveSlice = slice;
        a.storeAction = MTLStoreActionMultisampleResolve;
    }
    const uint32_t cleared = value[0] >> 8; // exact as the double of a clear color and as a float
    a.clearColor = f.kind == Uint ? MTLClearColorMake(cleared, 0, 0, 1) : MTLClearColorMake(clear[0], clear[1], clear[2], clear[3]);
    id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:d];
    const Area r = some_rect(v.w, v.h);
    if (draws) NOTE("  %d,%d %dx%d color %g %g %g %g", r.x, r.y, r.w, r.h, color[0], color[1], color[2], color[3]);
    if (draws) {
        [e setRenderPipelineState:painter(format, f.kind == Uint, resolve ? 4 : 1)];
        [e setScissorRect:MTLScissorRect{NSUInteger(r.x), NSUInteger(r.y), NSUInteger(r.w), NSUInteger(r.h)}];
        [e setFragmentBytes:f.kind == Uint ? (void *)value : color length:16 atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e endEncoding];
    uint8_t texel[16]; Format as = f; as.bgr = swapped ? !f.bgr : f.bgr;
    if (clears) { if (f.kind == Uint) memcpy(texel, &cleared, 4); else encode(as, clear, texel); fill(t, l, {0, 0, v.w, v.h}, texel); }
    if (draws) { if (f.kind == Uint) memcpy(texel, value, 4); else encode(as, color, texel); fill(t, l, r, texel); }
}
// Several layers in one pass, the draw goes to each of them in its own color.
static void paint_layers(id<MTLCommandBuffer> c, Texture &t, int level) {
    const Format &f = *t.f; const bool uint_ = f.kind == Uint;
    const int base = chance(50) ? 0 : pick(0, t.layers - 1), count = pick(1, std::min(8, t.layers - base));
    const Level &v = t.levels[level];
    const bool clears = chance(50), viewed = base || chance(30); const Area r = some_rect(v.w, v.h);
    NOTE("layered pass level %d layers %d to %d%s%s %d,%d %dx%d", level, base, base + count - 1, clears ? " clear" : "", viewed ? " view" : "", r.x, r.y, r.w, r.h);
    float clear[4], color[8][4]; uint32_t value[8][4] = {}; random_color(clear);
    for (int n = 0; n < count; ++n) random_color(color[n]), value[n][0] = rng();
    const uint32_t cleared = rng() >> 8;
    MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
    MTLRenderPassColorAttachmentDescriptor *a = d.colorAttachments[0];
    a.texture = viewed ? [t.t newTextureViewWithPixelFormat:f.mtl textureType:MTLTextureType2DArray levels:NSMakeRange(level, 1)
                                                     slices:NSMakeRange(base, count)] : t.t;
    a.level = viewed ? 0 : level;
    a.loadAction = clears ? MTLLoadActionClear : MTLLoadActionLoad;
    a.storeAction = MTLStoreActionStore;
    a.clearColor = uint_ ? MTLClearColorMake(cleared, 0, 0, 1) : MTLClearColorMake(clear[0], clear[1], clear[2], clear[3]);
    d.renderTargetArrayLength = count;
    NSString *key = [NSString stringWithFormat:@"layers.%lu", (unsigned long)f.mtl];
    if (!pipelines[key]) {
        MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
        p.vertexFunction = [library newFunctionWithName:@"cover_layers"];
        p.fragmentFunction = [library newFunctionWithName:uint_ ? @"paint_layers_uint" : @"paint_layers"];
        p.colorAttachments[0].pixelFormat = f.mtl;
        p.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        pipelines[key] = [device newRenderPipelineStateWithDescriptor:p error:nil];
    }
    id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:d];
    [e setRenderPipelineState:pipelines[key]];
    [e setScissorRect:MTLScissorRect{NSUInteger(r.x), NSUInteger(r.y), NSUInteger(r.w), NSUInteger(r.h)}];
    [e setVertexBytes:color length:sizeof color atIndex:0];
    [e setVertexBytes:value length:sizeof value atIndex:1];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:count];
    [e endEncoding];
    for (int n = 0; n < count; ++n) {
        const int l = (base + n) * t.mips + level; uint8_t texel[16];
        if (clears) { if (uint_) memcpy(texel, &cleared, 4); else encode(f, clear, texel); fill(t, l, {0, 0, v.w, v.h}, texel); }
        if (uint_) memcpy(texel, value[n], 4); else encode(f, color[n], texel);
        fill(t, l, r, texel);
    }
}
static void store(id<MTLCommandBuffer> c, Texture &t, int l) {
    const Format &f = *t.f; Level &v = t.levels[l]; const Area r = some_rect(v.w, v.h);
    float color[4]; random_color(color); uint32_t value[4] = {rng(), 0, 0, 1};
    const int first = chance(50) ? l - pick(0, t.mip(l)) : l - t.mip(l), base = chance(50) ? pick(0, t.layer(l)) : 0; const bool uint_ = f.kind == Uint;
    const bool array = t.layers > 1 && chance(70);
    NOTE("shader write layer %d level %d%s from level %d layer %d %d,%d %dx%d color %g %g %g %g", t.layer(l), t.mip(l), array ? " of the array" : "",
         t.mip(first), array ? base : t.layer(l), r.x, r.y, r.w, r.h, color[0], color[1], color[2], color[3]);
    const Args a{{uint32_t(r.x), uint32_t(r.y)}, {uint32_t(v.w), uint32_t(v.h)}, uint32_t(l - first), 0, uint32_t(t.layer(l) - base), 0};
    id<MTLTexture> target = t.t;
    if (array) target = [t.t newTextureViewWithPixelFormat:f.mtl textureType:MTLTextureType2DArray levels:NSMakeRange(t.mip(first), t.mips - t.mip(first))
                                                    slices:NSMakeRange(base, t.layers - base)];
    else if (t.layers > 1 || t.mip(first)) target = level_view(t, first, chance(50) ? l - first + 1 : t.mips - t.mip(first));
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    [e setComputePipelineState:compute(array ? uint_ ? @"store_array_uint" : @"store_array" : uint_ ? @"store_uint" : @"store")];
    [e setTexture:target atIndex:0];
    [e setBytes:&a length:sizeof a atIndex:0];
    [e setBytes:uint_ ? (void *)value : color length:16 atIndex:1];
    [e dispatchThreads:MTLSizeMake(r.w, r.h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    uint8_t texel[16]; if (uint_) memcpy(texel, value, 4); else encode(f, color, texel);
    fill(t, l, r, texel);
}
static void copy(id<MTLCommandBuffer> c, Texture &a, int la, Texture &b, int lb) {
    const Level &va = a.levels[la]; const Level &vb = b.levels[lb];
    // Whole blocks inside both, or whole levels of the same size.
    const bool same = va.w == vb.w && va.h == vb.h && (a.t != b.t || la != lb) && chance(50);
    const int k = a.f->block, wa = va.w / k, ha = va.h / k, wb = vb.w / k, hb = vb.h / k;
    if (!same && (!wa || !ha || !wb || !hb)) return;
    Area from{0, 0, va.bw, va.bh}, to = from;
    if (!same) {
        const int w = pick(1, std::min(wa, wb)), h = pick(1, std::min(ha, hb));
        from = {pick(0, wa - w), pick(0, ha - h), w, h}; to = {pick(0, wb - w), pick(0, hb - h), w, h};
        if (a.t == b.t && la == lb) return;
    }
    NOTE("copy level %d %d,%d to level %d %d,%d of %s, %dx%d", la, from.x, from.y, lb, to.x, to.y, a.t == b.t ? "itself" : "the other", from.w, from.h);
    std::vector<uint8_t> bytes(size_t(from.w) * from.h * a.f->bytes), known(size_t(from.w) * from.h);
    for (int y = 0; y < from.h; ++y) {
        memcpy(&bytes[size_t(y) * from.w * a.f->bytes], &va.bytes[(size_t(from.y + y) * va.bw + from.x) * a.f->bytes], size_t(from.w) * a.f->bytes);
        memcpy(&known[size_t(y) * from.w], &va.known[size_t(from.y + y) * va.bw + from.x], from.w);
    }
    id<MTLTexture> src = a.t; int level = a.mip(la), slice = a.layer(la);
    if (chance(30)) src = level_view(a, la, 1), level = slice = 0;
    id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    [e copyFromTexture:src sourceSlice:slice sourceLevel:level sourceOrigin:MTLOriginMake(from.x * k, from.y * k, 0) sourceSize:pixels_of(a, la, from)
             toTexture:b.t destinationSlice:b.layer(lb) destinationLevel:b.mip(lb) destinationOrigin:MTLOriginMake(to.x * k, to.y * k, 0)];
    [e endEncoding];
    put(b, lb, to, bytes.data(), size_t(from.w) * a.f->bytes);
    Level &out = b.levels[lb];
    for (int y = 0; y < to.h; ++y) memcpy(&out.known[size_t(to.y + y) * out.bw + to.x], &known[size_t(y) * to.w], to.w);
}

// Every level through a blit, or through the CPU path.
static bool check_bytes(Texture &t) {
    struct Read { id<MTLBuffer> b; size_t pitch, start; Area r; };
    std::vector<Read> reads; id<MTLCommandBuffer> c = [queue commandBuffer];
    const Format &f = *t.f;
    for (size_t l = 0; l < t.levels.size(); ++l) {
        const Level &v = t.levels[l]; const Area r = chance(80) ? Area{0, 0, v.bw, v.bh} : some_rect(v.bw, v.bh);
        const size_t pitch = some_pitch(f, r.w), start = size_t(pick(0, 9)) * f.bytes * 4;
        id<MTLBuffer> b = [device newBufferWithLength:start + pitch * r.h options:MTLResourceStorageModeShared];
        id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
        const bool view = chance(30);
        [e copyFromTexture:view ? level_view(t, int(l), 1) : t.t sourceSlice:view ? 0 : t.layer(int(l)) sourceLevel:view ? 0 : t.mip(int(l))
              sourceOrigin:MTLOriginMake(r.x * f.block, r.y * f.block, 0) sourceSize:pixels_of(t, int(l), r)
                  toBuffer:b destinationOffset:start destinationBytesPerRow:pitch destinationBytesPerImage:pitch * r.h];
        [e endEncoding];
        reads.push_back({b, pitch, start, r});
    }
    if (!finish(c, t)) return false;
    bool good = true;
    for (size_t l = 0; l < reads.size(); ++l)
        good &= compare(t, int(l), reads[l].r, (const uint8_t *)reads[l].b.contents + reads[l].start, reads[l].pitch, "blit");
    if (good && !((single || t.size) && t.mips == 1 && t.layers == 1) && chance(15)) {
        const int l = pick(0, int(t.levels.size()) - 1); const Level &v = t.levels[l]; const Area r = some_rect(v.bw, v.bh);
        const size_t pitch = some_pitch(f, r.w); std::vector<uint8_t> got(pitch * r.h);
        [t.t getBytes:got.data() bytesPerRow:pitch bytesPerImage:0 fromRegion:MTLRegion{MTLOriginMake(r.x * f.block, r.y * f.block, 0), pixels_of(t, l, r)}
              mipmapLevel:t.mip(l) slice:t.layer(l)];
        good &= compare(t, l, r, got.data(), pitch, "getBytes");
    }
    return good;
}
// Every level as shaders see it, through the texture or a view that starts at a later level and layer. Six layers of
// an array may be seen as a cube, and those of a cube as an array.
static bool check_shader(Texture &t, bool direct = false) {
    const Format &f = *t.f;
    if (f.kind == Block) return true;
    const int first = !direct && chance(50) ? pick(0, t.mips - 1) : 0, count = direct ? t.mips : pick(1, t.mips - first), w = t.levels[0].w, h = t.levels[0].h;
    const bool cube = t.layers >= 6 && w == h && f.kind != Uint && chance(50), array = !cube && t.layers > 1 && chance(80);
    const int base = cube ? 6 * pick(0, t.layers / 6 - 1) : chance(50) ? pick(0, t.layers - 1) : 0, slices = cube ? 6 : array ? pick(1, t.layers - base) : 1;
    const bool sampled = cube || (f.kind != Uint && (direct || chance(50))), swapped = !direct && f.swapped && chance(30);
    const bool swizzled = !direct && !swapped && f.kind != Uint && chance(20);
    id<MTLTexture> view = t.t;
    const MTLTextureType type = cube ? MTLTextureTypeCube : array ? MTLTextureType2DArray : MTLTextureType2D;
    if (first || base || count != t.mips || slices != t.layers || type != t.t.textureType || swapped || swizzled)
        view = [t.t newTextureViewWithPixelFormat:swapped ? f.swapped : f.mtl textureType:type levels:NSMakeRange(first, count)
                                           slices:NSMakeRange(base, slices)
                                          swizzle:swizzled ? MTLTextureSwizzleChannelsMake(MTLTextureSwizzleAlpha, MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue)
                                                           : MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha)];
    if (!view) { fail(t, base * t.mips + first, 0, 0, "shader", "no view"); return false; }
    char how[160]; snprintf(how, sizeof how, "shader%s%s, view of %d levels from %d and %d layers from %d%s%s", cube ? " cube" : array ? " array" : "", sampled ? " sample" : " read",
                            count, first, slices, base, swapped ? " swapped" : "", swizzled ? " swizzled" : "");
    std::vector<id<MTLBuffer>> out; id<MTLCommandBuffer> c = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    [e setComputePipelineState:compute(cube ? @"dump_cube" : array ? f.kind == Uint ? @"dump_array_uint" : sampled ? @"dump_array_sampled" : @"dump_array"
                                                            : f.kind == Uint ? @"dump_uint" : sampled ? @"dump_sampled" : @"dump")];
    [e setTexture:view atIndex:0];
    for (int n = 0; n < count * slices; ++n) {
        const Level &v = t.levels[first + n % count];
        const Args a{{0, 0}, {uint32_t(v.w), uint32_t(v.h)}, uint32_t(n % count), uint32_t(v.w), uint32_t(n / count), 0};
        out.push_back([device newBufferWithLength:size_t(v.w) * v.h * 16 options:MTLResourceStorageModeShared]);
        [e setBytes:&a length:sizeof a atIndex:0];
        [e setBuffer:out.back() offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(v.w, v.h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    [e endEncoding];
    if (!finish(c, t)) return false;
    bool good = true;
    Format as = f; if (swapped) as.bgr = !f.bgr;
    for (int n = 0; n < count * slices; ++n) {
        const int l = (base + n / count) * t.mips + first + n % count;
        const Level &v = t.levels[l]; int bad = 0, at = 0; char text[200] = ""; ++checks;
        for (int i = 0; i < v.w * v.h; ++i) {
            if (!v.known[i]) continue;
            if (f.kind == Uint) {
                uint32_t want; memcpy(&want, &v.bytes[size_t(i) * 4], 4);
                const uint32_t got = ((const uint32_t *)out[n].contents)[i * 4];
                if (want != got && !bad++) at = i, snprintf(text, sizeof text, "got %08x want %08x", got, want);
                continue;
            }
            float want[4]; decode(as, &v.bytes[size_t(i) * f.bytes], want);
            if (swizzled) { const float x[4] = {want[3], want[0], want[1], want[2]}; memcpy(want, x, 16); }
            const float *got = (const float *)out[n].contents + size_t(i) * 4;
            bool off = false;
            for (int k = 0; k < 4; ++k) off |= !(fabsf(got[k] - want[k]) <= (f.kind == Srgb ? 0.005f : 0.0005f) * std::max(1.0f, fabsf(want[k])));
            if (off && !bad++) at = i, snprintf(text, sizeof text, "got %.4f %.4f %.4f %.4f want %.4f %.4f %.4f %.4f", got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
        }
        if (bad) { char all[260]; snprintf(all, sizeof all, "%d wrong, %s", bad, text); fail(t, l, at % v.w, at / v.w, how, all); good = false; }
    }
    return good;
}
// Filtering across the edges of a cube: the same as in shared memory, which is linear.
static bool check_cube(Texture &t) {
    const Format &f = *t.f;
    if (!t.cube || f.kind == Block || f.kind == Uint) return true;
    for (const Level &v : t.levels) if (std::find(v.known.begin(), v.known.end(), 0) != v.known.end()) return true;
    MTLTextureDescriptor *d = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:f.mtl size:t.levels[0].w mipmapped:YES];
    d.mipmapLevelCount = t.mips;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> plain = [device newTextureWithDescriptor:d];
    const int base = 6 * pick(0, t.layers / 6 - 1);
    for (int l = 0; l < 6 * t.mips; ++l) {
        const Level &v = t.levels[base * t.mips + l];
        [plain replaceRegion:MTLRegionMake2D(0, 0, v.w, v.h) mipmapLevel:t.mip(l) slice:t.layer(l) withBytes:v.bytes.data() bytesPerRow:size_t(v.w) * f.bytes bytesPerImage:0];
    }
    id<MTLTexture> view = [t.t newTextureViewWithPixelFormat:f.mtl textureType:MTLTextureTypeCube levels:NSMakeRange(0, t.mips) slices:NSMakeRange(base, 6)];
    id<MTLBuffer> bad = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    *(uint32_t *)bad.contents = 0;
    id<MTLCommandBuffer> c = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    [e setComputePipelineState:compute(@"compare_cubes")];
    [e setTexture:view atIndex:0];
    [e setTexture:plain atIndex:1];
    [e setBuffer:bad offset:0 atIndex:1];
    for (uint32_t face = 0; face < 6; ++face) {
        const Args a{{0, 0}, {64, 64}, uint32_t(t.mips), 0, face, 0};
        [e setBytes:&a length:sizeof a atIndex:0];
        [e dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    [e endEncoding];
    ++checks;
    if (!finish(c, t)) return false;
    const uint32_t n = *(const uint32_t *)bad.contents;
    if (n) { char text[64]; snprintf(text, sizeof text, "%u filtered samples differ", n); fail(t, base * t.mips, 0, 0, "cube", text); }
    return !n;
}
// The levels must be averages of the one before; then what the driver made becomes the expected content.
static bool generate(Texture &t) {
    const Format &f = *t.f; const int first = chance(60) ? 0 : pick(0, t.mips - 2);
    const int count = first ? pick(2, t.mips - first) : t.mips, base = t.layers > 1 && chance(50) ? pick(0, t.layers - 1) : 0;
    const int slices = base ? pick(1, t.layers - base) : t.layers;
    if (!check_bytes(t)) return false;
    {
        id<MTLCommandBuffer> c = [queue commandBuffer];
        for (int n = base; n < base + slices; ++n) upload(c, t, n * t.mips + first, {0, 0, t.levels[first].w, t.levels[first].h}, false);
        if (!finish(c, t)) return false;
    }
    NOTE("mipmaps of %d levels from %d in %d layers from %d", count, first, slices, base);
    id<MTLCommandBuffer> c = [queue commandBuffer];
    id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    [e generateMipmapsForTexture:first || base ? [t.t newTextureViewWithPixelFormat:f.mtl textureType:slices > 1 ? MTLTextureType2DArray : MTLTextureType2D
                                                                             levels:NSMakeRange(first, count) slices:NSMakeRange(base, slices)] : t.t];
    std::vector<id<MTLBuffer>> out; std::vector<int> made;
    for (int n = base; n < base + slices; ++n) for (int m = first + 1; m < first + count; ++m) {
        const int l = n * t.mips + m;
        const Level &v = t.levels[l]; const size_t pitch = (size_t(v.w) * f.bytes + 255) & ~size_t(255);
        out.push_back([device newBufferWithLength:pitch * v.h options:MTLResourceStorageModeShared]);
        made.push_back(l);
        [e copyFromTexture:t.t sourceSlice:n sourceLevel:m sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(v.w, v.h, 1)
                  toBuffer:out.back() destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:pitch * v.h];
    }
    [e endEncoding];
    if (!finish(c, t)) return false;
    for (size_t i = 0; i < made.size(); ++i) {
        const int l = made[i];
        const Level s = t.levels[l - 1]; Level &v = t.levels[l]; const size_t pitch = (size_t(v.w) * f.bytes + 255) & ~size_t(255);
        const auto got = (const uint8_t *)out[i].contents; ++checks;
        int bad = 0, bx = 0, by = 0; char text[128];
        const float tolerance = f.kind == Packed565 ? 0.05f : f.kind == Srgb ? 0.012f : f.kind == Packed11 ? 0.04f : f.kind == Half ? 0.02f : 0.009f;
        for (int y = 0; y < v.h; ++y) for (int x = 0; x < v.w; ++x) {
            const float fx = (x + 0.5f) * s.w / v.w - 0.5f, fy = (y + 0.5f) * s.h / v.h - 0.5f;
            const int x0 = int(floorf(fx)), y0 = int(floorf(fy)); float want[4] = {}, have[4], scale = 1;
            for (int k = 0; k < 4; ++k) {
                const int sx = std::clamp(x0 + (k & 1), 0, s.w - 1), sy = std::clamp(y0 + (k >> 1), 0, s.h - 1);
                const float weight = (k & 1 ? fx - x0 : 1 - fx + x0) * (k >> 1 ? fy - y0 : 1 - fy + y0);
                float texel[4]; decode(f, &s.bytes[(size_t(sy) * s.w + sx) * f.bytes], texel);
                for (int n = 0; n < 4; ++n) want[n] += weight * texel[n], scale = std::max(scale, fabsf(texel[n]));
            }
            decode(f, got + y * pitch + size_t(x) * f.bytes, have);
            bool off = false;
            for (int n = 0; n < 4; ++n) if (!(fabsf(want[n] - have[n]) <= (f.kind == Packed10 && n == 3 ? 0.18f : tolerance) * scale)) {
                if (!bad && !off) snprintf(text, sizeof text, "channel %d is %.4f, average %.4f", n, have[n], want[n]), bx = x, by = y;
                off = true;
            }
            bad += off;
        }
        if (bad) {
            // Read it once more, to tell a level that was not made from one that did not arrive.
            const std::vector<uint8_t> before(got, got + pitch * v.h);
            id<MTLCommandBuffer> again = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [again blitCommandEncoder];
            [blit copyFromTexture:t.t sourceSlice:t.layer(l) sourceLevel:t.mip(l) sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(v.w, v.h, 1)
                         toBuffer:out[i] destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:pitch * v.h];
            [blit endEncoding]; [again commit]; [again waitUntilCompleted];
            char all[220]; snprintf(all, sizeof all, "%d of %d wrong, %s, %s when read again", bad, v.w * v.h, text,
                                    memcmp(before.data(), got, before.size()) ? "changed" : "the same");
            fail(t, l, bx, by, "generateMipmaps", all); return false;
        }
        put(t, l, {0, 0, v.w, v.h}, got, pitch);
    }
    return true;
}
// Memory that no tiled layout can show in this format: the driver has to move the texture.
static bool foreign(Texture &t) {
    const Format &f = *t.f; const int l = pick(0, int(t.levels.size()) - 1); const Level &v = t.levels[l];
    NOTE("view in a foreign format, layer %d level %d", t.layer(l), t.mip(l));
    id<MTLTexture> earlier = level_view(t, l, 1), view = [[t.t newTextureViewWithPixelFormat:f.foreign] newTextureViewWithPixelFormat:f.foreign
        textureType:MTLTextureType2D levels:NSMakeRange(t.mip(l), 1) slices:NSMakeRange(t.layer(l), 1)];
    if (!view) { fail(t, l, 0, 0, "foreign view", "nil"); return false; }
    id<MTLBuffer> out = [device newBufferWithLength:size_t(v.w) * v.h * 16 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> c = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    const Args a{{0, 0}, {uint32_t(v.w), uint32_t(v.h)}, 0, uint32_t(v.w), 0, 0};
    [e setComputePipelineState:compute(@"dump_uint")];
    [e setTexture:view atIndex:0];
    [e setBytes:&a length:sizeof a atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(v.w, v.h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    if (!finish(c, t)) return false;
    const int words = f.bytes == 8 ? 2 : 1; ++checks;
    for (int i = 0; i < v.w * v.h; ++i) {
        if (!v.known[i]) continue;
        uint32_t want[2] = {}; memcpy(want, &v.bytes[size_t(i) * f.bytes], f.bytes);
        if (memcmp(want, (const uint32_t *)out.contents + size_t(i) * 4, 4 * words)) { fail(t, l, i % v.w, i / v.w, "foreign view", "wrong bytes"); return false; }
    }
    c = [queue commandBuffer]; // a view that existed before still works
    id<MTLBuffer> b = [device newBufferWithLength:size_t((v.w * f.bytes + 255) & ~255) * v.h options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> blit = [c blitCommandEncoder];
    const size_t pitch = (size_t(v.w) * f.bytes + 255) & ~size_t(255);
    [blit copyFromTexture:earlier sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(v.w, v.h, 1)
                 toBuffer:b destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:pitch * v.h];
    [blit endEncoding];
    return finish(c, t) && compare(t, l, {0, 0, v.w, v.h}, (const uint8_t *)b.contents, pitch, "earlier view");
}

static id<MTLBuffer> table_for(NSString *name, id<MTLTexture> t) {
    auto ae = [[library newFunctionWithName:name] newArgumentEncoderWithBufferIndex:0];
    if (!ae.encodedLength) return nil;
    auto b = [device newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
    [ae setArgumentBuffer:b offset:0];
    [ae setTexture:t atIndex:0];
    return b;
}

// No earlier view. Keep the original descriptor and the argument buffer live across view creation.
static bool heap_case(int mips, bool pending, bool reuse, bool sync) {
    printf("heap case levels=%d pending=%d reuse=%d sync=%d\n", mips, pending, reuse, sync);
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement; hd.size = 2 << 20;
    hd.storageMode = MTLStorageModePrivate; hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
    auto heap = [device newHeapWithDescriptor:hd];
    Format f = kFormats[0];
    if (sync) f.foreign = f.swapped = MTLPixelFormatInvalid; // exercise the fast layout
    if (!heap) return false;
    Texture a = make(f, 256, 128, mips, true, 1, false, heap);
    if (!a.t) return false;
    auto table = table_for(@"put_level", a.t);
    if (!table || !compute(@"put_level")) return false;
    auto write = [&](id<MTLCommandBuffer> c, Texture &target, id<MTLBuffer> args, bool second) {
        auto e = [c computeCommandEncoder];
        [e setComputePipelineState:compute(@"put_level")];
        [e setBuffer:args offset:0 atIndex:0];
        [e useResource:target.t usage:MTLResourceUsageWrite];
        for (uint32_t m = 0; m < unsigned(target.mips); ++m) {
            const auto &v = target.levels[m];
            const uint32_t level = m + (second ? 256 : 0);
            [e setBytes:&level length:sizeof level atIndex:1];
            [e dispatchThreads:MTLSizeMake(v.w, v.h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            const uint8_t color[] = {uint8_t(255 * (m & 1)), uint8_t(255 * ((m >> 1) & 1)), uint8_t(second ? 0 : 255), 255};
            fill(target, m, {0, 0, v.w, v.h}, color);
        }
        [e endEncoding];
    };
    auto c = [queue commandBuffer];
    if (sync) {
        auto reader = table_for(@"read_heap", a.t);
        auto out = [device newBufferWithLength:256 * 128 * 16 options:MTLResourceStorageModeShared];
        if (!reader || !out || !compute(@"read_heap")) return false;
        write(c, a, table, false);
        auto e = [c computeCommandEncoder];
        [e setComputePipelineState:compute(@"read_heap")];
        [e setBuffer:reader offset:0 atIndex:0];
        [e setBuffer:out offset:0 atIndex:1];
        [e useHeap:heap];
        [e dispatchThreads:MTLSizeMake(256, 128, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
        Texture b = make(f, 128, 256, 1, true, 1, false, heap);
        if (!b.t) return false;
        auto dest = table_for(@"put_level", b.t);
        if (!dest) return false;
        write(c, b, dest, true);
        if (!finish(c, b)) return false;
        const float blue[4] = {0, 0, 1, 1};
        for (int i = 0; i < 256 * 128; ++i)
            if (memcmp((const float *)out.contents + 4*i, blue, 16)) {
                fail(a, 0, i % 256, i / 256, "useHeap", "wrong read"); return false;
            }
        if ([a.t newTextureViewWithPixelFormat:MTLPixelFormatR32Uint]) {
            fail(a, 0, 0, 0, "undeclared incompatible view", "expected nil"); return false;
        }
        return check_shader(b, true);
    }
    for (int m = 0; m < mips; ++m)
        upload(c, a, m, {0, 0, a.levels[m].w, a.levels[m].h}, false);
    if (!pending && (!finish(c, a) || !check_shader(a, true))) return false;
    if (reuse) {
        Texture b = make(f, 128, 256, 1, true, 1, false, heap);
        if (!b.t) return false;
        c = [queue commandBuffer];
        upload(c, b, 0, {0, 0, 128, 256}, false);
        if (!finish(c, b) || ![a.t newTextureViewWithPixelFormat:f.foreign]) return false;
        return check_shader(b, true);
    }
    auto view = [a.t newTextureViewWithPixelFormat:f.foreign];
    if (!view || (pending && !finish(c, a))) return false;
    auto verify = [&]() {
        Texture u = a;
        const Format raw{"r32u", f.foreign, Uint, 4, 1, 1, false, MTLPixelFormatInvalid, MTLPixelFormatInvalid};
        u.t = view; u.f = &raw;
        return check_shader(a, true) && check_shader(u, true);
    };
    if (!verify()) return false;
    c = [queue commandBuffer];
    write(c, a, table, false);
    return finish(c, a) && verify();
}

static int some_size(bool large) {
    const int kind = pick(0, 9);
    return large ? pick(600, 2100) : kind < 3 ? 1 << pick(0, 9) : kind < 5 ? (1 << pick(3, 9)) + pick(-1, 1) : pick(1, 500);
}
// Reads a level in the middle of a command buffer. The expected bytes are those known now.
struct Later { Texture t; id<MTLBuffer> b; size_t pitch; };
static std::vector<Later> later;
static void read_later(id<MTLCommandBuffer> c, Texture &t) {
    const int l = pick(0, int(t.levels.size()) - 1); const Level &v = t.levels[l]; const size_t pitch = (size_t(v.bw) * t.f->bytes + 255) & ~size_t(255);
    NOTE("read level %d", l);
    Later r{{t.f, nil, {v}, false, 1, 1, false}, [device newBufferWithLength:pitch * v.bh options:MTLResourceStorageModeShared], pitch};
    id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    [e copyFromTexture:t.t sourceSlice:t.layer(l) sourceLevel:t.mip(l) sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(v.w, v.h, 1)
              toBuffer:r.b destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:pitch * v.bh];
    [e endEncoding];
    later.push_back(std::move(r));
}
static bool check_later() {
    bool good = true;
    for (Later &r : later) good &= compare(r.t, 0, {0, 0, r.t.levels[0].bw, r.t.levels[0].bh}, (const uint8_t *)r.b.contents, r.pitch, "earlier read");
    later.clear();
    return good;
}
// fresh: nobody has written to it since it got its memory, so it is not read.
static void change(id<MTLCommandBuffer> c, Texture &a, Texture &other, bool fresh = false) {
    if (chance(15) && !fresh) read_later(c, a);
    const Format &f = *a.f; const int l = pick(0, int(a.levels.size()) - 1);
    const Level &v = a.levels[l]; const int what = pick(0, 99);
    if (what < 30 || (what < 75 && !a.writable)) upload(c, a, l, some_rect(v.bw, v.bh), false);
    else if (what < 48 && a.layers > 1 && chance(40)) paint_layers(c, a, a.mip(l));
    else if (what < 48) paint(c, a, l, false);
    else if (what < 55 && f.kind != Uint) paint(c, a, l, true);
    else if (what < 75 && f.kind != Srgb && f.kind != Packed565) store(c, a, l);
    else if (!fresh || other.t != a.t) copy(c, other, pick(0, int(other.levels.size()) - 1), a, l);
}
// Textures of any format and size share the memory of one heap. Those that overlap take turns: a write to one makes the
// contents of the others unknown, and all that is known must stay. Those are not read either, until they are written: the
// shader cache holds what a texture decoded from its memory, also for the next one that is read there. A texture may still be read by commands encoded before
// another one took its place. With --garbage buffers with random bytes take turns too, so compression flags are random.
static bool round_of_heap(const char *only) {
    history.clear();
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = chance(60) ? MTLHeapTypePlacement : MTLHeapTypeAutomatic;
    hd.size = size_t(pick(1, 12)) << 20; hd.storageMode = MTLStorageModePrivate; hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
    id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
    const bool placement = hd.type == MTLHeapTypePlacement;
    NOTE("%s heap of %zu MiB", placement ? "placement" : "automatic", size_t(hd.size) >> 20);
    std::vector<Texture> live; std::vector<id> former;
    later.clear();
    id<MTLCommandBuffer> c = nil;
    const auto overlap = [](const Texture &a, size_t at, size_t size) { return a.at < at + size && at < a.at + a.size; };
    const auto taken = [&](size_t at, size_t size, const Texture *by) {
        for (Texture &t : live) if (&t != by && overlap(t, at, size)) {
            t.lost = true;
            for (Level &v : t.levels) std::fill(v.known.begin(), v.known.end(), 0);
        } else if (&t == by) t.lost = false;
    };
    const auto settle = [&] {
        if (c && !finish(c, live.empty() ? Texture{&kFormats[0], nil, {Level{}}, false, 1, 1, false} : live[0])) return false;
        c = nil;
        return check_later();
    };
    for (int step = 0, steps = pick(15, 40); step < steps; ++step) {
        if (!c) c = [queue commandBuffer];
        const int what = live.empty() ? 0 : pick(0, 99);
        if (what < 25) {
            if (!live.empty() && chance(60)) { // read one more time, then give the memory away
                const int n = pick(0, int(live.size()) - 1); Texture &t = live[n];
                if (!t.lost) read_later(c, t);
                if (!placement || chance(50)) {
                    NOTE("aliasable at %zu, %zu bytes", t.at, t.size);
                    [t.t makeAliasable]; former.push_back(t.t); live.erase(live.begin() + n);
                }
            }
            const Format *f = &kFormats[rng() % std::size(kFormats)];
            if (only) for (const Format &x : kFormats) if (!strcmp(x.name, only)) f = &x;
            const bool cube = chance(15); const int w = some_size(false) + (f->block > 1 ? 3 : 0), h = cube ? w : some_size(false);
            const int full = 32 - __builtin_clz(std::max(w, h)), layers = cube ? 6 : chance(25) ? pick(2, 5) : 1;
            size_t at = 0;
            if (placement && !live.empty()) { const Texture &o = live[pick(0, int(live.size()) - 1)]; at = chance(50) ? o.at : (o.at + o.size + 4095) & ~size_t(4095); }
            if (placement && chance(25)) at = size_t(pick(0, int(hd.size >> 12) - 1)) << 12;
            Texture t = make(*f, w, h, single || chance(40) ? 1 : pick(1, full), f->kind != Block && chance(80), layers, cube, heap, at);
            if (!t.t && !t.levels.empty()) return false;
            if (!t.t) { if (!placement && !live.empty()) { [live[0].t makeAliasable]; former.push_back(live[0].t); live.erase(live.begin()); } continue; }
            NOTE("new %s %dx%d %d levels %d layers%s at %zu, %zu bytes", f->name, w, h, t.mips, layers, t.writable ? " target" : "", t.at, t.size);
            t.lost = true;
            live.push_back(std::move(t));
        } else if (what < 75) {
            Texture &t = live[pick(0, int(live.size()) - 1)]; Texture *other = &t;
            for (Texture &o : live) if (o.f == t.f && &o != &t && !o.lost && !overlap(o, t.at, t.size) && chance(50)) other = &o;
            NOTE("in the %s at %zu:", t.f->name, t.at);
            const bool fresh = t.lost;
            taken(t.at, t.size, &t);
            change(c, t, *other, fresh);
        } else if (what < 80 && garbage) {
            const Texture &t = live[pick(0, int(live.size()) - 1)]; const size_t at = t.at, size = std::min<size_t>(t.size, 1 << 20) & ~size_t(255);
            if (!placement || !size) continue;
            id<MTLBuffer> b = [heap newBufferWithLength:size options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked offset:at];
            id<MTLBuffer> from = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
            for (size_t i = 0; i < size / 4; ++i) ((uint32_t *)from.contents)[i] = rng();
            NOTE("random bytes at %zu, %zu bytes", at, size);
            id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
            [e copyFromBuffer:from sourceOffset:0 toBuffer:b destinationOffset:0 size:size];
            [e endEncoding];
            taken(at, size, nullptr);
        } else if (what < 85) { NOTE("commit"); [c commit]; [c waitUntilScheduled]; if (chance(50) && !later.empty()) [c waitUntilCompleted]; former.push_back(c); c = nil; if (!later.empty()) { c = [queue commandBuffer]; } }
        else if (what < 90 && live.size() > 1) {
            const int n = pick(0, int(live.size()) - 1); NOTE("release at %zu", live[n].at);
            live.erase(live.begin() + n);
        } else {
            NOTE("check");
            if (!settle()) return false;
            for (Texture &t : live) if (!t.lost) if (!check_bytes(t) || (chance(50) && !check_shader(t)) || !check_cube(t)) return false;
            if (chance(30)) former.clear();
            Texture &t = live[pick(0, int(live.size()) - 1)];
            const bool whole = t.t.usage & MTLTextureUsageRenderTarget && t.mips > 1 && t.f->kind != Uint && chance(20);
            if (whole) { taken(t.at, t.size, &t); if (!generate(t)) return false; }
            else if (!t.lost && t.f->foreign && chance(10) && !foreign(t)) return false;
        }
    }
    if (!settle()) return false;
    for (Texture &t : live) if (!t.lost && (!check_bytes(t) || !check_shader(t))) return false;
    return true;
}
static bool round_of(const Format &f, bool read_only) {
    history.clear(); later.clear();
    const bool large = chance(6), writable = f.kind != Block && !read_only && !chance(20);
    const bool layered = !flat && (arrays || chance(35)), cube = layered && chance(50);
    const int w = (thin ? pick(200, 800) : some_size(large)) + (f.block > 1 ? 3 : 0), h = cube ? w : thin ? pick(1, 4) : some_size(large), full = 32 - __builtin_clz(std::max(w, h));
    if (full < 2) return true;
    const int most = large ? 6 : 13, layers = cube ? 6 * pick(1, most / 6) : layered ? pick(2, most) : 1;
    Texture t[2] = {make(f, w, h, single ? 1 : chance(60) ? full : pick(2, full), writable, layers, cube), {}};
    const bool twin = chance(50);
    const int w2 = twin ? w : some_size(false) + 1, h2 = twin ? h : some_size(false) + 1;
    t[1] = make(f, w2, h2, single ? 1 : pick(2, std::max(2, 32 - __builtin_clz(std::max(w2, h2)))), f.kind != Block && chance(70),
                layered && !large && chance(50) ? pick(1, 4) : 1, false);
    if (!t[0].t || !t[1].t) { fail(t[0], 0, 0, 0, "creation", "nil"); return false; }
    NOTE("%s %dx%d %d levels %d layers%s%s, other %dx%d %d levels %d layers%s", f.name, w, h, t[0].mips, layers, cube ? " cube" : "",
         writable ? " target" : "", w2, h2, t[1].mips, t[1].layers, t[1].writable ? " target" : "");
    for (int n = 0; only_mipmaps && n < 3; ++n) if (writable && f.kind != Uint && !single && !generate(t[0])) return false;
    for (int n = 0; only_targets && n < 3; ++n) { // small first levels, drawn over levels that are all known
        if (!t[0].writable) break;
        id<MTLCommandBuffer> c = [queue commandBuffer];
        for (int l = 0; l < int(t[0].levels.size()); ++l) upload(c, t[0], l, {0, 0, t[0].levels[l].bw, t[0].levels[l].bh}, false);
        for (int i = 0; i < 4; ++i)
            paint(c, t[0], chance(50) ? pick(0, layers - 1) * t[0].mips : pick(0, int(t[0].levels.size()) - 1), f.kind != Uint && chance(30));
        if (!finish(c, t[0]) || !check_bytes(t[0])) return false;
    }
    for (int part = 0; part < 3 && !only_mipmaps && !only_targets; ++part) {
        id<MTLCommandBuffer> c = [queue commandBuffer];
        const int count = pick(3, 9);
        for (int i = 0; i < count; ++i) {
            change(c, t[chance(70) ? 0 : 1], t[pick(0, 1)]);
        }
        if (!finish(c, t[0]) || !check_later()) return false;
        if (!(single && t[0].layers == 1) && chance(15)) { const int l = pick(0, int(t[0].levels.size()) - 1); upload(nil, t[0], l, some_rect(t[0].levels[l].bw, t[0].levels[l].bh), true); }
        for (Texture &x : t) if (!(chance(50) ? check_bytes(x) && check_shader(x) : check_shader(x) && check_bytes(x))) return false;
        if (!check_cube(t[0])) return false;
        if (!single && t[0].writable && f.kind != Uint && chance(20) && !generate(t[0])) return false;
        if (f.foreign && chance(5) && !foreign(t[0])) return false;
    }
    return true;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        unsigned seed = 1; int rounds = 120; const char *only = nullptr; bool read_only = false;
        bool views = false, sync = false;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--seed")) seed = unsigned(atoi(argv[++i]));
            else if (!strcmp(argv[i], "--rounds")) rounds = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--only")) only = argv[++i];
            else if (!strcmp(argv[i], "--read-only")) read_only = true;
            else if (!strcmp(argv[i], "--single")) single = true;
            else if (!strcmp(argv[i], "--arrays")) arrays = true;
            else if (!strcmp(argv[i], "--flat")) flat = true;
            else if (!strcmp(argv[i], "--mipmaps")) only_mipmaps = true;
            else if (!strcmp(argv[i], "--targets")) only_targets = true;
            else if (!strcmp(argv[i], "--shared")) shared = true;
            else if (!strcmp(argv[i], "--heap-views")) views = true;
            else if (!strcmp(argv[i], "--heap-sync")) sync = true;
            else if (!strcmp(argv[i], "--heap")) heaps = true;
            else if (!strcmp(argv[i], "--aliased")) aliased = true;
            else if (!strcmp(argv[i], "--thin")) thin = true;
            else if (!strcmp(argv[i], "--garbage")) aliased = garbage = true;
            else if (!strcmp(argv[i], "--verbose")) verbose = true;
            else { printf("FAIL unknown option %s\n", argv[i]); return 2; }
        }
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        pipelines = [NSMutableDictionary new];
        NSError *error = nil;
        library = [device newLibraryWithSource:(views || sync ? [kSource stringByAppendingString:kHeapSource] : kSource) options:nil error:&error];
        if (!library) { printf("FAIL library: %s\n", error.localizedDescription.UTF8String); return 1; }
        if (views || sync) {
            rng.seed(seed);
            bool ok = true;
            for (int mips : {1, 4}) {
                if (views) {
                    ok &= heap_case(mips, true, false, false);
                    ok &= heap_case(mips, false, false, false);
                    ok &= heap_case(mips, false, true, false);
                }
                if (sync) ok &= heap_case(mips, false, true, true);
            }
            printf("%s mip_layouts heap: %d levels compared\n", ok && !failures ? "PASS" : "FAIL", checks);
            return !ok || failures;
        }
        const double start = CFAbsoluteTimeGetCurrent();
        int done = 0;
        for (; done < rounds && failures < 5 && CFAbsoluteTimeGetCurrent() - start < 9; ++done) @autoreleasepool {
            rng.seed(seed + unsigned(done));
            const Format *f = &kFormats[rng() % std::size(kFormats)];
            if (only) { f = nullptr; for (const Format &x : kFormats) if (!strcmp(x.name, only)) f = &x; if (!f) return 2; }
            if (!(aliased ? round_of_heap(only) : round_of(*f, read_only))) printf("  seed %u after:\n%s", seed + unsigned(done), history.c_str());
        }
        printf("%s mip_layouts: %d rounds, %d levels compared, %d wrong\n", failures ? "FAIL" : "PASS", done, checks, failures);
        return failures != 0;
    }
}
