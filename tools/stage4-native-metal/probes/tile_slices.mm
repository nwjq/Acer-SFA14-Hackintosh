// SPDX-License-Identifier: MIT
// texture.write(imageblock.slice(member)) copies one member of a whole imageblock to a texture. Tile kernels do it with
// attachments and with explicit data, compute kernels with explicit data of many types. The format of the texture has to
// match the member.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct Image { half4 a [[color(0)]]; uint b [[color(1)]]; float2 c [[color(2)]]; };
vertex float4 vs(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? -3 : 1, 0, 1); }
fragment Image draw(float4 p [[position]], uint s [[sample_id]]) {
    uint x = uint(p.x), y = uint(p.y);
    return {half4(x, y, s * 40, 255) / 255.h, x * 1000 + y, float2(x, -float(y))};
}
struct Size { ushort2 block, size; ushort sized; };
kernel void targets(imageblock<Image> b, ushort2 p [[thread_position_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]],
                    constant Size &s [[buffer(0)]], texture2d<half, access::write> a [[texture(0)]],
                    texture2d<uint, access::write> u [[texture(1)]], texture2d_array<float, access::write> c [[texture(2)]]) {
    // The thread does not need to be the first one.
    if (any(p != ushort2(3, 2))) return;
    uint2 at = g * uint2(s.block);
    if (s.sized) {
        a.write(b.slice<half4>(0, s.size), at + 1);
        u.write(b.slice<uint>(1, s.size), at + 1);
        c.write(b.slice<float2>(2, s.size), at + 1, 1);
    } else {
        a.write(b.slice<half4>(0), at);
        u.write(b.slice<uint>(1), at);
        c.write(b.slice<float2>(2), at, 1);
    }
}
struct Block {
    half4 h4; float f; rgba8unorm<half4> n8; short2 s2; half h; uchar2 b2; rg11b10f<half3> rg; srgba8unorm<half4> s8; uint4 u4;
};
#define TEXTURES texture2d<half, access::write> t0 [[texture(0)]], texture2d<float, access::write> t1 [[texture(1)]], \
    texture2d<half, access::write> t2 [[texture(2)]], texture2d<short, access::write> t3 [[texture(3)]], \
    texture2d<half, access::write> t4 [[texture(4)]], texture2d<ushort, access::write> t5 [[texture(5)]]
#define TEXTURES2 texture2d<half, access::write> t0 [[texture(0)]], texture2d<uint, access::write> t1 [[texture(1)]], \
    texture2d<half, access::write> t2 [[texture(2)]]
static Block fill(uint2 g) {
    half x = g.x, y = g.y;
    Block v;
    v.h4 = half4(x, y, -x, 0.5h);
    v.f = g.x * 256.f + g.y;
    v.n8 = half4(x, y, 255 - x, 255) / 255.h;
    v.s2 = short2(-short(g.x), short(g.y) - 300);
    v.h = x - y;
    v.b2 = uchar2(uchar(g.x), uchar(200 + g.y));
    v.rg = half3(x, y, 1);
    v.u4 = uint4(g, g.x * 70000, 7);
    v.s8 = half4(1, 0, 0.5h, 1);
    return v;
}
static void first(imageblock<Block, imageblock_layout_explicit> b, ushort2 p, uint2 at, TEXTURES) {
    // The pixel of the named member does not matter.
    const threadgroup_imageblock Block *d = b.data(p);
    t0.write(b.slice(d->h4), at);
    t1.write(b.slice(d->f), at);
    t2.write(b.slice(d->n8), at);
    t3.write(b.slice(d->s2), at);
    t4.write(b.slice(d->h), at);
    t5.write(b.slice(d->b2), at);
}
static void second(imageblock<Block, imageblock_layout_explicit> b, ushort2 p, uint2 at, TEXTURES2) {
    const threadgroup_imageblock Block *d = b.data(p);
    t0.write(b.slice(d->rg), at);
    t1.write(b.slice(d->u4), at);
    t2.write(b.slice(d->s8), at);
}
kernel void members(imageblock<Block, imageblock_layout_explicit> b, ushort2 p [[thread_position_in_threadgroup]],
                    uint2 g [[thread_position_in_grid]], TEXTURES) {
    *b.data(p) = fill(g);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(p == ushort2(5, 7))) first(b, p, g - uint2(p), t0, t1, t2, t3, t4, t5);
}
// An imageblock next to the other kinds of threadgroup memory.
struct Cell { uint v; uint w; };
kernel void mixed(imageblock<Cell, imageblock_layout_explicit> b, ushort2 p [[thread_position_in_threadgroup]],
                  uint2 g [[thread_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                  threadgroup uint *big [[threadgroup(1)]], threadgroup uint *small [[threadgroup(3)]],
                  texture2d<uint, access::write> out [[texture(0)]]) {
    threadgroup uint fixed[256];
    fixed[i] = i;
    big[i * 7] = i + 1000;
    small[i & 15] = 77;
    b.data(p)->v = g.x + 100 * g.y;
    b.data(p)->w = 5;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_threadgroup_imageblock);
    uint other = 255 - i;
    if (i & 1) other = i ^ 1;
    auto d = b.data(ushort2(other % 16, other / 16));
    out.write(uint4(d->v, d->w + fixed[other], big[other * 7], small[(i * 3) & 15]), g);
}
kernel void members2(imageblock<Block, imageblock_layout_explicit> b, ushort2 p [[thread_position_in_threadgroup]],
                     uint2 g [[thread_position_in_grid]], TEXTURES2) {
    *b.data(p) = fill(g);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(p == 0)) second(b, p, g, t0, t1, t2);
}
)";

static constexpr int W = 40, H = 24, T = 16;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;

static id<MTLTexture> output(MTLPixelFormat format, int layers = 0) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:W height:H mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModeShared;
    if (layers) d.textureType = MTLTextureType2DArray, d.arrayLength = layers;
    return [device newTextureWithDescriptor:d];
}
template <typename V, int N, typename F>
static bool compare(const char *name, id<MTLTexture> t, int layer, double tolerance, F want) {
    std::vector<V> v(W * H * N);
    [t getBytes:v.data() bytesPerRow:W * N * sizeof(V) bytesPerImage:0 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 slice:layer];
    int bad = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < N; ++c) {
                const double got = v[(y * W + x) * N + c], expected = want(x, y, c);
                if (fabs(got - expected) > tolerance && bad++ < 3)
                    printf("%s %d,%d component %d is %g, want %g\n", name, x, y, c, got, expected);
            }
    return !bad;
}

static bool targets(int samples, bool sized) {
    NSError *error = nil;
    const MTLPixelFormat formats[] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatR32Uint, MTLPixelFormatRG32Float};
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [library newFunctionWithName:@"vs"];
    r.fragmentFunction = [library newFunctionWithName:@"draw"];
    r.rasterSampleCount = samples;
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [library newFunctionWithName:@"targets"];
    t.rasterSampleCount = samples;
    t.threadgroupSizeMatchesTileSize = YES;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = p.tileHeight = T;
    for (int i = 0; i < 3; ++i) {
        r.colorAttachments[i].pixelFormat = t.colorAttachments[i].pixelFormat = formats[i];
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:formats[i] width:W height:H mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModeMemoryless;
        if (samples > 1) d.textureType = MTLTextureType2DMultisample, d.sampleCount = samples;
        p.colorAttachments[i].texture = [device newTextureWithDescriptor:d];
        p.colorAttachments[i].loadAction = MTLLoadActionClear;
        p.colorAttachments[i].storeAction = MTLStoreActionDontCare;
    }
    auto draw = [device newRenderPipelineStateWithDescriptor:r error:&error];
    auto tile = draw ? [device newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil error:&error] : nil;
    if (!tile) return printf("pipeline: %s\n", error.description.UTF8String), false;
    auto a = output(MTLPixelFormatRGBA8Unorm), u = output(MTLPixelFormatR32Uint), c = output(MTLPixelFormatRG32Float, 2);
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:draw];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    const uint16_t size[] = {T, T, 5, 6, sized, 0};
    [e setRenderPipelineState:tile];
    [e setTileBytes:size length:sizeof(size) atIndex:0];
    [e setTileTexture:a atIndex:0];
    [e setTileTexture:u atIndex:1];
    [e setTileTexture:c atIndex:2];
    [e dispatchThreadsPerTile:MTLSizeMake(T, T, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return printf("command: %s\n", cb.error.description.UTF8String), false;
    auto source = [=](int x, int y, int &sx, int &sy) {
        sx = x, sy = y;
        if (!sized) return true;
        const int lx = x % T - 1, ly = y % T - 1;
        sx = x - 1, sy = y - 1;
        return lx >= 0 && lx < 5 && ly >= 0 && ly < 6;
    };
    int sx, sy;
    bool ok = compare<uint8_t, 4>("color", a, 0, 1, [&](int x, int y, int i) {
        // M1 Pro averages the samples here only without a size.
        const int blue[] = {0, 20, 0, 60};
        return !source(x, y, sx, sy) ? 0 : i == 0 ? sx : i == 1 ? sy : i == 2 ? blue[samples - 1] : 255;
    });
    // With several samples, M1 Pro only copies the first attachment correctly.
    if (samples > 1) return ok;
    ok &= compare<uint32_t, 1>("integer", u, 0, 0, [&](int x, int y, int) { return source(x, y, sx, sy) ? sx * 1000 + sy : 0; });
    ok &= compare<float, 2>("float", c, 1, 0, [&](int x, int y, int i) { return !source(x, y, sx, sy) ? 0 : i ? -sy : sx; });
    return ok;
}

static bool members(bool tile) {
    bool ok = true;
    for (int part = 0; part < 2; ++part) {
        NSMutableArray<id<MTLTexture>> *out = [NSMutableArray array];
        const MTLPixelFormat formats[2][6] = {
            {MTLPixelFormatRGBA16Float, MTLPixelFormatR32Float, MTLPixelFormatRGBA8Unorm, MTLPixelFormatRG16Sint, MTLPixelFormatR16Float,
             MTLPixelFormatRG8Uint},
            {MTLPixelFormatRG11B10Float, MTLPixelFormatRGBA32Uint, MTLPixelFormatRGBA8Unorm_sRGB}};
        for (auto f : formats[part])
            if (f) [out addObject:output(f)];
        NSError *error = nil;
        auto fn = [library newFunctionWithName:part ? @"members2" : @"members"];
        auto cb = [queue commandBuffer];
        if (tile) {
            auto t = [MTLTileRenderPipelineDescriptor new];
            t.tileFunction = fn;
            t.rasterSampleCount = 1;
            t.threadgroupSizeMatchesTileSize = YES;
            t.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
            auto pipe = [device newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil error:&error];
            if (!pipe) return printf("pipeline: %s\n", error.description.UTF8String), false;
            auto p = [MTLRenderPassDescriptor renderPassDescriptor];
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:W height:H mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget;
            d.storageMode = MTLStorageModePrivate;
            p.colorAttachments[0].texture = [device newTextureWithDescriptor:d];
            p.tileWidth = p.tileHeight = T;
            p.imageblockSampleLength = pipe.imageblockSampleLength;
            auto e = [cb renderCommandEncoderWithDescriptor:p];
            [e setRenderPipelineState:pipe];
            for (NSUInteger i = 0; i < out.count; ++i) [e setTileTexture:out[i] atIndex:i];
            [e dispatchThreadsPerTile:MTLSizeMake(T, T, 1)];
            [e endEncoding];
        } else {
            auto pipe = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipe) return printf("pipeline: %s\n", error.description.UTF8String), false;
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:pipe];
            [e setImageblockWidth:T height:T];
            for (NSUInteger i = 0; i < out.count; ++i) [e setTexture:out[i] atIndex:i];
            [e dispatchThreadgroups:MTLSizeMake((W + T - 1) / T, (H + T - 1) / T, 1) threadsPerThreadgroup:MTLSizeMake(T, T, 1)];
            [e endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) return printf("command: %s\n", cb.error.description.UTF8String), false;
        if (part) {
            auto small = [](int v, int mantissa) { // of a small integer, with 5 exponent bits
                const int e = v ? 31 - __builtin_clz(v) : 0;
                return v ? uint32_t(e + 15) << mantissa | uint32_t((v << mantissa >> e) & ((1 << mantissa) - 1)) : 0u;
            };
            ok &= compare<uint32_t, 1>("rg11b10f", out[0], 0, 0, [&](int x, int y, int) { return small(x, 6) | small(y, 6) << 11 | small(1, 5) << 22; });
            ok &= compare<uint32_t, 4>("uint4", out[1], 0, 0, [](int x, int y, int i) { return i == 0 ? x : i == 1 ? y : i == 2 ? x * 70000 : 7; });
            ok &= compare<uint8_t, 4>("srgba8unorm", out[2], 0, 1, [](int, int, int i) { return i == 0 || i == 3 ? 255 : i == 1 ? 0 : 188; });
            continue;
        }
        ok &= compare<__fp16, 4>("half4", out[0], 0, 0, [](int x, int y, int i) { return i == 0 ? x : i == 1 ? y : i == 2 ? -x : 0.5; });
        ok &= compare<float, 1>("float", out[1], 0, 0, [](int x, int y, int) { return x * 256 + y; });
        ok &= compare<uint8_t, 4>("rgba8unorm", out[2], 0, 0, [](int x, int y, int i) { return i == 0 ? x : i == 1 ? y : i == 2 ? 255 - x : 255; });
        ok &= compare<int16_t, 2>("short2", out[3], 0, 0, [](int x, int y, int i) { return i ? y - 300 : -x; });
        ok &= compare<__fp16, 1>("half", out[4], 0, 0, [](int x, int y, int) { return x - y; });
        ok &= compare<uint8_t, 2>("uchar2", out[5], 0, 0, [](int x, int y, int i) { return i ? 200 + y : x; });
    }
    return ok;
}

static bool mixed() {
    NSError *error = nil;
    auto pipe = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"mixed"] error:&error];
    if (!pipe) return printf("pipeline: %s\n", error.description.UTF8String), false;
    auto out = output(MTLPixelFormatRGBA32Uint);
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setImageblockWidth:T height:T];
    [e setThreadgroupMemoryLength:7168 atIndex:1];
    [e setThreadgroupMemoryLength:64 atIndex:3];
    [e setTexture:out atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake((W + T - 1) / T, (H + T - 1) / T, 1) threadsPerThreadgroup:MTLSizeMake(T, T, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return printf("command: %s\n", cb.error.description.UTF8String), false;
    return compare<uint32_t, 4>("mixed", out, 0, 0, [](int x, int y, int c) {
        const int i = y % T * T + x % T, o = i & 1 ? i ^ 1 : 255 - i;
        const int ox = x / T * T + o % T, oy = y / T * T + o / T;
        return c == 0 ? ox + 100 * oy : c == 1 ? 5 + o : c == 2 ? o + 1000 : 77;
    });
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) return printf("library: %s\n", error.description.UTF8String), 1;
        int cases = 0, failures = 0;
        auto check = [&](const char *name, int a, int b, bool ok) {
            ++cases;
            if (!ok) ++failures, printf("FAIL %s %d %d\n", name, a, b);
        };
        for (int samples : {1, 2, 4})
            for (int sized = 0; sized < (samples > 1 ? 1 : 2); ++sized) check("targets", samples, sized, targets(samples, sized));
        for (int tile = 0; tile < 2; ++tile) check("members", tile, 0, members(tile));
        check("mixed", 0, 0, mixed());
        printf("%s: %d cases, %d failures\n", device.name.UTF8String, cases, failures);
        return failures != 0;
    }
}
