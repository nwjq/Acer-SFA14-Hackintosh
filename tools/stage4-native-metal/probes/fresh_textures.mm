// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation fresh_textures.mm -o fresh_textures
// A private texture that is written in one rectangle only, right after it was made: the rectangle must hold what was
// written, and everything else must still read as zero, also when the memory belonged to a texture with other contents.
// The rectangle cuts through blocks of the compressed layout. Depth is also tested against by a later pass.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 cover(uint i [[vertex_id]], constant float &z [[buffer(0)]]) { return float4(float2((i << 1) & 2, i & 2) * 2 - 1, z, 1); }
fragment float4 paint() { return 1; }
fragment uint4 paint_uint() { return 1; }
kernel void store(texture2d<float, access::write> t [[texture(0)]], constant uint2 &o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { t.write(float4(1), p + o); }
kernel void store_uint(texture2d<uint, access::write> t [[texture(0)]], constant uint2 &o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { t.write(uint4(1), p + o); }
struct Check { uint2 origin, size; float inside; uint samples; };
static bool within(uint2 p, constant Check &c) { return all(p >= c.origin) && all(p < c.origin + c.size); }
kernel void depth(depth2d<float> t [[texture(0)]], constant Check &c [[buffer(0)]], device atomic_uint &bad [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    if (fabs(t.read(p) - (within(p, c) ? c.inside : 0)) > 1e-4) atomic_fetch_add_explicit(&bad, 1, memory_order_relaxed);
}
kernel void depth_ms(depth2d_ms<float> t [[texture(0)]], constant Check &c [[buffer(0)]], device atomic_uint &bad [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    for (uint s = 0; s < c.samples; ++s)
        if (fabs(t.read(p, s) - (within(p, c) ? c.inside : 0)) > 1e-4) atomic_fetch_add_explicit(&bad, 1, memory_order_relaxed);
}
// The pass over the depth drew where nothing had been written.
kernel void drawn(texture2d<float> t [[texture(0)]], constant Check &c [[buffer(0)]], device atomic_uint &bad [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    if (t.read(p).r != (within(p, c) ? 0 : 1)) atomic_fetch_add_explicit(&bad, 1, memory_order_relaxed);
}
)";
struct Check { uint32_t origin[2], size[2]; float inside; uint32_t samples; };
struct Format { const char *name; MTLPixelFormat mtl; int bytes; bool uint_ = false; };
static const Format kColors[] = {
    {"rgba8", MTLPixelFormatRGBA8Unorm, 4}, {"bgra8", MTLPixelFormatBGRA8Unorm, 4}, {"rg8", MTLPixelFormatRG8Unorm, 2},
    {"r16f", MTLPixelFormatR16Float, 2}, {"rg16f", MTLPixelFormatRG16Float, 4}, {"rgba16f", MTLPixelFormatRGBA16Float, 8},
    {"r32f", MTLPixelFormatR32Float, 4}, {"rg32f", MTLPixelFormatRG32Float, 8}, {"rgba32f", MTLPixelFormatRGBA32Float, 16},
    {"rgb10a2", MTLPixelFormatRGB10A2Unorm, 4}, {"rg11b10", MTLPixelFormatRG11B10Float, 4}, {"r32u", MTLPixelFormatR32Uint, 4, true},
    {"rgba16u", MTLPixelFormatRGBA16Uint, 8, true}, {"rgba16", MTLPixelFormatRGBA16Unorm, 8},
};
static std::mt19937 rng(7);
static int pick(int a, int b) { return a + int(rng() % unsigned(b - a + 1)); }
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSMutableDictionary *pipelines;
static int failures, cases;

static id<MTLComputePipelineState> compute(NSString *name) {
    if (!pipelines[name]) pipelines[name] = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:nil];
    return pipelines[name];
}
static id<MTLRenderPipelineState> painter(MTLPixelFormat color, MTLPixelFormat depth, bool uint_, int samples) {
    NSString *key = [NSString stringWithFormat:@"%lu %lu %d", (unsigned long)color, (unsigned long)depth, samples];
    if (!pipelines[key]) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [library newFunctionWithName:@"cover"];
        d.fragmentFunction = color ? [library newFunctionWithName:uint_ ? @"paint_uint" : @"paint"] : nil;
        d.colorAttachments[0].pixelFormat = color;
        d.depthAttachmentPixelFormat = depth;
        d.rasterSampleCount = samples;
        pipelines[key] = [device newRenderPipelineStateWithDescriptor:d error:nil];
    }
    return pipelines[key];
}
static id<MTLTexture> texture(MTLPixelFormat f, int w, int h, int samples, bool stores) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    if (samples > 1) d.textureType = MTLTextureType2DMultisample, d.sampleCount = samples;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | (stores ? MTLTextureUsageShaderWrite : 0);
    return [device newTextureWithDescriptor:d];
}
static bool finish(id<MTLCommandBuffer> c, const char *name) {
    [c commit]; [c waitUntilCompleted];
    if (!c.error) return true;
    printf("FAIL %s: %s\n", name, c.error.localizedDescription.UTF8String); ++failures;
    return false;
}

static void color(const Format &f, int how, bool recycled) {
    const int w = pick(200, 420), h = pick(150, 300), rw = pick(1, 60), rh = pick(1, 40), x = pick(1, w - rw - 1), y = pick(1, h - rh - 1);
    static const char *const kHow[] = {"blit", "pass", "shader"};
    char name[128]; snprintf(name, sizeof name, "%s %dx%d %s %d,%d %dx%d%s", f.name, w, h, kHow[how], x, y, rw, rh, recycled ? " recycled" : "");
    ++cases;
    id<MTLBuffer> noise = [device newBufferWithLength:size_t(w) * h * f.bytes options:MTLResourceStorageModeShared];
    if (recycled) for (int i = 0; i < 3; ++i) @autoreleasepool { // several, as one of them may be kept elsewhere
        for (size_t n = 0; n < noise.length; ++n) ((uint8_t *)noise.contents)[n] = uint8_t(n / 64 * 37 + n % f.bytes);
        id<MTLTexture> t = texture(f.mtl, w, h, 1, true);
        id<MTLCommandBuffer> c = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
        [e copyFromBuffer:noise sourceOffset:0 sourceBytesPerRow:w * f.bytes sourceBytesPerImage:noise.length sourceSize:MTLSizeMake(w, h, 1)
                toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [e endEncoding];
        if (!finish(c, name)) return;
    }
    id<MTLTexture> t = texture(f.mtl, w, h, 1, true);
    id<MTLCommandBuffer> c = [queue commandBuffer];
    if (how == 0) {
        const size_t row = (size_t(rw) * f.bytes + 63) & ~size_t(63);
        id<MTLBuffer> b = [device newBufferWithLength:row * rh options:MTLResourceStorageModeShared];
        for (size_t n = 0; n < b.length; ++n) ((uint8_t *)b.contents)[n] = uint8_t(0x35 + n % f.bytes % 2);
        id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
        [e copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:b.length sourceSize:MTLSizeMake(rw, rh, 1)
                toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(x, y, 0)];
        [e endEncoding];
    } else if (how == 1) {
        MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
        d.colorAttachments[0].texture = t;
        d.colorAttachments[0].loadAction = MTLLoadActionLoad;
        d.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:d];
        const float z = 0;
        [e setRenderPipelineState:painter(f.mtl, MTLPixelFormatInvalid, f.uint_, 1)];
        [e setVertexBytes:&z length:4 atIndex:0];
        [e setScissorRect:MTLScissorRect{NSUInteger(x), NSUInteger(y), NSUInteger(rw), NSUInteger(rh)}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    } else {
        const uint32_t o[2] = {uint32_t(x), uint32_t(y)};
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setComputePipelineState:compute(f.uint_ ? @"store_uint" : @"store")];
        [e setTexture:t atIndex:0];
        [e setBytes:o length:8 atIndex:0];
        [e dispatchThreads:MTLSizeMake(rw, rh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
    }
    const size_t pitch = (size_t(w) * f.bytes + 63) & ~size_t(63);
    id<MTLBuffer> out = [device newBufferWithLength:pitch * h options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
              toBuffer:out destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:pitch * h];
    [e endEncoding];
    if (!finish(c, name)) return;
    const auto p = (const uint8_t *)out.contents; const uint8_t zero[16] = {}, *first = p + y * pitch + size_t(x) * f.bytes;
    int inside = !memcmp(first, zero, f.bytes), outside = 0, at[2] = {};
    for (int j = 0; j < h; ++j) for (int i = 0; i < w; ++i) {
        const uint8_t *texel = p + j * pitch + size_t(i) * f.bytes;
        if (i >= x && i < x + rw && j >= y && j < y + rh) inside += memcmp(texel, first, f.bytes) != 0;
        else if (memcmp(texel, zero, f.bytes) && !outside++) at[0] = i, at[1] = j;
    }
    if (inside || outside) printf("FAIL %s: %d wrong inside, %d not zero outside, first at %d,%d\n", name, inside, outside, at[0], at[1]), ++failures;
}

static void depth(MTLPixelFormat format, const char *kind, int samples) {
    const int w = pick(200, 420), h = pick(150, 300), rw = pick(1, 60), rh = pick(1, 40), x = pick(1, w - rw - 1), y = pick(1, h - rh - 1);
    char name[128]; snprintf(name, sizeof name, "%s x%d %dx%d %d,%d %dx%d", kind, samples, w, h, x, y, rw, rh);
    ++cases;
    id<MTLTexture> t = texture(format, w, h, samples, false), ms = texture(MTLPixelFormatRGBA8Unorm, w, h, samples, false),
                   shown = samples > 1 ? texture(MTLPixelFormatRGBA8Unorm, w, h, 1, false) : ms;
    id<MTLBuffer> bad = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];
    memset(bad.contents, 0, 8);
    MTLDepthStencilDescriptor *s = [MTLDepthStencilDescriptor new];
    s.depthWriteEnabled = YES;
    s.depthCompareFunction = MTLCompareFunctionAlways;
    id<MTLDepthStencilState> write = [device newDepthStencilStateWithDescriptor:s];
    s.depthWriteEnabled = NO;
    s.depthCompareFunction = MTLCompareFunctionGreater;
    id<MTLDepthStencilState> test = [device newDepthStencilStateWithDescriptor:s];
    id<MTLCommandBuffer> c = [queue commandBuffer];
    const Check k{{uint32_t(x), uint32_t(y)}, {uint32_t(rw), uint32_t(rh)}, 0.5f, uint32_t(samples)};
    auto check = [&](NSString *function, id<MTLTexture> what, int slot) {
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setComputePipelineState:compute(function)];
        [e setTexture:what atIndex:0];
        [e setBytes:&k length:sizeof k atIndex:0];
        [e setBuffer:bad offset:slot * 4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
    };
    for (int step = 0; step < 2; ++step) {
        MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
        if (step) {
            d.colorAttachments[0].texture = ms;
            d.colorAttachments[0].loadAction = MTLLoadActionClear;
            d.colorAttachments[0].storeAction = samples > 1 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
            if (samples > 1) d.colorAttachments[0].resolveTexture = shown;
        }
        d.depthAttachment.texture = t;
        d.depthAttachment.loadAction = MTLLoadActionLoad;
        d.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:d];
        const float z = step ? 0.25f : 0.5f;
        [e setRenderPipelineState:painter(step ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatInvalid, format, false, samples)];
        [e setDepthStencilState:step ? test : write];
        [e setVertexBytes:&z length:4 atIndex:0];
        if (!step) [e setScissorRect:MTLScissorRect{NSUInteger(x), NSUInteger(y), NSUInteger(rw), NSUInteger(rh)}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        if (step) check(@"drawn", shown, 1);
        else check(samples > 1 ? @"depth_ms" : @"depth", t, 0);
    }
    if (!finish(c, name)) return;
    const auto n = (const uint32_t *)bad.contents;
    if (n[0] || n[1]) printf("FAIL %s: %u texels read wrong, %u tested wrong\n", name, n[0], n[1]), ++failures;
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        pipelines = [NSMutableDictionary new];
        NSError *error = nil;
        library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) return printf("FAIL %s\n", error.localizedDescription.UTF8String), 1;
        for (const Format &f : kColors) for (int how = 0; how < 3; ++how) for (int n = 0; n < 6; ++n) @autoreleasepool { color(f, how, n >= 3); }
        for (int samples : {1, 2, 4}) for (int n = 0; n < 6; ++n) @autoreleasepool {
            depth(MTLPixelFormatDepth32Float, "depth32", samples);
            depth(MTLPixelFormatDepth16Unorm, "depth16", samples);
            depth(MTLPixelFormatDepth32Float_Stencil8, "depth32s8", samples);
        }
        printf("fresh_textures: %d cases %d failed\n", cases, failures);
        return failures != 0;
    }
}
