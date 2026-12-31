// SPDX-License-Identifier: MIT
// Enumerate all 65536 possible bit patterns. Check the decoded RGBA channels
// and the raw texels independently. Matching inverse permutations cannot pass.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void lookup(texture2d<float,access::read> t [[texture(0)]], device float4 *pixels [[buffer(0)]],
                   uint2 p [[thread_position_in_grid]]) {
    pixels[p.y*256+p.x] = t.read(p);
}
kernel void store(texture2d<float,access::write> t [[texture(0)]], device const float4 *src [[buffer(0)]],
                  uint2 p [[thread_position_in_grid]]) {
    t.write(src[p.y*256+p.x], p);
}
kernel void storeHalf(texture2d<half,access::write> t [[texture(0)]], device const float4 *src [[buffer(0)]],
                      uint2 p [[thread_position_in_grid]]) {
    t.write(half4(src[p.y*256+p.x]), p);
}
kernel void storeLayer(texture2d_array<float,access::write> t [[texture(0)]], device const float4 *src [[buffer(0)]],
                       constant uint2 &where [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    t.write(src[p.y*256+p.x], p, where.x, where.y);
}
kernel void storeFace(texturecube<float,access::write> t [[texture(0)]], device const float4 *src [[buffer(0)]],
                      constant uint2 &where [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    t.write(src[p.y*256+p.x], p, where.x, where.y);
}
vertex float4 vs(uint i [[vertex_id]]) { return float4(i==1?3:-1,i==2?3:-1,0,1); }
fragment float4 fs(float4 p [[position]],const device float4 *src [[buffer(0)]]) {
    return src[uint(p.y)*256+uint(p.x)];
}
)";
struct Format {
    MTLPixelFormat id;
    unsigned shifts[4], bits[4];
};
// Metal packed format names run from the least significant channel to the most.
// 44 is the private BGRA4Unorm format in the macOS 27 Metal format table.
static const Format formats[] = {{MTLPixelFormatB5G6R5Unorm, {11, 5, 0, 0}, {5, 6, 5, 0}},
                                 {MTLPixelFormatA1BGR5Unorm, {11, 6, 1, 0}, {5, 5, 5, 1}},
                                 {MTLPixelFormatABGR4Unorm, {12, 8, 4, 0}, {4, 4, 4, 4}},
                                 {MTLPixelFormatBGR5A1Unorm, {10, 5, 0, 15}, {5, 5, 5, 1}},
                                 {MTLPixelFormat(44), {8, 4, 0, 12}, {4, 4, 4, 4}}};
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static id<MTLComputePipelineState> pipeline;
static constexpr unsigned count = 65536;
using Pixel = std::array<float, 4>;
static Pixel decode(const Format &f, uint16_t word) {
    Pixel c;
    for (unsigned i = 0; i < 4; i++) {
        unsigned m = (1u << f.bits[i]) - 1;
        c[i] = m ? float((word >> f.shifts[i]) & m) / m : 1;
    }
    return c;
}
static id<MTLTexture> create(MTLPixelFormat f, bool priv, unsigned samples = 1, bool stored = false,
                             bool heap = false) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:256 height:256 mipmapped:NO];
    d.storageMode = priv ? MTLStorageModePrivate : MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    if (stored)
        d.usage |= MTLTextureUsageShaderWrite;
    if (samples > 1) {
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = samples;
    }
    if (heap) { // tiled on the X1-85
        auto h = [MTLHeapDescriptor new];
        auto need = [device heapTextureSizeAndAlignWithDescriptor:d];
        h.size = need.size + need.align;
        h.storageMode = d.storageMode;
        h.hazardTrackingMode = MTLHazardTrackingModeTracked;
        return [[device newHeapWithDescriptor:h] newTextureWithDescriptor:d];
    }
    return [device newTextureWithDescriptor:d];
}
enum Path { Upload, Clear, Render, Store, StoreHalf };
static bool run(const Format &f, Path path, bool priv, unsigned samples, bool heap = false) {
    auto t = create(f.id, priv, 1, path >= Store, heap);
    auto rt = samples == 1 ? t : create(f.id, true, samples);
    if (!t || !rt)
        return false;
    auto src = [device newBufferWithLength:count * sizeof(Pixel) options:0];
    auto dst = [device newBufferWithLength:count * sizeof(Pixel) options:0];
    auto raw = [device newBufferWithLength:count * 2 options:0];
    auto back = [device newBufferWithLength:count * 2 options:0];
    if (!src || !dst || !raw || !back)
        return false;
    auto words = static_cast<uint16_t *>(raw.contents);
    auto colors = static_cast<Pixel *>(src.contents);
    for (unsigned i = 0; i < count; i++) {
        words[i] = path == Clear ? 0xb82d : i;
        colors[i] = decode(f, words[i]);
    }
    auto cb = [queue commandBuffer];
    auto zero = MTLOriginMake(0, 0, 0);
    auto size = MTLSizeMake(256, 256, 1);
    if (path == Upload) {
        if (priv) {
            auto b = [cb blitCommandEncoder];
            [b copyFromBuffer:raw
                       sourceOffset:0
                  sourceBytesPerRow:512
                sourceBytesPerImage:count * 2
                         sourceSize:size
                          toTexture:t
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:zero];
            [b endEncoding];
        } else
            [t replaceRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0 withBytes:words bytesPerRow:512];
    } else if (path >= Store) {
        NSError *error = nil;
        auto kernel = [library newFunctionWithName:path == Store ? @"store" : @"storeHalf"];
        auto p = [device newComputePipelineStateWithFunction:kernel error:&error];
        auto encoder = [cb computeCommandEncoder];
        [encoder setComputePipelineState:p];
        [encoder setTexture:t atIndex:0];
        [encoder setBuffer:src offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [encoder endEncoding];
    } else {
        auto d = [MTLRenderPassDescriptor renderPassDescriptor];
        auto a = d.colorAttachments[0];
        a.texture = rt;
        a.loadAction = MTLLoadActionClear;
        a.clearColor = MTLClearColorMake(colors[0][0], colors[0][1], colors[0][2], colors[0][3]);
        a.storeAction = MTLStoreActionStore;
        if (samples > 1) {
            a.resolveTexture = t;
            a.storeAction = MTLStoreActionMultisampleResolve;
        }
        id<MTLRenderPipelineState> p = nil;
        if (path == Render) {
            auto desc = [MTLRenderPipelineDescriptor new];
            desc.rasterSampleCount = samples;
            desc.vertexFunction = [library newFunctionWithName:@"vs"];
            desc.fragmentFunction = [library newFunctionWithName:@"fs"];
            desc.colorAttachments[0].pixelFormat = f.id;
            NSError *error = nil;
            p = [device newRenderPipelineStateWithDescriptor:desc error:&error];
            if (!p) {
                fprintf(stderr, "pipeline: %s\n", error.localizedDescription.UTF8String);
                return false;
            }
        }
        auto encoder = [cb renderCommandEncoderWithDescriptor:d];
        if (p) {
            [encoder setRenderPipelineState:p];
            [encoder setFragmentBuffer:src offset:0 atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [encoder endEncoding];
    }
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipeline];
    [e setTexture:t atIndex:0];
    [e setBuffer:dst offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    auto b = [cb blitCommandEncoder];
    [b copyFromTexture:t
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:zero
                      sourceSize:size
                        toBuffer:back
               destinationOffset:0
          destinationBytesPerRow:512
        destinationBytesPerImage:count * 2];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU: %s\n", cb.error.localizedDescription.UTF8String);
        return false;
    }
    auto bytes = static_cast<const uint16_t *>(back.contents);
    auto floats = static_cast<const Pixel *>(dst.contents);
    unsigned bad = 0, channels = 0;
    float peak = 0;
    for (unsigned i = 0; i < count; i++) {
        if (bytes[i] != words[i]) {
            if (!bad)
                printf("raw %04x != %04x ", bytes[i], words[i]);
            ++bad;
        }
        for (unsigned c = 0; c < 4; c++) {
            float diff = std::abs(floats[i][c] - colors[i][c]);
            peak = std::max(peak, diff);
            if (!(diff <= 1.f / 255)) {
                if (!channels)
                    printf("word %04x channel %u got %.5f want %.5f ", words[i], c, floats[i][c], colors[i][c]);
                ++channels;
            }
        }
    }
    if (bad || channels)
        printf("raw=%u bad=%u peak=%g ", bad, channels, peak);
    return !bad && !channels;
}
// Stores of values between two steps, to a level, a layer or a face. The expected bits come from the exact product,
// rounded to the nearest with ties to even, as on an M1 Pro.
static bool stores(const Format &f, bool cube) {
    constexpr unsigned side = 256;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.id width:side * 2 height:side * 2 mipmapped:YES];
    d.textureType = cube ? MTLTextureTypeCube : MTLTextureType2DArray;
    d.arrayLength = cube ? 1 : 3;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto t = [device newTextureWithDescriptor:d];
    auto src = [device newBufferWithLength:count * sizeof(Pixel) options:0];
    auto colors = static_cast<Pixel *>(src.contents);
    std::vector<uint16_t> want(count);
    const float odd[] = {-1, 2, NAN, INFINITY, -INFINITY, 0, 1};
    for (unsigned i = 0; i < count; i++)
        for (unsigned c = 0; c < 4; c++) {
            const unsigned m = f.bits[c] ? (1u << f.bits[c]) - 1 : 1;
            float x = ((i + c * 7) % m + 0.5f) / m;
            uint32_t bits;
            memcpy(&bits, &x, 4);
            bits += (i / 97) % 5 - 2; // a tie and its neighbours
            memcpy(&x, &bits, 4);
            if (i % 11 == 0)
                x = odd[(i / 11) % 7];
            else if (i % 3 == 0)
                x = ((i * 2654435761u + c) % 1000003) / 1000003.f;
            colors[i][c] = x;
            const double v = x > 0 ? std::min<double>(x, 1) : 0;
            if (f.bits[c])
                want[i] |= unsigned(std::nearbyint(v * m)) << f.shifts[c];
        }
    NSError *error = nil;
    auto p = [device newComputePipelineStateWithFunction:[library newFunctionWithName:cube ? @"storeFace" : @"storeLayer"]
                                                   error:&error];
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setTexture:t atIndex:0];
    [e setBuffer:src offset:0 atIndex:0];
    const uint32_t where[2] = {cube ? 4u : 2u, 1u};
    [e setBytes:where length:8 atIndex:1];
    [e dispatchThreads:MTLSizeMake(side, side, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    auto back = [device newBufferWithLength:count * 2 options:0];
    auto b = [cb blitCommandEncoder];
    [b copyFromTexture:t
                     sourceSlice:where[0]
                     sourceLevel:1
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(side, side, 1)
                        toBuffer:back
               destinationOffset:0
          destinationBytesPerRow:side * 2
        destinationBytesPerImage:count * 2];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    unsigned bad = 0;
    for (unsigned i = 0; i < count; i++)
        if (static_cast<uint16_t *>(back.contents)[i] != want[i] && !bad++)
            printf("at %u got %04x want %04x ", i, static_cast<uint16_t *>(back.contents)[i], want[i]);
    if (bad)
        printf("bad=%u ", bad);
    return cb.status == MTLCommandBufferStatusCompleted && !bad;
}
// One kernel on textures of different formats in one encoder, so its packing has to follow each binding.
static bool rebinding() {
    const MTLPixelFormat ids[] = {MTLPixelFormatB5G6R5Unorm, MTLPixelFormatBGRA8Unorm, MTLPixelFormat(43),
                                  MTLPixelFormatB5G6R5Unorm, MTLPixelFormatB5G6R5Unorm, MTLPixelFormatRGBA8Unorm,
                                  MTLPixelFormat(42)};
    const uint32_t texel[] = {0x8410, 0xffff0000, 0x801f, 0x001f, 0x001f, 0xff0000ff, 0xf00f};
    const Pixel color[] = {{0.5f, 0.5f, 0.5f, 1}, {1, 0, 0, 1}, {0, 0, 1, 1}, {0, 0, 1, 1}, {0, 0, 1, 1}, {1, 0, 0, 1}, {1, 0, 0, 1}};
    auto src = [device newBufferWithLength:count * sizeof(Pixel) * 7 options:0];
    auto one = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"store"] error:nil];
    auto other = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"store"] error:nil];
    std::vector<id<MTLTexture>> textures;
    for (unsigned n = 0; n < 7; n++) {
        for (unsigned i = 0; i < count; i++)
            static_cast<Pixel *>(src.contents)[n * count + i] = color[n];
        textures.push_back(create(ids[n], false, 1, true));
    }
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    for (unsigned n = 0; n < 7; n++) {
        [e setComputePipelineState:n == 4 ? other : one];
        [e setTexture:textures[n] atIndex:0];
        [e setBuffer:src offset:n * count * sizeof(Pixel) atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    bool ok = cb.status == MTLCommandBufferStatusCompleted;
    for (unsigned n = 0; n < 7; n++) {
        const unsigned bytes = ids[n] == MTLPixelFormatBGRA8Unorm || ids[n] == MTLPixelFormatRGBA8Unorm ? 4 : 2;
        uint32_t got = 0;
        [textures[n] getBytes:&got bytesPerRow:256 * bytes fromRegion:MTLRegionMake2D(7, 9, 1, 1) mipmapLevel:0];
        if (got != texel[n]) {
            printf("dispatch %u got %x want %x ", n, got, texel[n]);
            ok = false;
        }
    }
    return ok;
}
int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        library = [device newLibraryWithSource:source options:nil error:&error];
        if (library)
            pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"lookup"]
                                                             error:&error];
        if (!pipeline || !queue) {
            fprintf(stderr, "setup %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        unsigned cases = 0, failed = 0;
        for (auto &f : formats)
            for (bool priv : {false, true})
                for (auto path : {Upload, Clear, Render})
                    for (auto samples : {1u, 2u, 4u})
                        @autoreleasepool {
                            if (path == Upload && samples > 1)
                                continue;
                            bool ok = run(f, path, priv, samples);
                            cases++;
                            failed += !ok;
                            printf("%s fmt=%lu %s %s %ux\n", ok ? "PASS" : "FAIL", (unsigned long)f.id,
                                   priv ? "private" : "shared",
                                   path == Upload  ? "upload"
                                   : path == Clear ? "clear"
                                                   : "render",
                                   samples);
                            fflush(stdout);
                        }
        for (auto &f : formats) {
            for (int where = 0; where < 3; where++)
                for (auto path : {Store, StoreHalf})
                    @autoreleasepool {
                        // Half floats hold every step of these formats closely enough, but not the ties of stores().
                        bool ok = run(f, path, where > 0, 1, where == 2);
                        cases++;
                        failed += !ok;
                        printf("%s fmt=%lu %s %s\n", ok ? "PASS" : "FAIL", (unsigned long)f.id,
                               where == 2 ? "heap" : where ? "private" : "shared",
                               path == Store ? "store" : "store half");
                    }
            for (bool cube : {false, true})
                @autoreleasepool {
                    bool ok = stores(f, cube);
                    cases++;
                    failed += !ok;
                    printf("%s fmt=%lu stores to a %s\n", ok ? "PASS" : "FAIL", (unsigned long)f.id,
                           cube ? "cube face" : "layer");
                }
        }
        {
            bool ok = rebinding();
            cases++;
            failed += !ok;
            printf("%s one kernel, several formats\n", ok ? "PASS" : "FAIL");
        }
        printf("%u cases %u failed\n", cases, failed);
        return failed ? 1 : 0;
    }
}
