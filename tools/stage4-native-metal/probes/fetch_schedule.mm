// SPDX-License-Identifier: MIT
// ./fetch_schedule [rounds] [seed]     WS=1 takes the code paths that the bundle uses only for WindowServer
//
// Random passes like the glass of CoreAnimation: draws fill, copy and blend into a memoryless color(1), and others read color(0) and
// color(1) and write color(0), each in its own scissor and with its own constants. The driver may cut such draws to what is read
// later, and change their order. Every pixel is compared with the same steps on the CPU. Pixels that depend on color(1)
// before anything was written there are left out.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct Mesh { float2 xy [[attribute(0)]]; };
vertex float4 mesh(Mesh v [[stage_in]]) { return float4(v.xy, 0, 1); }
vertex float4 screen(uint v [[vertex_id]]) {
    return float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1);
}
vertex float4 corner(uint v [[vertex_id]], constant float4 &r [[buffer(0)]]) {
    const uint2 c[6] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
    return float4((c[v].x ? r.z : r.x) * 2 - 1, 1 - (c[v].y ? r.w : r.y) * 2, 0, 1);
}
static uint4 bytes(float4 c) { return uint4(round(c * 255)); }
struct Two { float4 a [[color(0)]]; float4 b [[color(1)]]; };
struct Second { float4 b [[color(1)]]; };
fragment float4 base0(constant uint &k [[buffer(0)]]) { return float4(k) / 255; }
fragment float4 step0(constant uint &k [[buffer(0)]], float4 a [[color(0)]]) { return float4((bytes(a) * 3 + k) % 251) / 255; }
fragment Second fill1(constant uint &k [[buffer(0)]]) { return {float4(k) / 255}; }
fragment Second stripes1(float4 p [[position]]) { return {float4(uint(p.x) & 1u)}; }
fragment Second swap1(Second d) { return {quad_shuffle_xor(d.b, 1)}; }
fragment Second grad1(Second d) { return {dfdx(d.b)}; }
fragment Second lod1(Second d, texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, mip_filter::nearest);
    return {t.sample(s, float2(d.b.x, 0.5f))};
}
struct Mask { device uint *pixels [[id(0)]]; };
fragment Second mask1(float4 p [[position]], constant Mask &m [[buffer(1)]]) {
    uint i = uint(p.y) * 64 + uint(p.x);
    m.pixels[i] = i + 1;
    return {float4(33.0f / 255)};
}
fragment Second copy1(constant uint &k [[buffer(0)]], float4 a [[color(0)]]) { return {float4((bytes(a) + k) % 251) / 255}; }
fragment Second mix1(constant uint &k [[buffer(0)]], Two d) { return {float4((bytes(d.b) * 5 + bytes(d.a) + k) % 251) / 255}; }
fragment float4 join0(constant uint &k [[buffer(0)]], Two d) { return float4((bytes(d.a) * 3 + bytes(d.b) + k) % 251) / 255; }
fragment float4 show1(constant uint &k [[buffer(0)]], Second d) { return float4((bytes(d.b) + k) % 251) / 255; })";

enum Step { kBase0, kStep0, kFill1, kCopy1, kMix1, kJoin0, kShow1, kAdd1, kMesh0, kStripes1, kSwap1, kGrad1, kLod1, kMask1, kSteps };
static constexpr int kUnknown = 999; // of color(1) before the first write, and what follows from it

int main(int argc, char **argv) {
    @autoreleasepool {
        if (getenv("WS")) setprogname("WindowServer");
        const int rounds = argc > 1 ? atoi(argv[1]) : 150;
        std::mt19937 rng(argc > 2 ? atoi(argv[2]) : 1);
        auto pick = [&](int n) { return int(rng() % unsigned(n)); };
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) return printf("library: %s\n", error.localizedDescription.UTF8String), 2;
        id<MTLRenderPipelineState> pipelines[3][kSteps];
        const MTLPixelFormat formats[] = {MTLPixelFormatBGRA8Unorm, MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA16Float};
        NSString *const names[] = {@"base0", @"step0", @"fill1", @"copy1", @"mix1", @"join0", @"show1", @"fill1", @"base0",
                                   @"stripes1", @"swap1", @"grad1", @"lod1", @"mask1"};
        auto mipDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:YES];
        mipDesc.storageMode = MTLStorageModeShared;
        mipDesc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> mips = [device newTextureWithDescriptor:mipDesc];
        if (!mips) return printf("missing mip texture\n"), 2;
        for (int i = 0; i < 3; ++i) {
            uint8_t data[64];
            memset(data, 17 + 40 * i, sizeof(data));
            [mips replaceRegion:MTLRegionMake2D(0, 0, 4 >> i, 4 >> i) mipmapLevel:i withBytes:data bytesPerRow:16 >> i];
        }
        for (int f = 0; f < 3; ++f)
            for (int i = 0; i < kSteps; ++i) {
                auto d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = [library newFunctionWithName:i == kMesh0 ? @"mesh" : i >= kStripes1 ? @"screen" : @"corner"];
                if (i == kMesh0) {
                    auto vd = [MTLVertexDescriptor vertexDescriptor];
                    vd.attributes[0].format = MTLVertexFormatFloat2;
                    vd.attributes[0].bufferIndex = 1;
                    vd.layouts[1].stride = 8;
                    d.vertexDescriptor = vd;
                }
                d.fragmentFunction = [library newFunctionWithName:names[i]];
                d.colorAttachments[0].pixelFormat = formats[f];
                d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
                const bool second = i == kFill1 || i == kCopy1 || i == kMix1 || i == kAdd1 || i >= kStripes1;
                d.colorAttachments[second ? 0 : 1].writeMask = 0;
                if (i == kAdd1) {
                    d.colorAttachments[1].blendingEnabled = YES;
                    d.colorAttachments[1].destinationRGBBlendFactor = d.colorAttachments[1].destinationAlphaBlendFactor = MTLBlendFactorOne;
                }
                pipelines[f][i] = [device newRenderPipelineStateWithDescriptor:d error:&error];
                if (!pipelines[f][i]) return printf("%s: %s\n", names[i].UTF8String, error.localizedDescription.UTF8String), 2;
            }
        const int sizes[][2] = {{64, 48}, {302, 302}, {166, 647}, {640, 704}, {1100, 900}};
        long failures = 0, unknown = 0, total = 0;
        constexpr int fixed = 5;
        for (int round = -fixed; round < rounds; ++round) {
            @autoreleasepool {
                if (!round) rng.seed(argc > 2 ? atoi(argv[2]) : 1); // preserve the random sequence
                const int *size = sizes[round < 0 ? 0 : pick(5)], w = size[0], h = size[1], f = pick(3), bpp = f == 2 ? 8 : 4;
                const bool surface = f == 0 && pick(2); // a linear target
                const bool clear = pick(2);
                std::vector<int> a(w * h, 7), b(w * h, kUnknown);
                auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:formats[f] width:w height:h mipmapped:NO];
                td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModePrivate;
                id<MTLTexture> color = nil;
                if (surface) {
                    IOSurfaceRef io = IOSurfaceCreate((__bridge CFDictionaryRef) @{
                        (id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @(h), (id)kIOSurfaceBytesPerElement : @4,
                        (id)kIOSurfacePixelFormat : @((unsigned)'BGRA')});
                    td.storageMode = MTLStorageModeShared;
                    color = [device newTextureWithDescriptor:td iosurface:io plane:0];
                    CFRelease(io);
                } else {
                    color = [device newTextureWithDescriptor:td];
                }
                td.pixelFormat = MTLPixelFormatRGBA16Float;
                td.usage = MTLTextureUsageRenderTarget;
                td.storageMode = MTLStorageModeMemoryless;
                id<MTLTexture> spare = [device newTextureWithDescriptor:td];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture = color;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(7 / 255., 7 / 255., 7 / 255., 7 / 255.);
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (!clear) {
                    [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
                    pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
                }
                pass.colorAttachments[1].texture = spare;
                pass.colorAttachments[1].loadAction = MTLLoadActionDontCare;
                pass.colorAttachments[1].storeAction = MTLStoreActionDontCare;
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
                id<MTLBuffer> mask = nil, args = nil;
                if (round == -5) {
                    auto table = [[library newFunctionWithName:@"mask1"] newArgumentEncoderWithBufferIndex:1];
                    mask = [device newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
                    args = [device newBufferWithLength:table.encodedLength options:MTLResourceStorageModeShared];
                    if (!table || !mask || !args) return printf("missing mask argument buffer\n"), 2;
                    memset(mask.contents, 0, mask.length);
                    [table setArgumentBuffer:args offset:0];
                    [table setBuffer:mask offset:0 atIndex:0];
                    [e useResource:mask usage:MTLResourceUsageWrite stages:MTLRenderStageFragment];
                }
                std::string log;
                auto draw = [&](int step, MTLScissorRect s, MTLScissorRect quad) {
                    const uint32_t k = step == kAdd1 ? pick(4) : pick(251);
                    const float r[4] = {float(quad.x) / w, float(quad.y) / h, float(quad.x + quad.width) / w, float(quad.y + quad.height) / h};
                    [e setRenderPipelineState:pipelines[f][step]];
                    [e setScissorRect:s];
                    if (step == kMesh0) {
                        const float xy[] = {-1, 1, 1, 1, -1, -1, 1, 1, 1, -1, -1, -1};
                        [e setVertexBytes:xy length:sizeof(xy) atIndex:1];
                    } else {
                        [e setVertexBytes:r length:16 atIndex:0];
                    }
                    [e setFragmentBytes:&k length:4 atIndex:0];
                    if (step == kLod1) [e setFragmentTexture:mips atIndex:0];
                    if (step == kMask1) [e setFragmentBuffer:args offset:0 atIndex:1];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:step >= kStripes1 ? 3 : 6];
                    log += [NSString stringWithFormat:@"  %@ k %u scissor %lu %lu %lux%lu quad %lu %lu %lux%lu\n", step == kAdd1 ? @"add1" : names[step], k, s.x, s.y,
                                                      s.width, s.height, quad.x, quad.y, quad.width, quad.height].UTF8String;
                    for (int y = std::max(s.y, quad.y); y < int(std::min(s.y + s.height, quad.y + quad.height)); ++y)
                        for (int x = std::max(s.x, quad.x); x < int(std::min(s.x + s.width, quad.x + quad.width)); ++x) {
                            int &p = a[y * w + x], &q = b[y * w + x];
                            const bool lost = (step == kStep0 && p == kUnknown) || (step == kCopy1 && p == kUnknown) || (step == kShow1 && q == kUnknown) ||
                                              ((step == kMix1 || step == kJoin0) && (p == kUnknown || q == kUnknown));
                            switch (step) {
                                case kMesh0: case kBase0: p = k; break;
                                case kStep0: p = lost ? kUnknown : (p * 3 + k) % 251; break;
                                case kFill1: q = k; break;
                                case kStripes1: q = (x & 1) * 255; break;
                                case kSwap1: q = 255 - q; break;
                                case kGrad1: q = 255; break;
                                case kLod1: q = 97; break; // adjacent coordinates differ by four texels
                                case kMask1: q = 33; break;
                                case kCopy1: q = lost ? kUnknown : (p + k) % 251; break;
                                case kMix1: q = lost ? kUnknown : (q * 5 + p + k) % 251; break;
                                case kJoin0: p = lost ? kUnknown : (p * 3 + q + k) % 251; break;
                                case kShow1: p = lost ? kUnknown : (q + k) % 251; break;
                                case kAdd1: if (q != kUnknown) q += k; break;
                            }
                        }
                };
                const MTLScissorRect whole = {0, 0, NSUInteger(w), NSUInteger(h)};
                auto any = [&]() -> MTLScissorRect {
                    const int x = pick(w), y = pick(h);
                    return {NSUInteger(x), NSUInteger(y), NSUInteger(1 + pick(w - x)), NSUInteger(1 + pick(h - y))};
                };
                if (round == -1) {
                    draw(kMesh0, whole, whole);
                    draw(kStep0, whole, whole);
                    draw(kStep0, whole, whole);
                } else if (round == -5) {
                    // Only half the colour is needed, but every pixel writes through the argument buffer.
                    draw(kMask1, whole, whole);
                    draw(kShow1, {0, 0, 32, NSUInteger(h)}, whole);
                    draw(kStep0, whole, whole);
                } else if (round < -1) {
                    // A single triangle keeps every quad active. Column 30 needs column 31.
                    draw(kStripes1, whole, whole);
                    draw(kSwap1 + (-round - 2), whole, whole);
                    draw(kShow1, {0, 0, 31, NSUInteger(h)}, whole);
                } else if (pick(2)) {
                    // Labels as CoreAnimation draws them: whole scissors for color(1), the label for color(0), some of them neighbours
                    draw(kBase0, whole, whole);
                    const int count = 2 + pick(12), pitch = std::max(1, h / (count + 1)), height = std::max(1, pitch - pick(std::min(pitch, 9)));
                    const bool upwards = pick(2), tight = pick(2);
                    for (int i = 0; i < count; ++i) {
                        const int n = upwards ? count - 1 - i : i;
                        MTLScissorRect label = {NSUInteger(pick(8)), NSUInteger(n * pitch), 0, NSUInteger(height)};
                        label.width = 1 + pick(w - int(label.x));
                        draw(kFill1, whole, tight ? label : whole);
                        if (pick(3)) draw(kCopy1, whole, tight ? label : whole);
                        if (pick(2)) draw(kAdd1, whole, tight ? label : whole);
                        draw(kJoin0, label, label);
                        if (!pick(6)) draw(kStep0, any(), whole);
                    }
                } else {
                    for (int i = 3 + pick(30); i-- > 0;) draw(pick(kMesh0), pick(4) ? any() : whole, pick(3) ? whole : any());
                }
                [e endEncoding];
                const NSUInteger pitch = (w * bpp + 255) & ~255;
                id<MTLBuffer> out = [device newBufferWithLength:pitch * h options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromTexture:color sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                             toBuffer:out destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:pitch * h];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                auto value = [&](int x, int y, int c) {
                    const auto *p = static_cast<const uint8_t *>(out.contents) + y * pitch + x * bpp;
                    return bpp == 8 ? int(reinterpret_cast<const __fp16 *>(p)[c] * 255 + .5f) : int(p[c]);
                };
                long wrong = 0;
                int fx = 0, fy = 0;
                if (mask) {
                    auto pixels = static_cast<const uint32_t *>(mask.contents);
                    for (int i = 0; i < w * h; ++i)
                        if (pixels[i] != uint32_t(i + 1)) {
                            printf("mask at %d %d: %u instead of %d\n", i % w, i / w, pixels[i], i + 1);
                            ++failures;
                            break;
                        }
                }
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        ++total;
                        if (a[y * w + x] == kUnknown) { ++unknown; continue; }
                        for (int c = 0; c < 4; ++c)
                            if (value(x, y, c) != a[y * w + x]) { if (!wrong++) fx = x, fy = y; break; }
                    }
                if (wrong || cb.error) {
                    if (!failures++) printf("round %d, %dx%d format %d%s, %s: %ld pixels wrong, first %d %d: %d instead of %d %s\n%s", round, w, h, f, surface ? " surface" : "", clear ? "clear" : "load", wrong, fx, fy,
                                            value(fx, fy, 0), a[fy * w + fx], cb.error.localizedDescription.UTF8String ?: "", log.c_str());
                }
            }
        }
        printf("%s: %d passes, %ld failures, %.0f%% of the pixels compared\n", device.name.UTF8String, rounds + fixed, failures, 100. * (total - unknown) / total);
        return failures != 0;
    }
}
