// SPDX-License-Identifier: MIT
// ./framebuffer_fetch_overlap [rounds]     WS=1 takes the code paths that the bundle uses only for WindowServer
//
// Primitives of a single draw that overlap must see each other's color in order, without any barrier between them.
// Random rectangles replace the color that they read by (3 * color + id) % 251, which depends on the order, and every
// pixel is compared with the same steps on the CPU. A second kind of draw reads color(0) and writes only color(1), as
// the vibrancy of CoreAnimation does, then a third one reads both.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct Out { float4 p [[position]]; uint id [[flat]]; };
vertex Out box(uint v [[vertex_id]], uint i [[instance_id]], constant float4 *r [[buffer(0)]], constant uint &perDraw [[buffer(1)]],
               constant float2 &size [[buffer(2)]]) {
    const uint2 corner[6] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
    const uint id = i * perDraw + v / 6;
    const uint2 c = corner[v % 6];
    const float2 at = float2(c.x ? r[id].z : r[id].x, c.y ? r[id].w : r[id].y) / size;
    return {float4(at.x * 2 - 1, 1 - at.y * 2, 0, 1), id};
}
static uint4 bytes(float4 c) { return uint4(round(c * 255)); }
struct Two { float4 a [[color(0)]]; float4 b [[color(1)]]; };
struct Second { float4 b [[color(1)]]; };
fragment float4 step0(Out in [[stage_in]], float4 d [[color(0)]]) { return float4((bytes(d) * 3 + in.id) % 251) / 255; }
fragment Second copy1(Out in [[stage_in]], float4 d [[color(0)]]) { return {float4((bytes(d) + 7) % 251) / 255}; }
fragment Second fill1(Out in [[stage_in]]) { return {float4(in.id) / 255}; }
fragment float4 join0(Out in [[stage_in]], Two d) { return float4((bytes(d.a) * 3 + bytes(d.b) + in.id) % 251) / 255; })";

struct Mode { const char *name; MTLPixelFormat color; int width, height, samples; bool surface; };

int main(int argc, char **argv) {
    @autoreleasepool {
        if (getenv("WS")) setprogname("WindowServer");
        const int rounds = argc > 1 ? atoi(argv[1]) : 6;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) return printf("library: %s\n", error.localizedDescription.UTF8String), 2;
        const Mode modes[] = {{"rgba8 small", MTLPixelFormatRGBA8Unorm, 61, 47, 1, false},
                              {"rgba8", MTLPixelFormatRGBA8Unorm, 700, 500, 1, false},
                              {"bgra8 surface", MTLPixelFormatBGRA8Unorm, 700, 500, 1, true},
                              {"rgba16f", MTLPixelFormatRGBA16Float, 700, 500, 1, false},
                              {"rgba8 full screen", MTLPixelFormatRGBA8Unorm, 2944, 1840, 1, false},
                              {"rgba8 4 samples", MTLPixelFormatRGBA8Unorm, 700, 500, 4, false}};
        int cases = 0, failures = 0;
        for (const Mode &m : modes) {
            const int w = m.width, h = m.height;
            auto pipeline = [&](NSString *name, bool first, bool second) {
                auto d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = [library newFunctionWithName:@"box"];
                d.fragmentFunction = [library newFunctionWithName:name];
                d.rasterSampleCount = m.samples;
                d.supportIndirectCommandBuffers = m.samples == 1;
                d.colorAttachments[0].pixelFormat = m.color;
                d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
                if (!first) d.colorAttachments[0].writeMask = 0;
                if (!second) d.colorAttachments[1].writeMask = 0;
                NSError *e = nil;
                id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:d error:&e];
                if (!p) printf("%s: %s\n", name.UTF8String, e.localizedDescription.UTF8String), exit(2);
                return p;
            };
            id<MTLRenderPipelineState> step0 = pipeline(@"step0", true, false), copy1 = pipeline(@"copy1", false, true),
                                       join0 = pipeline(@"join0", true, false), fill1 = pipeline(@"fill1", false, true);
            auto texture = [&](MTLPixelFormat f, int samples, MTLTextureUsage usage) {
                auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
                d.usage = usage;
                d.storageMode = MTLStorageModePrivate;
                if (samples > 1) d.textureType = MTLTextureType2DMultisample, d.sampleCount = samples;
                return d;
            };
            for (int round = 0; round < rounds; ++round)
                for (int kind = 0; kind < (m.samples > 1 ? 2 : 3); ++kind) {
                    @autoreleasepool {
                        const bool instanced = kind == 1;
                        // With few reads among many draws, the driver may choose another way to render a large pass.
                        const bool first = w < 2000 || kind != 1;
                        srand(round * 3 + kind + 1);
                        const uint32_t count = 40, perDraw = instanced ? 1 : count;
                        std::vector<float> rects(count * 4);
                        std::vector<uint8_t> want(w * h, 5);
                        for (uint32_t i = 0; i < count; ++i) {
                            const int x0 = rand() % w, y0 = rand() % h, x1 = std::min(w, x0 + 1 + rand() % (w / 2 + 1)),
                                      y1 = std::min(h, y0 + 1 + rand() % (h / 2 + 1));
                            rects[i * 4] = x0, rects[i * 4 + 1] = y0, rects[i * 4 + 2] = x1, rects[i * 4 + 3] = y1;
                            for (int y = y0; first && y < y1; ++y)
                                for (int x = x0; x < x1; ++x) want[y * w + x] = (want[y * w + x] * 3 + i) % 251;
                        }
                        // copy1 and join0 with the last eight rectangles, one draw each: they may overlap in join0 too.
                        std::vector<uint8_t> second(w * h, 0);
                        for (uint32_t i = 0; i < 8; ++i)
                            for (int y = rects[i * 4 + 1]; y < rects[i * 4 + 3]; ++y)
                                for (int x = rects[i * 4]; x < rects[i * 4 + 2]; ++x) second[y * w + x] = (want[y * w + x] + 7) % 251;
                        for (uint32_t i = 0; i < 8; ++i)
                            for (int y = rects[i * 4 + 1]; y < rects[i * 4 + 3]; ++y)
                                for (int x = rects[i * 4]; x < rects[i * 4 + 2]; ++x)
                                    want[y * w + x] = (want[y * w + x] * 3 + second[y * w + x] + i) % 251;

                        const MTLTextureUsage usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                        id<MTLTexture> resolved = nil, color = nil;
                        if (m.surface) {
                            IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef) @{
                                (id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @(h), (id)kIOSurfaceBytesPerElement : @4,
                                (id)kIOSurfacePixelFormat : @((unsigned)'BGRA')});
                            auto d = texture(m.color, 1, usage);
                            d.storageMode = MTLStorageModeShared;
                            color = [device newTextureWithDescriptor:d iosurface:s plane:0];
                            CFRelease(s);
                        } else {
                            color = [device newTextureWithDescriptor:texture(m.color, m.samples, usage)];
                        }
                        if (m.samples > 1) resolved = [device newTextureWithDescriptor:texture(m.color, 1, usage)];
                        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                        pass.colorAttachments[0].texture = color;
                        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                        pass.colorAttachments[0].clearColor = MTLClearColorMake(5 / 255., 5 / 255., 5 / 255., 5 / 255.);
                        pass.colorAttachments[0].storeAction = resolved ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
                        pass.colorAttachments[0].resolveTexture = resolved;
                        pass.colorAttachments[1].texture =
                            [device newTextureWithDescriptor:texture(MTLPixelFormatRGBA16Float, m.samples, usage)];
                        pass.colorAttachments[1].loadAction = MTLLoadActionDontCare;
                        pass.colorAttachments[1].storeAction = MTLStoreActionDontCare;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
                        const float size[2] = {float(w), float(h)};
                        const uint32_t eight = instanced ? 1 : 8;
                        [e setVertexBytes:rects.data() length:rects.size() * 4 atIndex:0];
                        [e setVertexBytes:size length:8 atIndex:2];
                        [e setVertexBytes:&perDraw length:4 atIndex:1];
                        [e setRenderPipelineState:step0];
                        if (first && kind == 2) {
                            // Eight commands of five rectangles each. Every command reads what the ones before drew.
                            auto d = [MTLIndirectCommandBufferDescriptor new];
                            d.commandTypes = MTLIndirectCommandTypeDraw;
                            d.inheritPipelineState = NO;
                            d.inheritBuffers = NO;
                            d.maxVertexBufferBindCount = 3;
                            d.maxFragmentBufferBindCount = 0;
                            id<MTLIndirectCommandBuffer> icb = [device newIndirectCommandBufferWithDescriptor:d maxCommandCount:8 options:0];
                            id<MTLBuffer> box = [device newBufferWithBytes:rects.data() length:rects.size() * 4 options:0],
                                          one = [device newBufferWithBytes:&perDraw length:4 options:0],
                                          extent = [device newBufferWithBytes:size length:8 options:0];
                            for (int k = 0; k < 8; ++k) {
                                id<MTLIndirectRenderCommand> c = [icb indirectRenderCommandAtIndex:k];
                                [c setRenderPipelineState:step0];
                                [c setVertexBuffer:box offset:0 atIndex:0];
                                [c setVertexBuffer:one offset:0 atIndex:1];
                                [c setVertexBuffer:extent offset:0 atIndex:2];
                                [c drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:k * 30 vertexCount:30 instanceCount:1 baseInstance:0];
                            }
                            for (id<MTLBuffer> u in @[ box, one, extent ]) [e useResource:u usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                            [e executeCommandsInBuffer:icb withRange:NSMakeRange(0, 8)];
                            [e setVertexBuffer:box offset:0 atIndex:0];
                            [e setVertexBuffer:extent offset:0 atIndex:2];
                        } else if (first) {
                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:perDraw * 6 instanceCount:count / perDraw];
                        }
                        [e setVertexBytes:&eight length:4 atIndex:1];
                        for (id<MTLRenderPipelineState> p in @[ fill1, fill1, fill1, fill1, copy1, join0 ]) {
                            [e setRenderPipelineState:p];
                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:eight * 6 instanceCount:8 / eight];
                        }
                        [e endEncoding];
                        const NSUInteger bpp = m.color == MTLPixelFormatRGBA16Float ? 8 : 4, pitch = (w * bpp + 255) & ~255ull;
                        id<MTLBuffer> out = [device newBufferWithLength:pitch * h options:MTLResourceStorageModeShared];
                        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
                        [b copyFromTexture:resolved ?: color sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                                sourceSize:MTLSizeMake(w, h, 1) toBuffer:out destinationOffset:0 destinationBytesPerRow:pitch
                            destinationBytesPerImage:pitch * h];
                        [b endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        long wrong = 0;
                        for (int y = 0; y < h; ++y) {
                            const auto *row = static_cast<const uint8_t *>(out.contents) + y * pitch;
                            for (int x = 0; x < w; ++x)
                                for (int c = 0; c < 4; ++c) {
                                    const int got = bpp == 8 ? int(reinterpret_cast<const __fp16 *>(row)[x * 4 + c] * 255 + .5f)
                                                             : row[x * 4 + c];
                                    wrong += got != want[y * w + x];
                                }
                        }
                        ++cases;
                        if (wrong || cb.error) {
                            ++failures;
                            printf("%s, %s, round %d: %ld channels wrong %s\n", m.name, kind == 2 ? "indirect commands" : instanced ? "instances" : "one instance", round,
                                   wrong, cb.error.localizedDescription.UTF8String ?: "");
                        }
                    }
                }
        }
        printf("%s: %d cases, %d failures\n", device.name.UTF8String, cases, failures);
        return failures != 0;
    }
}
