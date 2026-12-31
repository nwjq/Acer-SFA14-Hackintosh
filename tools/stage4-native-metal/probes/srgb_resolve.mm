// SPDX-License-Identifier: MIT
// 4x multisample resolve of sRGB targets (UniXNU/NativeMetal PR 164). Apple GPUs average the linear values, so an
// edge pixel with k of 4 samples covered reads sRGB(k/4). Unorm targets are the control and read k/4.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include <vector>

static int encode(double linear, bool srgb) {
    const double v = !srgb ? linear : linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1 / 2.4) - 0.055;
    return int(std::lround(v * 255));
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
// Covers the pixels left of x = 8.5 of each 16 pixels, and a slanted edge in the lower half.
vertex float4 vs(uint i [[vertex_id]], constant float2 &size [[buffer(0)]]) {
    const float2 p[9] = {{0, 0}, {8.5, 0}, {0, 16}, {8.5, 0}, {8.5, 16}, {0, 16},
                         {16.3, 1.2}, {62.7, 4.1}, {16.3, 60.4}};
    return float4(p[i] / size * 2.0 - 1.0, 0, 1);
}
fragment float4 fs() { return float4(1); }
)" options:nil error:&error];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const struct { MTLPixelFormat format; bool srgb; const char *name; } formats[] = {
            {MTLPixelFormatRGBA8Unorm, false, "rgba8"},
            {MTLPixelFormatRGBA8Unorm_sRGB, true, "rgba8_srgb"},
            {MTLPixelFormatBGRA8Unorm_sRGB, true, "bgra8_srgb"}};
        const struct { MTLStoreAction action; bool memoryless, iosurface; const char *name; } modes[] = {
            {MTLStoreActionMultisampleResolve, false, false, "resolve"},
            {MTLStoreActionMultisampleResolve, true, false, "memoryless"},
            {MTLStoreActionStoreAndMultisampleResolve, false, false, "store+resolve"},
            {MTLStoreActionMultisampleResolve, false, true, "shared-resolve"}};
        int failures = 0, checks = 0;
        for (auto &f : formats)
            for (auto &mode : modes)
                for (int size : {64, 512}) {
                    @autoreleasepool {
                        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.format
                                                                                                      width:size
                                                                                                     height:size
                                                                                                  mipmapped:NO];
                        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                        td.storageMode = mode.iosurface ? MTLStorageModeShared : MTLStorageModePrivate;
                        id<MTLTexture> resolved = [dev newTextureWithDescriptor:td];
                        td.textureType = MTLTextureType2DMultisample;
                        td.sampleCount = 4;
                        td.usage = MTLTextureUsageRenderTarget;
                        td.storageMode = mode.memoryless ? MTLStorageModeMemoryless : MTLStorageModePrivate;
                        id<MTLTexture> ms = [dev newTextureWithDescriptor:td];
                        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
                        pd.vertexFunction = [lib newFunctionWithName:@"vs"];
                        pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
                        pd.colorAttachments[0].pixelFormat = f.format;
                        pd.rasterSampleCount = 4;
                        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = ms;
                        rp.colorAttachments[0].resolveTexture = resolved;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                        rp.colorAttachments[0].storeAction = mode.action;
                        id<MTLBuffer> out = [dev newBufferWithLength:size * size * 4
                                                             options:MTLResourceStorageModeShared];
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                        const float extent[2] = {float(size), float(size)};
                        [e setRenderPipelineState:pso];
                        [e setVertexBytes:extent length:8 atIndex:0];
                        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:9];
                        [e endEncoding];
                        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                        [blit copyFromTexture:resolved sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(size, size, 1) toBuffer:out destinationOffset:0
                       destinationBytesPerRow:size * 4 destinationBytesPerImage:size * size * 4];
                        [blit endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        const uint8_t *p = (const uint8_t *)out.contents;
                        // Row 0 is the top: y = 16 - 0.5 up from the bottom is row size - 8.
                        const int half = p[((size - 8) * size + 8) * 4 + 1];
                        int off = 0, partial = 0, worst = 0;
                        for (int i = 0; i < size * size; i++) {
                            const int v = p[i * 4 + 1];
                            int best = 255;
                            for (int k = 0; k <= 4; k++)
                                best = std::min(best, std::abs(v - encode(k / 4.0, f.srgb)));
                            off += best > 1;
                            worst = std::max(worst, best);
                            partial += v > 1 && v < 254;
                        }
                        const bool ok = cb.status == MTLCommandBufferStatusCompleted &&
                                        std::abs(half - encode(0.5, f.srgb)) <= 1 && !off && partial > 20;
                        printf("%s %-10s %-14s %3d: half-covered %3d want %3d, %d of %d edge pixels wrong (by %d)\n",
                               ok ? "PASS" : "FAIL", f.name, mode.name, size, half, encode(0.5, f.srgb), off, partial,
                               worst);
                        checks++;
                        failures += !ok;
                    }
                }
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
