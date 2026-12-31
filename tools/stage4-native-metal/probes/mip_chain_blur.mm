// SPDX-License-Identifier: MIT
// Each mip level is drawn from the one above through a binding of the whole texture, then the next pass reads it
// (the in-pass barrier item of UniXNU/NativeMetal PR 164). Level L must hold the base value plus L in every
// texel, in every frame. Also reads the last level with a compute shader and, in "resample", through the fragment
// stage of a second target.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <vector>

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 vs(uint i [[vertex_id]]) { return float4(float2((i << 1) & 2, i & 2) * 2.0 - 1.0, 0, 1); }
fragment float4 base(constant float &v [[buffer(0)]]) { return float4(v / 255.0); }
fragment float4 down(float4 p [[position]], texture2d<float> t [[texture(0)]], constant uint &level [[buffer(0)]]) {
    const uint2 at = min(uint2(p.xy) * 2, uint2(t.get_width(level) - 1, t.get_height(level) - 1));
    return t.read(at, level) + 1.0 / 255.0;
}
kernel void gather(texture2d<float> t [[texture(0)]], device uint *out [[buffer(0)]], constant uint &level [[buffer(1)]],
                   uint2 p [[thread_position_in_grid]]) {
    out[p.y * t.get_width(level) + p.x] = uint(t.read(p, level).x * 255.0 + 0.5);
}
)" options:nil error:&error];
        auto render = [&](NSString *fragment, MTLPixelFormat format) {
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:@"vs"];
            pd.fragmentFunction = [lib newFunctionWithName:fragment];
            pd.colorAttachments[0].pixelFormat = format;
            return [dev newRenderPipelineStateWithDescriptor:pd error:&error];
        };
        id<MTLComputePipelineState> gather =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gather"] error:&error];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const struct { MTLPixelFormat format; const char *name; } formats[] = {
            {MTLPixelFormatR8Unorm, "r8"}, {MTLPixelFormatRGBA8Unorm, "rgba8"}, {MTLPixelFormatRGBA16Float, "rgba16f"}};
        int failures = 0, checks = 0;
        for (auto &f : formats)
            for (NSUInteger size : {64, 256, 1024}) {
                @autoreleasepool {
                    id<MTLRenderPipelineState> base = render(@"base", f.format), down = render(@"down", f.format);
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.format
                                                                                                  width:size
                                                                                                 height:size
                                                                                              mipmapped:YES];
                    td.storageMode = MTLStorageModePrivate;
                    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
                    const NSUInteger levels = 5;
                    id<MTLBuffer> out[levels];
                    for (NSUInteger l = 1; l < levels; l++)
                        out[l] = [dev newBufferWithLength:(size >> l) * (size >> l) * 4
                                                  options:MTLResourceStorageModeShared];
                    size_t wrong = 0, total = 0;
                    int badFrames = 0;
                    std::vector<double> gpu;
                    for (int frame = 0; frame < 40; frame++) {
                        const float value = 10 + (frame * 37) % 200;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        for (NSUInteger l = 0; l < levels; l++) {
                            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                            rp.colorAttachments[0].texture = tex;
                            rp.colorAttachments[0].level = l;
                            rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                            if (l) {
                                const uint32_t above = uint32_t(l - 1);
                                [e setRenderPipelineState:down];
                                [e setFragmentTexture:tex atIndex:0];
                                [e setFragmentBytes:&above length:4 atIndex:0];
                            } else {
                                [e setRenderPipelineState:base];
                                [e setFragmentBytes:&value length:4 atIndex:0];
                            }
                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                            [e endEncoding];
                        }
                        id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
                        [c setComputePipelineState:gather];
                        [c setTexture:tex atIndex:0];
                        for (NSUInteger l = 1; l < levels; l++) {
                            const uint32_t level = uint32_t(l);
                            [c setBuffer:out[l] offset:0 atIndex:0];
                            [c setBytes:&level length:4 atIndex:1];
                            [c dispatchThreads:MTLSizeMake(size >> l, size >> l, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        }
                        [c endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        gpu.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                        size_t bad = 0;
                        for (NSUInteger l = 1; l < levels; l++) {
                            const uint32_t *got = (const uint32_t *)out[l].contents;
                            for (size_t i = 0; i < (size >> l) * (size >> l); i++, total++)
                                bad += got[i] != uint32_t(value) + l;
                        }
                        wrong += bad;
                        badFrames += bad != 0;
                    }
                    std::sort(gpu.begin(), gpu.end());
                    printf("%s %-7s %4lu: %zu of %zu texels wrong, %d of 40 frames, median GPU %.3f ms\n", wrong ? "FAIL" : "PASS", f.name,
                           (unsigned long)size, wrong, total, badFrames, gpu[gpu.size() / 2]);
                    checks++;
                    failures += wrong != 0;
                }
            }
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
