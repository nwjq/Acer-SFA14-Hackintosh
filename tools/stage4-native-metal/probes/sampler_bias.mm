// SPDX-License-Identifier: MIT
// MTLSamplerDescriptor.lodBias (UniXNU/NativeMetal PR 158). Level L of a 64x64 texture is filled with L*32, the
// draw has four texels per pixel (LOD 2), and the expected value is computed here. Apple GPUs before Apple10
// ignore the property, so the Mac run only shows that.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 position [[position]]; float2 uv; };
vertex V vs(uint i [[vertex_id]]) {
    const float2 p = float2((i << 1) & 2, i & 2);
    return {float4(p * 2.0 - 1.0, 0, 1), p};
}
fragment float4 implicitLod(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    return t.sample(s, in.uv);
}
fragment float4 shaderBias(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    return t.sample(s, in.uv, bias(1.0));
}
fragment float4 gradientLod(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    return t.sample(s, in.uv, gradient2d(dfdx(in.uv), dfdy(in.uv)));
}
)" options:nil error:&error];
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:64 height:64 mipmapped:YES];
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        for (NSUInteger level = 0; level < tex.mipmapLevelCount; level++) {
            const NSUInteger size = 64 >> level;
            uint32_t texels[64 * 64];
            std::fill_n(texels, size * size, uint32_t(level * 32) | 0xff000000u);
            [tex replaceRegion:MTLRegionMake2D(0, 0, size, size) mipmapLevel:level withBytes:texels bytesPerRow:size * 4];
        }
        MTLTextureDescriptor *rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:16 height:16 mipmapped:NO];
        rd.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> target = [dev newTextureWithDescriptor:rd];
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        struct Case { float bias, lo, hi; bool linear; };
        const Case cases[] = {{0, 0, 1000, false},     {-1.25f, 0, 1000, false}, {1.75f, 0, 1000, false},
                              {-5, 0, 1000, false},    {10, 0, 1000, false},     {0.5f, 0, 1000, true},
                              {-1.25f, 0, 1000, true}, {1.5f, 0, 3, true},       {-1.5f, 1, 1000, true}};
        const char *shaders[] = {"implicitLod", "shaderBias", "gradientLod"};
        int failures = 0, checks = 0;
        for (const char *name : shaders) {
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:@"vs"];
            pd.fragmentFunction = [lib newFunctionWithName:@(name)];
            pd.colorAttachments[0].pixelFormat = rd.pixelFormat;
            id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
            if (!pso) {
                printf("FAIL pipeline %s %s\n", name, error.localizedDescription.UTF8String);
                return 1;
            }
            for (const Case &c : cases) {
                MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
                sd.mipFilter = c.linear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
                sd.lodMinClamp = c.lo;
                sd.lodMaxClamp = c.hi;
                sd.lodBias = c.bias;
                id<MTLSamplerState> sampler = [dev newSamplerStateWithDescriptor:sd];
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = target;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                [e setRenderPipelineState:pso];
                [e setFragmentTexture:tex atIndex:0];
                [e setFragmentSamplerState:sampler atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                uint8_t pixel[4] = {};
                [target getBytes:pixel bytesPerRow:4 fromRegion:MTLRegionMake2D(5, 9, 1, 1) mipmapLevel:0];
                const float base = 2.0f + (name == shaders[1] ? 1.0f : 0.0f);
                float lod = std::clamp(base + c.bias, c.lo, std::min(c.hi, 6.0f));
                if (!c.linear)
                    lod = std::floor(lod + 0.5f);
                const float want = lod * 32;
                const bool ok = std::fabs(pixel[0] - want) <= 2;
                printf("%s %-11s bias %5.2f clamp %g..%g %s: got %3u want %5.1f\n", ok ? "PASS" : "FAIL", name, c.bias,
                       c.lo, c.hi, c.linear ? "linear " : "nearest", pixel[0], want);
                checks++;
                failures += !ok;
            }
        }
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
