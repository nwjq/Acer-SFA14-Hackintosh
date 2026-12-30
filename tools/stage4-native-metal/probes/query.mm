// SPDX-License-Identifier: MIT
// Vary the texture footprint per 2x2 pixel quad and compare LOD queries
// against the same fragment program on Apple silicon.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <initializer_list>
static NSString *const src = @R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 vs(uint i [[vertex_id]]) {
    return float4(i==1?3:-1,i==2?3:-1,0.5,1);
}
#if SHAPE==0
#define TEX texture2d
#elif SHAPE==1
#define TEX texture2d_array
#elif SHAPE==2
#define TEX texture3d
#elif SHAPE==3
#define TEX texturecube
#elif SHAPE==4
#define TEX texturecube_array
#elif SHAPE==5
#define TEX depth2d
#elif SHAPE==7
#define TEX depth2d_array
#elif SHAPE==8
#define TEX depthcube
#else
#define TEX depthcube_array
#endif
#if INDIRECT
struct Table { TEX<float> t; sampler smp; };
#define ARGS constant Table &table [[buffer(1)]]
#define a table.t
#define s table.smp
#else
#define ARGS TEX<float> a [[texture(0)]], sampler s [[sampler(0)]]
#endif
fragment float4 fs(float4 p [[position]], ARGS,
                    constant float *lv [[buffer(0)]]) {
    uint i=uint(p.x)/2+8*(uint(p.y)/2);
    float2 d=(float2(uint2(p.xy)%2)-.5f)*exp2(lv[i])/64.0f;
#if SHAPE==2
    float3 pos=float3(.25f,d.y,d.x)+.5f;
#elif SHAPE==3 || SHAPE==4 || SHAPE==6 || SHAPE==8
    float3 pos=float3(1,d*2);
#else
    float2 pos=d+.5f;
#endif
    constexpr sampler k(filter::linear,mip_filter::linear,lod_clamp(.5f,2.5f));
    return float4(a.calculate_clamped_lod(s,pos),a.calculate_unclamped_lod(s,pos),
                  a.calculate_clamped_lod(k,pos),a.calculate_unclamped_lod(k,pos));
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static unsigned passed, failed;
static bool run(unsigned shape, bool indirect, FILE *fp, bool write) {
    auto opts = [MTLCompileOptions new];
    opts.preprocessorMacros = @{@"SHAPE" : @(shape), @"INDIRECT" : @(int(indirect))};
    NSError *error = nil;
    auto lib = [dev newLibraryWithSource:src options:opts error:&error];
    if (!lib) {
        NSLog(@"%@", error);
        return false;
    }
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vs"];
    d.fragmentFunction = [lib newFunctionWithName:@"fs"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    auto pso = [dev newRenderPipelineStateWithDescriptor:d error:&error];
    if (!pso) {
        NSLog(@"shape%u %@", shape, error);
        return false;
    }
    MTLTextureType types[] = {MTLTextureType2D,        MTLTextureType2DArray,   MTLTextureType3D,
                              MTLTextureTypeCube,      MTLTextureTypeCubeArray, MTLTextureType2D,
                              MTLTextureTypeCubeArray, MTLTextureType2DArray,   MTLTextureTypeCube};
    auto td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:shape >= 5 ? MTLPixelFormatDepth32Float : MTLPixelFormatRGBA8Unorm
                                     width:64
                                    height:64
                                 mipmapped:NO];
    td.textureType = types[shape];
    td.arrayLength = shape == 1 || shape == 4 || shape == 6 || shape == 7 ? 2 : 1;
    td.depth = shape == 2 ? 64 : 1;
    td.mipmapLevelCount = 5;
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    auto a = [dev newTextureWithDescriptor:td];
    auto targetDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                         width:16
                                                                        height:4
                                                                     mipmapped:NO];
    targetDesc.storageMode = MTLStorageModeShared;
    targetDesc.usage = MTLTextureUsageRenderTarget;
    auto t = [dev newTextureWithDescriptor:targetDesc];
    if (!t || !a)
        return false;
    for (unsigned mode = 0; mode < 3; mode++)
        for (unsigned clamp = 0; clamp < 4; clamp++)
            @autoreleasepool {
                auto sd = [MTLSamplerDescriptor new];
                sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
                sd.mipFilter = MTLSamplerMipFilter(mode);
                if (clamp & 1)
                    sd.lodMinClamp = 1.25;
                if (clamp & 2)
                    sd.lodMaxClamp = 2.75;
                sd.supportArgumentBuffers = indirect;
                __attribute__((objc_precise_lifetime)) id<MTLSamplerState> s =
                    [dev newSamplerStateWithDescriptor:sd];
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                auto att = rp.colorAttachments[0];
                att.texture = t;
                att.loadAction = MTLLoadActionClear;
                att.storeAction = MTLStoreActionStore;
                auto cb = [queue commandBuffer];
                auto e = [cb renderCommandEncoderWithDescriptor:rp];
                const float values[] = {-3, -1, -.5, 0, .25, .75, 1, 1.25, 1.75, 2, 2.25, 2.75, 3, 3.25, 4, 5};
                [e setRenderPipelineState:pso];
                if (indirect) {
                    MTLResourceID ids[] = {a.gpuResourceID, s.gpuResourceID};
                    [e setFragmentBytes:ids length:sizeof(ids) atIndex:1];
                    [e useResource:a usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                } else {
                    [e setFragmentTexture:a atIndex:0];
                    [e setFragmentSamplerState:s atIndex:0];
                }
                [e setFragmentBytes:values length:sizeof(values) atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"%@", cb.error);
                    return false;
                }
                float v[64][4], ref[64][4];
                [t getBytes:v bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 16, 4) mipmapLevel:0];
                if (write) {
                    if (fwrite(v, sizeof(v), 1, fp) != 1)
                        return false;
                    memcpy(ref, v, sizeof(ref));
                } else if (fread(ref, sizeof(ref), 1, fp) != 1)
                    return false;
                unsigned bad = 0;
                for (unsigned i = 0; i < 64; i++)
                    for (unsigned k = 0; k < 4; k++) {
                        float level = values[(i % 16) / 2 + i / 32 * 8];
                        float lo = (clamp & 1) ? 1.25f : 0.f, hi = (clamp & 2) ? 2.75f : 4.f;
                        float capped = fminf(hi, fmaxf(level, lo));
                        float expected = k % 2       ? level
                                         : k == 2    ? fminf(2.5f, fmaxf(level, .5f))
                                         : mode == 0 ? 0.f
                                         : mode == 1 ? roundf(capped)
                                                     : capped;
                        if (fabs(v[i][k] - expected) > .04 || !std::isfinite(v[i][k]) ||
                            !std::isfinite(ref[i][k]) || fabs(v[i][k] - ref[i][k]) > .04) {
                            if (!bad)
                                printf("FAIL shape%u indirect%d mode%u clamp%u i%u k%u got %.4f want %.4f ", shape,
                                       indirect, mode, clamp, i, k, v[i][k], ref[i][k]);
                            bad++;
                        }
                    }
                if (!bad)
                    passed++;
                else {
                    printf("bad%u\n", bad);
                    failed++;
                }
            }
    return true;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3)
            return 2;
        bool write = !strcmp(argv[1], "write");
        FILE *fp = fopen(argv[2], write ? "wb" : "rb");
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        if (!fp || !queue)
            return 2;
        for (bool indirect : {false, true})
            for (unsigned i = 0; i < 9; i++)
                @autoreleasepool {
                    if (!run(i, indirect, fp, write))
                        return 2;
                }
        fclose(fp);
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
