// SPDX-License-Identifier: MIT
// Within each quad change gradients independently. Contrast explicit level,
// explicit gradients, implicit sampling and texel reads on five mip levels.
// Variants 2..5 combine a shader minimum with the sampler's clamps, via
// regular binding, encoder overrides, a GPU sampler ID and a constexpr sampler.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <algorithm>
static NSString *const src = @R"(
#include <metal_stdlib>
using namespace metal;
inline float4 readLevels(texture2d<float> t, texture2d_array<float> a, texture3d<float> v, sampler s,
                         constant float *levels, uint variant, uint i) {
    float2 p=float2(0.3,0.6);
    float m=levels[i],step=exp2(m)/float(t.get_width());
    if (variant>=2) {
        float lo=max(0.0f,levels[15-i]);
        gradient2d g(float2(step,0),float2(0,step));
        gradient3d h(float3(0,0,step),float3(0,step,0));
        return float4(t.sample(s,p,min_lod_clamp(lo)).x,
                      t.sample(s,p,g,min_lod_clamp(lo)).x,
                      a.sample(s,p,i%2,g,min_lod_clamp(lo)).x,
                      v.sample(s,float3(p,.5f),h,min_lod_clamp(lo)).x);
    }
    if (variant) {
        uint layer=i%2;
        float3 q=float3(p,0.5);
        return float4(a.sample(s,p,layer,level(m)).x,
                      a.sample(s,p,layer,gradient2d(float2(step,0),float2(0,step))).x,
                      v.sample(s,q,level(m)).x,
                      v.sample(s,q,gradient3d(float3(0,0,step),float3(0,step,0))).x);
    }
    return float4(t.sample(s,p,level(m)).x, t.sample(s,p,gradient2d(float2(step,0),float2(0,step))).x,
                  t.sample(s,p).x, t.read(uint2(0),i%5).x);
}
struct Table { sampler smp; };
#define ARGS sampler bound [[sampler(0)]], constant Table &table [[buffer(3)]]
inline float4 readBound(texture2d<float> t, texture2d_array<float> a, texture3d<float> v, sampler bound,
                        constant Table &table,constant float *levels, uint variant, uint i) {
    if (variant==4) return readLevels(t,a,v,table.smp,levels,variant,i);
    constexpr sampler fixed(coord::normalized,filter::linear,mip_filter::linear,lod_clamp(1.25f,2.75f));
    if (variant==5) return readLevels(t,a,v,fixed,levels,variant,i);
    return readLevels(t,a,v,bound,levels,variant,i);
}
vertex void vertexLevels(texture2d<float> t [[texture(0)]], ARGS,device float4 *dst [[buffer(0)]],
                       texture2d_array<float> a [[texture(1)]], texture3d<float> v [[texture(2)]],
                       constant uint &variant [[buffer(2)]], constant float *levels [[buffer(1)]], uint i [[vertex_id]]) {
    dst[i]=readBound(t,a,v,bound,table,levels,variant,i);
    return;
}
kernel void sampleLevels(texture2d<float> t [[texture(0)]], ARGS,device float4 *dst [[buffer(0)]],
                       texture2d_array<float> a [[texture(1)]], texture3d<float> v [[texture(2)]],
                       constant uint &variant [[buffer(2)]], constant float *levels [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    dst[i]=readBound(t,a,v,bound,table,levels,variant,i);
}
vertex float4 cover(uint i [[vertex_id]]){
    return float4(i==1?3:-1, i==2?3:-1,0,1);
}
fragment float4 shade(float4 p [[position]], texture2d<float> t [[texture(0)]],ARGS,
                      texture2d_array<float> a [[texture(1)]], texture3d<float> v [[texture(2)]],
                       constant uint &variant [[buffer(2)]], constant float *levels [[buffer(1)]]){
    return readBound(t,a,v,bound,table,levels,variant,uint(p.x)+4*uint(p.y));
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pso;
static id<MTLRenderPipelineState> render, vertex;
static bool test(unsigned variant, unsigned fs, unsigned filter, unsigned clamp, bool write, FILE *f) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                 width:16
                                                                height:16
                                                             mipmapped:YES];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    auto t = [dev newTextureWithDescriptor:td];
    td.textureType = MTLTextureType2DArray;
    td.arrayLength = 2;
    auto a = [dev newTextureWithDescriptor:td];
    td.textureType = MTLTextureType3D;
    td.arrayLength = 1;
    td.depth = 16;
    auto vtex = [dev newTextureWithDescriptor:td];
    if (!t || !a || !vtex)
        return false;
    for (unsigned i = 0; i < 5; i++) {
        unsigned side = 16 >> i;
        uint8_t data[4096];
        memset(data, 5 + 60 * i, sizeof(data));
        [t replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:i withBytes:data bytesPerRow:side];
        [vtex replaceRegion:MTLRegionMake3D(0, 0, 0, side, side, side)
                mipmapLevel:i
                      slice:0
                  withBytes:data
                bytesPerRow:side
              bytesPerImage:side * side];
        for (unsigned layer = 0; layer < 2; layer++) {
            memset(data, layer ? 250 - 55 * i : 5 + 60 * i, sizeof(data));
            [a replaceRegion:MTLRegionMake2D(0, 0, side, side)
                  mipmapLevel:i
                        slice:layer
                    withBytes:data
                  bytesPerRow:side
                bytesPerImage:side * side];
        }
    }
    auto d = [MTLSamplerDescriptor new];
    d.mipFilter = MTLSamplerMipFilter(filter);
    d.minFilter = d.magFilter = MTLSamplerMinMagFilterLinear;
    if (clamp & 1)
        d.lodMinClamp = 1.25f;
    if (clamp & 2)
        d.lodMaxClamp = 2.75f;
    d.supportArgumentBuffers = YES;
    __attribute__((objc_precise_lifetime)) id<MTLSamplerState> table = [dev newSamplerStateWithDescriptor:d];
    auto handle = table.gpuResourceID;
    if (!handle._impl)
        return false;
    float lo = d.lodMinClamp, hi = d.lodMaxClamp;
    if (variant == 3 || variant == 4) {
        d.lodMinClamp = 0;
        d.lodMaxClamp = 15;
    }
    auto s = [dev newSamplerStateWithDescriptor:d];
    const float lv[] = {-1, 0, .25, .75, 1, 1.25, 1.75, 2, 2.25, 2.75, 3, 3.25, 3.75, 4, 5, 9};
    constexpr unsigned n = sizeof(lv) / sizeof(lv[0]);
    float reference[n][4] = {};
    auto out = [dev newBufferWithLength:sizeof(reference) options:MTLResourceStorageModeShared];
    if (!s || !out || !t)
        return false;
    auto cb = [queue commandBuffer];
    id<MTLTexture> target = nil;
    if (fs == 2) {
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.renderTargetWidth = rp.renderTargetHeight = 4;
        rp.defaultRasterSampleCount = 1;
        rp.renderTargetArrayLength = 1;
        auto e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:vertex];
        [e setVertexTexture:t atIndex:0];
        [e setVertexTexture:a atIndex:1];
        [e setVertexTexture:vtex atIndex:2];
        [e setVertexBuffer:out offset:0 atIndex:0];
        [e setVertexBytes:lv length:sizeof(lv) atIndex:1];
        [e setVertexBytes:&variant length:sizeof(variant) atIndex:2];
        [e setVertexBytes:&handle length:sizeof(handle) atIndex:3];
        if (variant == 3)
            [e setVertexSamplerState:s lodMinClamp:lo lodMaxClamp:hi atIndex:0];
        else
            [e setVertexSamplerState:s atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:n];
        [e endEncoding];
    } else if (fs) {
        auto rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                     width:4
                                                                    height:4
                                                                 mipmapped:NO];
        rd.usage = MTLTextureUsageRenderTarget;
        rd.storageMode = MTLStorageModeShared;
        target = [dev newTextureWithDescriptor:rd];
        if (!target)
            return false;
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = target;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:render];
        [e setFragmentTexture:t atIndex:0];
        [e setFragmentTexture:a atIndex:1];
        [e setFragmentTexture:vtex atIndex:2];
        [e setFragmentBytes:&variant length:sizeof(variant) atIndex:2];
        [e setFragmentBytes:&handle length:sizeof(handle) atIndex:3];
        if (variant == 3)
            [e setFragmentSamplerState:s lodMinClamp:lo lodMaxClamp:hi atIndex:0];
        else
            [e setFragmentSamplerState:s atIndex:0];
        [e setFragmentBytes:lv length:sizeof(lv) atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    } else {
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setTexture:t atIndex:0];
        [e setTexture:a atIndex:1];
        [e setTexture:vtex atIndex:2];
        [e setBytes:&variant length:sizeof(variant) atIndex:2];
        [e setBytes:&handle length:sizeof(handle) atIndex:3];
        if (variant == 3)
            [e setSamplerState:s lodMinClamp:lo lodMaxClamp:hi atIndex:0];
        else
            [e setSamplerState:s atIndex:0];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBytes:lv length:sizeof(lv) atIndex:1];
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
        [e endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        return false;
    float (*v)[4] = (float (*)[4])out.contents;
    if (target)
        [target getBytes:v bytesPerRow:64 fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0];
    if (write) {
        if (fwrite(v, sizeof(reference), 1, f) != 1)
            return false;
        memcpy(reference, v, sizeof(reference));
    } else if (fread(reference, sizeof(reference), 1, f) != 1)
        return false;
    // With no clamps and integer level one, the direct sample and
    // gradients must both return byte 65. Thread 4 uses array layer 0.
    if (variant < 2 && filter && !clamp && (fabsf(v[4][0] * 255 - 65) > 1 || fabsf(v[4][1] * 255 - 65) > 1))
        return false;
    unsigned bad[4] = {};
    for (unsigned i = 0; i < n; i++)
        for (unsigned c = 0; c < 4; c++) {
            float x = v[i][c];
            if (!std::isfinite(x) || !std::isfinite(reference[i][c]) || fabsf(x - reference[i][c]) > .005f) {
                if (!bad[c])
                    printf("at %g c%u got %g expected %g ", lv[i], c, x, reference[i][c]);
                bad[c]++;
            }
        }
    printf("bad %u %u %u %u ", bad[0], bad[1], bad[2], bad[3]);
    return !(bad[0] + bad[1] + bad[2] + bad[3]);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3)
            return 2;
        bool write = !strcmp(argv[1], "write");
        FILE *f = fopen(argv[2], write ? "wb" : "rb");
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 2;
        }
        pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sampleLevels"] error:&err];
        auto rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = [lib newFunctionWithName:@"cover"];
        rd.fragmentFunction = [lib newFunctionWithName:@"shade"];
        rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
        render = [dev newRenderPipelineStateWithDescriptor:rd error:&err];
        auto vd = [MTLRenderPipelineDescriptor new];
        vd.vertexFunction = [lib newFunctionWithName:@"vertexLevels"];
        vd.rasterizationEnabled = NO;
        vertex = [dev newRenderPipelineStateWithDescriptor:vd error:&err];
        if (!f || !pso || !render || !vertex) {
            NSLog(@"%@", err);
            return 2;
        }
        unsigned failed = 0, passed = 0;
        for (unsigned variant = 0; variant < 6; variant++)
            for (unsigned fs = 0; fs < (variant < 2 ? 2u : 3u); fs++)
                for (unsigned filter = 0; filter < 3; filter++)
                    for (unsigned clamp = 0; clamp < 4; clamp++)
                        @autoreleasepool {
                            if (variant == 5 && (filter != 2 || clamp != 3))
                                continue;
                            printf("variant %u %s ", variant, fs == 2 ? "vertex" : fs ? "frag" : "compute");
                            bool ok = test(variant, fs, filter, clamp, write, f);
                            printf("filter %u clamp %u %s\n", filter, clamp, ok ? "ok" : "FAIL");
                            failed += !ok;
                            passed += ok;
                        }
        fclose(f);
        printf("Passed %u failed %u\n", passed, failed);
        return !!failed;
    }
}
