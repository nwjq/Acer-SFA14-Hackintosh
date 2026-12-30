// SPDX-License-Identifier: MIT
// Check every texel, including untouched levels and slices outside a subview.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
#if ARRAY
#define T texturecube_array
#define SLICE ,cube
#else
#define T texturecube
#define SLICE
#endif
#if MODE==0
using Map=T<float,access::read>;
#elif MODE==1 || MODE==4
using Map=T<float,access::sample>;
#elif MODE==2 || MODE==5
using Map=T<float,access::write>;
#else
using Map=T<float,access::read_write>;
#endif
#if INDIRECT
struct Table{Map tex;};
#define BIND constant Table &ab [[buffer(1)]]
#define t ab.tex
#else
#define BIND Map t [[texture(0)]]
#endif
kernel void check(BIND,device uchar4 *out [[buffer(0)]], constant uint &n [[buffer(2)]],uint3 p [[thread_position_in_grid]]) {
    uint f=p.z%6,m=p.z/(6*n);
#if ARRAY
    uint cube=(p.z/6)%n;
#endif
#if MODE==5
    // Permute mip indices per lane. The mapping stays one-to-one for each xy.
    m=(m+p.x+p.y)%t.get_num_mip_levels();
    p.z=m*(6*n)+p.z%(6*n);
#endif
    uint2 xy=p.xy;
    uint i=p.z*256+p.y*16+p.x;
    uint w=t.get_width(m);
    if (p.x>=w || p.y>=w) return;
#if MODE==0
    float4 c=t.read(xy,f SLICE,m);
#elif MODE==1 || MODE==4
    float2 uv=(float2(xy)+.5f)*2.0f/float(w)-1.0f;
    float u=uv.x,v=uv.y;
    float3 dir=f==0?float3(1,-v,-u):f==1?float3(-1,-v,u):f==2?float3(u,1,v):
               f==3?float3(u,-1,-v):f==4?float3(u,-v,1):float3(-u,-v,-1);
    constexpr sampler s(coord::normalized,filter::nearest,mip_filter::nearest);
    float4 c=t.sample(s,dir SLICE,level(float(m)));
#if MODE==4
    if (any(abs(t.read(xy,f SLICE,m)-c)>.001f)) c=0;
#endif
#elif MODE==2 || MODE==5
    float4 c=float4(p.x,p.y,p.z,101)/255.f;
    t.write(c,xy,f SLICE,m);
#else
    float4 c=t.read(xy,f SLICE);
    t.write(c.wzyx,xy,f SLICE);
#endif
    out[i]=uchar4(round(255.f*c));
#if ARRAY
    uint len=t.get_array_size();
#else
    uint len=1;
#endif
    if(all(p==0))out[256*18*5]=uchar4(t.get_width(),t.get_height(),len,t.get_num_mip_levels());
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
struct Shape {
    unsigned size, count, mips, base, num, first, levels;
};
static constexpr Shape shapes[] = {{16, 1, 1, 0, 1, 0, 1}, {16, 3, 1, 0, 3, 0, 1}, {16, 1, 5, 0, 1, 0, 5},
                                   {16, 3, 5, 0, 3, 0, 5}, {16, 3, 5, 1, 1, 1, 3}, {16, 3, 5, 1, 2, 1, 3},
                                   {13, 1, 4, 0, 1, 0, 4}, {13, 3, 4, 0, 3, 0, 4}};
static unsigned value(unsigned x, unsigned y, unsigned s, unsigned m) {
    return 0xca000000u | ((m * 31 + s) << 16) | ((y * 13 + m) << 8) | (x * 7 + s);
}
static bool test(id<MTLComputePipelineState> pso, Shape a, unsigned mode, bool indirect) {
    auto d = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   size:a.size
                                                              mipmapped:a.mips > 1];
    if (a.count > 1)
        d.textureType = MTLTextureTypeCubeArray;
    d.arrayLength = a.count;
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsagePixelFormatView | MTLTextureUsageShaderRead |
              ((mode >= 2 && mode != 4) ? MTLTextureUsageShaderWrite : 0);
    auto orig = [dev newTextureWithDescriptor:d];
    for (unsigned s = 0; s < a.count * 6; s++)
        for (unsigned m = 0; m < a.mips; m++) {
            unsigned w = a.size >> m, buf[256];
            for (unsigned i = 0; i < w * w; i++)
                buf[i] = value(i % w, i / w, s, m);
            [orig replaceRegion:MTLRegionMake2D(0, 0, w, w)
                    mipmapLevel:m
                          slice:s
                      withBytes:buf
                    bytesPerRow:4 * w
                  bytesPerImage:4 * w * w];
        }
    auto t = a.base ? [orig newTextureViewWithPixelFormat:d.pixelFormat
                                              textureType:a.num == 1 ? MTLTextureTypeCube : MTLTextureTypeCubeArray
                                                   levels:NSMakeRange(a.first, a.levels)
                                                   slices:NSMakeRange(6 * a.base, 6 * a.num)]
                    : orig;
    if (!t || t.arrayLength != a.num || t.width != (a.size >> a.first) || t.mipmapLevelCount != a.levels)
        return false;
    constexpr unsigned header = 256 * 18 * 5;
    auto out = [dev newBufferWithLength:(header + 1) * 4 options:MTLResourceStorageModeShared];
    memset(out.contents, 0xdd, out.length);
    auto cmd = [queue commandBuffer];
    auto e = [cmd computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:out offset:0 atIndex:0];
    [e setBytes:&a.num length:4 atIndex:2];
    if (indirect) {
        auto id = t.gpuResourceID;
        [e setBytes:&id length:sizeof(id) atIndex:1];
        [e useResource:t
                 usage:(mode >= 2 && mode != 4) ? MTLResourceUsageRead | MTLResourceUsageWrite
                                                : MTLResourceUsageRead];
    } else
        [e setTexture:t atIndex:0];
    unsigned levels = mode == 3 ? 1 : a.levels;
    [e dispatchThreadgroups:MTLSizeMake(2, 2, 6 * a.num * levels) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"%@", cmd.error);
        return false;
    }
    unsigned *data = (unsigned *)out.contents;
    unsigned size = a.size >> a.first;
    unsigned desc = size | (size << 8) | (a.num << 16) | (a.levels << 24);
    bool ok = data[header] == desc;
    if (!ok)
        printf(" desc %08x/%08x", data[header], desc);
    unsigned err = 0;
    for (unsigned s = 0; s < a.count * 6; s++)
        for (unsigned m = 0; m < a.mips; m++) {
            unsigned w = a.size >> m, buf[256] = {};
            [orig getBytes:buf
                  bytesPerRow:4 * w
                bytesPerImage:4 * w * w
                   fromRegion:MTLRegionMake2D(0, 0, w, w)
                  mipmapLevel:m
                        slice:s];
            for (unsigned i = 0; i < w * w; i++) {
                unsigned x = i % w, y = i / w, v = value(x, y, s, m), expected = v,
                         z = (m - a.first) * 6 * a.num + s - a.base * 6;
                if (s / 6 - a.base < a.num && m - a.first < levels) {
                    if ((mode == 2 || mode == 5))
                        v = x | (y << 8) | (z << 16) | (101u << 24);
                    if ((mode == 2 || mode == 5))
                        expected = v;
                    if (mode == 3)
                        expected = __builtin_bswap32(v);
                    unsigned got = data[256 * z + 16 * y + x];
                    if (got != v && err++ == 0)
                        printf(" result slice%u mip%u xy%u,%u %08x/%08x", s, m, x, y, got, v);
                }
                if (buf[i] != expected && err++ == 0)
                    printf(" memory slice%u mip%u xy%u,%u %08x/%08x", s, m, x, y, buf[i], expected);
            }
        }
    return ok && !err;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        unsigned pass = 0, fail = 0;
        for (int ind : {0, 1})
            for (int mode : {0, 1, 2, 3, 4, 5})
                for (int arr : {0, 1})
                    @autoreleasepool {
                        NSError *err = nil;
                        auto opts = [MTLCompileOptions new];
                        opts.preprocessorMacros = @{@"INDIRECT" : @(ind), @"MODE" : @(mode), @"ARRAY" : @(arr)};
                        auto lib = [dev newLibraryWithSource:shader options:opts error:&err];
                        auto fn = [lib newFunctionWithName:@"check"];
                        auto pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
                        if (!pso) {
                            NSLog(@"failed %d %d %d %@", ind, mode, arr, err);
                            fail++;
                            continue;
                        }
                        for (Shape a : shapes)
                            if ((a.num > 1) == arr)
                                @autoreleasepool {
                                    if (test(pso, a, mode, ind))
                                        pass++;
                                    else {
                                        printf(" FAIL indirect=%d op=%d maps=%u levels=%u\n", ind, mode, a.num,
                                               a.levels);
                                        fflush(stdout);
                                        fail++;
                                    }
                                }
                    }
        printf("Passed %u failed %u\n", pass, fail);
        return fail || !pass;
    }
}
