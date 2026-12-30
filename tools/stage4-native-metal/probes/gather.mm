// SPDX-License-Identifier: MIT
// Gather order, channel selection, depth comparison and filtering at face boundaries.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
#if CUBE
#if ARRAY
#define COLOR texturecube_array
#define DEPTH depthcube_array
#else
#define COLOR texturecube
#define DEPTH depthcube
#endif
#define OFFSET
#define STEP
#else
#if ARRAY
#define COLOR texture2d_array
#define DEPTH depth2d_array
#else
#define COLOR texture2d
#define DEPTH depth2d
#endif
#define OFFSET ,int2(0)
#define STEP ,int2(1,-1)
#endif
#if ARRAY
#define LAYER ,slice
#else
#define LAYER
#endif
kernel void inspect(COLOR<float> t [[texture(0)]],DEPTH<float> d [[texture(1)]],
                    sampler s [[sampler(0)]],sampler cmp [[sampler(1)]],
                    device float4 *dst [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
    float2 uv=(float2(p.xy)+select(float2(.75f),float2(.25f),p.xy==0))/16.f;
    uint i=p.x+16*(p.y+16*p.z);
#if CUBE
    uint f=p.z%6;
    float u=uv.x*2-1,v=uv.y*2-1;
    float3 a=f==0?float3(1,-v,-u):f==1?float3(-1,-v,u):f==2?float3(u,1,v):
               f==3?float3(u,-1,-v):f==4?float3(u,-v,1):float3(-u,-v,-1);
#if ARRAY
    uint slice=p.z/6;
#endif
#define FACE ,f
#else
    float2 a=uv;
#if ARRAY
    uint slice=p.z;
#endif
#define FACE
#endif
    float value=float((p.x+3*p.y+7*p.z)&31)/32.f;
    dst[i*8]=t.gather(s,a LAYER OFFSET,component::x);
    dst[i*8+1]=t.gather(s,a LAYER STEP,component::y);
    dst[i*8+2]=t.gather(s,a LAYER OFFSET,component::z);
    dst[i*8+3]=t.gather(s,a LAYER OFFSET,component::w);
    dst[i*8+4]=d.gather(s,a LAYER);
    dst[i*8+5]=d.gather_compare(cmp,a LAYER,value);
    dst[i*8+6]=float4(d.sample_compare(cmp,a LAYER,value), d.sample(s,a LAYER),
                      d.read(p.xy FACE LAYER),t.sample(s,a LAYER).x);
    dst[i*8+7]=float4(d.sample_compare(cmp,a LAYER,0.5f STEP),d.sample_compare(cmp,a LAYER,0.25f),
                      d.sample_compare(cmp,a LAYER,0.f),d.sample_compare(cmp,a LAYER,1.f));
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static unsigned pass, fail;
static unsigned different, modeled;
static bool compareDepth(unsigned fn, float a, float b) {
    switch (fn) {
    case MTLCompareFunctionLess:
        return a < b;
    case MTLCompareFunctionEqual:
        return a == b;
    case MTLCompareFunctionLessEqual:
        return a <= b;
    case MTLCompareFunctionGreater:
        return a > b;
    case MTLCompareFunctionNotEqual:
        return a != b;
    case MTLCompareFunctionGreaterEqual:
        return a >= b;
    default:
        return fn == MTLCompareFunctionAlways;
    }
}
// At the intersection of three faces X1-85 averages the three real taps.
// M1 Pro uses a different corner tap, especially for depth. Reconstruct the
// X1-85 value from the other three Apple taps and count every difference.
static float corner(const float *ref, unsigned lane, unsigned diagonal, unsigned fn, bool linear) {
    unsigned group = lane / 4;
    if (group < 6 && lane % 4 != diagonal)
        return ref[lane];
    if (group >= 6 && (!linear || lane == 26))
        return ref[lane];
    float a = 0, b = 0;
    for (unsigned i = 0; i < 4; i++) {
        if (i == diagonal)
            continue;
        float v;
        if (group < 6)
            v = ref[4 * group + i];
        else if (group == 7) {
            constexpr float levels[] = {.5f, .25f, 0, 1};
            v = compareDepth(fn, levels[lane % 4], ref[16 + i]);
        } else
            v = ref[(lane == 24 ? 20 : lane == 25 ? 16 : 0) + i];
        a += v;
        b += v * ((diagonal ^ 2) == i ? 9 : 3);
    }
    modeled++;
    return group < 6 ? a / 3 : (b + a / 3) / 16;
}
static bool run(bool cube, bool array, bool write, FILE *file) {
    auto opts = [MTLCompileOptions new];
    NSError *err = nil;
    opts.preprocessorMacros = @{@"CUBE" : @(int(cube)), @"ARRAY" : @(int(array))};
    auto lib = [dev newLibraryWithSource:source options:opts error:&err];
    auto fn = [lib newFunctionWithName:@"inspect"];
    auto pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pso) {
        NSLog(@"%@", err);
        return false;
    }
    unsigned count = array ? 2 : 1, slices = count * (cube ? 6 : 1);
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:16
                                                                  height:16
                                                               mipmapped:NO];
    desc.textureType = cube ? (array ? MTLTextureTypeCubeArray : MTLTextureTypeCube)
                            : (array ? MTLTextureType2DArray : MTLTextureType2D);
    desc.arrayLength = count;
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    auto color = [dev newTextureWithDescriptor:desc];
    desc.pixelFormat = MTLPixelFormatDepth32Float;
    auto depth = [dev newTextureWithDescriptor:desc];
    if (!color || !depth)
        return false;
    auto upload = [dev newBufferWithLength:slices * 8192 options:MTLResourceStorageModeShared];
    auto cb = [q commandBuffer];
    auto b = [cb blitCommandEncoder];
    for (unsigned j = 0; j < slices; j++) {
        auto data = (unsigned char *)upload.contents + 8192 * j;
        for (unsigned y = 0; y < 16; y++)
            for (unsigned x = 0; x < 16; x++) {
                unsigned k = 256 * y + 4 * x;
                data[k] = x * 10 + j;
                data[k + 1] = y * 10 + j;
                data[k + 2] = x + 16 * y;
                data[k + 3] = 240 - 7 * j;
                *(float *)(data + 4096 + k) = float((x + 3 * y + 7 * j) & 31) / 32.f;
            }
        for (unsigned z = 0; z < 2; z++)
            [b copyFromBuffer:upload
                       sourceOffset:8192 * j + 4096 * z
                  sourceBytesPerRow:256
                sourceBytesPerImage:4096
                         sourceSize:MTLSizeMake(16, 16, 1)
                          toTexture:z ? depth : color
                   destinationSlice:j
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        return false;
    for (unsigned filter = 0; filter < 2; filter++)
        for (unsigned cmp = 0; cmp < 8; cmp++)
            @autoreleasepool {
                auto sd = [MTLSamplerDescriptor new];
                sd.magFilter = sd.minFilter = MTLSamplerMinMagFilter(filter);
                sd.sAddressMode = sd.tAddressMode = sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
                auto s = [dev newSamplerStateWithDescriptor:sd];
                sd.compareFunction = MTLCompareFunction(cmp);
                auto c = [dev newSamplerStateWithDescriptor:sd];
                const size_t n = slices * 256 * 32;
                auto out = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
                memset(out.contents, 0xff, out.length);
                auto cmd = [q commandBuffer];
                auto e = [cmd computeCommandEncoder];
                [e setComputePipelineState:pso];
                [e setTexture:color atIndex:0];
                [e setTexture:depth atIndex:1];
                [e setSamplerState:s atIndex:0];
                [e setSamplerState:c atIndex:1];
                [e setBuffer:out offset:0 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(2, 2, slices) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"%@", cmd.error);
                    return false;
                }
                auto v = (float *)out.contents;
                std::vector<float> ref(n);
                if (write) {
                    if (fwrite(v, 4, n, file) != n)
                        return false;
                    memcpy(ref.data(), v, n * 4);
                } else if (fread(ref.data(), 4, n, file) != n)
                    return false;
                unsigned bad[8] = {}, interior[8] = {}, total = 0;
                for (size_t k = 0; k < n; k++) {
                    unsigned i = k / 32, x = i % 16, y = i / 16 % 16, j = i / 256, group = k % 32 / 4;
                    float expected = ref[k];
                    if (!write && cube && (x == 0 || x == 15) && (y == 0 || y == 15)) {
                        const unsigned diagonal = y == 0 ? (x == 0 ? 3 : 2) : (x == 0 ? 0 : 1);
                        expected = corner(ref.data() + 32 * i, k % 32, diagonal, cmp, filter);
                        different += fabsf(ref[k] - v[k]) > .004f;
                    }
                    if (k % 32 == 26)
                        expected = float((x + 3 * y + 7 * j) & 31) / 32.f;
                    if (!std::isfinite(v[k]) || !std::isfinite(expected) || fabsf(v[k] - expected) > .004f) {
                        total++;
                        if (!bad[group]++ && (cmp == 1 || !fail))
                            printf(" g%u.%zu xy%u,%u,%u %.4g/%.4g", group, k % 4, x, y, j, v[k], expected);
                        if (x > 1 && y > 1 && x < 14 && y < 14)
                            interior[group]++;
                    }
                }
                if (!total) {
                    pass++;
                    continue;
                }
                fail++;
                printf(" FAIL cube%d array%d linear%u cmp%u", cube, array, filter, cmp);
                for (unsigned i = 0; i < 8; i++)
                    if (bad[i])
                        printf(" %u:%u/%u", i, bad[i], interior[i]);
                puts("");
                fflush(stdout);
            }
    return true;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3)
            return 2;
        bool write = !strcmp(argv[1], "write");
        auto f = fopen(argv[2], write ? "wb" : "rb");
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        if (!f || !q)
            return 2;
        for (int cube : {0, 1})
            for (int array : {0, 1})
                @autoreleasepool {
                    if (!run(cube, array, write, f))
                        return 2;
                }
        fclose(f);
        if (!write)
            printf("Cube corners %u components checked by CPU, %u differ from Apple by >0.004\n", modeled,
                   different);
        printf("Passed %u failed %u\n", pass, fail);
        return fail != 0;
    }
}
