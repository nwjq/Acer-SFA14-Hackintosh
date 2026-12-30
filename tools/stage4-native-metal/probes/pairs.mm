// SPDX-License-Identifier: MIT
// Sample two adjacent integer coordinates and compare with scalar reads.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
#if SHAPE==0
#define T texture1d
#define ARGS(q) (q).x
#elif SHAPE==1
#define T texture1d_array
#define ARGS(q) (q).x,layer
#elif SHAPE==2
#define T texture2d
#define ARGS(q) q,int2(-1,1),m
#elif SHAPE==3
#define T texture2d_array
#define ARGS(q) q,layer,int2(-1,1),m
#elif SHAPE==4
#define T texturecube
#define ARGS(q) q,f,m
#elif SHAPE==5
#define T texturecube_array
#define ARGS(q) q,f,layer,m
#elif SHAPE==6
#define T depth2d
#define ARGS(q) q,int2(-1,1),m
#elif SHAPE==7
#define T depth2d_array
#define ARGS(q) q,layer,int2(-1,1),m
#elif SHAPE==8
#define T depthcube
#define ARGS(q) q,f,m
#elif SHAPE==9
#define T depthcube_array
#define ARGS(q) q,f,layer,m
#else
#define T texture_buffer
#define ARGS(q) (q).x
#endif
#if SHAPE==10
using Tex=T<uint,access::read>;
#define COLOR(...) uchar4(__VA_ARGS__)
#elif SHAPE>=6
using Tex=T<float>;
#define COLOR(...) uchar4(round(__VA_ARGS__*255))
#else
using Tex=T<half>;
#define COLOR(...) uchar4(round(float4(__VA_ARGS__)*255))
#endif
#if INDIRECT==2
struct Table {Tex img;};
#define BIND constant Table &table [[buffer(1)]],sampler s [[sampler(0)]]
#define t table.img
#elif INDIRECT
struct Table {Tex img; sampler smp;};
#define BIND constant Table &table [[buffer(1)]]
#define t table.img
#define s table.smp
#else
#define BIND Tex t [[texture(0)]],sampler s [[sampler(0)]]
#endif
kernel void pairs(BIND,device uchar4 *out [[buffer(0)]],uint i [[thread_position_in_grid]]){
    uint m=(i/144)%3;
    uint layer=(i/432)%2;
    uint f=i/864;
    int2 p=int2(int(i%12)-2,int(i/12%12)-2);
    (void)m;(void)layer;(void)f;
    auto a=t.block_read<2,1>(s,ARGS(p));
    out[8*i]=COLOR(a.value<0,0>());
    out[8*i+1]=COLOR(a.value<1,0>());
    out[8*i+2]=COLOR(t.read(s,ARGS(p)));
    out[8*i+3]=COLOR(t.read(s,ARGS(p+int2(1,0))));
#if SHAPE>=2 && SHAPE<=9
    auto b=t.block_read<1,2>(s,ARGS(p));
    auto z=t.sparse_block_read<1,2>(s,ARGS(p));
    auto one=t.sparse_read(s,ARGS(p));
    out[8*i+6]=COLOR(z.value<0,1>());
    out[8*i+7]=uchar4(z.resident<0,0>(),z.resident<0,1>(),one.resident(),1);
    out[8*i+4]=COLOR(b.value<0,1>());
    out[8*i+5]=COLOR(t.read(s,ARGS(p+int2(0,1))));
#else
    out[8*i+4]=out[8*i+5]=0;
#endif
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static unsigned passed, failed, different;
static bool appleReference;
static bool run(unsigned shape, unsigned indirect) {
    NSError *err = nil;
    auto options = [MTLCompileOptions new];
    options.preprocessorMacros = @{@"SHAPE" : @(shape), @"INDIRECT" : @(int(indirect))};
    auto lib = [dev newLibraryWithSource:source options:options error:&err];
    auto fn = [lib newFunctionWithName:@"pairs"];
    auto pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pso) {
        NSLog(@"shape%u %@", shape, err);
        return false;
    }
    MTLTextureType types[] = {MTLTextureType1D,        MTLTextureType1DArray,      MTLTextureType2D,
                              MTLTextureType2DArray,   MTLTextureTypeCube,         MTLTextureTypeCubeArray,
                              MTLTextureType2D,        MTLTextureType2DArray,      MTLTextureTypeCube,
                              MTLTextureTypeCubeArray, MTLTextureTypeTextureBuffer};
    bool array = shape % 2, cube = shape == 4 || shape == 5 || shape == 8 || shape == 9,
         line = shape <= 1 || shape == 10, depth = shape >= 6 && shape <= 9;
    unsigned slices = (array ? 2 : 1) * (cube ? 6 : 1), levels = line ? 1 : 3;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depth         ? MTLPixelFormatDepth32Float
                                                                      : shape == 10 ? MTLPixelFormatRGBA8Uint
                                                                                    : MTLPixelFormatRGBA8Unorm
                                                                width:8
                                                               height:line ? 1 : 8
                                                            mipmapped:NO];
    d.textureType = types[shape];
    d.arrayLength = array ? 2 : 1;
    d.mipmapLevelCount = levels;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead;
    auto tex = [dev newTextureWithDescriptor:d];
    if (!tex)
        return false;
    auto data = [dev newBufferWithLength:2048 * slices * levels options:MTLResourceStorageModeShared];
    auto cb = [q commandBuffer];
    auto b = [cb blitCommandEncoder];
    for (unsigned j = 0; j < slices; j++)
        for (unsigned m = 0; m < levels; m++) {
            unsigned w = 8 >> m, h = line ? 1 : w, base = 2048 * (j * levels + m);
            for (unsigned y = 0; y < h; y++)
                for (unsigned x = 0; x < w; x++) {
                    unsigned char *p = (unsigned char *)data.contents + base + y * 256 + 4 * x;
                    unsigned v = 17 + x + 8 * y + 64 * m + j * 3;
                    if (depth)
                        *(float *)p = float(v) / 255.f;
                    else {
                        p[0] = v;
                        p[1] = x + 1;
                        p[2] = y + 1;
                        p[3] = 170;
                    }
                }
            [b copyFromBuffer:data
                       sourceOffset:base
                  sourceBytesPerRow:256
                sourceBytesPerImage:256 * h
                         sourceSize:MTLSizeMake(w, h, 1)
                          toTexture:tex
                   destinationSlice:j
                   destinationLevel:m
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        return false;
    for (unsigned mode : {0, 1, 2, 3, 4, 5, 6})
        @autoreleasepool {
            if (mode >= 3 && (line || indirect != 0))
                continue;
            auto sd = [MTLSamplerDescriptor new];
            sd.supportArgumentBuffers = indirect == 1;
            if (!line && mode != 3 && mode < 5)
                sd.mipFilter = MTLSamplerMipFilterNearest;
            if (mode == 4)
                sd.lodMinClamp = sd.lodMaxClamp = 1.f;
            sd.sAddressMode =
                (mode == 1 || mode == 6) ? MTLSamplerAddressModeClampToZero : MTLSamplerAddressModeClampToEdge;
            sd.tAddressMode =
                (mode == 0 || mode == 5) ? MTLSamplerAddressModeClampToEdge : MTLSamplerAddressModeClampToZero;
            __attribute__((objc_precise_lifetime)) id<MTLSamplerState> sampler =
                [dev newSamplerStateWithDescriptor:sd];
            unsigned count = 864 * (cube ? 6 : 1);
            auto buf = [dev newBufferWithLength:count * 32 options:MTLResourceStorageModeShared];
            memset(buf.contents, 0xdd, buf.length);
            auto cmd = [q commandBuffer];
            auto e = [cmd computeCommandEncoder];
            [e setComputePipelineState:pso];
            if (indirect) {
                MTLResourceID ids[] = {tex.gpuResourceID, indirect == 1 ? sampler.gpuResourceID : MTLResourceID{0}};
                [e setBytes:ids length:indirect == 1 ? sizeof(ids) : sizeof(ids[0]) atIndex:1];
                if (indirect == 2)
                    [e setSamplerState:sampler atIndex:0];
                [e useResource:tex usage:MTLResourceUsageRead];
            } else {
                [e setTexture:tex atIndex:0];
                [e setSamplerState:sampler atIndex:0];
            }
            [e setBuffer:buf offset:0 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(count / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"%@", cmd.error);
                return false;
            }
            auto v = (unsigned *)buf.contents;
            unsigned bad = 0, edgeDifference = 0;
            for (unsigned i = 0; i < count; i++) {
                unsigned m = line || (mode == 3 || mode >= 5) ? 0 : i / 144 % 3,
                         j = (array ? i / 432 % 2 : 0) * (cube ? 6 : 1) + i / 864;
                int w = 8 >> m;
                int mipWidth = 8 >> (i / 144 % 3);
                bool forceBase = cube && (mode == 3 || mode >= 5);
                for (unsigned k = 0; k < (line ? 4u : 8u); k++) {
                    int x = int(i % 12) - 2 + (k == 1 || k == 3), y = line ? 0 : int(i / 12 % 12) - 2 + (k >= 4);
                    if (!line && !cube) {
                        x--;
                        y++;
                    }
                    bool outside = x < 0 || x >= w || y < 0 || y >= w;
                    if (mode != 1 && mode != 6)
                        x = x < 0 ? 0 : x >= w ? w - 1 : x;
                    if (mode == 0 || mode == 5)
                        y = y < 0 ? 0 : y >= w ? w - 1 : y;
                    unsigned expect = 0;
                    if (x >= 0 && y >= 0 && x < ((forceBase && mode == 6) ? mipWidth : w) &&
                        y < ((forceBase && mode != 5) ? mipWidth : w)) {
                        unsigned c = 17 + x + 8 * y + 64 * m + 3 * j;
                        expect = depth ? 0x01010101u * c : c | ((x + 1) << 8) | ((y + 1) << 16) | 0xaa000000u;
                    }
                    if (k == 7)
                        expect = 0x01010101u;
                    if (v[8 * i + k] != expect) {
                        // M1 Pro sometimes returns zero or wraps a clamped
                        // coordinate with both handles in the table. Keep
                        // counting these differences separately on Apple.
                        if (appleReference && indirect == 1 && (cube || shape == 10) && mode != 1 && k != 7 &&
                            outside) {
                            edgeDifference++;
                            continue;
                        }
                        if (!bad++)
                            printf("FAIL shape%u ab%u mode%u i%u k%u got%08x exp%08x ", shape, indirect, mode, i, k,
                                   v[8 * i + k], expect);
                    }
                }
            }
            if (bad) {
                failed++;
                printf("bad %u\n", bad);
            } else if (edgeDifference) {
                different++;
                printf("Reference difference shape%u mode%u at %u edge values\n", shape, mode, edgeDifference);
            } else
                passed++;
        }
    return true;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        appleReference = argc == 2 && !strcmp(argv[1], "--apple");
        if (!q || (appleReference && ![dev.name hasPrefix:@"Apple"]))
            return 2;
        for (unsigned indirect : {0, 1, 2})
            for (unsigned i = 0; i < 11; i++)
                @autoreleasepool {
                    if (!run(i, indirect))
                        return 2;
                }
        if (appleReference)
            printf("Apple argument table edge differences in %u cases\n", different);
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
