// SPDX-License-Identifier: MIT
// Metal Shading Language 6.13. Invalid writes leave the full resource intact,
// including the last mip and the first face of the adjacent cube.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <vector>
static NSString *const src = @R"(
#include <metal_stdlib>
using namespace metal;
#if KIND==0
#define T texture1d
#define POS x,0u
#elif KIND==1
#define T texture1d_array
#define POS x,z,0u
#elif KIND==2
#define T texture2d
#define POS uint2(x,y),m
#elif KIND==3
#define T texture2d_array
#define POS uint2(x,y),z,m
#elif KIND==4
#define T texturecube
#define POS uint2(x,y),f,m
#elif KIND==5
#define T texturecube_array
#define POS uint2(x,y),f,z,m
#else
#define T texture3d
#define POS uint3(x,y,z),m
#endif
using R=T<float,access::read>;
using W=T<float,access::write>;
#if INDIRECT
struct Table { R input;W output; };
#define BIND constant Table &a [[buffer(1)]]
#define SRC a.input
#define DST a.output
#else
#define BIND R input [[texture(0)]], W output [[texture(1)]]
#define SRC input
#define DST output
#endif
kernel void edges(BIND,device uchar4 *out [[buffer(0)]],constant uint *cases [[buffer(2)]],
                  uint i [[thread_position_in_grid]]){
    // One write per dispatch. Each case also checks an in-bounds read.
    uint idx=i?0:cases[0];
    uint x=idx==16?65536:idx==1?8:idx==2?uint(-1):idx==9?2:0;
    uint y=idx==3?8:0;
    uint f=idx==14?uint(-1):idx==4?6:idx==5?uint(-1):0;
    uint z=idx==13?0x80000000u:idx==14?1:idx==15?65536:idx==6?2:idx==7?uint(-1):0;
    uint m=idx==11?16:idx==12?256:idx==8?3:idx==9?2:idx==10?uint(-1):0;
    (void)f; (void)y; (void)m; (void)z;
    out[i]=uchar4(round(SRC.read(POS)*255));
    if(i==0)DST.write(float4(1),POS);
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static unsigned passed, failed;
static bool run(unsigned kind, unsigned indirect) {
    NSError *err = nil;
    auto opts = [MTLCompileOptions new];
    opts.preprocessorMacros = @{@"KIND" : @(kind), @"INDIRECT" : @(indirect)};
    auto lib = [dev newLibraryWithSource:src options:opts error:&err];
    auto fn = [lib newFunctionWithName:@"edges"];
    auto pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pso) {
        NSLog(@"kind=%u %@", kind, err);
        return false;
    }
    MTLTextureType types[] = {MTLTextureType1D,   MTLTextureType1DArray,   MTLTextureType2D, MTLTextureType2DArray,
                              MTLTextureTypeCube, MTLTextureTypeCubeArray, MTLTextureType3D};
    bool line = kind < 2, array = kind == 1 || kind == 3 || kind == 5, cube = kind == 4 || kind == 5,
         volume = kind == 6;
    unsigned slices = (array ? 2 : 1) * (cube ? 6 : 1), levels = line ? 1 : 3;
    for (unsigned bytes : {1, 4})
        @autoreleasepool {
            auto d = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:bytes == 1 ? MTLPixelFormatR8Unorm : MTLPixelFormatRGBA8Unorm
                                             width:8
                                            height:line ? 1 : 8
                                         mipmapped:NO];
            d.textureType = types[kind];
            d.arrayLength = array ? 2 : 1;
            d.depth = volume ? 2 : 1;
            d.mipmapLevelCount = levels;
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModeShared;
            auto t = [dev newTextureWithDescriptor:d];
            d.usage = MTLTextureUsageShaderWrite;
            auto dst = [dev newTextureWithDescriptor:d];
            if (!t || !dst)
                return false;
            auto visit = [&](id<MTLTexture> tex, bool read) {
                bool ok = true;
                for (unsigned j = 0; j < slices; j++)
                    for (unsigned m = 0; m < levels; m++) {
                        unsigned w = 8 >> m, h = line ? 1 : w, z = volume && !m ? 2 : 1;
                        uint8_t data[512];
                        uint8_t c = 33 + j + 16 * m;
                        memset(data, read ? 0 : c, sizeof(data));
                        auto r = MTLRegionMake3D(0, 0, 0, w, h, z);
                        if (read) {
                            [tex getBytes:data
                                  bytesPerRow:w * bytes
                                bytesPerImage:w * h * bytes
                                   fromRegion:r
                                  mipmapLevel:m
                                        slice:j];
                            for (unsigned k = 0; k < w * h * z * bytes; k++)
                                ok &= data[k] == c;
                        } else
                            [tex replaceRegion:r
                                   mipmapLevel:m
                                         slice:j
                                     withBytes:data
                                   bytesPerRow:w * bytes
                                 bytesPerImage:w * h * bytes];
                    }
                return ok;
            };
            visit(t, false);
            auto out = [dev newBufferWithLength:8 options:MTLResourceStorageModeShared];
            for (unsigned idx = 1; idx <= 16; idx++)
                @autoreleasepool {
                    if ((idx == 3 && line) || ((idx == 4 || idx == 5) && !cube) ||
                        ((idx == 6 || idx == 7) && !array && !volume) || (idx >= 8 && idx <= 12 && line) ||
                        ((idx == 13 || idx == 15) && !array && !volume) || (idx == 14 && kind != 5))
                        continue;
                    visit(dst, false);
                    auto cb = [q commandBuffer];
                    auto e = [cb computeCommandEncoder];
                    [e setComputePipelineState:pso];
                    if (indirect) {
                        MTLResourceID ids[] = {t.gpuResourceID, dst.gpuResourceID};
                        [e setBytes:ids length:sizeof(ids) atIndex:1];
                        [e useResource:t usage:MTLResourceUsageRead];
                        [e useResource:dst usage:MTLResourceUsageWrite];
                    } else {
                        [e setTexture:t atIndex:0];
                        [e setTexture:dst atIndex:1];
                    }
                    [e setBuffer:out offset:0 atIndex:0];
                    [e setBytes:&idx length:4 atIndex:2];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(2, 1, 1)];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        NSLog(@"%@", cb.error);
                        return false;
                    }
                    const auto data = (unsigned *)out.contents;
                    bool mem = visit(dst, true);
                    if (data[0] == (bytes == 1 ? 0xff000000u : 0u) &&
                        data[1] == (bytes == 1 ? 0xff000021u : 0x21212121u) && mem)
                        passed++;
                    else {
                        printf("FAIL kind%u ab%u b%u case%u %08x %08x memory%d\n", kind, indirect, bytes, idx,
                               data[0], data[1], mem);
                        failed++;
                    }
                }
        }
    return true;
}
static bool multisample(bool array) {
    NSError *err = nil;
    auto opts = [MTLCompileOptions new];
    opts.preprocessorMacros = @{@"ARRAY" : @(int(array))};
    auto lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
#if ARRAY
#define T texture2d_ms_array
#define LAYER ,uint(i==5?2:1)
#else
#define T texture2d_ms
#define LAYER
#endif
kernel void check(T<float,access::read> t [[texture(0)]], device uchar4 *out [[buffer(0)]],uint i [[thread_position_in_grid]]){
    uint s=t.get_num_samples();
    uint sample=i==0?s-1:i==1?s:i==2?s+1:i==3?uint(-1):0;
    out[i]=uchar4(round(255*t.read(uint2(i==4?8:0,0) LAYER,sample)));
}
)" options:opts error:&err];
    auto fn = [lib newFunctionWithName:@"check"];
    auto pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pso) {
        NSLog(@"MS %@", err);
        return false;
    }
    for (unsigned samples : {2, 4})
        for (unsigned b : {1, 4})
            @autoreleasepool {
                auto d = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:b == 1 ? MTLPixelFormatR8Unorm : MTLPixelFormatRGBA8Unorm
                                                 width:8
                                                height:8
                                             mipmapped:NO];
                d.textureType = array ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample;
                d.arrayLength = array ? 2 : 1;
                d.sampleCount = samples;
                d.storageMode = MTLStorageModePrivate;
                d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
                auto tex = [dev newTextureWithDescriptor:d];
                if (!tex)
                    return false;
                auto cb = [q commandBuffer];
                for (unsigned j = 0; j < d.arrayLength; j++) {
                    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    auto a = rp.colorAttachments[0];
                    a.texture = tex;
                    a.slice = j;
                    a.loadAction = MTLLoadActionClear;
                    a.storeAction = MTLStoreActionStore;
                    a.clearColor = MTLClearColorMake(1, 1, 1, 1);
                    [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
                }
                auto out = [dev newBufferWithLength:24 options:MTLResourceStorageModeShared];
                memset(out.contents, 0xdd, 24);
                auto e = [cb computeCommandEncoder];
                [e setComputePipelineState:pso];
                [e setTexture:tex atIndex:0];
                [e setBuffer:out offset:0 atIndex:0];
                unsigned count = array ? 6 : 5;
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(count, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    return false;
                for (unsigned i = 0; i < count; i++) {
                    unsigned c = ((unsigned *)out.contents)[i];
                    if (c == (i == 0 ? (b == 1 ? 0xff0000ffu : 0xffffffffu) : (b == 1 ? 0xff000000u : 0u)))
                        passed++;
                    else {
                        printf("FAIL MS%u array%d bytes%u i%u got %08x\n", samples, array, b, i, c);
                        failed++;
                    }
                }
            }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        if (!q)
            return 2;
        for (unsigned ind : {0, 1})
            for (unsigned k = 0; k < 7; k++)
                @autoreleasepool {
                    if (!run(k, ind))
                        return 2;
                }
        if (!multisample(false) || !multisample(true))
            return 2;
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
