// SPDX-License-Identifier: MIT
// Compare vertex and fragment stores at the same texture slots, with independent destinations.
// clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation mip_stores.mm -o mip_stores
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
using Target=texture2d<uint,access::write>;
struct Args { array<Target,4> t; };
#if INDIRECT
#define BIND constant Args &args [[buffer(1)]]
#define T(i) args.t[i]
#else
#define BIND Target t0 [[texture(1)]], Target t1 [[texture(2)]], Target t2 [[texture(3)]], Target t3 [[texture(4)]]
#define T(i) t##i
#endif
struct Vertex {float4 p [[position]];float size [[point_size]];};
inline void writeMip(Target tex,uint2 p,uint base,uint m) {
    if (all(p < uint2(16u >> m))) tex.write(uint4(base+m),p,m);
}
vertex Vertex vs(uint id [[vertex_id]],constant uint2 &cfg [[buffer(0)]], BIND) {
    uint2 xy=uint2(id%16,id/16);
    uint m=cfg.y==4?(xy.x+xy.y)%4:cfg.y;
    writeMip(T(0),xy,cfg.x,m);
    writeMip(T(1),xy,cfg.x+8,m);
    writeMip(T(2),xy,cfg.x+16,m);
    writeMip(T(3),xy,cfg.x+24,m);
    return Vertex{float4((float2(xy)+.5f)*float2(0.125f,-0.125f)+float2(-1,1),0.5f,1),1};
}
fragment float4 fs(float4 p [[position]],constant uint2 &cfg [[buffer(0)]], BIND) {
    uint2 xy=uint2(p.xy);
    uint m=cfg.y==4?(xy.x+xy.y)%4:cfg.y;
    writeMip(T(3),xy,cfg.x+24,m);
    writeMip(T(2),xy,cfg.x+16,m);
    writeMip(T(1),xy,cfg.x+8,m);
    writeMip(T(0),xy,cfg.x,m);
    return float4(1);
}
kernel void cs(uint2 xy [[thread_position_in_grid]],constant uint2 &cfg [[buffer(0)]],constant Args &args [[buffer(1)]]){
    uint m=cfg.y==4?(xy.x+xy.y)%4:cfg.y;
    for(uint i=0;i<4;i++) writeMip(args.t[i],xy,cfg.x+8*i,m);
}
// Read every result back from the GPU through a different argument
// buffer. Adjacent threads in a wave use different texture IDs.
struct Reads { array<texture2d<uint,access::read>,12> t; };
kernel void verify(uint3 p [[thread_position_in_grid]],constant Reads &src [[buffer(1)]],
                   device uint *out [[buffer(0)]]) {
    uint i=p.x, m=p.z;
    uint2 xy=uint2(p.y%16,p.y/16);
    if (all(xy < uint2(16u>>m)))
        out[(m*256+p.y)*12+i]=src.t[i].read(xy,m).x;
}
)";
static id<MTLTexture> tex() {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                width:16
                                                               height:16
                                                            mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.mipmapLevelCount = 4;
    d.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    auto t = [dev newTextureWithDescriptor:d];
    uint32_t clear[256] = {};
    for (unsigned m = 0; m < 4; m++) {
        unsigned w = 16 >> m;
        [t replaceRegion:MTLRegionMake2D(0, 0, w, w) mipmapLevel:m withBytes:clear bytesPerRow:w * 4];
    }
    return t;
}
static unsigned fails, total;
static bool run(bool indirect) {
    NSError *err = nil;
    auto opts = [MTLCompileOptions new];
    opts.preprocessorMacros = @{@"INDIRECT" : @(indirect ? 1 : 0)};
    lib = [dev newLibraryWithSource:shader options:opts error:&err];
    if (!lib) {
        NSLog(@"shader %@", err);
        return false;
    }
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto pso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!pso) {
        NSLog(@"pso %@", err);
        return false;
    }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:16
                                                                height:16
                                                             mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    auto out = [dev newTextureWithDescriptor:td];
    auto fn = [lib newFunctionWithName:@"cs"];
    auto cp = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!cp) {
        NSLog(@"cp %@", err);
        return false;
    }
    auto vr = [lib newFunctionWithName:@"verify"];
    auto verify = [dev newComputePipelineStateWithFunction:vr error:&err];
    if (!verify) {
        NSLog(@"readback %@", err);
        return false;
    }
    for (unsigned which = 0; which <= 4; which++)
        @autoreleasepool {
            id<MTLTexture> ts[12];
            for (auto &t : ts) {
                t = tex();
                if (!t)
                    return false;
            }
            auto cb = [queue commandBuffer];
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            auto a = pass.colorAttachments[0];
            a.texture = out;
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            auto e = [cb renderCommandEncoderWithDescriptor:pass];
            [e setRenderPipelineState:pso];
            uint32_t vs[] = {10, which}, fs[] = {60, which};
            [e setVertexBytes:vs length:sizeof(vs) atIndex:0];
            [e setFragmentBytes:fs length:sizeof(fs) atIndex:0];
            id<MTLBuffer> bufs[3];
            if (!indirect)
                for (unsigned i = 0; i < 4; i++) {
                    [e setVertexTexture:ts[i] atIndex:i + 1];
                    [e setFragmentTexture:ts[i + 4] atIndex:i + 1];
                }
            if (indirect)
                for (unsigned stage = 0; stage < 3; stage++) {
                    auto ae = [(stage == 0   ? pd.vertexFunction
                                : stage == 1 ? pd.fragmentFunction
                                             : fn) newArgumentEncoderWithBufferIndex:1];
                    if (!ae || ae.encodedLength < 32) {
                        printf("encoder fail %u %lu\n", stage, (unsigned long)ae.encodedLength);
                        return false;
                    }
                    bufs[stage] = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
                    [ae setArgumentBuffer:bufs[stage] offset:0];
                    for (unsigned i = 0; i < 4; i++) {
                        auto t = ts[stage * 4 + i];
                        [ae setTexture:t atIndex:i];
                        if (stage < 2)
                            [e useResource:t
                                     usage:MTLResourceUsageWrite
                                    stages:stage == 0 ? MTLRenderStageVertex : MTLRenderStageFragment];
                    }
                }
            if (indirect) {
                [e setVertexBuffer:bufs[0] offset:0 atIndex:1];
                [e setFragmentBuffer:bufs[1] offset:0 atIndex:1];
            }
            [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:256];
            [e endEncoding];
            if (indirect) {
                auto ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:cp];
                uint32_t cs[] = {110, which};
                [ce setBytes:cs length:sizeof(cs) atIndex:0];
                [ce setBuffer:bufs[2] offset:0 atIndex:1];
                for (unsigned i = 8; i < 12; i++)
                    [ce useResource:ts[i] usage:MTLResourceUsageWrite];
                [ce dispatchThreads:MTLSizeMake(16, 16, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [ce endEncoding];
            }
            const unsigned count = indirect ? 12 : 8;
            auto reader = [vr newArgumentEncoderWithBufferIndex:1];
            if (!reader || reader.encodedLength < 12 * 8)
                return false;
            auto ids = [dev newBufferWithLength:reader.encodedLength options:MTLResourceStorageModeShared];
            [reader setArgumentBuffer:ids offset:0];
            auto pixelsGPU = [dev newBufferWithLength:4 * 256 * 12 * sizeof(uint32_t)
                                              options:MTLResourceStorageModeShared];
            if (!pixelsGPU || !ids)
                return false;
            memset(pixelsGPU.contents, 0xff, pixelsGPU.length);
            auto v = [cb computeCommandEncoder];
            [v setComputePipelineState:verify];
            for (unsigned i = 0; i < 12; i++) {
                [reader setTexture:ts[i] atIndex:i];
                [v useResource:ts[i] usage:MTLResourceUsageRead];
            }
            [v setBuffer:pixelsGPU offset:0 atIndex:0];
            [v setBuffer:ids offset:0 atIndex:1];
            [v dispatchThreads:MTLSizeMake(count, 256, 4) threadsPerThreadgroup:MTLSizeMake(count, 4, 1)];
            [v endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"cb %@", cb.error);
                return false;
            }
            for (unsigned i = 0; i < count; i++) {
                unsigned bad = 0, readBad = 0;
                uint32_t first[4] = {};
                for (unsigned m = 0; m < 4; m++) {
                    unsigned w = 16 >> m;
                    uint32_t pixels[256] = {};
                    [ts[i] getBytes:pixels bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, w) mipmapLevel:m];
                    first[m] = pixels[0];
                    for (unsigned y = 0; y < w; y++)
                        for (unsigned x = 0; x < w; x++) {
                            auto expected = (which == 4 ? (x + y) % 4 : which) == m ? (i < 4   ? 10
                                                                                       : i < 8 ? 60
                                                                                               : 110) +
                                                                                          8 * (i % 4) + m
                                                                                    : 0;
                            bad += pixels[y * w + x] != expected;
                            readBad +=
                                ((uint32_t *)pixelsGPU.contents)[(m * 256 + y * 16 + x) * 12 + i] != expected;
                        }
                }
                if (bad || readBad)
                    printf("FAIL argbuf=%d level=%u %s %u first=%u,%u,%u,%u cpu=%u gpu=%u\n", indirect, which,
                           i < 4   ? "vs"
                           : i < 8 ? "fs"
                                   : "cs",
                           i % 4, first[0], first[1], first[2], first[3], bad, readBad);
                fails += (bad || readBad);
                total++;
            }
        }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        if (!queue || !run(false) || !run(true))
            return 2;
        printf("%u cases %u failed\n", total, fails);
        return fails ? 1 : 0;
    }
}
