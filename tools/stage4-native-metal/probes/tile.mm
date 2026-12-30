// SPDX-License-Identifier: MIT
// Exercise imageblocks, persistent tile memory, render ordering and partial tiles.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Data { half4 a [[color(0)]]; float4 b [[color(1)]]; };
vertex float4 v(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
fragment Data paint(constant uint &value [[buffer(0)]]) {
 return {half4(float(value)/255.f,0,0,1),float4(0,0,1,1)};
}
fragment Data post(half4 c [[color(0)]], float4 d [[color(1)]],
                      ushort2 p [[pixel_position_in_tile]], constant uint &k [[buffer(1)]]) {
    return {c+half4(float(k)/255.f,float(p.x)/255.f,31.f/255.f,0),float4(1-d.xyz,1)};
}
kernel void tint(imageblock<Data,imageblock_layout_implicit> pixels,
 ushort2 lid [[thread_position_in_threadgroup]],uint2 gid [[threadgroup_position_in_grid]],
 device uint4* values [[buffer(0)]], constant uint &value [[buffer(1)]],
 texture2d<uint, access::read> blue [[texture(127)]]) {
 ushort2 step=ushort2(16);
 if (value > 255) step = ushort2(8);
 for(ushort y=lid.y;y<16;y+=step.y) for(ushort x=lid.x;x<16;x+=step.x){
    ushort2 xy=ushort2(x,y);
    Data v=pixels.read(xy);
    v.a.xy+=half2(float(value&255)/255.f, float(x)/255.f);
    v.a.z+=half(float(blue.read(uint2(0)).r)/255.f);
    v.b.xyz=1-v.b.xyz;
    pixels.write(v,xy);
 }
 if(all(lid==0))values[gid.x+3*gid.y]=uint4(pixels.get_width(), pixels.get_height(),gid);
}

struct Small {
 float a [[color(0)]];
 uint b [[color(1)]];
 half2 c [[color(2)]];
 int4 d [[color(3)]];
};
kernel void fill(imageblock<Small,imageblock_layout_implicit> pixels,ushort2 lid [[thread_position_in_threadgroup]]){
 Small v=pixels.read(lid);
 v.a+=0.5;
 v.b+=5;
 v.c+=half2(0.25,0.75);
 v.d-=int4(1,3,5,7);
 pixels.write(v,lid);
}
fragment uint4 coords(uint2 a [[pixel_position_in_tile]],uint2 b [[pixels_per_tile]],uint index [[tile_index]]){
    return uint4(a,b.x|(b.y<<16),index);
}
struct Payload { half4 color; uint index; float scale; };
kernel void seed(imageblock<Payload,imageblock_layout_explicit> block, ushort2 lid [[thread_position_in_threadgroup]],
 uint2 pos [[thread_position_in_grid]], constant uint &base [[buffer(30)]]) {
 auto p=block.data(lid);
 p->color=half4(half(pos.x),half(pos.y),0.25h,1.0h);
 p->index=base+pos.y*64+pos.x;
 p->scale=2.0;
}
kernel void consume(imageblock<Payload,imageblock_layout_explicit> block, ushort2 lid [[thread_position_in_threadgroup]],
 uint2 pos [[thread_position_in_grid]], device uint4 *output [[buffer(0)]]) {
 auto self=block.data(lid);
 self->scale=3.0+float(lid.y);
 threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
 auto p=block.data(ushort2(lid.y,lid.x));
 output[pos.x+48*pos.y]=uint4(uint2(p->color.xy),p->index,uint(p->scale));
}
kernel void check_slot(device uint *observed [[buffer(29)]], constant uint &token [[buffer(30)]]) {
    observed[0]=token;
}
kernel void swap_payload(imageblock<Payload,imageblock_layout_explicit> block,
 ushort2 lid [[thread_position_in_threadgroup]],uint2 pos [[thread_position_in_grid]],
 device uint4 *dest [[buffer(0)]],constant uint &extra [[buffer(30)]]) {
 auto p=block.data(lid);
 p->index=pos.y*64+pos.x+extra;
 p->color=half4(half(pos.x),half(pos.y),2.5,1);
 threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
 auto at=block.data(ushort2(lid.y,lid.x));
 dest[pos.y*48+pos.x]=uint4(uint2(at->color.xy),at->index,block.get_width()*block.get_height());
}
struct FI {
 half4 color [[raster_order_group(0)]];
 uint index [[user(id),raster_order_group(0)]];
 float scale [[raster_order_group(0)]];
};
struct Output {half4 pixel [[color(0)]];FI data [[imageblock_data(FI)]];};
struct Partial { float scale; uint serial [[user(id)]]; };
struct Updated { half4 pixel [[color(0)]]; Partial data [[imageblock_data(FI)]]; };
fragment Output initialize(float4 p [[position]],constant uint &base [[buffer(0)]]) {
 Output o;
 o.pixel=half4(0,0,0,1);
 o.data.color=half4(half(uint(p.x)),half(uint(p.y)),0,1);
 o.data.index=base+uint(p.x)+64*uint(p.y);
 o.data.scale=1;
 return o;
}
fragment Updated increment(Partial old [[imageblock_data(FI)]], constant uint &amount [[buffer(1)]]) {
 Updated o;
 o.data.serial=old.serial+amount;
 o.data.scale=old.scale+1;
 o.pixel=half4(o.data.serial&255,old.scale,0,255)/255.h;
 return o;
}
fragment half4 read_values(FI data [[imageblock_data(FI)]]) {
 return half4(data.color.xy,half(data.index&255),half(data.scale))/255.h;
}
kernel void snapshot(imageblock<FI,imageblock_layout_explicit> block,ushort2 lid [[thread_position_in_threadgroup]],
 uint2 p [[thread_position_in_grid]], device uint4 *dst [[buffer(0)]]) {
 if(p.x>=37||p.y>=29)return;
 auto a=block.data(lid);
 dst[p.x+p.y*37]=uint4(uint2(a->color.xy),a->index,uint(a->scale));
}
kernel void first(threadgroup uint *v [[threadgroup(1)]], threadgroup atomic_uint *n [[threadgroup(4)]],
                  uint i [[thread_index_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]],
                  device uint *out [[buffer(1)]]) {
    if (!i) atomic_store_explicit(n, 0, memory_order_relaxed);
    v[i] = g.x + 10 * g.y + i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(n, 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!i) out[g.x + 3 * g.y] = v[255] + atomic_load_explicit(n, memory_order_relaxed);
}
fragment uint4 readit(threadgroup uint *v [[threadgroup(0)]], threadgroup uint *n [[threadgroup(4)]],
                      uint2 p [[pixel_position_in_tile]], uint ti [[tile_index]]) {
    return uint4(v[p.y * 16 + p.x], *n, p.y, ti);
}

kernel void advance(threadgroup uint *v [[threadgroup(3)]], threadgroup uint *w [[threadgroup(2)]],
                    uint i [[thread_index_in_threadgroup]]) {
    w[i] = v[255 - i] + 2000;
}
)";
static bool test(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, int mode, bool fragment = false) {
    constexpr int W = 37, H = 25;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [lib newFunctionWithName:@"v"];
    r.fragmentFunction = [lib newFunctionWithName:@"paint"];
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [lib newFunctionWithName:(fragment ? @"post" : @"tint")];
    t.rasterSampleCount = 1;
    t.threadgroupSizeMatchesTileSize = mode < 4;
    for (int i = 0; i < 2; ++i) {
        auto fmt = i ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatRGBA8Unorm;
        r.colorAttachments[i].pixelFormat = fmt;
        t.colorAttachments[i].pixelFormat = fmt;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto a = p.colorAttachments[i];
        a.texture = [d newTextureWithDescriptor:td];
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0, 0, 0, 1);
    }
    NSError *err = nil;
    auto draw = [d newRenderPipelineStateWithDescriptor:r error:&err];
    __block id<MTLRenderPipelineState> tile = nil;
    if (mode == 3) {
        dispatch_semaphore_t ready = dispatch_semaphore_create(0);
        __block MTLRenderPipelineReflection *bindings = nil;
        [d newRenderPipelineStateWithTileDescriptor:t
                                            options:MTLPipelineOptionBindingInfo
                                  completionHandler:^(id<MTLRenderPipelineState> state,
                                                      MTLRenderPipelineReflection *info, NSError *error) {
                                      if (error)
                                          NSLog(@"asynchronous tile pipeline %@", error);
                                      tile = state;
                                      bindings = info;
                                      dispatch_semaphore_signal(ready);
                                  }];
        if (dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC)))
            return false;
        unsigned mask = 0;
        for (id<MTLBinding> b in bindings.tileBindings) {
            if (b.type == MTLBindingTypeBuffer && b.index < 2)
                mask |= 1u << b.index;
            if (b.type == MTLBindingTypeTexture && b.index == 127)
                mask |= 4;
            if (b.type == MTLBindingTypeImageblock && b.index == 0 && b.isUsed &&
                [b.name isEqualToString:@"pixels"])
                mask |= 8;
            if (b.type == MTLBindingTypeTexture && b.index != 127)
                return false;
        }
        if (bindings.tileBindings.count != (fragment ? 1 : 4) || mask != (fragment ? 2u : 15u))
            return false;
    } else {
        tile = [d newRenderPipelineStateWithTileDescriptor:t
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
    }
    if (!draw || !tile || tile.threadgroupSizeMatchesTileSize != (mode < 4) ||
        tile.maxTotalThreadsPerThreadgroup < (mode < 4 ? 256 : 64)) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:1
                                                                height:1
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    auto blue = [d newTextureWithDescriptor:td];
    const uint32_t channel = 31;
    [blue replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&channel bytesPerRow:4];
    auto out = [d newBufferWithLength:6 * 16 options:MTLResourceStorageModeShared];
    memset(out.contents, 0xff, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    unsigned value = 81;
    if (mode) {
        [e setRenderPipelineState:draw];
        [e setFragmentBytes:&value length:4 atIndex:0];
        [e setScissorRect:MTLScissorRect{3, 1, 25, 12}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    if (mode == 2) {
        // The backend can batch this indexed draw until its next state change.
        // It must not execute after the first tile dispatch.
        uint16_t indices[3] = {0, 1, 2};
        auto ib = [d newBufferWithBytes:indices length:sizeof(indices) options:0];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                      indexCount:3
                       indexType:MTLIndexTypeUInt16
                     indexBuffer:ib
               indexBufferOffset:0];
    }
    [e setRenderPipelineState:tile];
    if (!fragment) {
        [e setTileTexture:blue atIndex:127];
        [e setTileBuffer:out offset:0 atIndex:0];
    }
    for (int i = 0; i < (mode == 2 ? 2 : 1); i++) {
        unsigned add = i ? 13 : 41;
        if (mode == 4)
            add += 256;
        [e setTileBytes:&add length:4 atIndex:1];
        [e dispatchThreadsPerTile:MTLSizeMake(mode == 4 ? 8 : 16, mode == 4 ? 8 : 16, 1)];
    }
    if (mode == 3) {
        [e setRenderPipelineState:draw];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    unsigned tw = e.tileWidth, th = e.tileHeight;
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    int bad = 0;
    auto stats = (uint32_t *)out.contents;
    for (int i = 0; !fragment && i < 6; i++) {
        auto s = stats + 4 * i;
        if (s[0] != 16 || s[1] != 16 || s[2] != i % 3 || s[3] != i / 3) {
            if (!bad++)
                printf("group %d got %u %u %u %u\n", i, s[0], s[1], s[2], s[3]);
        }
    }
    for (int i = 0; i < 2; i++) {
        uint8_t bytes[H][W][4];
        [p.colorAttachments[i].texture getBytes:bytes
                                    bytesPerRow:W * 4
                                     fromRegion:MTLRegionMake2D(0, 0, W, H)
                                    mipmapLevel:0];
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                bool painted = mode && x >= 3 && x < 28 && y >= 1 && y < 13;
                int n = mode == 2 ? 2 : mode == 3 && painted ? 0 : 1;
                int want[4] = {painted * 81 + (n == 2 ? 54 : n * 41), n * (x % 16), n * 31, 255};
                if (i) {
                    want[0] = painted ? 255 : 0;
                    want[1] = want[2] = 0;
                    if (n == 1)
                        for (int j = 0; j < 3; j++)
                            want[j] = 255 - want[j];
                }
                for (int j = 0; j < 4; j++)
                    if (abs(int(bytes[y][x][j]) - want[j]) > 1) {
                        if (bad++ < 3)
                            printf("target %d (%d,%d) ch%d %d expected %d\n", i, x, y, j, bytes[y][x][j], want[j]);
                    }
            }
    }
    printf("tile %s mode=%d dim=%ux%u mismatches=%d\n", fragment ? "fragment" : "kernel", mode, tw, th, bad);
    return !bad && tw == 16 && th == 16;
}
static bool smallFormats(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    constexpr int W = 17, H = 31;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [lib newFunctionWithName:@"fill"];
    t.rasterSampleCount = 1;
    t.threadgroupSizeMatchesTileSize = YES;
    MTLPixelFormat fmts[] = {MTLPixelFormatR32Float, MTLPixelFormatR32Uint, MTLPixelFormatRG16Float,
                             MTLPixelFormatRGBA8Sint};
    for (int i = 0; i < 4; ++i) {
        auto fmt = fmts[i];
        t.colorAttachments[i].pixelFormat = fmt;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto a = p.colorAttachments[i];
        a.texture = [d newTextureWithDescriptor:td];
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0, 0, 0, 0);
    }
    NSError *err = nil;
    auto tile = [d newRenderPipelineStateWithTileDescriptor:t
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
    if (!tile) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:tile];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    int bad = 0;
    // IEEE float 0.5, unsigned 5, binary16 pair (0.25,0.75), int8 (-1,-3,-5,-7).
    uint32_t expected[] = {0x3f000000, 5, 0x3a003400, 0xf9fbfdff};
    for (int i = 0; i < 4; i++) {
        uint32_t bytes[H][W];
        [p.colorAttachments[i].texture getBytes:bytes
                                    bytesPerRow:W * 4
                                     fromRegion:MTLRegionMake2D(0, 0, W, H)
                                    mipmapLevel:0];
        int hits = 0;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if (bytes[y][x] != expected[i]) {
                    if (!hits++)
                        printf("target %d (%d,%d) %08x expected %08x\n", i, x, y, bytes[y][x], expected[i]);
                }
        bad += hits;
    }
    printf("tile mixed channels mismatches=%d\n", bad);
    return !bad;
}
static bool addresses(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, int tw, int th) {
    constexpr int W = 73, H = 53;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = tw;
    p.tileHeight = th;
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [lib newFunctionWithName:@"v"];
    r.fragmentFunction = [lib newFunctionWithName:@"coords"];
    auto fmt = MTLPixelFormatRGBA32Uint;
    r.colorAttachments[0].pixelFormat = fmt;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionDontCare;
    a.storeAction = MTLStoreActionStore;
    NSError *err = nil;
    auto draw = [d newRenderPipelineStateWithDescriptor:r error:&err];
    if (!draw) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:draw];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    unsigned width = e.tileWidth, height = e.tileHeight;
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    uint32_t bytes[H][W][4];
    [a.texture getBytes:bytes bytesPerRow:W * 16 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    printf("actual %u %u\n", width, height);
    if (!width || !height || (tw && width != tw) || (th && height != th))
        return false;
    int bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = bytes[y][x];
            if (v[0] != x % width || v[1] != y % height || v[2] != (width | (height << 16)) ||
                v[3] != x / width + (y / height) * ((W + width - 1) / width))
                bad++;
        }
    printf("tile coordinates mismatches=%d\n", bad);
    return !bad;
}
static bool explicitTiles(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    const int W = 48, H = 32;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto fmt = MTLPixelFormatRGBA8Unorm;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionDontCare;
    a.storeAction = MTLStoreActionDontCare;
    auto make = [&](NSString *name) {
        auto t = [MTLTileRenderPipelineDescriptor new];
        t.tileFunction = [lib newFunctionWithName:name];
        t.rasterSampleCount = 1;
        t.threadgroupSizeMatchesTileSize = YES;
        t.colorAttachments[0].pixelFormat = fmt;
        NSError *err = nil;
        auto tile = [d newRenderPipelineStateWithTileDescriptor:t
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&err];
        if (!tile)
            NSLog(@"pipeline %@", err);
        return tile;
    };
    auto seed = make(@"seed"), consume = make(@"consume");
    if (!seed || !consume)
        return false;
    p.imageblockSampleLength = MAX(seed.imageblockSampleLength, consume.imageblockSampleLength);
    printf("explicit sample length=%lu memory=%lu\n", p.imageblockSampleLength,
           [seed imageblockMemoryLengthForDimensions:MTLSizeMake(16, 16, 1)]);
    if (p.imageblockSampleLength < sizeof(uint32_t) * 4 ||
        [seed imageblockMemoryLengthForDimensions:MTLSizeMake(16, 16, 1)] != p.imageblockSampleLength * 256)
        return false;
    auto dst = [d newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
    memset(dst.contents, 0, dst.length);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    unsigned base = 4321;
    [e setRenderPipelineState:seed];
    [e setTileBytes:&base length:4 atIndex:30];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e setRenderPipelineState:consume];
    [e setTileBuffer:dst offset:0 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    int bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = (const uint32_t *)dst.contents + (x + y * W) * 4;
            unsigned rx = (x & ~15u) + (y & 15), ry = (y & ~15u) + (x & 15);
            if (v[0] != rx || v[1] != ry || v[2] != base + 64 * ry + rx || v[3] != 3 + (x & 15)) {
                if (bad++ < 3)
                    printf("pixel %u,%u got %u %u %u %u expected %u %u %u %u\n", x, y, v[0], v[1], v[2], v[3], rx,
                           ry, base + 64 * ry + rx, 3 + (x & 15));
            }
        }
    printf("explicit mismatches=%d\n", bad);
    return !bad;
}
static bool explicitCompute(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, unsigned side) {
    const int W = 48, H = 32;
    NSError *err = nil;
    auto pipeline = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"swap_payload"] error:&err];
    if (!pipeline) {
        NSLog(@"compute %@", err);
        return false;
    }
    auto n = [pipeline imageblockMemoryLengthForDimensions:MTLSizeMake(side, side, 1)];
    printf("compute explicit %u x %u memory=%lu\n", side, side, n);
    if (n != 16 * side * side)
        return false;
    auto dst = [d newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
    memset(dst.contents, 0, dst.length);
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipeline];
    [e setImageblockWidth:side height:side];
    [e setBuffer:dst offset:0 atIndex:0];
    // The following pipeline uses the temporary slot as a public binding.
    // Reuse it without rebinding, including the inline value at index 30.
    auto check = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"check_slot"] error:&err];
    if (!check)
        return false;
    auto marker = [d newBufferWithLength:4 options:MTLResourceStorageModeShared];
    *(uint32_t *)marker.contents = 0;
    [e setBuffer:marker offset:0 atIndex:29];
    unsigned base = 1234;
    [e setBytes:&base length:4 atIndex:30];
    [e dispatchThreadgroups:MTLSizeMake(W / side, H / side, 1) threadsPerThreadgroup:MTLSizeMake(side, side, 1)];
    [e setComputePipelineState:check];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    int bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = (const uint32_t *)dst.contents + (x + y * W) * 4;
            unsigned rx = x - x % side + y % side, ry = y - y % side + x % side;
            if (v[0] != rx || v[1] != ry || v[2] != base + 64 * ry + rx || v[3] != side * side) {
                if (bad++ < 3)
                    printf("compute %u,%u got %u %u %u %u\n", x, y, v[0], v[1], v[2], v[3]);
            }
        }
    if (*(uint32_t *)marker.contents != base) {
        printf("buffer 29 was not restored after compute imageblock\n");
        ++bad;
    }
    printf("compute explicit mismatches=%d\n", bad);
    return !bad;
}
static bool fragmentIB(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, int mode) {
    const int W = 37, H = 29;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto fmt = MTLPixelFormatRGBA8Unorm;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionClear;
    a.storeAction = MTLStoreActionStore;
    auto make = [&](NSString *name, bool tile) {
        NSError *error = nil;
        id<MTLRenderPipelineState> state = nil;
        auto f = [lib newFunctionWithName:name];
        if (tile) {
            auto t = [MTLTileRenderPipelineDescriptor new];
            t.tileFunction = f;
            t.rasterSampleCount = 1;
            t.threadgroupSizeMatchesTileSize = YES;
            t.colorAttachments[0].pixelFormat = fmt;
            state = [d newRenderPipelineStateWithTileDescriptor:t
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&error];
        } else {
            auto r = [MTLRenderPipelineDescriptor new];
            r.vertexFunction = [lib newFunctionWithName:@"v"];
            r.fragmentFunction = f;
            r.colorAttachments[0].pixelFormat = fmt;
            state = [d newRenderPipelineStateWithDescriptor:r error:&error];
        }
        if (!state)
            NSLog(@"%@ %@", name, error);
        return state;
    };
    auto init = make(@"initialize", false), inc = make(@"increment", mode == 2), snap = make(@"snapshot", true),
         last = make(@"read_values", false);
    if (!init || !inc || !snap || !last)
        return false;
    printf("lengths %lu %lu %lu %lu\n", init.imageblockSampleLength, inc.imageblockSampleLength,
           snap.imageblockSampleLength, last.imageblockSampleLength);
    p.imageblockSampleLength = MAX(MAX(init.imageblockSampleLength, inc.imageblockSampleLength),
                                   MAX(last.imageblockSampleLength, snap.imageblockSampleLength));
    if (init.imageblockSampleLength < 16 || init.imageblockSampleLength != last.imageblockSampleLength ||
        inc.imageblockSampleLength != init.imageblockSampleLength ||
        snap.imageblockSampleLength != inc.imageblockSampleLength)
        return false;
    auto out = [d newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
    memset(out.contents, 0, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    unsigned base = 1256, delta = 17;
    [e setRenderPipelineState:init];
    [e setFragmentBytes:&base length:4 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (mode == 1 || mode == 3) {
        [e setRenderPipelineState:inc];
        [e setScissorRect:MTLScissorRect{2, 4, 26, 16}];
        [e setFragmentBytes:&delta length:4 atIndex:1];
        if (mode == 3)
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:9];
        else
            for (int t = 0; t < 3; t++)
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e setScissorRect:MTLScissorRect{0, 0, W, H}];
    } else if (mode == 2) {
        [e setRenderPipelineState:inc];
        [e setTileBytes:&delta length:4 atIndex:1];
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    }
    [e setRenderPipelineState:snap];
    [e setTileBuffer:out offset:0 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e setRenderPipelineState:last];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    unsigned char bytes[H][W][4];
    [a.texture getBytes:bytes bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    int bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = (const uint32_t *)out.contents + (x + y * W) * 4;
            unsigned n = mode == 2                                                          ? 1
                         : (mode == 1 || mode == 3) && x >= 2 && x < 28 && y >= 4 && y < 20 ? (mode == 3 ? 9 : 3)
                                                                                            : 0;
            unsigned expected[] = {x, y, base + x + 64 * y + delta * n, 1 + n};
            for (unsigned i = 0; i < 4; i++)
                if (v[i] != expected[i] || bytes[y][x][i] != (expected[i] & 255)) {
                    if (bad++ < 4)
                        printf("mode %d pixel %u,%u ch%u kernel %u fragment %u want %u\n", mode, x, y, i, v[i],
                               bytes[y][x][i], expected[i]);
                }
        }
    printf("explicit fragments mode %d mismatch %d\n", mode, bad);
    return !bad;
}
static bool checkGroups(id<MTLBuffer> buf) {
    auto values = static_cast<const uint32_t *>(buf.contents);
    for (unsigned i = 0; i < 6; i++)
        if (values[i] != 511 + i % 3 + 10 * (i / 3)) {
            printf("group %u got %u want %u\n", i, values[i], 511 + i % 3 + 10 * (i / 3));
            return false;
        }
    return true;
}
// Use precisely the same MTLFunction on both sides of the tile test.
// Its ordinary compute pipeline must still use dynamic shared memory.
static bool ordinary(id<MTLDevice> d, id<MTLFunction> first, id<MTLCommandQueue> q) {
    NSError *err = nil;
    auto pipe = [d newComputePipelineStateWithFunction:first error:&err];
    if (!pipe) {
        NSLog(@"compute %@", err);
        return false;
    }
    auto buf = [d newBufferWithLength:6 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!buf)
        return false;
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setBuffer:buf offset:0 atIndex:1];
    [e setThreadgroupMemoryLength:1024 atIndex:1];
    [e setThreadgroupMemoryLength:16 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(3, 2, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"compute %@", cb.error);
        return false;
    }
    return checkGroups(buf);
}
static bool persistent(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLFunction> first, id<MTLCommandQueue> q,
                       int mode) {
    constexpr int W = 37, H = 29;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    p.threadgroupMemoryLength = 2304;
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [lib newFunctionWithName:@"v"];
    r.fragmentFunction = [lib newFunctionWithName:@"readit"];
    auto fmt = MTLPixelFormatRGBA32Uint;
    r.colorAttachments[0].pixelFormat = fmt;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionDontCare;
    a.storeAction = MTLStoreActionStore;
    NSError *err = nil;
    auto draw = [d newRenderPipelineStateWithDescriptor:r error:&err];
    if (!draw) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.rasterSampleCount = 1;
    t.threadgroupSizeMatchesTileSize = YES;
    t.colorAttachments[0].pixelFormat = fmt;
    t.tileFunction = first;
    auto seed = [d newRenderPipelineStateWithTileDescriptor:t
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
    if (!seed) {
        NSLog(@"seed %@", err);
        return false;
    }
    t.tileFunction = [lib newFunctionWithName:@"advance"];
    auto advance = [d newRenderPipelineStateWithTileDescriptor:t
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&err];
    if (!advance) {
        NSLog(@"advance %@", err);
        return false;
    }
    t.tileFunction = r.fragmentFunction;
    auto show = [d newRenderPipelineStateWithTileDescriptor:t
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
    if (!show) {
        NSLog(@"show %@", err);
        return false;
    }
    auto buf = [d newBufferWithLength:6 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!buf)
        return false;
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:seed];
    [e setTileBuffer:buf offset:0 atIndex:1];
    [e setThreadgroupMemoryLength:1024 offset:128 atIndex:1];
    [e setThreadgroupMemoryLength:16 offset:0 atIndex:4];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    if (mode) {
        [e setRenderPipelineState:advance];
        [e setThreadgroupMemoryLength:1024 offset:128 atIndex:3];
        [e setThreadgroupMemoryLength:1024 offset:1152 atIndex:2];
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    }
    [e setRenderPipelineState:mode == 2 ? show : draw];
    [e setThreadgroupMemoryLength:1024 offset:mode ? 1152 : 128 atIndex:0];
    if (mode == 2)
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    else {
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (mode == 3) {
            [e setRenderPipelineState:advance];
            [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
            [e setRenderPipelineState:draw];
            [e setScissorRect:(MTLScissorRect){13, 0, W - 13, H}];
            [e setThreadgroupMemoryLength:1024 offset:128 atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    uint32_t bytes[H][W][4];
    [a.texture getBytes:bytes bytesPerRow:W * 16 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    int bad = 0;
    if (!checkGroups(buf))
        return false;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = bytes[y][x];
            unsigned lane = y % 16 * 16 + x % 16;
            unsigned want = x / 16 + 10 * (y / 16) + ((mode && (mode != 3 || x < 13)) ? 2255 - lane : lane);
            if (v[0] != want || v[1] != 256 || v[2] != y % 16 || v[3] != x / 16 + 3 * (y / 16)) {
                if (bad++ < 3)
                    printf("pixel %u,%u got %u %u %u %u want %u 256 %u %u\n", x, y, v[0], v[1], v[2], v[3], want,
                           y % 16, x / 16 + 3 * (y / 16));
            }
        }
    printf("persistent tile mode %d mismatches=%d\n", mode, bad);
    return !bad;
}
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        auto q = [d newCommandQueue];
        NSError *err = nil;
        auto lib = [d newLibraryWithSource:source options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 1;
        }
        auto first = [lib newFunctionWithName:@"first"];
        int ok = ordinary(d, first, q);
        for (int mode = 0; mode < 4; mode++)
            ok += persistent(d, lib, first, q, mode);
        ok += ordinary(d, first, q);
        for (int mode = 0; mode < 4; ++mode)
            ok += fragmentIB(d, lib, q, mode);
        ok += explicitTiles(d, lib, q);
        ok += explicitCompute(d, lib, q, 16);
        ok += explicitCompute(d, lib, q, 8);
        for (int i = 0; i < 5; i++)
            @autoreleasepool {
                ok += test(d, lib, q, i);
            }
        for (int i = 0; i < 4; i++)
            @autoreleasepool {
                ok += test(d, lib, q, i, true);
            }
        ok += smallFormats(d, lib, q);
        ok += addresses(d, lib, q, 16, 16);
        ok += addresses(d, lib, q, 0, 0);
        printf("tile %s %d/25\n", d.name.UTF8String, ok);
        printf("%d cases, %d failures\n", 25, 25 - ok);
        return ok == 25 ? 0 : 1;
    }
}
