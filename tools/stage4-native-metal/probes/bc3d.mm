// SPDX-License-Identifier: MIT
// Decode the same BC blocks as a volume and as independent 2D arrays per mip.
// Check the halfway samples along Z, the mip extents and the raw block round trip.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

@interface NSObject (BC3D)
- (BOOL)supports3DBCTextures;
@end
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pso, flat;
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Pixel{float4 direct,reference,linear,slice0,slice1;};
kernel void decode(texture3d<float> t [[texture(0)]],texture2d_array<float> a [[texture(1)]],
                   constant uint4& args [[buffer(0)]],device Pixel* out [[buffer(1)]],
                   uint3 p [[thread_position_in_grid]]){
    constexpr sampler s(coord::normalized,filter::linear,mip_filter::nearest,address::clamp_to_edge);
    uint m=args.w;
    uint3 size=uint3(t.get_width(m),t.get_height(m),t.get_depth(m));
    if(any(size!=args.xyz))return;
    uint k=(p.z*size.y+p.y)*size.x+p.x;
    float3 uvw=(float3(p)+float3(.5f,.5f,1.f))/float3(size);
    out[k].direct=t.read(p,m);
    out[k].reference=a.read(p.xy,p.z);
    out[k].linear=t.sample(s,uvw,level(m));
    // Filter each slice at the same XY location so rounding XY to 8 bits
    // does not overwhelm the Z comparison on high-contrast BC6H blocks.
    out[k].slice0=a.sample(s,uvw.xy,p.z,level(0));
    out[k].slice1=a.sample(s,uvw.xy,min(p.z+1,size.z-1),level(0));
}
kernel void decodePlane(texture2d<float> t [[texture(0)]],texture2d_array<float> a [[texture(1)]],
                        constant uint4& args [[buffer(0)]],device Pixel* out [[buffer(1)]],
                        uint2 p [[thread_position_in_grid]]){
    uint m=args.w;
    if(t.get_width(m)!=args.x || t.get_height(m)!=args.y)return;
    uint k=p.y*args.x+p.x;
    float4 pixel=t.read(p,m);
    float4 expected=a.read(p,0);
    out[k]=Pixel{pixel,expected,pixel,expected,expected};
}
)";
struct Pixel {
    float direct[4], reference[4], linear[4], slice0[4], slice1[4];
};
struct Level {
    unsigned w, h, d, m, row, image, offset, first;
};
enum Path { Shared, Private, Heap, Copy };
static bool run(MTLPixelFormat fmt, Path path, unsigned levels, unsigned w, unsigned h, unsigned depth,
                bool views = false, bool plane = false) {
    auto desc = [MTLTextureDescriptor new];
    desc.textureType = plane ? MTLTextureType2D : MTLTextureType3D;
    desc.pixelFormat = fmt;
    desc.width = w;
    desc.height = h;
    desc.depth = depth;
    desc.mipmapLevelCount = levels;
    desc.storageMode = path == Shared ? MTLStorageModeShared : MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> volume = nil;
    if (path == Heap) {
        auto size = [dev heapTextureSizeAndAlignWithDescriptor:desc];
        auto hd = [MTLHeapDescriptor new];
        hd.size = size.size + size.align;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
        volume = [[dev newHeapWithDescriptor:hd] newTextureWithDescriptor:desc];
    } else
        volume = [dev newTextureWithDescriptor:desc];
    if (!volume)
        return false;
    unsigned bytes = (fmt == MTLPixelFormatBC1_RGBA || fmt == MTLPixelFormatBC1_RGBA_sRGB ||
                      fmt == MTLPixelFormatBC4_RUnorm || fmt == MTLPixelFormatBC4_RSnorm)
                         ? 8
                         : 16;
    const bool uncompressed = fmt < MTLPixelFormatBC1_RGBA;
    if (uncompressed)
        bytes = fmt == MTLPixelFormatR8Unorm       ? 1
                : fmt == MTLPixelFormatRG8Unorm    ? 2
                : fmt == MTLPixelFormatRGBA16Unorm ? 8
                                                   : 4;
    std::vector<Level> layout;
    unsigned total = 0, texels = 0;
    for (unsigned m = 0; m < levels; m++) {
        unsigned row = ((w + 3) / 4) * bytes, image = row * ((h + 3) / 4);
        if (uncompressed) {
            row = w * bytes;
            image = h * row;
        }
        layout.push_back({w, h, depth, m, row, image, total, texels});
        total += image * depth;
        texels += w * h * depth;
        w = std::max(1u, w / 2);
        h = std::max(1u, h / 2);
        depth = std::max(1u, depth / 2);
    }
    std::vector<uint8_t> blocks(total);
    unsigned state = 73 + unsigned(fmt);
    for (auto &b : blocks) {
        state = state * 1664525u + 1013904223u;
        b = state >> 24;
    }
    for (unsigned i = 0; i < total; i += bytes) {
        // Keep BC6H in mode 11 and BC7 in mode 6, both with a single subset.
        if (fmt == MTLPixelFormatBC6H_RGBFloat || fmt == MTLPixelFormatBC6H_RGBUfloat)
            blocks[i] = (blocks[i] & 0xe0) | 3;
        if (fmt == MTLPixelFormatBC7_RGBAUnorm || fmt == MTLPixelFormatBC7_RGBAUnorm_sRGB)
            blocks[i] = (blocks[i] & 0x80) | 0x40;
    }
    auto out = [dev newBufferWithLength:texels * sizeof(Pixel) options:MTLResourceStorageModeShared];
    auto back = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    auto upload = [dev newBufferWithBytes:blocks.data() length:total options:MTLResourceStorageModeShared];
    if (!out || !back || !upload)
        return false;
    memset(out.contents, 0xff, out.length);
    memset(back.contents, 0, back.length);
    auto cb = [queue commandBuffer];
    auto zero = MTLOriginMake(0, 0, 0);
    id<MTLTexture> temp = nil;
    if (path == Copy) {
        desc.storageMode = MTLStorageModeShared;
        temp = [dev newTextureWithDescriptor:desc];
        if (!temp)
            return false;
    }
    id<MTLBlitCommandEncoder> blit = path == Shared ? nil : [cb blitCommandEncoder];
    for (auto r : layout) {
        auto size = MTLSizeMake(r.w, r.h, r.d);
        if (path == Shared || path == Copy) {
            auto tex = path == Shared ? volume : temp;
            [tex replaceRegion:MTLRegionMake3D(0, 0, 0, r.w, r.h, r.d)
                   mipmapLevel:r.m
                         slice:0
                     withBytes:blocks.data() + r.offset
                   bytesPerRow:r.row
                 bytesPerImage:r.image];
            if (path == Copy)
                [blit copyFromTexture:temp
                          sourceSlice:0
                          sourceLevel:r.m
                         sourceOrigin:zero
                           sourceSize:size
                            toTexture:volume
                     destinationSlice:0
                     destinationLevel:r.m
                    destinationOrigin:zero];
        } else
            [blit copyFromBuffer:upload
                       sourceOffset:r.offset
                  sourceBytesPerRow:r.row
                sourceBytesPerImage:r.image
                         sourceSize:size
                          toTexture:volume
                   destinationSlice:0
                   destinationLevel:r.m
                  destinationOrigin:zero];
    }
    [blit endEncoding];
    auto cs = [cb computeCommandEncoder];
    [cs setComputePipelineState:plane ? flat : pso];
    [cs setTexture:volume atIndex:0];
    for (auto r : layout) {
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:r.w height:r.h mipmapped:NO];
        td.textureType = MTLTextureType2DArray;
        td.arrayLength = r.d;
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead;
        auto array = [dev newTextureWithDescriptor:td];
        if (!array)
            return false;
        for (unsigned z = 0; z < r.d; z++)
            [array replaceRegion:MTLRegionMake2D(0, 0, r.w, r.h)
                     mipmapLevel:0
                           slice:z
                       withBytes:blocks.data() + r.offset + z * r.image
                     bytesPerRow:r.row
                   bytesPerImage:r.image];
        unsigned lod = r.m;
        if (views) {
            const unsigned base = (r.m / 3) * 3;
            auto sub = [volume newTextureViewWithPixelFormat:fmt
                                                 textureType:desc.textureType
                                                      levels:NSMakeRange(base, std::min(3u, levels - base))
                                                      slices:NSMakeRange(0, 1)];
            if (!sub)
                return false;
            [cs setTexture:sub atIndex:0];
            lod -= base;
        }
        unsigned args[] = {r.w, r.h, r.d, lod};
        [cs setTexture:array atIndex:1];
        [cs setBytes:args length:sizeof(args) atIndex:0];
        [cs setBuffer:out offset:r.first * sizeof(Pixel) atIndex:1];
        [cs dispatchThreads:MTLSizeMake(r.w, r.h, r.d) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    [cs endEncoding];
    blit = [cb blitCommandEncoder];
    for (auto r : layout)
        [blit copyFromTexture:volume
                         sourceSlice:0
                         sourceLevel:r.m
                        sourceOrigin:zero
                          sourceSize:MTLSizeMake(r.w, r.h, r.d)
                            toBuffer:back
                   destinationOffset:r.offset
              destinationBytesPerRow:r.row
            destinationBytesPerImage:r.image];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"completion %@", cb.error);
        return false;
    }
    bool ok = true;
    for (auto r : layout) {
        unsigned direct = 0, linear = 0;
        const auto a = (const Pixel *)out.contents + r.first;
        float worst = 0;
        for (unsigned i = 0; i < r.w * r.h * r.d; i++)
            for (unsigned k = 0; k < 4; k++) {
                auto &p = a[i];
                direct += !std::isfinite(p.direct[k]) || p.direct[k] != p.reference[k];
                float x = p.slice0[k], y = p.slice1[k];
                float error = std::abs(p.linear[k] - (x + y) * .5f);
                worst = std::max(worst, error);
                // Allow a single 1/256 step in the Z interpolation weight
                // on non-power-of-two depth and roundoff in the returned value.
                float tolerance = std::max(1.f, std::max(std::abs(x), std::abs(y))) * .001f;
                if (r.d & (r.d - 1))
                    tolerance += std::abs(x - y) / 256.f;
                linear += !(error <= tolerance);
            }
        bool copied = !memcmp((uint8_t *)back.contents + r.offset, blocks.data() + r.offset, r.image * r.d);
        if (direct || linear || !copied) {
            if (ok)
                printf("fmt %lu path %u levels %u mip %u %ux%ux%u direct %u linear %u worst %.7g copied %d vals "
                       "%.4g/%.4g/%.4g\n",
                       (unsigned long)fmt, path, levels, r.m, r.w, r.h, r.d, direct, linear, worst, copied,
                       a[0].direct[0], a[0].reference[0], a[0].linear[0]);
            ok = false;
        }
    }
    return ok;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        printf("device %s flag %d\n", dev.name.UTF8String, [(id)dev supports3DBCTextures]);
        if (![(id)dev supports3DBCTextures])
            return 2;
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!lib) {
            NSLog(@"library %@", err);
            return 2;
        }
        pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"decode"] error:&err];
        flat = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"decodePlane"] error:&err];
        if (!pso || !flat) {
            NSLog(@"pipeline %@", err);
            return 2;
        }
        unsigned total = 0, failed = 0;
        for (auto k : {MTLPixelFormatBC1_RGBA, MTLPixelFormatBC1_RGBA_sRGB, MTLPixelFormatBC2_RGBA,
                       MTLPixelFormatBC2_RGBA_sRGB, MTLPixelFormatBC3_RGBA, MTLPixelFormatBC3_RGBA_sRGB,
                       MTLPixelFormatBC4_RUnorm, MTLPixelFormatBC4_RSnorm, MTLPixelFormatBC5_RGUnorm,
                       MTLPixelFormatBC5_RGSnorm, MTLPixelFormatBC6H_RGBFloat, MTLPixelFormatBC6H_RGBUfloat,
                       MTLPixelFormatBC7_RGBAUnorm, MTLPixelFormatBC7_RGBAUnorm_sRGB})
            for (unsigned levels : {1, 7, 8})
                for (auto path : {Shared, Private, Heap, Copy})
                    @autoreleasepool {
                        bool ok = levels == 8 ? run(k, path, levels, 132, 88, 7) : run(k, path, levels, 64, 32, 8);
                        if (!ok)
                            printf("FAIL fmt %u path %u levels %u\n", (unsigned)k, path, levels);
                        total++;
                        failed += !ok;
                    }
        // Test floor values that do not fit in four bits without adjusting
        // the base stride. Include ordinary volume formats and rebased views.
        for (auto fmt : {MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm, MTLPixelFormatRGBA8Unorm,
                         MTLPixelFormatRGBA16Unorm, MTLPixelFormatBC1_RGBA, MTLPixelFormatBC7_RGBAUnorm})
            for (bool plane : {false, true})
                for (bool views : {false, true})
                    @autoreleasepool {
                        bool ok = run(fmt, Shared, 10, 513, 129, plane ? 1u : 5u, views, plane);
                        if (!ok)
                            printf("FAIL fmt %lu views %d plane %d\n", (unsigned long)fmt, views, plane);
                        failed += !ok;
                        total++;
                    }
        printf("Passed %u failed %u\n", total - failed, failed);
        return failed != 0;
    }
}
