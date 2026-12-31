// SPDX-License-Identifier: MIT
// Sub-rect copies between private linear textures (UniXNU/NativeMetal PR 146). Private textures stay linear when
// they are narrower than 16 pixels, mipmapped, arrays or views of a private buffer. Expected bytes are computed on
// the CPU; only the last row group overlaps within one texture and expects memmove order.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static int failures, checks;

enum Kind { kMip, kArray, kBuffer, kNarrow, kPlain, kHeap };
static const char *kinds[] = {"mipmapped", "array", "buffer-backed", "narrow", "plain", "private-heap"};

struct Image {
    id<MTLTexture> tex;
    id<MTLBuffer> backing;
    NSUInteger w, h, bpp, slice, level;
    std::vector<uint8_t> want;
};

static Image make(Kind kind, MTLPixelFormat format, NSUInteger bpp, uint8_t salt) {
    Image m{};
    m.bpp = bpp;
    m.w = kind == kNarrow ? 13 : 256;
    m.h = kind == kNarrow ? 240 : 128;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:m.w height:m.h
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead;
    if (kind == kMip) {
        d.width = m.w * 2;
        d.height = m.h * 2;
        d.mipmapLevelCount = 2;
        m.level = 1;
    } else if (kind == kArray) {
        d.textureType = MTLTextureType2DArray;
        d.arrayLength = 3;
        m.slice = 2;
    }
    if (kind == kBuffer) {
        const NSUInteger align = [dev minimumLinearTextureAlignmentForPixelFormat:format];
        const NSUInteger pitch = (m.w * bpp + align - 1) / align * align;
        m.backing = [dev newBufferWithLength:pitch * m.h options:MTLResourceStorageModePrivate];
        m.tex = [m.backing newTextureWithDescriptor:d offset:0 bytesPerRow:pitch];
    } else if (kind == kHeap) {
        static NSMutableArray *heaps = [NSMutableArray array];
        MTLHeapDescriptor *h = [MTLHeapDescriptor new];
        h.storageMode = MTLStorageModePrivate;
        h.size = 4 << 20;
        id<MTLHeap> heap = [dev newHeapWithDescriptor:h];
        [heaps addObject:heap];
        d.hazardTrackingMode = MTLHazardTrackingModeTracked;
        m.tex = [heap newTextureWithDescriptor:d];
    } else {
        m.tex = [dev newTextureWithDescriptor:d];
    }
    m.want.resize(m.w * m.h * bpp);
    for (size_t i = 0; i < m.want.size(); i++)
        m.want[i] = uint8_t(i * 37 + (i >> 8) * 11 + salt);
    return m;
}

struct Region {
    NSUInteger sx, sy, dx, dy, w, h;
};

static void copy(id<MTLBlitCommandEncoder> e, Image &a, Image &b, Region r) {
    [e copyFromTexture:a.tex sourceSlice:a.slice sourceLevel:a.level sourceOrigin:MTLOriginMake(r.sx, r.sy, 0)
            sourceSize:MTLSizeMake(r.w, r.h, 1) toTexture:b.tex destinationSlice:b.slice destinationLevel:b.level
     destinationOrigin:MTLOriginMake(r.dx, r.dy, 0)];
    const std::vector<uint8_t> from = a.want;
    for (NSUInteger y = 0; y < r.h; y++)
        memcpy(&b.want[((r.dy + y) * b.w + r.dx) * b.bpp], &from[((r.sy + y) * a.w + r.sx) * a.bpp], r.w * a.bpp);
}

static void run(Kind kind, MTLPixelFormat format, NSUInteger bpp, const char *name, bool aligned, bool overlap) {
    @autoreleasepool {
        Image a = make(kind, format, bpp, 3), b = make(kind, format, bpp, 101);
        if (!a.tex || !b.tex) {
            printf("FAIL %s %s: no texture\n", kinds[kind], name);
            failures++, checks++;
            return;
        }
        const NSUInteger row = a.w * bpp, bytes = row * a.h;
        id<MTLBuffer> in[2], out[2];
        Image *images[2] = {&a, &b};
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        for (int i = 0; i < 2; i++) {
            Image &m = *images[i];
            in[i] = [dev newBufferWithBytes:m.want.data() length:bytes options:MTLResourceStorageModeShared];
            out[i] = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            [e copyFromBuffer:in[i] sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:bytes
                   sourceSize:MTLSizeMake(m.w, m.h, 1) toTexture:m.tex destinationSlice:m.slice
             destinationLevel:m.level destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        if (aligned) {
            copy(e, a, b, {0, 0, 0, 64, a.w, 32});
        } else if (overlap) {
            // Same texture: overlapping rows and columns.
            copy(e, a, a, {1, 1, 4, 6, kind == kNarrow ? 7u : 70u, 60});
        } else if (kind == kNarrow) {
            copy(e, a, b, {3, 5, 7, 9, 5, 111});
            copy(e, a, b, {1, 130, 2, 131, 11, 17});
        } else {
            copy(e, a, b, {3, 5, 7, 9, 13, 11});
            copy(e, a, b, {65, 33, 129, 70, 101, 41});
            copy(e, b, a, {7, 9, 201, 101, 13, 11}); // reads what the first copy wrote
        }
        for (int i = 0; i < 2; i++) {
            Image &m = *images[i];
            [e copyFromTexture:m.tex sourceSlice:m.slice sourceLevel:m.level sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(m.w, m.h, 1) toBuffer:out[i] destinationOffset:0
        destinationBytesPerRow:row destinationBytesPerImage:bytes];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        size_t bad = 0;
        if (cb.status == MTLCommandBufferStatusCompleted)
            for (int i = 0; i < 2; i++)
                for (size_t j = 0; j < bytes; j++)
                    bad += ((uint8_t *)out[i].contents)[j] != images[i]->want[j];
        const bool ok = cb.status == MTLCommandBufferStatusCompleted && !bad;
        printf("%s %-13s %-6s %-9s", ok ? "PASS" : "FAIL", kinds[kind], name,
               aligned ? "aligned" : overlap ? "overlap" : "unaligned");
        if (!ok)
            printf(" status=%d bad=%zu %s", int(cb.status), bad, cb.error.localizedDescription.UTF8String ?: "");
        printf("\n");
        checks++;
        failures += !ok;
    }
}

int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        for (Kind kind : {kMip, kArray, kBuffer, kNarrow, kPlain, kHeap})
            for (int f = 0; f < 3; f++) {
                const MTLPixelFormat format[] = {MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm, MTLPixelFormatRGBA8Unorm};
                const NSUInteger bpp[] = {1, 2, 4};
                const char *name[] = {"r8", "rg8", "rgba8"};
                run(kind, format[f], bpp[f], name[f], true, false);
                run(kind, format[f], bpp[f], name[f], false, false);
                run(kind, format[f], bpp[f], name[f], false, true);
            }
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
