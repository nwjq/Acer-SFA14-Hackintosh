// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation depth_copies.mm -o depth_copies
// Blits between depth and stencil textures with several levels and layers: whole textures, single subresources,
// regions, and through buffers. Every destination is compared with a copy of the same operation made by the CPU.
// Also Depth16Unorm next to Stencil8, which the driver has to emulate, and copies at the start of a command buffer whose next pass draws with a depth buffer: both use the render caches.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
#include <unistd.h>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void read_depth(depth2d_array<float> t [[texture(0)]], constant uint2 &at [[buffer(0)]],
                       device float *out [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    out[p.y * t.get_width(at.y) + p.x] = t.read(p, at.x, at.y);
}
kernel void read_stencil(texture2d_array<uint> t [[texture(0)]], constant uint2 &at [[buffer(0)]],
                         device float *out [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    out[p.y * t.get_width(at.y) + p.x] = t.read(p, 0, at.y).r;
}
struct Vertex { float4 position [[position]]; };
vertex Vertex cover(uint i [[vertex_id]], constant float &depth [[buffer(0)]]) {
    return {float4(float2((i << 1) & 2, i & 2) * 2 - 1, depth, 1)};
}
fragment float4 white() { return 1; }
struct LayerVertex { float4 position [[position]]; uint layer [[render_target_array_index]]; };
vertex LayerVertex cover_layer(uint i [[vertex_id]], uint layer [[instance_id]], constant float &depth [[buffer(0)]]) {
    return {float4(float2((i << 1) & 2, i & 2) * 2 - 1, depth, 1), layer};
}
)";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> readDepth, readStencil;
static int failures, checks;

struct Plane { std::vector<float> depth; std::vector<uint8_t> stencil; unsigned w, h; };
struct Image {
    id<MTLTexture> texture;
    unsigned levels, slices;
    std::vector<Plane> planes;  // slice * levels + level
    Plane &at(unsigned level, unsigned slice) { return planes[slice * levels + level]; }
};

static bool stencilled(MTLPixelFormat f) { return f == MTLPixelFormatDepth32Float_Stencil8; }
static float stored(MTLPixelFormat f, float d) {
    return f == MTLPixelFormatDepth16Unorm ? roundf(d * 65535) / 65535 : d;
}

static bool finish(id<MTLCommandBuffer> commands, const char *what) {
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status == MTLCommandBufferStatusCompleted) return true;
    printf("  %s: %s\n", what, commands.error.localizedDescription.UTF8String ?: "command buffer failed");
    ++failures;
    return false;
}

// Each subresource gets its own value and a rectangle of another one, so that both contents and places are checked.
static Image make(MTLPixelFormat format, unsigned width, unsigned height, unsigned levels, unsigned slices, unsigned seed) {
    Image image{nil, levels, slices, {}};
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:NO];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = slices;
    d.mipmapLevelCount = levels;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
    image.texture = [device newTextureWithDescriptor:d];
    static NSMutableDictionary<NSNumber *, NSArray *> *states;
    if (!states) states = [NSMutableDictionary new];
    if (!states[@(format)]) {
        MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:nil];
        p.vertexFunction = [library newFunctionWithName:@"cover"];
        p.depthAttachmentPixelFormat = format;
        p.stencilAttachmentPixelFormat = stencilled(format) ? format : MTLPixelFormatInvalid;
        MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
        ds.depthCompareFunction = MTLCompareFunctionAlways;
        ds.depthWriteEnabled = YES;
        ds.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
        ds.backFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
        states[@(format)] = @[[device newRenderPipelineStateWithDescriptor:p error:nil], [device newDepthStencilStateWithDescriptor:ds]];
    }
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    for (unsigned slice = 0; slice < slices; ++slice)
        for (unsigned level = 0; level < levels; ++level) {
            const unsigned w = std::max(1u, width >> level), h = std::max(1u, height >> level);
            const unsigned n = seed + slice * levels + level;
            const float base = (n % 29 + 1) / 64.f, inner = base + 0.5f;
            const uint8_t stencilBase = n % 97 + 1, stencilInner = stencilBase + 128;
            const unsigned x0 = w / 4, y0 = h / 8, x1 = std::max(x0 + 1, w * 3 / 4), y1 = std::max(y0 + 1, h / 2);
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.depthAttachment.texture = image.texture;
            pass.depthAttachment.level = level;
            pass.depthAttachment.slice = slice;
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.storeAction = MTLStoreActionStore;
            pass.depthAttachment.clearDepth = base;
            if (stencilled(format)) {
                pass.stencilAttachment.texture = image.texture;
                pass.stencilAttachment.level = level;
                pass.stencilAttachment.slice = slice;
                pass.stencilAttachment.loadAction = MTLLoadActionClear;
                pass.stencilAttachment.storeAction = MTLStoreActionStore;
                pass.stencilAttachment.clearStencil = stencilBase;
            }
            id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
            [encoder setRenderPipelineState:states[@(format)][0]];
            [encoder setDepthStencilState:states[@(format)][1]];
            [encoder setStencilReferenceValue:stencilInner];
            [encoder setScissorRect:MTLScissorRect{x0, y0, x1 - x0, y1 - y0}];
            [encoder setVertexBytes:&inner length:sizeof inner atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder endEncoding];
            Plane plane{std::vector<float>(w * h, stored(format, base)), std::vector<uint8_t>(w * h, stencilBase), w, h};
            for (unsigned y = y0; y < y1; ++y)
                for (unsigned x = x0; x < x1; ++x) plane.depth[y * w + x] = stored(format, inner), plane.stencil[y * w + x] = stencilInner;
            image.planes.push_back(plane);
        }
    finish(commands, "fill");
    return image;
}

static std::vector<float> readPlane(id<MTLTexture> texture, id<MTLComputePipelineState> reader, unsigned slice, unsigned level,
                                    unsigned w, unsigned h) {
    id<MTLBuffer> out = [device newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:reader];
    [encoder setTexture:texture atIndex:0];
    const uint32_t at[2] = {slice, level};
    [encoder setBytes:at length:sizeof at atIndex:0];
    [encoder setBuffer:out offset:0 atIndex:1];
    [encoder dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [encoder endEncoding];
    finish(commands, "read");
    const float *p = (const float *)out.contents;
    return std::vector<float>(p, p + w * h);
}

static void verify(Image &image, const char *what) {
    ++checks;
    const MTLPixelFormat format = image.texture.pixelFormat;
    unsigned badPlanes = 0;
    char first[128] = "";
    for (unsigned slice = 0; slice < image.slices; ++slice) {
        id<MTLTexture> stencil = stencilled(format)
            ? [image.texture newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8 textureType:MTLTextureType2DArray
                  levels:NSMakeRange(0, image.levels) slices:NSMakeRange(slice, 1)]
            : nil;
        for (unsigned level = 0; level < image.levels; ++level) {
            const Plane &p = image.at(level, slice);
            unsigned wrongDepth = 0, wrongStencil = 0;
            const std::vector<float> depth = readPlane(image.texture, readDepth, slice, level, p.w, p.h);
            for (size_t i = 0; i < depth.size(); ++i) wrongDepth += std::fabs(depth[i] - p.depth[i]) > 2e-5;
            if (stencilled(format)) {
                const std::vector<float> s = readPlane(stencil, readStencil, slice, level, p.w, p.h);
                for (size_t i = 0; i < s.size(); ++i) wrongStencil += s[i] != p.stencil[i];
            }
            if ((wrongDepth || wrongStencil) && !badPlanes++)
                snprintf(first, sizeof first, "level %u slice %u: %u depth, %u stencil values", level, slice, wrongDepth, wrongStencil);
        }
    }
    if (badPlanes) {
        printf("  %s: %u subresources wrong, first %s\n", what, badPlanes, first);
        ++failures;
    }
}

static void copyRegion(Image &from, unsigned fromLevel, unsigned fromSlice, unsigned sx, unsigned sy, Image &to,
                       unsigned toLevel, unsigned toSlice, unsigned dx, unsigned dy, unsigned w, unsigned h,
                       bool depth, bool stencil) {
    const Plane source = from.at(fromLevel, fromSlice);
    Plane &target = to.at(toLevel, toSlice);
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) {
            const size_t a = (sy + y) * source.w + sx + x, b = (dy + y) * target.w + dx + x;
            if (depth) target.depth[b] = source.depth[a];
            if (stencil) target.stencil[b] = source.stencil[a];
        }
}

// One blit per destination, so that a refused one is named and does not hide the others.
static void blit(const char *what, Image &to, const std::function<void(id<MTLBlitCommandEncoder>)> &encode) {
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLBlitCommandEncoder> encoder = [commands blitCommandEncoder];
    encode(encoder);
    [encoder endEncoding];
    if (!finish(commands, what)) {
        ++checks;
        return;
    }
    verify(to, what);
}

static void run(const char *name, MTLPixelFormat format, unsigned width, unsigned height, unsigned levels) {
    const unsigned slices = 3;
    const int before = failures;
    Image from = make(format, width, height, levels, slices, 1);
    auto fresh = [&] { return make(format, width, height, levels, slices, 40); };
    char what[160];
    const unsigned last = levels - 1;
    auto label = [&](const char *op) {
        snprintf(what, sizeof what, "%s %ux%u %u levels, %s", name, width, height, levels, op);
        return what;
    };
    {
        Image to = fresh();
        for (unsigned s = 0; s < slices; ++s)
            for (unsigned l = 0; l < levels; ++l)
                copyRegion(from, l, s, 0, 0, to, l, s, 0, 0, from.at(l, s).w, from.at(l, s).h, true, true);
        blit(label("whole texture"), to, [&](id<MTLBlitCommandEncoder> e) { [e copyFromTexture:from.texture toTexture:to.texture]; });
    }
    // Full subresources, each to another layer.
    for (unsigned level : {0u, std::min(1u, last), last}) {
        Image to = fresh();
        const unsigned w = from.at(level, 0).w, h = from.at(level, 0).h;
        copyRegion(from, level, 2, 0, 0, to, level, 1, 0, 0, w, h, true, true);
        char op[64];
        snprintf(op, sizeof op, "level %u of one layer", level);
        blit(label(op), to, [&](id<MTLBlitCommandEncoder> e) {
            [e copyFromTexture:from.texture sourceSlice:2 sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(w, h, 1) toTexture:to.texture destinationSlice:1 destinationLevel:level
             destinationOrigin:MTLOriginMake(0, 0, 0)];
        });
    }
    {
        Image to = fresh();
        for (unsigned s = 0; s < 2; ++s)
            for (unsigned l = 0; l < levels; ++l)
                copyRegion(from, l, s + 1, 0, 0, to, l, s, 0, 0, from.at(l, s).w, from.at(l, s).h, true, true);
        blit(label("two layers, all levels"), to, [&](id<MTLBlitCommandEncoder> e) {
            [e copyFromTexture:from.texture sourceSlice:1 sourceLevel:0 toTexture:to.texture destinationSlice:0
              destinationLevel:0 sliceCount:2 levelCount:levels];
        });
    }
    for (unsigned level : {0u, std::min(1u, last)}) {
        Image to = fresh();
        const unsigned w = from.at(level, 0).w / 2 + 1, h = from.at(level, 0).h / 3 + 1;
        const unsigned sx = from.at(level, 0).w / 5, sy = from.at(level, 0).h / 7;
        const unsigned dx = from.at(level, 0).w - w - 1, dy = from.at(level, 0).h - h - 1;
        copyRegion(from, level, 1, sx, sy, to, level, 2, dx, dy, w, h, true, true);
        char op[64];
        snprintf(op, sizeof op, "region of level %u", level);
        blit(label(op), to, [&](id<MTLBlitCommandEncoder> e) {
            [e copyFromTexture:from.texture sourceSlice:1 sourceLevel:level sourceOrigin:MTLOriginMake(sx, sy, 0)
                    sourceSize:MTLSizeMake(w, h, 1) toTexture:to.texture destinationSlice:2 destinationLevel:level
             destinationOrigin:MTLOriginMake(dx, dy, 0)];
        });
    }
    // Each plane out to a buffer and back into another texture.
    for (int plane = 0; plane < (stencilled(format) ? 2 : 1); ++plane)
        for (unsigned level : {0u, std::min(1u, last), last}) {
            Image to = fresh();
            const unsigned lw = from.at(level, 0).w, lh = from.at(level, 0).h;
            const unsigned w = lw / 2 ? lw / 2 : 1, h = lh / 2 ? lh / 2 : 1, sx = lw - w, sy = lh - h;
            const unsigned bytes = plane ? 1 : format == MTLPixelFormatDepth16Unorm ? 2 : 4;
            const NSUInteger row = (w * bytes + 255) & ~255ul;
            const MTLBlitOption option = !stencilled(format) ? MTLBlitOptionNone
                : plane ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
            id<MTLBuffer> pixels = [device newBufferWithLength:row * h options:MTLResourceStorageModeShared];
            copyRegion(from, level, 1, sx, sy, to, level, 2, 0, 0, w, h, !plane, plane);
            char op[64];
            snprintf(op, sizeof op, "%s of level %u through a buffer", plane ? "stencil" : "depth", level);
            blit(label(op), to, [&](id<MTLBlitCommandEncoder> e) {
                [e copyFromTexture:from.texture sourceSlice:1 sourceLevel:level sourceOrigin:MTLOriginMake(sx, sy, 0)
                        sourceSize:MTLSizeMake(w, h, 1) toBuffer:pixels destinationOffset:0 destinationBytesPerRow:row
          destinationBytesPerImage:row * h options:option];
                [e copyFromBuffer:pixels sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * h
                       sourceSize:MTLSizeMake(w, h, 1) toTexture:to.texture destinationSlice:2 destinationLevel:level
                destinationOrigin:MTLOriginMake(0, 0, 0) options:option];
            });
        }
    // A level of a chain into a texture of its own.
    if (levels > 1) {
        const unsigned w = from.at(1, 0).w, h = from.at(1, 0).h;
        Image to = make(format, w, h, 1, slices, 70);
        copyRegion(from, 1, 2, 0, 0, to, 0, 1, 0, 0, w, h, true, true);
        blit(label("level 1 into a texture without levels"), to, [&](id<MTLBlitCommandEncoder> e) {
            [e copyFromTexture:from.texture sourceSlice:2 sourceLevel:1 sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(w, h, 1) toTexture:to.texture destinationSlice:1 destinationLevel:0
             destinationOrigin:MTLOriginMake(0, 0, 0)];
        });
    }
    verify(from, label("source afterwards"));
    printf("%s %s %ux%u, %u levels\n", failures == before ? "PASS" : "FAIL", name, width, height, levels);
}

// The copied pixels are still in the color cache when the pass fills the depth cache.
static void copyThenDepthPass(const char *name, MTLPixelFormat format, id<MTLLibrary> library) {
    const int before = failures;
    MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = [library newFunctionWithName:@"cover"];
    p.fragmentFunction = [library newFunctionWithName:@"white"];
    p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    p.depthAttachmentPixelFormat = format;
    if (stencilled(format)) p.stencilAttachmentPixelFormat = format;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:p error:nil];
    MTLDepthStencilDescriptor *s = [MTLDepthStencilDescriptor new];
    s.depthWriteEnabled = YES;
    s.depthCompareFunction = MTLCompareFunctionLess;
    id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:s];
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:1024 height:640
                                                                            mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> depth = [device newTextureWithDescriptor:d];
    d.pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.height = 200;
    d.storageMode = MTLStorageModeShared;  // a linear color target keeps the pass out of tile memory
    id<MTLTexture> target = [device newTextureWithDescriptor:d];
    auto pass = [&](id<MTLCommandBuffer> commands, MTLLoadAction load, float z) {
        MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
        r.colorAttachments[0].texture = target;
        r.colorAttachments[0].loadAction = load;
        r.colorAttachments[0].storeAction = MTLStoreActionStore;
        r.renderTargetWidth = target.width;
        r.renderTargetHeight = target.height;
        r.depthAttachment.texture = depth;
        r.depthAttachment.loadAction = load;
        r.depthAttachment.storeAction = MTLStoreActionStore;
        if (stencilled(format)) {
            r.stencilAttachment.texture = depth;
            r.stencilAttachment.loadAction = load;
            r.stencilAttachment.storeAction = MTLStoreActionStore;
        }
        id<MTLRenderCommandEncoder> e = [commands renderCommandEncoderWithDescriptor:r];
        [e setRenderPipelineState:pipeline];
        [e setDepthStencilState:state];
        [e setVertexBytes:&z length:sizeof z atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    };
    const unsigned sizes[][2] = {{100, 48}, {256, 256}, {640, 360}};
    for (const auto &size : sizes)
        for (MTLStorageMode mode : {MTLStorageModePrivate, MTLStorageModeShared}) {
            const unsigned w = size[0], h = size[1], row = (w * 4 + 255) & ~255u;
            MTLTextureDescriptor *c = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:w height:h mipmapped:NO];
            c.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            c.storageMode = mode;
            id<MTLTexture> color = [device newTextureWithDescriptor:c];
            id<MTLBuffer> from = [device newBufferWithLength:row * h options:MTLResourceStorageModeShared];
            id<MTLBuffer> back = [device newBufferWithLength:row * h options:MTLResourceStorageModeShared];
            auto pixel = [&](unsigned x, unsigned y) { return 0xff000001u + x * 3 + y * 1031; };
            for (unsigned y = 0; y < h; ++y)
                for (unsigned x = 0; x < w; ++x) ((uint32_t *)from.contents)[y * row / 4 + x] = pixel(x, y);
            id<MTLCommandBuffer> first = [queue commandBuffer];
            pass(first, MTLLoadActionClear, 0.75f);
            if (!finish(first, "first pass")) continue;
            usleep(3000);  // the GPU loses its registers when it goes idle
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            id<MTLBlitCommandEncoder> e = [commands blitCommandEncoder];
            [e copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * h
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:color destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
            [e endEncoding];
            pass(commands, MTLLoadActionLoad, 0.5f);
            e = [commands blitCommandEncoder];
            [e copyFromTexture:color sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(w, h, 1) toBuffer:back destinationOffset:0 destinationBytesPerRow:row
      destinationBytesPerImage:row * h];
            [e endEncoding];
            if (!finish(commands, "copy and pass")) continue;
            unsigned wrong = 0;
            for (unsigned y = 0; y < h; ++y)
                for (unsigned x = 0; x < w; ++x) wrong += ((uint32_t *)back.contents)[y * row / 4 + x] != pixel(x, y);
            ++checks;
            if (wrong) {
                ++failures;
                printf("  %s: %u pixels of a %s %ux%u copy are wrong after a depth pass\n", name, wrong,
                       mode == MTLStorageModePrivate ? "private" : "shared", w, h);
            }
        }
    printf("%s %s, copy before a depth pass\n", failures == before ? "PASS" : "FAIL", name);
}

// Two passes on a level of a D16 and an S8 texture. The first writes depth .5 and stencil 1 on the left half, the second
// keeps both, adds 1 where the stencil is 1 and the depth passes, and moves the depth of the lower part.
static void depth16WithStencil(id<MTLLibrary> library, unsigned samples, unsigned level, unsigned layers, bool memoryless) {
    const int before = failures;
    const unsigned w = 36, h = 64, slice = layers > 1 ? 0 : 2;
    auto texture = [&](MTLPixelFormat format, bool multi) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = multi ? layers > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample : MTLTextureType2DArray;
        d.pixelFormat = format;
        d.width = multi ? w : w << level;
        d.height = multi ? h : h << level;
        d.mipmapLevelCount = multi ? 1 : level + 2;
        d.arrayLength = multi ? layers : 3;
        d.sampleCount = multi ? samples : 1;
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = memoryless && format == MTLPixelFormatDepth16Unorm ? MTLStorageModeMemoryless : MTLStorageModePrivate;
        return [device newTextureWithDescriptor:d];
    };
    const bool multi = samples > 1;
    id<MTLTexture> depth = texture(MTLPixelFormatDepth16Unorm, multi), stencil = texture(MTLPixelFormatStencil8, multi);
    id<MTLTexture> depthOut = multi ? texture(MTLPixelFormatDepth16Unorm, false) : depth;
    id<MTLTexture> stencilOut = multi ? texture(MTLPixelFormatStencil8, false) : stencil;
    MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = [library newFunctionWithName:@"cover_layer"];
    p.depthAttachmentPixelFormat = MTLPixelFormatDepth16Unorm;
    p.stencilAttachmentPixelFormat = MTLPixelFormatStencil8;
    p.rasterSampleCount = samples;
    p.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:p error:nil];
    auto state = [&](MTLCompareFunction compare) {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = MTLCompareFunctionLess;
        d.depthWriteEnabled = YES;
        d.frontFaceStencil.stencilCompareFunction = compare;
        d.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationIncrementWrap;
        d.backFaceStencil = d.frontFaceStencil;
        return [device newDepthStencilStateWithDescriptor:d];
    };
    auto draw = [&](id<MTLRenderCommandEncoder> e, float z, unsigned x, unsigned y, unsigned dw, unsigned dh) {
        [e setVertexBytes:&z length:sizeof z atIndex:0];
        [e setScissorRect:MTLScissorRect{x, y, dw, dh}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
    };
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLRenderCommandEncoder> e = nil;
    for (int second = 0; second < 2; ++second) {
        if (!e || !memoryless) {
            MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
            const bool last = second || memoryless;
            for (MTLRenderPassAttachmentDescriptor *a : {(MTLRenderPassAttachmentDescriptor *)r.depthAttachment,
                                                         (MTLRenderPassAttachmentDescriptor *)r.stencilAttachment}) {
                const bool z = a == r.depthAttachment;
                a.texture = z ? depth : stencil;
                a.level = multi ? 0 : level;
                a.slice = multi ? 0 : slice;
                a.loadAction = second ? MTLLoadActionLoad : MTLLoadActionClear;
                a.storeAction = z && memoryless ? MTLStoreActionDontCare : MTLStoreActionStore;
                if (multi && last && !(z && memoryless)) {
                    a.storeAction = MTLStoreActionMultisampleResolve;
                    a.resolveTexture = z ? depthOut : stencilOut;
                    a.resolveLevel = level;
                    a.resolveSlice = slice;
                }
            }
            r.depthAttachment.clearDepth = 1;
            r.stencilAttachment.clearStencil = 0;
            if (layers > 1) r.renderTargetArrayLength = layers;
            e = [commands renderCommandEncoderWithDescriptor:r];
            [e setRenderPipelineState:pipeline];
        }
        [e setDepthStencilState:state(second ? MTLCompareFunctionEqual : MTLCompareFunctionAlways)];
        [e setStencilReferenceValue:1];
        if (!second) draw(e, .5f, 0, 0, w / 2, h);
        else draw(e, .75f, 0, 0, w, h / 4), draw(e, .25f, 0, h / 2, w, h / 2); // the first is behind
        if (second || !memoryless) [e endEncoding];
    }
    const unsigned count = layers > 1 ? layers : 1, zrow = 256, srow = 256;
    id<MTLBuffer> z = [device newBufferWithLength:zrow * h * count options:MTLResourceStorageModeShared];
    id<MTLBuffer> s = [device newBufferWithLength:srow * h * count options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> b = [commands blitCommandEncoder];
    for (unsigned i = 0; i < count; ++i) {
        if (!memoryless)
            [b copyFromTexture:depthOut sourceSlice:slice + i sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(w, h, 1) toBuffer:z destinationOffset:zrow * h * i destinationBytesPerRow:zrow
      destinationBytesPerImage:zrow * h];
        [b copyFromTexture:stencilOut sourceSlice:slice + i sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
                sourceSize:MTLSizeMake(w, h, 1) toBuffer:s destinationOffset:srow * h * i destinationBytesPerRow:srow
  destinationBytesPerImage:srow * h];
    }
    [b endEncoding];
    if (!finish(commands, "D16 with S8")) return;
    unsigned badDepth = 0, badStencil = 0;
    for (unsigned i = 0; i < count; ++i)
        for (unsigned y = 0; y < h; ++y)
            for (unsigned x = 0; x < w; ++x) {
                const bool left = x < w / 2, low = y >= h / 2;
                const float want = !left ? 1 : low ? .25f : .5f;
                const uint16_t gotZ = ((uint16_t *)z.contents)[(i * h + y) * zrow / 2 + x];
                badDepth += !memoryless && fabsf(gotZ / 65535.f - want) > 1.5f / 65535;
                badStencil += ((uint8_t *)s.contents)[(i * h + y) * srow + x] != (left ? low ? 2 : 1 : 0);
            }
    ++checks;
    if (badDepth || badStencil) ++failures;
    printf("%s D16 with S8, %u samples, level %u, %u layers%s: %u depth, %u stencil values wrong\n",
           failures == before ? "PASS" : "FAIL", samples, level, layers, memoryless ? ", memoryless" : "", badDepth, badStencil);
}

// A multisample texture is copied as a whole. Half of it has other values than the rest.
static void multisampleCopy(const char *name, MTLPixelFormat format, id<MTLLibrary> library, unsigned samples) {
    const unsigned w = 100, h = 60;
    const bool hasDepth = format != MTLPixelFormatStencil8, hasStencil = stencilled(format) || !hasDepth;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = samples;
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> from = [device newTextureWithDescriptor:d], to = [device newTextureWithDescriptor:d];
    d.textureType = MTLTextureType2D;
    d.sampleCount = 1;
    id<MTLTexture> out = [device newTextureWithDescriptor:d];
    MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = [library newFunctionWithName:@"cover"];
    if (hasDepth) p.depthAttachmentPixelFormat = format;
    if (hasStencil) p.stencilAttachmentPixelFormat = format;
    p.rasterSampleCount = samples;
    MTLDepthStencilDescriptor *s = [MTLDepthStencilDescriptor new];
    s.depthWriteEnabled = hasDepth;
    s.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
    s.backFaceStencil = s.frontFaceStencil;
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    for (int resolve = 0; resolve < 2; ++resolve) {
        MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
        for (int plane = 0; plane < 2; ++plane) {
            if (!(plane ? hasStencil : hasDepth)) continue;
            MTLRenderPassAttachmentDescriptor *a = plane ? (MTLRenderPassAttachmentDescriptor *)r.stencilAttachment : r.depthAttachment;
            a.texture = resolve ? to : from;
            a.loadAction = resolve ? MTLLoadActionLoad : MTLLoadActionClear;
            a.storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
            if (resolve) a.resolveTexture = out;
        }
        r.depthAttachment.clearDepth = 0.75;
        r.stencilAttachment.clearStencil = 9;
        id<MTLRenderCommandEncoder> e = [commands renderCommandEncoderWithDescriptor:r];
        if (!resolve) {
            const float z = 0.25f;
            [e setRenderPipelineState:[device newRenderPipelineStateWithDescriptor:p error:nil]];
            [e setDepthStencilState:[device newDepthStencilStateWithDescriptor:s]];
            [e setStencilReferenceValue:200];
            [e setVertexBytes:&z length:sizeof z atIndex:0];
            [e setScissorRect:MTLScissorRect{0, 0, w / 2, h}];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [e endEncoding];
        if (resolve) break;
        id<MTLBlitCommandEncoder> b = [commands blitCommandEncoder];
        [b copyFromTexture:from sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                 toTexture:to destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [b endEncoding];
    }
    const unsigned row = 512, bytes = format == MTLPixelFormatDepth16Unorm ? 2 : 4;
    id<MTLBuffer> z = [device newBufferWithLength:row * h options:MTLResourceStorageModeShared];
    id<MTLBuffer> st = [device newBufferWithLength:row * h options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> b = [commands blitCommandEncoder];
    for (int plane = 0; plane < 2; ++plane)
        if (plane ? hasStencil : hasDepth)
            [b copyFromTexture:out sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                      toBuffer:plane ? st : z destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h
                       options:!stencilled(format) ? MTLBlitOptionNone
                               : plane ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil];
    [b endEncoding];
    if (!finish(commands, name)) return;
    unsigned wrong = 0;
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) {
            const bool left = x < w / 2;
            const uint8_t *at = (const uint8_t *)z.contents + y * row + x * bytes;
            const float got = bytes == 2 ? *(const uint16_t *)at / 65535.f : *(const float *)at;
            if (hasDepth) wrong += fabsf(got - (left ? .25f : .75f)) > 1.f / 65535;
            if (hasStencil) wrong += ((uint8_t *)st.contents)[y * row + x] != (left ? 200 : 9);
        }
    ++checks;
    if (wrong) ++failures;
    printf("%s %s, copy of %u samples: %u values wrong\n", wrong ? "FAIL" : "PASS", name, samples, wrong);
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        readDepth = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"read_depth"] error:nil];
        readStencil = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"read_stencil"] error:nil];
        if (!readDepth || !readStencil) {
            printf("cannot build the shaders: %s\n", error.localizedDescription.UTF8String ?: "?");
            return 2;
        }
        const struct { const char *name; MTLPixelFormat format; } formats[] = {
            {"D32S8", MTLPixelFormatDepth32Float_Stencil8}, {"D32", MTLPixelFormatDepth32Float},
            {"D16", MTLPixelFormatDepth16Unorm}};
        for (const auto &f : formats) {
            @autoreleasepool { run(f.name, f.format, 64, 64, 1); }
            @autoreleasepool { run(f.name, f.format, 64, 64, 4); }
            @autoreleasepool { run(f.name, f.format, 129, 97, 4); }
            @autoreleasepool { multisampleCopy(f.name, f.format, library, 2); }
            @autoreleasepool { multisampleCopy(f.name, f.format, library, 4); }
            @autoreleasepool { copyThenDepthPass(f.name, f.format, library); }
        }
        @autoreleasepool { multisampleCopy("S8", MTLPixelFormatStencil8, library, 4); }
        for (unsigned samples : {1u, 4u})
            for (unsigned level : {0u, 1u})
                for (unsigned layers : {1u, 3u})
                    for (bool memoryless : {false, true})
                        @autoreleasepool { depth16WithStencil(library, samples, level, layers, memoryless); }
        printf("checks=%d failures=%d\n", checks, failures);
        return failures ? 1 : 0;
    }
}
