// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation depth_views.mm -o depth_views
// Views of views of depth and stencil textures with several mip levels. Every level and slice is cleared to its
// own value and read through both views, with and without a swizzle. The swizzle takes only Red, Zero and One,
// so what the other channels of a depth or stencil texture read as does not matter.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void read_float(texture2d_array<float> t [[texture(0)]], constant uint2 &at [[buffer(0)]],
                       device float4 *out [[buffer(1)]]) { *out = t.read(uint2(0), at.x, at.y); }
kernel void read_uint(texture2d_array<uint> t [[texture(0)]], constant uint2 &at [[buffer(0)]],
                      device float4 *out [[buffer(1)]]) { *out = float4(t.read(uint2(0), at.x, at.y)); }
)";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> readFloat, readUint;
static int failures, checks;

static float depthOf(unsigned level, unsigned slice) { return 0.9f - 0.07f * level - 0.02f * slice; }
static unsigned stencilOf(unsigned level, unsigned slice) { return 0x10 * (level + 1) + slice + 1; }

typedef MTLTextureSwizzleChannels Swizzle;
static const MTLTextureSwizzle R = MTLTextureSwizzleRed, Z = MTLTextureSwizzleZero, O = MTLTextureSwizzleOne;

static float pick(MTLTextureSwizzle s, const float in[4]) {
    return s == Z ? 0.f : s == O ? 1.f : in[s - R];
}
static void apply(Swizzle s, float value[4]) {
    const float in[4] = {value[0], value[1], value[2], value[3]};
    value[0] = pick(s.red, in), value[1] = pick(s.green, in), value[2] = pick(s.blue, in), value[3] = pick(s.alpha, in);
}

static void read(id<MTLTexture> texture, bool isStencil, unsigned slice, unsigned level, float out[4]) {
    id<MTLBuffer> result = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:isStencil ? readUint : readFloat];
    [encoder setTexture:texture atIndex:0];
    const uint32_t at[2] = {slice, level};
    [encoder setBytes:at length:sizeof at atIndex:0];
    [encoder setBuffer:result offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    for (int c = 0; c < 4; ++c) out[c] = commands.status == MTLCommandBufferStatusCompleted ? ((float *)result.contents)[c] : -1;
}

// `parent` is a view of `source` with these swizzles of the original applied, levels and slices starting at the bases.
static void verify(const char *what, id<MTLTexture> view, bool isStencil, unsigned baseLevel, unsigned baseSlice,
                   const Swizzle *swizzles, int swizzleCount) {
    ++checks;
    if (!view) {
        printf("  %s: no view\n", what);
        ++failures;
        return;
    }
    int wrong = 0;
    char first[160] = "";
    for (unsigned slice = 0; slice < view.arrayLength; ++slice)
        for (unsigned level = 0; level < view.mipmapLevelCount; ++level) {
            const float value = isStencil ? stencilOf(level + baseLevel, slice + baseSlice)
                                          : depthOf(level + baseLevel, slice + baseSlice);
            float expect[4] = {value, 0, 0, 1};
            for (int i = 0; i < swizzleCount; ++i) apply(swizzles[i], expect);
            float got[4];
            read(view, isStencil, slice, level, got);
            // Without a swizzle only the first channel of a depth or stencil texture is defined.
            const int channels = swizzleCount ? 4 : 1;
            for (int c = 0; c < channels; ++c)
                if (std::fabs(got[c] - expect[c]) > 2e-4) {
                    if (!wrong++) snprintf(first, sizeof first, "level %u slice %u: got %g %g %g %g, want %g %g %g %g",
                                           level, slice, got[0], got[1], got[2], got[3],
                                           expect[0], expect[1], expect[2], expect[3]);
                }
        }
    if (wrong) {
        printf("  %s: %d channels wrong, first %s\n", what, wrong, first);
        ++failures;
    }
}

static void run(const char *name, MTLPixelFormat format, unsigned width, unsigned height) {
    const unsigned levels = 4, slices = 3;
    const bool stencil = format == MTLPixelFormatDepth32Float_Stencil8;
    const int before = failures;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:YES];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = slices;
    d.mipmapLevelCount = levels;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
    id<MTLTexture> texture = [device newTextureWithDescriptor:d];
    if (!texture) {
        printf("FAIL %s: no texture\n", name);
        ++failures;
        return;
    }
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    for (unsigned slice = 0; slice < slices; ++slice)
        for (unsigned level = 0; level < levels; ++level) {
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.depthAttachment.texture = texture;
            pass.depthAttachment.level = level;
            pass.depthAttachment.slice = slice;
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.storeAction = MTLStoreActionStore;
            pass.depthAttachment.clearDepth = depthOf(level, slice);
            if (stencil) {
                pass.stencilAttachment.texture = texture;
                pass.stencilAttachment.level = level;
                pass.stencilAttachment.slice = slice;
                pass.stencilAttachment.loadAction = MTLLoadActionClear;
                pass.stencilAttachment.storeAction = MTLStoreActionStore;
                pass.stencilAttachment.clearStencil = stencilOf(level, slice);
            }
            [[commands renderCommandEncoderWithDescriptor:pass] endEncoding];
        }
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        printf("FAIL %s: clear failed\n", name);
        ++failures;
        return;
    }
    const Swizzle s1 = MTLTextureSwizzleChannelsMake(Z, R, O, R);
    struct Plane { const char *name; MTLPixelFormat first, second; bool isStencil; };
    const Plane planes[] = {
        {"same format", format, format, false},
        {"stencil of stencil", MTLPixelFormatX32_Stencil8, MTLPixelFormatX32_Stencil8, true},
        {"stencil of combined", format, MTLPixelFormatX32_Stencil8, true},
        {"depth plane of depth plane", MTLPixelFormatDepth32Float, MTLPixelFormatDepth32Float, false},
    };
    for (const Plane &p : planes) {
        if (!stencil && (p.first != format || &p != planes)) continue;
        // Only this driver casts the combined format to its depth plane.
        if (stencil && p.first == MTLPixelFormatDepth32Float && [device.name hasPrefix:@"Apple"]) continue;
        // The combined format itself cannot be read as a float texture.
        const bool readable = !(stencil && p.second == format);
        if (!readable) continue;
        // At most one of the two views names a swizzle: a view without one takes its parent's.
        for (int swizzled = 0; swizzled < 3; ++swizzled) {
            id<MTLTexture> outer = swizzled == 1
                ? [texture newTextureViewWithPixelFormat:p.first textureType:MTLTextureType2DArray
                      levels:NSMakeRange(1, 3) slices:NSMakeRange(1, 2) swizzle:s1]
                : [texture newTextureViewWithPixelFormat:p.first textureType:MTLTextureType2DArray
                      levels:NSMakeRange(1, 3) slices:NSMakeRange(1, 2)];
            id<MTLTexture> inner = swizzled == 2
                ? [outer newTextureViewWithPixelFormat:p.second textureType:MTLTextureType2DArray
                      levels:NSMakeRange(1, 2) slices:NSMakeRange(1, 1) swizzle:s1]
                : [outer newTextureViewWithPixelFormat:p.second textureType:MTLTextureType2DArray
                      levels:NSMakeRange(1, 2) slices:NSMakeRange(1, 1)];
            const char *kind = swizzled == 0 ? "plain" : swizzled == 1 ? "outer swizzle" : "inner swizzle";
            char what[128];
            snprintf(what, sizeof what, "%s %ux%u %s, %s", name, width, height, p.name, kind);
            verify(what, inner, p.isStencil, 2, 2, &s1, swizzled ? 1 : 0);
        }
    }
    // A swizzle of the texture itself applies once.
    d.swizzle = s1;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    id<MTLTexture> swizzledTexture = [device newTextureWithDescriptor:d];
    if (swizzledTexture) {
        commands = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit copyFromTexture:texture toTexture:swizzledTexture];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        const MTLPixelFormat viewFormat = stencil ? MTLPixelFormatX32_Stencil8 : format;
        id<MTLTexture> outer = [swizzledTexture newTextureViewWithPixelFormat:viewFormat textureType:MTLTextureType2DArray
            levels:NSMakeRange(1, 3) slices:NSMakeRange(1, 2)];
        id<MTLTexture> inner = [outer newTextureViewWithPixelFormat:viewFormat textureType:MTLTextureType2DArray
            levels:NSMakeRange(1, 2) slices:NSMakeRange(1, 1)];
        char what[128];
        snprintf(what, sizeof what, "%s %ux%u swizzled texture, view of view", name, width, height);
        verify(what, inner, stencil, 2, 2, &s1, 1);
    }
    printf("%s %s %ux%u\n", failures == before ? "PASS" : "FAIL", name, width, height);
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        readFloat = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"read_float"] error:nil];
        readUint = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"read_uint"] error:nil];
        if (!readFloat || !readUint) {
            printf("cannot build the shaders: %s\n", error.localizedDescription.UTF8String ?: "?");
            return 2;
        }
        const struct { const char *name; MTLPixelFormat format; } formats[] = {
            {"D32S8", MTLPixelFormatDepth32Float_Stencil8}, {"D32", MTLPixelFormatDepth32Float},
            {"D16", MTLPixelFormatDepth16Unorm}};
        for (const auto &f : formats) {
            @autoreleasepool { run(f.name, f.format, 64, 64); }
            @autoreleasepool { run(f.name, f.format, 129, 97); }
        }
        printf("checks=%d failures=%d\n", checks, failures);
        return failures ? 1 : 0;
    }
}
