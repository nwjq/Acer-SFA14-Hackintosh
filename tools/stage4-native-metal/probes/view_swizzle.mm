// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation -framework IOSurface view_swizzle.mm -o view_swizzle
// Which channels a view of a view reads, and what its swizzle property says, as measured on an Apple M1 Pro:
// a swizzle given to newTextureViewWithPixelFormat:...swizzle: (the default one too) replaces that of the parent,
// and a view made without one keeps it.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void read_float(texture2d<float> t [[texture(0)]], device float4 *out [[buffer(0)]]) {
    constexpr sampler s(coord::pixel, filter::nearest);
    out[0] = t.read(uint2(0));
    out[1] = t.sample(s, float2(0.5));
}
kernel void read_uint(texture2d<uint> t [[texture(0)]], device float4 *out [[buffer(0)]]) {
    out[0] = out[1] = float4(t.read(uint2(0)));
}
struct Arguments { texture2d<float> t; };
kernel void read_argument(constant Arguments &a [[buffer(1)]], device float4 *out [[buffer(0)]]) {
    out[0] = out[1] = a.t.read(uint2(0));
}
)";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> readFloat, readUint, readArgument;
static id<MTLFunction> argumentFunction;
static int checks, failures, shown;

typedef MTLTextureSwizzleChannels Swizzle;
static const MTLTextureSwizzle Z = MTLTextureSwizzleZero, O = MTLTextureSwizzleOne, R = MTLTextureSwizzleRed,
                               G = MTLTextureSwizzleGreen, B = MTLTextureSwizzleBlue, A = MTLTextureSwizzleAlpha;
enum Way { kNone, kShort, kNoneRanges, kIdentity, kFirst, kSecond, kDescriptor, kDescriptorSecond, kWays };
static const char *const kWayNames[] = {"-", "format only", "ranges", "identity", "swizzle 1", "swizzle 2", "descriptor",
                                        "descriptor with swizzle 2"};

struct Source {
    const char *name;
    MTLPixelFormat format;           // of the texture
    bool depth;                      // only Red, Zero and One have a defined value
    bool uint;                       // read as stencil
    id<MTLTexture> (^make)(MTLTextureDescriptor *);
    bool ownSwizzle;                 // the texture can have a swizzle of its own
    MTLPixelFormat base;             // of the first view of a combined depth and stencil texture
    MTLPixelFormat other;            // a second format to view it in, or 0
};

static void channels(MTLPixelFormat format, float out[4]) {
    // The bytes are 51 102 153 204.
    const float a = 51 / 255.f, b = 102 / 255.f, c = 153 / 255.f, d = 204 / 255.f;
    float v[4] = {a, b, c, d};
    if (format == MTLPixelFormatBGRA8Unorm || format == MTLPixelFormatBGRA8Unorm_sRGB) v[0] = c, v[2] = a;
    if (format == MTLPixelFormatRGBA8Unorm_sRGB || format == MTLPixelFormatBGRA8Unorm_sRGB)
        for (int i = 0; i < 3; ++i) v[i] = std::pow((v[i] + 0.055f) / 1.055f, 2.4f);
    if (format == MTLPixelFormatR8Unorm) v[1] = v[2] = 0, v[3] = 1;
    if (format == MTLPixelFormatRG8Unorm) v[2] = 0, v[3] = 1;
    if (format == MTLPixelFormatA8Unorm) v[0] = v[1] = v[2] = 0, v[3] = a;
    if (format == MTLPixelFormatDepth32Float) v[0] = 0.25f, v[1] = v[2] = 0, v[3] = 1;
    if (format == MTLPixelFormatStencil8 || format == MTLPixelFormatX32_Stencil8) v[0] = 51, v[1] = v[2] = 0, v[3] = 1;
    memcpy(out, v, sizeof v);
}
static float pick(MTLTextureSwizzle s, const float in[4]) { return s == Z ? 0.f : s == O ? 1.f : in[s - R]; }

static id<MTLTexture> view(id<MTLTexture> parent, Way way, MTLPixelFormat format, Swizzle first, Swizzle second) {
    const MTLTextureType type = parent.textureType;
    const NSRange levels = NSMakeRange(0, 1), slices = NSMakeRange(0, 1);
    switch (way) {
        case kNone: return parent;
        case kShort: return [parent newTextureViewWithPixelFormat:format];
        case kNoneRanges: return [parent newTextureViewWithPixelFormat:format textureType:type levels:levels slices:slices];
        case kIdentity: case kFirst: case kSecond:
            return [parent newTextureViewWithPixelFormat:format textureType:type levels:levels slices:slices
                        swizzle:way == kIdentity ? MTLTextureSwizzleChannelsDefault : way == kFirst ? first : second];
        default: {
            if (@available(macOS 26.0, *)) {
                MTLTextureViewDescriptor *d = [MTLTextureViewDescriptor new];
                d.pixelFormat = format;
                d.textureType = type;
                d.levelRange = levels;
                d.sliceRange = slices;
                if (way == kDescriptorSecond) d.swizzle = second;
                return [parent newTextureViewWithDescriptor:d];
            }
            return nil;
        }
    }
}

static bool read(id<MTLTexture> texture, bool uint, bool argument, float out[8]) {
    id<MTLBuffer> result = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setBuffer:result offset:0 atIndex:0];
    if (argument) {
        id<MTLArgumentEncoder> arguments = [argumentFunction newArgumentEncoderWithBufferIndex:1];
        id<MTLBuffer> table = [device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
        [arguments setArgumentBuffer:table offset:0];
        [arguments setTexture:texture atIndex:0];
        [encoder setComputePipelineState:readArgument];
        [encoder setBuffer:table offset:0 atIndex:1];
        [encoder useResource:texture usage:MTLResourceUsageRead];
    } else {
        [encoder setComputePipelineState:uint ? readUint : readFloat];
        [encoder setTexture:texture atIndex:0];
    }
    [encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    memcpy(out, result.contents, 32);
    return commands.status == MTLCommandBufferStatusCompleted;
}

static void run(const Source &source, bool own) {
    const Swizzle first = source.depth ? MTLTextureSwizzleChannelsMake(Z, R, O, R) : MTLTextureSwizzleChannelsMake(A, R, O, G);
    const Swizzle second = source.depth ? MTLTextureSwizzleChannelsMake(O, Z, R, R) : MTLTextureSwizzleChannelsMake(G, B, A, R);
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:source.format width:64 height:64 mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    if (own) d.swizzle = first;
    id<MTLTexture> texture = source.make(d);
    if (!texture) {
        printf("  %s%s: no texture\n", source.name, own ? " (swizzled)" : "");
        ++failures;
        return;
    }
    const int before = failures;
    const MTLPixelFormat base = source.base ? source.base : source.format;
    // The first step also goes from the combined format to the plane that the shader reads.
    for (int outer = source.base ? kShort : kNone; outer < kWays; ++outer)
        for (int inner = kNone; inner < kWays; ++inner)
            // With a second format, the outer view, then the inner one, is in that format.
            for (int formats = 0; formats < (source.other ? 3 : 1); ++formats) {
                const MTLPixelFormat outerFormat = formats == 1 ? source.other : base;
                const MTLPixelFormat innerFormat = formats ? source.other : base;
                if ((formats == 1 && outer == kNone) || (formats == 2 && inner == kNone)) continue;
                id<MTLTexture> middle = view(texture, Way(outer), outerFormat, first, second);
                id<MTLTexture> last = middle ? view(middle, Way(inner), inner == kNone ? outerFormat : innerFormat, first, second) : nil;
                char what[160];
                snprintf(what, sizeof what, "%s%s: %s, then %s%s", source.name, own ? " (swizzled)" : "", kWayNames[outer],
                         kWayNames[inner], formats == 1 ? ", format changed first" : formats == 2 ? ", format changed second" : "");
                Swizzle want = own ? first : MTLTextureSwizzleChannelsDefault;
                for (int step : {outer, inner}) {
                    if (step == kIdentity || step == kDescriptor) want = MTLTextureSwizzleChannelsDefault;
                    if (step == kFirst) want = first;
                    if (step == kSecond || step == kDescriptorSecond) want = second;
                }
                ++checks;
                if (!last) {
                    ++failures;
                    if (shown++ < 40) printf("  %s: no view\n", what);
                    continue;
                }
                float in[4], expect[4], got[8];
                channels(last.pixelFormat, in);
                expect[0] = pick(want.red, in), expect[1] = pick(want.green, in), expect[2] = pick(want.blue, in),
                expect[3] = pick(want.alpha, in);
                const bool plain = want.red == R && want.green == G && want.blue == B && want.alpha == A;
                const Swizzle has = last.swizzle;
                bool wrong = has.red != want.red || has.green != want.green || has.blue != want.blue || has.alpha != want.alpha;
                const bool said = wrong;
                for (int argument = 0; argument < (source.uint ? 1 : 2); ++argument) {
                    const bool completed = read(last, source.uint, argument, got);
                    for (int i = 0; i < 8; ++i)
                        // Without a swizzle only the first channel of depth and stencil is defined.
                        if (!(source.depth && plain && i % 4) && !(std::fabs(got[i] - expect[i % 4]) < 0.01f)) wrong = true;
                    wrong |= !completed;
                    if (wrong && !said) break;
                }
                if (wrong) {
                    ++failures;
                    if (shown++ < 40)
                        printf("  %s: read %g %g %g %g want %g %g %g %g, swizzle %d%d%d%d want %d%d%d%d\n", what, got[0], got[1],
                               got[2], got[3], expect[0], expect[1], expect[2], expect[3], (int)has.red, (int)has.green,
                               (int)has.blue, (int)has.alpha, (int)want.red, (int)want.green, (int)want.blue, (int)want.alpha);
                }
            }
    printf("%s %s%s\n", failures == before ? "PASS" : "FAIL", source.name, own ? " (swizzled)" : "");
}

static const uint8_t kBytes[4] = {51, 102, 153, 204};
static void fill(void *out, NSUInteger pixel, NSUInteger row) {
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) memcpy((uint8_t *)out + y * row + x * pixel, kBytes, pixel);
}
static void upload(id<MTLTexture> texture, NSUInteger pixel) {
    uint8_t data[64 * 64 * 4];
    fill(data, pixel, 64 * pixel);
    [texture replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:data bytesPerRow:64 * pixel];
}
static id<MTLTexture> depthTexture(MTLTextureDescriptor *d, bool mips) {
    const Swizzle swizzle = d.swizzle;
    if (swizzle.red != R || swizzle.green != G || swizzle.blue != B || swizzle.alpha != A) {
        // A swizzled texture cannot be rendered to: clear one without a swizzle and copy it.
        MTLTextureDescriptor *plain = [d copy];
        plain.swizzle = MTLTextureSwizzleChannelsDefault;
        id<MTLTexture> from = depthTexture(plain, mips);
        d.storageMode = MTLStorageModePrivate;
        d.mipmapLevelCount = mips ? 3 : 1;
        id<MTLTexture> texture = [device newTextureWithDescriptor:d];
        if (!from || !texture) return nil;
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit copyFromTexture:from toTexture:texture];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        return texture;
    }
    d.storageMode = MTLStorageModePrivate;
    d.usage |= MTLTextureUsageRenderTarget;
    d.mipmapLevelCount = mips ? 3 : 1;
    id<MTLTexture> texture = [device newTextureWithDescriptor:d];
    if (!texture) return nil;
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.depthAttachment.texture = texture;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionStore;
    pass.depthAttachment.clearDepth = 0.25;
    if (d.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
        pass.stencilAttachment.texture = texture;
        pass.stencilAttachment.loadAction = MTLLoadActionClear;
        pass.stencilAttachment.storeAction = MTLStoreActionStore;
        pass.stencilAttachment.clearStencil = 51;
    }
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    [[commands renderCommandEncoderWithDescriptor:pass] endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    return texture;
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        readFloat = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"read_float"] error:nil];
        readUint = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"read_uint"] error:nil];
        argumentFunction = [library newFunctionWithName:@"read_argument"];
        readArgument = [device newComputePipelineStateWithFunction:argumentFunction error:nil];
        if (!readFloat || !readUint || !readArgument) {
            printf("cannot build the shaders: %s\n", error.localizedDescription.UTF8String ?: "?");
            return 2;
        }
        auto plain = ^id<MTLTexture>(MTLTextureDescriptor *d) {
            id<MTLTexture> t = [device newTextureWithDescriptor:d];
            upload(t, d.pixelFormat == MTLPixelFormatR8Unorm || d.pixelFormat == MTLPixelFormatA8Unorm ? 1
                      : d.pixelFormat == MTLPixelFormatRG8Unorm ? 2 : 4);
            return t;
        };
        auto heap = ^id<MTLTexture>(MTLTextureDescriptor *d) {
            static NSMutableArray *heaps;
            if (!heaps) heaps = [NSMutableArray new];
            d.storageMode = MTLStorageModeShared;
            MTLHeapDescriptor *h = [MTLHeapDescriptor new];
            h.size = 1 << 20;
            h.storageMode = MTLStorageModeShared;
            id<MTLHeap> memory = [device newHeapWithDescriptor:h];
            [heaps addObject:memory];
            id<MTLTexture> t = [memory newTextureWithDescriptor:d];
            upload(t, 4);
            return t;
        };
        auto buffer = ^id<MTLTexture>(MTLTextureDescriptor *d) {
            d.storageMode = MTLStorageModeShared;
            id<MTLBuffer> memory = [device newBufferWithLength:256 * 64 options:MTLResourceStorageModeShared];
            fill(memory.contents, 4, 256);
            return [memory newTextureWithDescriptor:d offset:0 bytesPerRow:256];
        };
        auto surface = ^id<MTLTexture>(MTLTextureDescriptor *d) {
            d.storageMode = MTLStorageModeShared;
            IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth: @64, (id)kIOSurfaceHeight: @64,
                (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA')});
            IOSurfaceLock(s, 0, nullptr);
            fill(IOSurfaceGetBaseAddress(s), 4, IOSurfaceGetBytesPerRow(s));
            IOSurfaceUnlock(s, 0, nullptr);
            id<MTLTexture> t = [device newTextureWithDescriptor:d iosurface:s plane:0];
            CFRelease(s);
            return t;
        };
        auto depth = ^id<MTLTexture>(MTLTextureDescriptor *d) { return depthTexture(d, false); };
        auto depthMips = ^id<MTLTexture>(MTLTextureDescriptor *d) { return depthTexture(d, true); };
        const MTLPixelFormat rgba = MTLPixelFormatRGBA8Unorm, bgra = MTLPixelFormatBGRA8Unorm;
        const Source sources[] = {
            {"RGBA8", rgba, false, false, plain, true, MTLPixelFormatInvalid, bgra},
            {"BGRA8", bgra, false, false, plain, true, MTLPixelFormatInvalid, rgba},
            {"RGBA8 and sRGB", rgba, false, false, plain, true, MTLPixelFormatInvalid, MTLPixelFormatRGBA8Unorm_sRGB},
            {"R8", MTLPixelFormatR8Unorm, false, false, plain, true, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
            {"RG8", MTLPixelFormatRG8Unorm, false, false, plain, true, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
            {"A8", MTLPixelFormatA8Unorm, false, false, plain, true, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
            {"D32", MTLPixelFormatDepth32Float, true, false, depth, true, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
            {"D32 with levels", MTLPixelFormatDepth32Float, true, false, depthMips, true, MTLPixelFormatInvalid, MTLPixelFormatInvalid},
            {"stencil of D32S8", MTLPixelFormatDepth32Float_Stencil8, true, true, depth, true, MTLPixelFormatX32_Stencil8, MTLPixelFormatInvalid},
            {"stencil of D32S8 with levels", MTLPixelFormatDepth32Float_Stencil8, true, true, depthMips, true, MTLPixelFormatX32_Stencil8, MTLPixelFormatInvalid},
            {"heap", rgba, false, false, heap, true, MTLPixelFormatInvalid, bgra},
            {"buffer texture", bgra, false, false, buffer, true, MTLPixelFormatInvalid, rgba},
            {"IOSurface", bgra, false, false, surface, true, MTLPixelFormatInvalid, rgba},
        };
        for (const Source &source : sources)
            for (int own = 0; own <= (source.ownSwizzle ? 1 : 0); ++own)
                @autoreleasepool { run(source, own); }
        printf("checks=%d failures=%d\n", checks, failures);
        return failures ? 1 : 0;
    }
}
