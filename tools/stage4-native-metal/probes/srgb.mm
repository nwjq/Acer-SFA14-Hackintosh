// SPDX-License-Identifier: MIT
// Narrow sRGB masks. Validate stored bytes and shader-visible linear values
// independently. A linear view of the same allocation must not decode twice.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void lookup(texture2d<float> image [[texture(0)]],device float4 *out [[buffer(0)]],
                   uint x [[thread_position_in_grid]]) {
    constexpr sampler linear(coord::normalized,filter::linear);
    out[2*x] = image.read(uint2(x,0));
    out[2*x+1] = image.sample(linear,float2(float(x+1)/256.0f,0.5f),level(0));
}
vertex float4 vertexMain(uint n [[vertex_id]]) {
    return float4(n==1?3:-1,n==2?3:-1,0,1);
}
fragment float4 fragmentMain(float4 p [[position]]) {
    float x=floor(p.x)/255.f;
    return float4(x,1-x,0,.5f);
}
)";
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> compute;
static id<MTLLibrary> library;
static unsigned cases, failures;
static void report(const char *kind, unsigned n, bool ok, double worst = 0) {
    cases++;
    failures += !ok;
    if (n)
        printf("%s %u-channel %s max=%.6g\n", ok ? "PASS" : "FAIL", n, kind, worst);
    else
        printf("%s %s\n", ok ? "PASS" : "FAIL", kind);
}
static double decode(double v) { return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4); }
static double encode(double v) { return v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1 / 2.4) - 0.055; }
static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    fprintf(stderr, "GPU error %s\n", cb.error.localizedDescription.UTF8String);
    return false;
}
static id<MTLTexture> make(MTLPixelFormat fmt, NSUInteger samples = 1, bool mip = false) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:256 height:8 mipmapped:mip];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    if (samples > 1) {
        d.storageMode = MTLStorageModePrivate;
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = samples;
    } else
        d.storageMode = MTLStorageModeShared;
    return [device newTextureWithDescriptor:d];
}
static double ramp(unsigned x, unsigned c) { return (c ? 255 - x : x) / 255.; }
static float control[256 * 8];
static void sample(unsigned n, MTLPixelFormat format, MTLPixelFormat view, const char *name, bool gamma) {
    auto t = make(format);
    std::vector<uint8_t> data(256 * 8 * n);
    for (unsigned i = 0; i < 256 * 8; ++i)
        for (unsigned c = 0; c < n; c++)
            data[i * n + c] = c < 2 ? uint8_t(round(255 * ramp(i % 256, c))) : uint8_t(c == 3 ? 255 : 0);
    [t replaceRegion:MTLRegionMake2D(0, 0, 256, 8) mipmapLevel:0 withBytes:data.data() bytesPerRow:256 * n];
    auto read = view == format ? t : [t newTextureViewWithPixelFormat:view];
    auto out = [device newBufferWithLength:256 * 8 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!read || !out) {
        report(name, n, false);
        return;
    }
    auto cb = [queue commandBuffer];
    auto cs = [cb computeCommandEncoder];
    [cs setComputePipelineState:compute];
    [cs setTexture:read atIndex:0];
    [cs setBuffer:out offset:0 atIndex:0];
    [cs dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [cs endEncoding];
    if (!finish(cb)) {
        report(name, n, false);
        return;
    }
    auto values = (const float *)out.contents;
    auto ref = [&](unsigned x, unsigned c) {
        if (c >= n || c >= 2)
            return double(c == 3);
        double v = ramp(x, c);
        return gamma ? decode(v) : v;
    };
    double err[2] = {};
    double delta = 0;
    for (unsigned x = 0; x < 256; ++x)
        for (unsigned c = 0; c < 4; c++)
            for (unsigned mode = 0; mode < 2; mode++) {
                double wanted = (ref(x, c) + ref(std::min(255u, x + mode), c)) / 2;
                double actual = values[8 * x + mode * 4 + c];
                unsigned idx = 8 * x + mode * 4 + c;
                if (n == 4)
                    control[idx] = actual;
                else if (gamma && c < n)
                    delta = std::max(delta, std::abs(actual - control[idx]));
                err[mode] = std::isfinite(actual) ? std::max(err[mode], std::abs(wanted - actual)) : INFINITY;
            }
    printf("read=%.6g bilinear=%.6g\n", err[0], err[1]);
    // Allow one 8-bit linear step for hardware gamma approximation, and
    // separately enforce parity with the native RGBA8 sRGB texture path.
    printf("RGBA8 delta=%.6g\n", delta);
    double limit = gamma ? 1. / 255 : 0.001;
    report(name, n, err[0] <= limit && err[1] <= limit && delta < .0005, std::max(err[0], err[1]));
}
static void draw(unsigned n, MTLPixelFormat fmt, unsigned samples, bool blend, bool clear) {
    char label[64];
    snprintf(label, sizeof label, "%ux %s", samples, clear ? "clear" : blend ? "blend" : "draw");
    auto tex = make(fmt);
    auto dest = samples == 1 ? tex : make(fmt, samples);
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"vertexMain"];
    d.fragmentFunction = [library newFunctionWithName:@"fragmentMain"];
    d.rasterSampleCount = samples;
    auto a = d.colorAttachments[0];
    a.pixelFormat = fmt;
    a.blendingEnabled = blend;
    a.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    a.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    NSError *error = nil;
    auto p = [device newRenderPipelineStateWithDescriptor:d error:&error];
    if (!p || !tex || !dest) {
        report(label, n, false);
        return;
    }
    auto desc = [MTLRenderPassDescriptor renderPassDescriptor];
    auto att = desc.colorAttachments[0];
    att.texture = dest;
    att.loadAction = MTLLoadActionClear;
    att.clearColor = MTLClearColorMake(.125, .75, .5, 1);
    if (samples > 1) {
        att.resolveTexture = tex;
        att.storeAction = MTLStoreActionMultisampleResolve;
    } else
        att.storeAction = MTLStoreActionStore;
    auto cb = [queue commandBuffer];
    auto encoder = [cb renderCommandEncoderWithDescriptor:desc];
    if (!clear) {
        [encoder setRenderPipelineState:p];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [encoder endEncoding];
    if (!finish(cb)) {
        report(label, n, false);
        return;
    }
    std::vector<uint8_t> output(256 * 8 * n);
    [tex getBytes:output.data() bytesPerRow:256 * n fromRegion:MTLRegionMake2D(0, 0, 256, 8) mipmapLevel:0];
    double peak = 0;
    for (unsigned i = 0; i < 256 * 8; i++)
        for (unsigned c = 0; c < n; c++) {
            double bg = c ? .75 : .125, fg = ramp(i % 256, c), v = clear ? bg : blend ? (bg + fg) / 2 : fg;
            peak = std::max(peak, std::abs(double(output[i * n + c]) - 255 * encode(v)));
        }
    report(label, n, peak <= 2, peak);
}
static void mip(unsigned n, MTLPixelFormat fmt) {
    auto tex = make(fmt, 1, true);
    if (!tex) {
        report("mip", n, false);
        return;
    }
    std::vector<uint8_t> data(8 * 256 * n);
    for (unsigned i = 0; i < 8 * 256; i++) {
        data[i * n] = (i & 1) ? 255 : 0;
        if (n == 2)
            data[i * n + 1] = (i & 1) ? 176 : 32;
    }
    [tex replaceRegion:MTLRegionMake2D(0, 0, 256, 8) mipmapLevel:0 withBytes:data.data() bytesPerRow:256 * n];
    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    [blit generateMipmapsForTexture:tex];
    [blit endEncoding];
    if (!finish(cb)) {
        report("mip", n, false);
        return;
    }
    double peak = 0;
    for (unsigned m = 1; m < tex.mipmapLevelCount; m++) {
        unsigned w = 256 >> m, h = std::max(1u, 8u >> m);
        [tex getBytes:data.data() bytesPerRow:w * n fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:m];
        for (unsigned i = 0; i < w * h; i++)
            for (unsigned c = 0; c < n; c++) {
                double expected = 255 * encode(c ? (decode(176. / 255) + decode(32. / 255)) / 2 : .5);
                peak = std::max(peak, std::abs(data[i * n + c] - expected));
            }
    }
    report("mip", n, peak <= 2, peak);
}
// Compare Metal's own descriptions against the same device without the
// format-specific answers. Include private video and reserved slots.
// No textures are created for the unsupported formats.
struct Info {
    uint64_t label, flags, kind, bytes, components, width, height;
};
using GetInfo = Info (*)(id, MTLPixelFormat);
@interface BaselineDevice : NSObject
@end
@implementation BaselineDevice
- (BOOL)supportsFamily:(MTLGPUFamily)family {
    if (family == MTLGPUFamilyApple1)
        return NO;
    return [device supportsFamily:family];
}
- (id)forwardingTargetForSelector:(SEL)selector {
    return device;
}
@end
static void validateFormats() {
    auto query = reinterpret_cast<GetInfo>(dlsym(RTLD_DEFAULT, "MTLPixelFormatGetInfoForDevice"));
    if (!query || [[NSProcessInfo processInfo] operatingSystemVersion].majorVersion != 27) {
        report("format queries unavailable", 0, false);
        return;
    }
    auto baseline = [BaselineDevice new];
    unsigned changed = 0;
    for (unsigned i = 0; i < 608; i++) {
        auto fmt = MTLPixelFormat(i);
        Info a = query(device, fmt);
        if (i == MTLPixelFormatR8Unorm_sRGB || i == MTLPixelFormatRG8Unorm_sRGB) {
            unsigned n = i == MTLPixelFormatR8Unorm_sRGB ? 1 : 2;
            report("sRGB metadata", n, a.flags && a.kind == n && a.bytes == n);
            continue;
        }
        if (i == 170 || i == 172 || i == 174 || i == 176 || (i >= 178 && i <= 183)) {
            unsigned size = (i >= 174 && i <= 179) ? 16 : 8;
            bool color = i == 179 || i == 181 || i == 183;
            char name[40];
            snprintf(name, sizeof name, "ETC2/EAC metadata %u", i);
            report(name, 0,
                   a.flags == (color ? 0x30c05 : 0x30405) && a.bytes == size && a.components == 4 && a.width == 4 &&
                       a.height == 1);
            continue;
        }
        if (i >= 40 && i <= 44) {
            char name[40];
            snprintf(name, sizeof name, "packed metadata %u", i);
            report(name, 0, a.flags == 0x3019d && a.bytes == 2 && a.kind == 2 &&
                            (a.components & 255) == (i == 40 ? 3 : 4));
            continue;
        }
        Info b = query(baseline, fmt);
        if (a.flags != b.flags || a.bytes != b.bytes || a.kind != b.kind || a.components != b.components ||
            a.width != b.width || a.height != b.height) {
            if (!changed)
                fprintf(stderr, "unrelated format changed: %u\n", i);
            changed++;
        }
    }
    report("unrelated formats", 0, changed == 0, changed);
    report("family", 0, ![device supportsFamily:MTLGPUFamilyApple1]);
}
int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--x1e")))
        return 2;
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        library = [device newLibraryWithSource:source options:nil error:&error];
        if (library)
            compute = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"lookup"]
                                                            error:&error];
        if (!device || !queue || !compute) {
            fprintf(stderr, "setup failed %s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        if (argc == 2)
            validateFormats();
        sample(4, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatRGBA8Unorm_sRGB, "RGBA control", true);
        for (unsigned n : {1u, 2u}) {
            auto linear = n == 1 ? MTLPixelFormatR8Unorm : MTLPixelFormatRG8Unorm;
            auto gamma = n == 1 ? MTLPixelFormatR8Unorm_sRGB : MTLPixelFormatRG8Unorm_sRGB;
            mip(n, gamma);
            sample(n, gamma, gamma, "sRGB read", true);
            sample(n, gamma, linear, "linear view", false);
            sample(n, linear, gamma, "sRGB view", true);
            for (unsigned samples : {1u, 2u, 4u}) {
                draw(n, gamma, samples, false, true);
                draw(n, gamma, samples, false, false);
                draw(n, gamma, samples, true, false);
            }
        }
        printf("%u cases %u failed\n", cases, failures);
        return failures ? 1 : 0;
    }
}
