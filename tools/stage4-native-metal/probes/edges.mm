// SPDX-License-Identifier: MIT
// Check samples outside and just inside each texture edge against an Apple GPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
struct S {sampler sm [[id(0)]];};
kernel void test(texture2d<float> tex [[texture(0)]],sampler sm [[sampler(0)]],constant S &arg [[buffer(0)]],
                 constant float2 *uv [[buffer(1)]], device float4 *out [[buffer(2)]],uint i [[thread_position_in_grid]]){
    auto p=uv[i];
    out[i*2]=tex.sample(sm,p);
    out[i*2+1]=tex.sample(arg.sm,p);
}

template<filter F>
inline void atEdge(texture2d<float> t, constant float2 *coords, device float4 *out, uint i) {
    constexpr sampler a(coord::normalized,address::clamp_to_edge,F);
    constexpr sampler b(coord::normalized,address::mirrored_repeat,F);
    constexpr sampler c(coord::normalized,address::repeat,F);
    constexpr sampler d(coord::normalized,address::clamp_to_zero,F);
    constexpr sampler e(coord::normalized,address::clamp_to_border,border_color::opaque_black,F);
    constexpr sampler f(coord::normalized,address::clamp_to_border,border_color::opaque_white,F);
    constexpr sampler g(coord::normalized,address::clamp_to_border,border_color::transparent_black,F);
    constexpr sampler h(coord::pixel,address::clamp_to_edge,F);
    float2 p=coords[i];
    out[i*8]=t.sample(a,p);
    out[i*8+1]=t.sample(b,p);
    out[i*8+2]=t.sample(c,p);
    out[i*8+3]=t.sample(d,p);
    out[i*8+4]=t.sample(e,p);
    out[i*8+5]=t.sample(f,p);
    out[i*8+6]=t.sample(g,p);
    out[i*8+7]=t.sample(h,p);
}


kernel void edges(texture2d<float> t [[texture(0)]], constant float2 *coords [[buffer(0)]],device float4 *out [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    atEdge<filter::nearest>(t,coords,out,i);
}
kernel void smoothEdges(texture2d<float> t [[texture(0)]], constant float2 *coords [[buffer(0)]],device float4 *out [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    atEdge<filter::linear>(t,coords,out,i);
}
)";
static const float uv[][2] = {
    {-.125f, .375f},  {.375f, -.125f}, {1.125f, .375f},    {.375f, 1.125f},  {-1.375f, -1.625f}, {2.375f, 2.625f},
    {-.0625f, .125f}, {.0625f, .125f}, {.9375f, .375f},    {1.0625f, .375f}, {.625f, -.0625f},   {.625f, .0625f},
    {.625f, 1.0625f}, {.625f, .9375f}, {-.0625f, 1.0625f}, {.375f, .375f},   {.5f, .5f},         {.625f, .625f}};
static constexpr unsigned count = sizeof(uv) / sizeof(uv[0]);
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeState, inlineState[2];
static id<MTLArgumentEncoder> enc;
static FILE *ref;
static bool writing;
struct Format {
    const char *name;
    MTLPixelFormat fmt;
    unsigned bytes;
    bool view = false;
};
// Each filter starts with mode 0, where one extra dispatch captures the
// eight inline samplers for this texture to compare with the dynamic ones.
static float inlines[count * 32];
static bool sample(Format fmt, unsigned filter, unsigned mode) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt.fmt width:4 height:4 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    if (fmt.view)
        td.usage |= MTLTextureUsagePixelFormatView;
    td.storageMode = MTLStorageModeShared;
    auto t = [dev newTextureWithDescriptor:td];
    auto sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilter(filter);
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressMode(std::min(mode, 5u));
    // Deliberately choose a non-default border with clamp-to-zero.
    if (mode == 8)
        sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToZero;
    if (mode == 9) {
        sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        sd.normalizedCoordinates = NO;
    }
    if (mode >= 5 && mode < 9)
        sd.borderColor = MTLSamplerBorderColor(std::min(mode - 5, 2u));
    auto sm = [dev newSamplerStateWithDescriptor:sd];
    auto arg = [dev newBufferWithLength:enc.encodedLength options:MTLResourceStorageModeShared];
    float values[count * 8] = {};
    auto out = [dev newBufferWithLength:sizeof(values) options:MTLResourceStorageModeShared];
    if (!t || !sm || !arg || !out) {
        puts("missing resource");
        return false;
    }
    unsigned char texels[128];
    for (unsigned i = 0; i < sizeof(texels); i++)
        texels[i] = (i * 53 + 17) % 251;
    [t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:texels bytesPerRow:4 * fmt.bytes];
    if (fmt.view) {
        const auto sw = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleAlpha, MTLTextureSwizzleOne,
                                                      MTLTextureSwizzleRed, MTLTextureSwizzleAlpha);
        t = [t newTextureViewWithPixelFormat:fmt.fmt
                                 textureType:MTLTextureType2D
                                      levels:NSMakeRange(0, 1)
                                      slices:NSMakeRange(0, 1)
                                     swizzle:sw];
        if (!t) {
            puts("missing view");
            return false;
        }
    }
    [enc setArgumentBuffer:arg offset:0];
    [enc setSamplerState:sm atIndex:0];
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipeState];
    [e setTexture:t atIndex:0];
    [e setSamplerState:sm atIndex:0];
    [e setBuffer:arg offset:0 atIndex:0];
    [e setBytes:uv length:sizeof(uv) atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(count, 1, 1)];
    [e endEncoding];
    id<MTLBuffer> extra = nil;
    if (mode == 0) {
        extra = [dev newBufferWithLength:sizeof(inlines) options:MTLResourceStorageModeShared];
        auto inlinePass = [cb computeCommandEncoder];
        [inlinePass setComputePipelineState:inlineState[filter]];
        [inlinePass setTexture:t atIndex:0];
        [inlinePass setBytes:uv length:sizeof(uv) atIndex:0];
        [inlinePass setBuffer:extra offset:0 atIndex:1];
        [inlinePass dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(count, 1, 1)];
        [inlinePass endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"%@", cb.error);
        return false;
    }
    if (extra)
        memcpy(inlines, extra.contents, sizeof(inlines));
    const float *v = (const float *)out.contents;
    if (writing) {
        if (fwrite(v, sizeof(values), 1, ref) != 1)
            return false;
        memcpy(values, v, sizeof(values));
    } else if (fread(values, sizeof(values), 1, ref) != 1)
        return false;
    unsigned bad = 0, at = 0;
    float worst = 0;
    for (unsigned i = 0; i < count * 8; i++) {
        float err = std::abs(v[i] - values[i]);
        if (!std::isfinite(v[i]) || !std::isfinite(values[i]) || err > .005f || fabs(v[i] - v[i ^ 4]) > 1e-5f) {
            if (!bad || err > worst) {
                at = i;
                worst = err;
            }
            bad++;
        }
    }
    if (bad)
        printf("%u errors at %u mode %u c%u got %g expect %g ", bad, at / 8, at % 8 / 4, at % 4, v[at], values[at]);
    static const int corresponding[] = {0, -1, 2, 1, 3, 6, 4, 5, -1, 7};
    unsigned missed = 0;
    if (corresponding[mode] >= 0)
        for (unsigned i = 0; i < count; i++)
            for (unsigned c = 0; c < 4; c++) {
                float got = inlines[i * 32 + corresponding[mode] * 4 + c];
                if (!std::isfinite(got) || std::abs(got - values[i * 8 + c]) > .005f) {
                    if (missed++ == 0)
                        printf("inline at %u c%u got %g want %g ", i, c, got, values[i * 8 + c]);
                }
            }
    bad += missed;
    return bad == 0;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3)
            return 2;
        writing = !strcmp(argv[1], "write");
        ref = fopen(argv[2], writing ? "wb" : "rb");
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:shader options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 2;
        }
        for (unsigned i = 0; i < 2; i++) {
            inlineState[i] =
                [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:i ? @"smoothEdges" : @"edges"]
                                                   error:&err];
            if (!inlineState[i]) {
                NSLog(@"%@", err);
                return 2;
            }
        }
        auto fn = [lib newFunctionWithName:@"test"];
        enc = [fn newArgumentEncoderWithBufferIndex:0];
        pipeState = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!ref || !enc || !pipeState) {
            NSLog(@"%@", err);
            return 2;
        }
        const Format formats[] = {
            {"R8", MTLPixelFormatR8Unorm, 1},          {"RG8", MTLPixelFormatRG8Unorm, 2},
            {"RGBA8", MTLPixelFormatRGBA8Unorm, 4},    {"BGRA8", MTLPixelFormatBGRA8Unorm, 4},
            {"A8", MTLPixelFormatA8Unorm, 1},          {"A8-view", MTLPixelFormatA8Unorm, 1, true},
            {"sRGB", MTLPixelFormatRGBA8Unorm_sRGB, 4}};
        unsigned pass = 0, fail = 0;
        for (auto f : formats)
            for (unsigned filter : {0, 1})
                for (unsigned mode = 0; mode < 10; mode++)
                    @autoreleasepool {
                        bool ok = sample(f, filter, mode);
                        printf("%s %s %u %u\n", ok ? "ok" : "FAIL", f.name, filter, mode);
                        pass += ok;
                        fail += !ok;
                    }
        if (fclose(ref))
            return 2;
        printf("Passed %u failed %u\n", pass, fail);
        return fail != 0;
    }
}
