// SPDX-License-Identifier: MIT
// perfsuite GROUP   -- everyday operations, timed. Run through compare.py (old driver vs new driver).
// Output: "R name gpu_ms cpu_ms wall_ms" (medians). gpu = GPUEndTime-GPUStartTime with NM_GPU_TIMESTAMPS=1,
// cpu = creating the command buffer until commit returns, wall = time per command buffer with three in flight.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <CoreVideo/CoreVideo.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <unistd.h>
#include <vector>
#include <pthread/qos.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib;
static const int W = 2560, H = 1600;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double med(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static void result(const char *name, double g, double c, double w) { printf("R %s %.4f %.4f %.4f\n", name, g, c, w); fflush(stdout); }

// Three command buffers in flight, as applications do, so that the GPU does not drop its clock between them.
// Runs for about 0.3 s and at least `iters` times; cpu and gpu are medians, wall is the time per command buffer.
static void bench(const std::string &name, int iters, void (^body)(id<MTLCommandBuffer>, int), int warm = 3) {
    // ONLY=text runs the tests with that text in the name, LONG=seconds each for that long, to sample the process meanwhile.
    static const char *only = getenv("ONLY"), *longer = getenv("LONG");
    if (only && name.find(only) == std::string::npos) return;
    std::vector<double> g, c;
    std::vector<id<MTLCommandBuffer>> flight;
    std::vector<id<MTLCommandBuffer>> *f = &flight;
    double start = now(), measured = 0;
    int done = 0, i = 0;
    auto take = [&](bool count) {
        id<MTLCommandBuffer> cb = f->front(); f->erase(f->begin());
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { printf("E %s %s\n", name.c_str(), cb.error.localizedDescription.UTF8String); exit(3); }
        if (count) g.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
    };
    auto submit = [&](bool count) {
        @autoreleasepool {
            if (flight.size() == 3) take(done++ >= 0 && count);
            double a = now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            body(cb, i++);
            [cb commit];
            if (count) c.push_back(now() - a);
            flight.push_back(cb);
        }
    };
    for (int k = 0; k < warm || now() - start < 80; k++) { submit(false); if (k >= 200) break; }
    while (!flight.empty()) @autoreleasepool { take(false); }
    double t0 = now();
    int n = 0;
    while (n < iters || (now() - t0 < 250 && n < 400) || (longer && now() - t0 < 1e3 * atof(longer))) { submit(true); n++; }
    while (!flight.empty()) @autoreleasepool { take(true); }
    measured = (now() - t0) / n;
    result(name.c_str(), med(g), med(c), measured);
}

static NSString *SRC = @R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float2 uv; float4 c; };
struct U { float2 off; float2 size; float z; float a; };
vertex V quad_v(uint id [[vertex_id]], constant U &u [[buffer(0)]]) {
  float2 t = float2((id << 1) & 2, id & 2);
  V o; o.p = float4(u.off + t * u.size, u.z, 1); o.uv = t; o.c = float4(t, u.z, u.a); return o; }
fragment float4 color_f(V v [[stage_in]]) { return v.c; }
fragment float4 color2_f(V v [[stage_in]], constant float4 &k [[buffer(0)]]) { return v.c * k; }
fragment float4 tex_f(V v [[stage_in]], texture2d<float> t [[texture(0)]]) {
  constexpr sampler s(filter::linear); return t.sample(s, v.uv) * float4(1, 1, 1, v.c.a); }
fragment float4 fetch_f(V v [[stage_in]], float4 d [[color(0)]]) { return float4(mix(d.rgb, 1.0 - d.rgb * v.c.rgb, v.c.a), 1); }
fragment float4 blur_f(V v [[stage_in]], texture2d<float> t [[texture(0)]]) {
  constexpr sampler s(filter::linear, address::clamp_to_edge);
  float2 px = 1.0 / float2(t.get_width(), t.get_height());
  return (t.sample(s, v.uv + px * float2(-1, -1)) + t.sample(s, v.uv + px * float2(1, -1)) +
          t.sample(s, v.uv + px * float2(-1, 1)) + t.sample(s, v.uv + px * float2(1, 1))) * 0.25; }
fragment float4 video_f(V v [[stage_in]], texture2d<float> y [[texture(0)]], texture2d<float> c [[texture(1)]]) {
  constexpr sampler s(filter::linear);
  float l = 1.164 * (y.sample(s, v.uv).r - 0.0627); float2 uv = c.sample(s, v.uv).rg - 0.5;
  return float4(l + 1.793 * uv.y, l - 0.213 * uv.x - 0.533 * uv.y, l + 2.112 * uv.x, 1); }
kernel void box5(texture2d<float, access::read> in [[texture(0)]], texture2d<float, access::write> out [[texture(1)]], uint2 g [[thread_position_in_grid]]) {
  float4 s = 0; for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) s += in.read(uint2(clamp(int2(g) + int2(x, y), int2(0), int2(in.get_width() - 1, in.get_height() - 1))));
  out.write(s / 25.0, g); }
kernel void rw(texture2d<float, access::read_write> t [[texture(0)]], uint2 g [[thread_position_in_grid]]) { t.write(t.read(g) * 0.999 + 0.001, g); }
kernel void tgmem(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], threadgroup float *m [[threadgroup(0)]],
  uint g [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]], uint gid [[threadgroup_position_in_grid]]) {
  m[l] = in[g];
  for (uint k = n / 2; k; k /= 2) { threadgroup_barrier(mem_flags::mem_threadgroup); if (l < k) m[l] += m[l + k]; }
  threadgroup_barrier(mem_flags::mem_threadgroup); if (l == 0) out[gid] = m[0]; }
kernel void simd_k(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], uint g [[thread_position_in_grid]]) {
  float x = in[g]; for (int i = 0; i < 16; i++) { x = simd_sum(x) * 0.01 + simd_shuffle(x, i & 7) * 0.5 + simd_max(x) * 0.1; } out[g] = x; }
kernel void tiny(device float *b [[buffer(0)]], uint g [[thread_position_in_grid]]) { b[g] += 1; }
)";

static id<MTLRenderPipelineState> rp(NSString *f, MTLPixelFormat fmt, bool blend = false, int samples = 1, bool depth = false) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"quad_v"];
    d.fragmentFunction = [lib newFunctionWithName:f];
    d.colorAttachments[0].pixelFormat = fmt;
    d.rasterSampleCount = samples;
    if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    if (blend) {
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    }
    NSError *e = nil;
    id<MTLRenderPipelineState> s = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!s) printf("E pipeline %s %s\n", f.UTF8String, e.localizedDescription.UTF8String);
    return s;
}
static id<MTLComputePipelineState> cp(NSString *f) {
    NSError *e = nil;
    id<MTLComputePipelineState> s = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:f] error:&e];
    if (!s) printf("E pipeline %s %s\n", f.UTF8String, e.localizedDescription.UTF8String);
    return s;
}
static id<MTLTexture> tex(MTLPixelFormat f, int w, int h, MTLTextureUsage u = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead,
                          MTLStorageMode m = MTLStorageModePrivate, bool mips = false) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mips];
    d.usage = u; d.storageMode = m;
    return [dev newTextureWithDescriptor:d];
}
static MTLRenderPassDescriptor *pass(id<MTLTexture> t, MTLLoadAction load = MTLLoadActionClear) {
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor new];
    p.colorAttachments[0].texture = t;
    p.colorAttachments[0].loadAction = load;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    return p;
}
struct U { float ox, oy, sx, sy, z, a; };
static void full(id<MTLRenderCommandEncoder> e, float a = 0.3f) {
    U u = {-1, -1, 2, 2, 0.5f, a};
    [e setVertexBytes:&u length:sizeof u atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}
static U small(int i) {
    float x = (i * 37 % 1000) / 500.0f - 1, y = (i * 91 % 997) / 500.0f - 1;
    return {x, y, 24.0f / W * 2, 24.0f / H * 2, (i % 101) / 110.0f, 0.5f};
}

static void draws(int samples) {
    const int N = 5000;
    const char *s = samples == 1 ? "1x" : "4x";
    for (int mode = 0; mode < 4; mode++) {
        const char *names[] = {"draws_plain", "draws_depth", "draws_blend", "draws_switch"};
        bool depth = mode == 1, blend = mode == 2;
        id<MTLRenderPipelineState> a = rp(@"color_f", MTLPixelFormatBGRA8Unorm, blend, samples, depth);
        id<MTLRenderPipelineState> b = rp(@"tex_f", MTLPixelFormatBGRA8Unorm, true, samples, false);
        id<MTLTexture> t = tex(MTLPixelFormatBGRA8Unorm, W, H), st = tex(MTLPixelFormatRGBA8Unorm, 64, 64);
        MTLRenderPassDescriptor *p = pass(t);
        if (samples > 1) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
            d.textureType = MTLTextureType2DMultisample; d.sampleCount = 4; d.storageMode = MTLStorageModePrivate; d.usage = MTLTextureUsageRenderTarget;
            p.colorAttachments[0].texture = [dev newTextureWithDescriptor:d];
            p.colorAttachments[0].resolveTexture = t;
            p.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        }
        id<MTLDepthStencilState> ds = nil;
        if (depth) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:W height:H mipmapped:NO];
            if (samples > 1) { d.textureType = MTLTextureType2DMultisample; d.sampleCount = 4; }
            d.storageMode = MTLStorageModePrivate; d.usage = MTLTextureUsageRenderTarget;
            p.depthAttachment.texture = [dev newTextureWithDescriptor:d];
            p.depthAttachment.loadAction = MTLLoadActionClear; p.depthAttachment.storeAction = MTLStoreActionDontCare; p.depthAttachment.clearDepth = 1;
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new]; dd.depthCompareFunction = MTLCompareFunctionLess; dd.depthWriteEnabled = YES;
            ds = [dev newDepthStencilStateWithDescriptor:dd];
        }
        bench(std::string(names[mode]) + "_" + s, 15, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
            [e setRenderPipelineState:a];
            if (ds) [e setDepthStencilState:ds];
            for (int i = 0; i < N; i++) {
                U u = small(i);
                if (mode == 3) { [e setRenderPipelineState:(i & 1) ? b : a]; if (i & 1) [e setFragmentTexture:st atIndex:0]; }
                [e setVertexBytes:&u length:sizeof u atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            [e endEncoding];
        });
    }
}

static const struct { const char *n; MTLPixelFormat f; } FMTS[] = {
    {"rgba8", MTLPixelFormatRGBA8Unorm}, {"bgra8", MTLPixelFormatBGRA8Unorm}, {"rgba16f", MTLPixelFormatRGBA16Float}, {"bgr10a2", MTLPixelFormatBGR10A2Unorm}};

static void blend() {
    for (auto &f : FMTS) {
        id<MTLTexture> t = tex(f.f, W, H), src = tex(f.f, W, H);
        id<MTLRenderPipelineState> a = rp(@"color_f", f.f, true), b = rp(@"tex_f", f.f, true);
        bench(std::string("overlay_solid_") + f.n, 10, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t)];
            [e setRenderPipelineState:a];
            for (int i = 0; i < 12; i++) full(e);
            [e endEncoding];
        });
        bench(std::string("overlay_tex_") + f.n, 10, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> c = [cb renderCommandEncoderWithDescriptor:pass(src)];
            [c endEncoding];
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t)];
            [e setRenderPipelineState:b];
            [e setFragmentTexture:src atIndex:0];
            for (int i = 0; i < 8; i++) full(e);
            [e endEncoding];
        });
    }
}

static void passes() {
    id<MTLTexture> t = tex(MTLPixelFormatBGRA8Unorm, W, H);
    id<MTLRenderPipelineState> a = rp(@"color_f", MTLPixelFormatBGRA8Unorm, true);
    bench("passes_20_full_load", 10, ^(id<MTLCommandBuffer> cb, int) {
        for (int i = 0; i < 20; i++) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t, MTLLoadActionLoad)];
            [e setRenderPipelineState:a];
            U u = small(i); [e setVertexBytes:&u length:sizeof u atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e endEncoding];
        }
    });
    NSMutableArray *small_ = [NSMutableArray array];
    for (int i = 0; i < 16; i++) [small_ addObject:tex(MTLPixelFormatBGRA8Unorm, 200, 120)];
    bench("passes_200_small", 10, ^(id<MTLCommandBuffer> cb, int) {
        for (int i = 0; i < 200; i++) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(small_[i % 16])];
            [e setRenderPipelineState:a]; full(e); [e endEncoding];
        }
    });
    id<MTLRenderPipelineState> s = rp(@"tex_f", MTLPixelFormatBGRA8Unorm, true);
    id<MTLTexture> u = tex(MTLPixelFormatBGRA8Unorm, 1024, 1024), v = tex(MTLPixelFormatBGRA8Unorm, 1024, 1024);
    bench("passes_60_pingpong", 10, ^(id<MTLCommandBuffer> cb, int) {
        for (int i = 0; i < 60; i++) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass((i & 1) ? u : v)];
            [e setRenderPipelineState:s]; [e setFragmentTexture:(i & 1) ? v : u atIndex:0]; full(e, 1); [e endEncoding];
        }
    });
}

static void views() {
    const struct { const char *n; MTLPixelFormat base, view; } cases[] = {
        {"bgra_as_rgba", MTLPixelFormatBGRA8Unorm, MTLPixelFormatRGBA8Unorm},
        {"rgba_as_bgra", MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm},
        {"bgra_as_srgb", MTLPixelFormatBGRA8Unorm, MTLPixelFormatBGRA8Unorm_sRGB},
        {"rgba_as_srgb", MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm_sRGB},
        {"srgb_as_unorm", MTLPixelFormatBGRA8Unorm_sRGB, MTLPixelFormatBGRA8Unorm}};
    for (auto &c : cases) {
        MTLTextureUsage u = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> base = tex(c.base, W, H, u), other = tex(c.base, W, H);
        id<MTLTexture> view = [base newTextureViewWithPixelFormat:c.view];
        id<MTLRenderPipelineState> d = rp(@"color_f", c.view, true), s = rp(@"tex_f", c.base, true);
        bench(std::string("view_draw_") + c.n, 8, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(view, MTLLoadActionLoad)];
            [e setRenderPipelineState:d];
            for (int i = 0; i < 8; i++) full(e);
            [e endEncoding];
        });
        bench(std::string("view_sample_") + c.n, 8, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(other)];
            [e setRenderPipelineState:s]; [e setFragmentTexture:view atIndex:0];
            for (int i = 0; i < 8; i++) full(e);
            [e endEncoding];
        });
    }
    // the base format of a texture that merely allows views
    MTLTextureUsage u = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    id<MTLTexture> t = tex(MTLPixelFormatBGRA8Unorm, W, H, u);
    id<MTLRenderPipelineState> d = rp(@"color_f", MTLPixelFormatBGRA8Unorm, true);
    bench("view_capable_base_draw", 8, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t)];
        [e setRenderPipelineState:d];
        for (int i = 0; i < 8; i++) full(e);
        [e endEncoding];
    });
}

static void fbfetch() {
    for (auto &f : FMTS) {
        id<MTLTexture> t = tex(f.f, W, H);
        id<MTLRenderPipelineState> a = rp(@"fetch_f", f.f);
        bench(std::string("fbfetch_8full_") + f.n, 8, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t)];
            [e setRenderPipelineState:a];
            for (int i = 0; i < 8; i++) full(e);
            [e endEncoding];
        });
        if (f.f == MTLPixelFormatBGRA8Unorm)
            bench("fbfetch_1000small_bgra8", 10, ^(id<MTLCommandBuffer> cb, int) {
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t)];
                [e setRenderPipelineState:a];
                for (int i = 0; i < 1000; i++) { U u = small(i); [e setVertexBytes:&u length:sizeof u atIndex:0]; [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; }
                [e endEncoding];
            });
    }
}

static void blur() {
    for (auto &f : FMTS) {
        if (f.f == MTLPixelFormatRGBA8Unorm || f.f == MTLPixelFormatBGR10A2Unorm) continue;
        const int L = 6;
        id<MTLTexture> t = tex(f.f, W, H, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView, MTLStorageModePrivate, true);
        NSMutableArray *lv = [NSMutableArray array];
        for (int i = 0; i < L; i++) [lv addObject:[t newTextureViewWithPixelFormat:f.f textureType:MTLTextureType2D levels:NSMakeRange(i, 1) slices:NSMakeRange(0, 1)]];
        id<MTLRenderPipelineState> a = rp(@"blur_f", f.f);
        bench(std::string("blur_downup_views_") + f.n, 10, ^(id<MTLCommandBuffer> cb, int) {
            auto step = ^(int from, int to) {
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(lv[to], MTLLoadActionDontCare)];
                [e setRenderPipelineState:a]; [e setFragmentTexture:lv[from] atIndex:0]; full(e); [e endEncoding];
            };
            for (int i = 1; i < L; i++) step(i - 1, i);
            for (int i = L - 2; i >= 0; i--) step(i + 1, i);
        });
        bench(std::string("generate_mipmaps_") + f.n, 10, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder]; [e generateMipmapsForTexture:t]; [e endEncoding];
        });
        // separate small textures, the way a backdrop blur chain is usually built
        NSMutableArray *sep = [NSMutableArray array];
        for (int i = 0; i < L; i++) [sep addObject:tex(f.f, W >> i, H >> i)];
        bench(std::string("blur_downup_textures_") + f.n, 10, ^(id<MTLCommandBuffer> cb, int) {
            auto step = ^(int from, int to) {
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(sep[to], MTLLoadActionDontCare)];
                [e setRenderPipelineState:a]; [e setFragmentTexture:sep[from] atIndex:0]; full(e); [e endEncoding];
            };
            for (int i = 1; i < L; i++) step(i - 1, i);
            for (int i = L - 2; i >= 0; i--) step(i + 1, i);
        });
    }
}

static void copies() {
    const int TW = 2048;
    std::vector<uint8_t> px(TW * TW * 4, 0x5a);
    for (auto &f : FMTS) {
        if (f.f != MTLPixelFormatRGBA8Unorm && f.f != MTLPixelFormatBGRA8Unorm) continue;
        for (int mode = 0; mode < 2; mode++) {
            int w = mode ? 64 : TW, n = mode ? 300 : 1;
            id<MTLTexture> t = tex(f.f, w, w, MTLTextureUsageShaderRead, MTLStorageModeShared);
            const uint8_t *data = px.data();
            std::string name = std::string(mode ? "upload_300x64px_" : "upload_2048px_") + f.n;
            bench(name, 10, ^(id<MTLCommandBuffer>, int) {
                for (int i = 0; i < n; i++) [t replaceRegion:MTLRegionMake2D(0, 0, w, w) mipmapLevel:0 withBytes:data bytesPerRow:w * 4];
            });
        }
    }
    id<MTLBuffer> a = [dev newBufferWithLength:64 << 20 options:MTLResourceStorageModeShared], b = [dev newBufferWithLength:64 << 20 options:MTLResourceStorageModeShared];
    memset(a.contents, 1, a.length); memset(b.contents, 0, b.length);
    // The first copy of 4 KiB or more starts the compiler for the copy kernel, which takes about 0.3 s without a cache.
    {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:1 << 20];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; usleep(600000);
    }
    bench("copy_buf_2000x256B", 10, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        for (int i = 0; i < 2000; i++) [e copyFromBuffer:a sourceOffset:i * 512 toBuffer:b destinationOffset:i * 512 size:256];
        [e endEncoding];
    });
    bench("copy_buf_200x64KB", 10, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        for (int i = 0; i < 200; i++) [e copyFromBuffer:a sourceOffset:i * 65536 toBuffer:b destinationOffset:i * 65536 size:65536];
        [e endEncoding];
    });
    for (int mb : {1, 4, 64})
        bench("copy_buf_1x" + std::to_string(mb) + "MB", 8, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
            [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:(NSUInteger)mb << 20];
            [e endEncoding];
        });
    bench("fill_buf_32MB", 8, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder]; [e fillBuffer:b range:NSMakeRange(0, 32 << 20) value:7]; [e endEncoding];
    });
    id<MTLTexture> t = tex(MTLPixelFormatBGRA8Unorm, W, H), t2 = tex(MTLPixelFormatBGRA8Unorm, W, H);
    bench("copy_tex_to_buf_1600p", 10, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
        [e endEncoding];
    });
    bench("copy_buf_to_tex_1600p", 10, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        [e copyFromBuffer:a sourceOffset:0 sourceBytesPerRow:W * 4 sourceBytesPerImage:W * H * 4 sourceSize:MTLSizeMake(W, H, 1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [e endEncoding];
    });
    bench("copy_tex_to_tex_1600p", 10, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder]; [e copyFromTexture:t toTexture:t2]; [e endEncoding];
    });
    // write by a shader, then copy at once (the path that was changed for stale reads)
    id<MTLComputePipelineState> k = cp(@"tiny");
    bench("dispatch_then_copy_x100", 10, ^(id<MTLCommandBuffer> cb, int) {
        for (int i = 0; i < 100; i++) {
            id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
            [c setComputePipelineState:k]; [c setBuffer:a offset:0 atIndex:0];
            [c dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [c endEncoding];
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder]; [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:4096]; [e endEncoding];
        }
    });
    id<MTLTexture> rt = tex(MTLPixelFormatBGRA8Unorm, 1024, 1024, MTLTextureUsageShaderRead, MTLStorageModeShared);
    uint8_t *out = px.data();
    bench("getbytes_1024px", 10, ^(id<MTLCommandBuffer>, int) { [rt getBytes:out bytesPerRow:4096 fromRegion:MTLRegionMake2D(0, 0, 1024, 1024) mipmapLevel:0]; });
}

static void compute() {
    id<MTLTexture> in = tex(MTLPixelFormatRGBA8Unorm, 1920, 1080, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    id<MTLTexture> out = tex(MTLPixelFormatRGBA8Unorm, 1920, 1080, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    id<MTLTexture> r32 = tex(MTLPixelFormatR32Float, 1920, 1080, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    id<MTLComputePipelineState> box = cp(@"box5"), rwk = cp(@"rw"), tg = cp(@"tgmem"), sm = cp(@"simd_k"), ti = cp(@"tiny");
    id<MTLBuffer> a = [dev newBufferWithLength:4 << 20 options:MTLResourceStorageModeShared], b = [dev newBufferWithLength:4 << 20 options:MTLResourceStorageModeShared];
    memset(a.contents, 0, a.length);
    auto one = ^(const char *name, id<MTLComputePipelineState> p, void (^bind)(id<MTLComputeCommandEncoder>), MTLSize grid, MTLSize group, int reps) {
        if (!p) return;
        bench(name, 10, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p]; bind(e);
            for (int i = 0; i < reps; i++) [e dispatchThreads:grid threadsPerThreadgroup:group];
            [e endEncoding];
        });
    };
    one("cs_box5_1080p", box, ^(id<MTLComputeCommandEncoder> e) { [e setTexture:in atIndex:0]; [e setTexture:out atIndex:1]; }, MTLSizeMake(1920, 1080, 1), MTLSizeMake(32, 8, 1), 1);
    one("cs_readwrite_r32f_x8", rwk, ^(id<MTLComputeCommandEncoder> e) { [e setTexture:r32 atIndex:0]; }, MTLSizeMake(1920, 1080, 1), MTLSizeMake(32, 8, 1), 8);
    one("cs_threadgroup_mem", tg, ^(id<MTLComputeCommandEncoder> e) { [e setBuffer:a offset:0 atIndex:0]; [e setBuffer:b offset:0 atIndex:1]; [e setThreadgroupMemoryLength:64 * 4 atIndex:0]; }, MTLSizeMake(1 << 20, 1, 1), MTLSizeMake(64, 1, 1), 4);
    one("cs_simdgroup", sm, ^(id<MTLComputeCommandEncoder> e) { [e setBuffer:a offset:0 atIndex:0]; [e setBuffer:b offset:0 atIndex:1]; }, MTLSizeMake(1 << 19, 1, 1), MTLSizeMake(64, 1, 1), 2);
    one("cs_2000_small_dispatch", ti, ^(id<MTLComputeCommandEncoder> e) { [e setBuffer:a offset:0 atIndex:0]; }, MTLSizeMake(64, 1, 1), MTLSizeMake(64, 1, 1), 2000);
    bench("cs_300_encoders", 10, ^(id<MTLCommandBuffer> cb, int) {
        for (int i = 0; i < 300; i++) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ti]; [e setBuffer:a offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [e endEncoding];
        }
    });
}

static IOSurfaceRef surface420(int w, int h, int seed) {
    size_t ys = ((w + 255) & ~255), off = ys * ((h + 15) & ~15), uvb = off, total = off + ys * ((h / 2 + 15) & ~15);
    NSDictionary *p = @{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfacePixelFormat: @((uint32_t)'420v'),
        (id)kIOSurfaceAllocSize: @(total), (id)kIOSurfacePlaneInfo: @[
            @{(id)kIOSurfacePlaneWidth: @(w), (id)kIOSurfacePlaneHeight: @(h), (id)kIOSurfacePlaneBytesPerRow: @(ys), (id)kIOSurfacePlaneOffset: @0, (id)kIOSurfacePlaneSize: @(off), (id)kIOSurfacePlaneBytesPerElement: @1},
            @{(id)kIOSurfacePlaneWidth: @(w / 2), (id)kIOSurfacePlaneHeight: @(h / 2), (id)kIOSurfacePlaneBytesPerRow: @(ys), (id)kIOSurfacePlaneOffset: @(uvb), (id)kIOSurfacePlaneSize: @(total - off), (id)kIOSurfacePlaneBytesPerElement: @2}]};
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)p);
    if (!s) return nullptr;
    IOSurfaceLock(s, 0, nullptr);
    memset(IOSurfaceGetBaseAddressOfPlane(s, 0), 80 + seed * 9, off);
    memset(IOSurfaceGetBaseAddressOfPlane(s, 1), 120, total - off);
    IOSurfaceUnlock(s, 0, nullptr);
    return s;
}

static void video(int w, int h, const char *tag) {
    std::vector<IOSurfaceRef> s;
    for (int i = 0; i < 8; i++) { IOSurfaceRef x = surface420(w, h, i); if (!x) { printf("E video surface\n"); return; } s.push_back(x); }
    auto wrap = ^(IOSurfaceRef x, int plane) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:plane ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm width:w >> plane height:h >> plane mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
        return [dev newTextureWithDescriptor:d iosurface:x plane:plane];
    };
    id<MTLTexture> target = tex(MTLPixelFormatBGRA8Unorm, w, h);
    id<MTLRenderPipelineState> p = rp(@"video_f", MTLPixelFormatBGRA8Unorm);
    const IOSurfaceRef *sp = s.data();
    for (int n : {4, 8}) {
        bench(std::string("video420_") + tag + "_rot" + std::to_string(n) + "_newtex", 24, ^(id<MTLCommandBuffer> cb, int i) {
            id<MTLTexture> y = wrap(sp[i % n], 0), c = wrap(sp[i % n], 1);
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(target)];
            [e setRenderPipelineState:p]; [e setFragmentTexture:y atIndex:0]; [e setFragmentTexture:c atIndex:1]; full(e, 1); [e endEncoding];
        }, 10);
        NSMutableArray *ys = [NSMutableArray array], *cs = [NSMutableArray array];
        for (int i = 0; i < n; i++) { [ys addObject:wrap(sp[i], 0)]; [cs addObject:wrap(sp[i], 1)]; }
        bench(std::string("video420_") + tag + "_rot" + std::to_string(n) + "_reused", 24, ^(id<MTLCommandBuffer> cb, int i) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(target)];
            [e setRenderPipelineState:p]; [e setFragmentTexture:ys[i % n] atIndex:0]; [e setFragmentTexture:cs[i % n] atIndex:1]; full(e, 1); [e endEncoding];
        }, 10);
    }
    for (auto x : s) CFRelease(x);
}

static void simd() {
    id<MTLBuffer> a = [dev newBufferWithLength:4 << 20 options:MTLResourceStorageModeShared], b = [dev newBufferWithLength:4 << 20 options:MTLResourceStorageModeShared];
    memset(a.contents, 0, a.length);
    const struct { const char *n; const char *op; } ops[] = {{"sum", "x = simd_sum(x) * 0.01 + 0.5;"}, {"max", "x = simd_max(x) * 0.1 + 0.5;"},
        {"shuffle", "x = simd_shuffle(x, i & 7) * 0.5 + 0.5;"}, {"prefix", "x = simd_prefix_inclusive_sum(x) * 0.01 + 0.5;"}, {"none", "x = x * 0.999 + 0.5;"}};
    for (auto &o : ops) {
        NSString *src = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], uint g [[thread_position_in_grid]]){float x=in[g]; for(int i=0;i<16;i++){%s} out[g]=x;}\n", o.op];
        NSError *e = nil;
        id<MTLLibrary> l = [dev newLibraryWithSource:src options:nil error:&e];
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&e];
        if (!p) { printf("E simd %s\n", e.localizedDescription.UTF8String); continue; }
        printf("width %s %lu max %lu\n", o.n, (unsigned long)p.threadExecutionWidth, (unsigned long)p.maxTotalThreadsPerThreadgroup);
        bench(std::string("cs_simd_") + o.n, 10, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
            [c setComputePipelineState:p]; [c setBuffer:a offset:0 atIndex:0]; [c setBuffer:b offset:0 atIndex:1];
            for (int i = 0; i < 2; i++) [c dispatchThreads:MTLSizeMake(1 << 19, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [c endEncoding];
        });
    }
}

// Window content in a linear IOSurface (what applications hand to the window server) or in a private texture.
static id<MTLTexture> linearSurface(int w, int h) {
    NSDictionary *p = @{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @(w * 4), (id)kIOSurfaceAllocSize: @(w * h * 4)};
    IOSurfaceRef x = IOSurfaceCreate((__bridge CFDictionaryRef)p);
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d iosurface:x plane:0];
    CFRelease(x);
    return t;
}
static void window() {
    // UI-like content: flat background, panels, rows of short dark strokes
    std::vector<uint32_t> px(W * H);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        uint32_t c = y < 80 ? 0xffd8d8dc : x < 480 ? 0xffe8e8ee : 0xfffafafa;
        if (y > 100 && y % 36 < 18 && x % 700 > 40 && x % 700 < 560 && ((x * 7 + y * 13) % 11) < 4) c = 0xff303034;
        px[y * W + x] = c;
    }
    id<MTLBuffer> data = [dev newBufferWithBytes:px.data() length:px.size() * 4 options:MTLResourceStorageModeShared];
    auto source = ^(bool linear) {
        id<MTLTexture> t = linear ? linearSurface(W, H) : tex(MTLPixelFormatBGRA8Unorm, W, H);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        [e copyFromBuffer:data sourceOffset:0 sourceBytesPerRow:W * 4 sourceBytesPerImage:W * H * 4 sourceSize:MTLSizeMake(W, H, 1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return t;
    };
    id<MTLTexture> icon = tex(MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageShaderRead, MTLStorageModeShared);
    std::vector<uint32_t> ip(64 * 64);
    for (int i = 0; i < 4096; i++) ip[i] = ((i % 64) / 8 + i / 512) % 2 ? 0xff3060e0 : 0x80ffffff;
    [icon replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:ip.data() bytesPerRow:256];
    id<MTLRenderPipelineState> opaque = rp(@"color_f", MTLPixelFormatBGRA8Unorm), trans = rp(@"color_f", MTLPixelFormatBGRA8Unorm, true),
        image = rp(@"tex_f", MTLPixelFormatBGRA8Unorm, true), copy = rp(@"tex_f", MTLPixelFormatBGRA8Unorm), blur = rp(@"blur_f", MTLPixelFormatBGRA8Unorm);
    for (int linear = 1; linear >= 0; linear--) {
        std::string k = linear ? "linear" : "private";
        id<MTLTexture> t = linear ? linearSurface(W, H) : tex(MTLPixelFormatBGRA8Unorm, W, H);
        bench("target_" + k + "_1opaque", 7, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t, MTLLoadActionDontCare)];
            [e setRenderPipelineState:opaque]; full(e, 1); [e endEncoding];
        });
        bench("target_" + k + "_3translucent", 7, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t)];
            [e setRenderPipelineState:trans]; for (int i = 0; i < 3; i++) full(e, 0.4f); [e endEncoding];
        });
        bench("target_" + k + "_300icons_text", 7, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t)];
            [e setRenderPipelineState:image]; [e setFragmentTexture:icon atIndex:0];
            // a triangle of twice the size clipped by a scissor gives an exact rectangle
            auto rect = ^(int x, int y, int w, int h) {
                [e setScissorRect:(MTLScissorRect){(NSUInteger)x, (NSUInteger)y, (NSUInteger)w, (NSUInteger)h}];
                U u = {x / (float)W * 2 - 1, 1 - (y + h) / (float)H * 2, w / (float)W * 2, h / (float)H * 2, 0.5f, 1};
                [e setVertexBytes:&u length:sizeof u atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            };
            for (int i = 0; i < 300; i++) rect(20 + (i % 25) * 100, 20 + (i / 25) * 128, 48, 48);
            for (int i = 0; i < 2000; i++) rect(20 + (i % 100) * 25, 76 + (i / 100) * 75, 14, 22);
            [e endEncoding];
        });
    }
    for (int linear = 1; linear >= 0; linear--) {
        std::string k = linear ? "linear" : "private";
        NSMutableArray<id<MTLTexture>> *src = [NSMutableArray array];
        for (int i = 0; i < 6; i++) [src addObject:source(linear)];
        id<MTLTexture> dst = tex(MTLPixelFormatBGRA8Unorm, W, H);
        for (int n : {1, 6}) {
            bench("source_" + k + "_1to1_" + std::to_string(n) + "layer", 7, ^(id<MTLCommandBuffer> cb, int) {
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(dst)];
                [e setRenderPipelineState:n == 1 ? copy : image];
                for (int i = 0; i < n; i++) { [e setFragmentTexture:src[i] atIndex:0]; full(e, 0.9f); }
                [e endEncoding];
            });
            bench("source_" + k + "_scale0.4_" + std::to_string(n) + "win", 7, ^(id<MTLCommandBuffer> cb, int) {
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(dst)];
                [e setRenderPipelineState:image];
                for (int i = 0; i < n; i++) {
                    [e setFragmentTexture:src[i] atIndex:0];
                    // 0.4 x 0.4 of the screen per window, three across and two down, not overlapping
                    int x = (i % 3) * (W / 3), y = (i / 3) * (H / 2), w = W * 2 / 5, h = H * 2 / 5;
                    if (w > W / 3) x = (i % 3) * ((W - w) / 2);
                    [e setViewport:(MTLViewport){(double)x, (double)y, (double)w, (double)h, 0, 1}];
                    full(e, 1);
                }
                [e endEncoding];
            });
        }
        const int L = 5;
        NSMutableArray<id<MTLTexture>> *lv = [NSMutableArray array];
        for (int i = 0; i < L; i++) [lv addObject:tex(MTLPixelFormatBGRA8Unorm, W >> i, H >> i)];
        bench("blur_from_" + k, 7, ^(id<MTLCommandBuffer> cb, int) {
            auto step = ^(id<MTLTexture> from, id<MTLTexture> to) {
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(to, MTLLoadActionDontCare)];
                [e setRenderPipelineState:blur]; [e setFragmentTexture:from atIndex:0]; full(e, 1); [e endEncoding];
            };
            step(src[0], lv[1]);
            for (int i = 2; i < L; i++) step(lv[i - 1], lv[i]);
            for (int i = L - 2; i >= 0; i--) step(lv[i + 1], lv[i]);
        });
    }
}

static void churn() {
    id<MTLRenderPipelineState> a = rp(@"color_f", MTLPixelFormatBGRA8Unorm, true), s = rp(@"tex_f", MTLPixelFormatBGRA8Unorm, true);
    id<MTLTexture> t = tex(MTLPixelFormatBGRA8Unorm, 1024, 1024);
    id<MTLComputePipelineState> ti = cp(@"tiny");
    for (auto mode : {MTLResourceStorageModeShared, MTLResourceStorageModePrivate})
        bench(mode == MTLResourceStorageModeShared ? "new_500_buf4K_shared" : "new_500_buf4K_private", 10, ^(id<MTLCommandBuffer> cb, int) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ti];
            for (int i = 0; i < 500; i++) {
                id<MTLBuffer> b = [dev newBufferWithLength:4096 options:mode];
                [e setBuffer:b offset:0 atIndex:0];
                [e dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [e endEncoding];
        });
    std::vector<uint8_t> px(256 * 256 * 4, 9); const uint8_t *data = px.data();
    bench("new_100_tex256_upload_sample", 10, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(t)];
        [e setRenderPipelineState:s];
        for (int i = 0; i < 100; i++) {
            id<MTLTexture> x = tex(MTLPixelFormatRGBA8Unorm, 256, 256, MTLTextureUsageShaderRead, MTLStorageModeShared);
            [x replaceRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0 withBytes:data bytesPerRow:1024];
            [e setFragmentTexture:x atIndex:0]; full(e);
        }
        [e endEncoding];
    });
    bench("new_30_rendertargets_512", 10, ^(id<MTLCommandBuffer> cb, int) {
        for (int i = 0; i < 30; i++) {
            id<MTLTexture> x = tex(MTLPixelFormatBGRA8Unorm, 512, 512);
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(x)];
            [e setRenderPipelineState:a]; full(e); [e endEncoding];
        }
    });
    bench("new_fullscreen_target", 10, ^(id<MTLCommandBuffer> cb, int) {
        id<MTLTexture> x = tex(MTLPixelFormatBGRA8Unorm, W, H);
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass(x)];
        [e setRenderPipelineState:a]; full(e); [e endEncoding];
    });
}

static void submit() {
    id<MTLBuffer> a = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared], b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    for (int kind = 0; kind < 2; kind++) {
        std::vector<double> c, w;
        for (int r = 0; r < 6; r++) @autoreleasepool {
            double t0 = now(); id<MTLCommandBuffer> last = nil;
            for (int i = 0; i < 300; i++) {
                last = [q commandBuffer];
                if (kind) { id<MTLBlitCommandEncoder> e = [last blitCommandEncoder]; [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:256]; [e endEncoding]; }
                [last commit];
            }
            double t1 = now(); [last waitUntilCompleted]; double t2 = now();
            if (r) { c.push_back(t1 - t0); w.push_back(t2 - t0); }
        }
        result(kind ? "submit_300_small_cb" : "submit_300_empty_cb", -1, med(c), med(w));
    }
    for (int gap : {0, 8000}) {
        std::vector<double> w, c, h;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        for (int i = 0; i < (gap ? 80 : 200); i++) @autoreleasepool {
            if (gap) usleep(gap);
            double t0 = now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder]; [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:256]; [e endEncoding];
            [cb commit]; double t1 = now(); [cb waitUntilCompleted];
            w.push_back(now() - t0); c.push_back(t1 - t0);
            double t2 = now();
            cb = [q commandBuffer];
            e = [cb blitCommandEncoder]; [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:256]; [e endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(sem); }];
            [cb commit]; dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            h.push_back(now() - t2);
        }
        result(gap ? "roundtrip_idle8ms_wait" : "roundtrip_backtoback_wait", -1, med(c), med(w));
        result(gap ? "roundtrip_idle8ms_handler" : "roundtrip_backtoback_handler", -1, -1, med(h));
    }
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    __block uint64_t v = 0;
    bench("sharedevent_50_signals", 10, ^(id<MTLCommandBuffer> cb, int) {
        for (int i = 0; i < 50; i++) { [cb encodeSignalEvent:ev value:++v]; [cb encodeWaitForEvent:ev value:v]; }
    });
}

static void pipeline() {
    std::vector<double> l, r, c, rw_, cw;
    uint32_t seed = (uint32_t)(now() * 1000);
    for (int i = 0; i < 10; i++) @autoreleasepool {
        NSString *src = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct V{float4 p [[position]];float2 uv;};\n"
            "vertex V v(uint i [[vertex_id]], constant float4x4 &m [[buffer(0)]]){V o;float2 t=float2((i<<1)&2,i&2);o.p=m*float4(t*2-1,0,1);o.uv=t;return o;}\n"
            "fragment float4 f(V v [[stage_in]], texture2d<float> t [[texture(0)]]){constexpr sampler s(filter::linear);float4 a=0;"
            "for(int k=0;k<8;k++){a+=t.sample(s,v.uv+float2(k)*0.001)*exp(-float(k*k)/%u.0);} a.rgb=pow(abs(a.rgb),float3(2.2))+sin(v.uv.x*%u.0)*0.01; return a;}\n"
            "kernel void k(device float *b [[buffer(0)]], uint g [[thread_position_in_grid]]){float x=b[g];for(int j=0;j<32;j++)x=sin(x*%u.0)+sqrt(abs(x));b[g]=x;}\n",
            8 + (seed + i * 7919) % 100000, 1 + (seed + i * 104729) % 100000, 1 + (seed + i * 31) % 100000];
        NSError *e = nil;
        double t0 = now();
        id<MTLLibrary> L = [dev newLibraryWithSource:src options:nil error:&e];
        double t1 = now();
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [L newFunctionWithName:@"v"]; d.fragmentFunction = [L newFunctionWithName:@"f"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> R = [dev newRenderPipelineStateWithDescriptor:d error:&e];
        double t2 = now();
        id<MTLComputePipelineState> C = [dev newComputePipelineStateWithFunction:[L newFunctionWithName:@"k"] error:&e];
        double t3 = now();
        if (!R || !C) { printf("E pipeline cold %s\n", e.localizedDescription.UTF8String); return; }
        double t4 = now();
        for (int j = 0; j < 20; j++) @autoreleasepool { R = [dev newRenderPipelineStateWithDescriptor:d error:&e]; }
        double t5 = now();
        for (int j = 0; j < 20; j++) @autoreleasepool { C = [dev newComputePipelineStateWithFunction:[L newFunctionWithName:@"k"] error:&e]; }
        double t6 = now();
        l.push_back(t1 - t0); r.push_back(t2 - t1); c.push_back(t3 - t2); rw_.push_back((t5 - t4) / 20); cw.push_back((t6 - t5) / 20);
    }
    result("library_source_compile", -1, med(l), -1);
    result("pipeline_render_cold", -1, med(r), -1);
    result("pipeline_compute_cold", -1, med(c), -1);
    result("pipeline_render_warm", -1, med(rw_), -1);
    result("pipeline_compute_warm", -1, med(cw), -1);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string g = argc > 1 ? argv[1] : "";
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        dev = MTLCreateSystemDefaultDevice(); q = [dev newCommandQueue];
        NSError *e = nil;
        lib = [dev newLibraryWithSource:SRC options:nil error:&e];
        if (!lib) { printf("E library %s\n", e.localizedDescription.UTF8String); return 1; }
        printf("device %s group %s\n", dev.name.UTF8String, g.c_str());
        if (g == "draws") draws(1);
        else if (g == "msaa") draws(4);
        else if (g == "blend") blend();
        else if (g == "passes") passes();
        else if (g == "views") views();
        else if (g == "fbfetch") fbfetch();
        else if (g == "blur") blur();
        else if (g == "copy") copies();
        else if (g == "compute") compute();
        else if (g == "video1080") video(1920, 1080, "1080p");
        else if (g == "video4k") video(3840, 2160, "4k");
        else if (g == "simd") simd();
        else if (g == "window") window();
        else if (g == "churn") churn();
        else if (g == "submit") submit();
        else if (g == "pipeline") pipeline();
        else { printf("usage: perfsuite draws|msaa|blend|passes|views|fbfetch|blur|copy|compute|simd|video1080|video4k|window|churn|submit|pipeline\n"); return 2; }
        printf("done\n");
    }
    return 0;
}
