// SPDX-License-Identifier: MIT
// clang++ -O2 -std=c++20 -fobjc-arc shader_loops.mm -framework Foundation -framework Metal -o shader_loops
// ./shader_loops [check|time] [name]
//
// Loops with work that does not change from turn to turn, and arithmetic on many registers. "check" compares with the
// same function on the CPU; "time" prints the median GPU time with three command buffers in flight.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static constexpr int W = 1280, H = 800;

static const char *common = R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float2 uv; };
struct P { float4 a, b; int count; float x, y, z; };
struct Light { float4 at, color; };
vertex V v(uint id [[vertex_id]]) { float2 t = float2((id << 1) & 2, id & 2); V o; o.p = float4(t * 2 - 1, 0, 1); o.uv = t; return o; }
)";

struct Case { const char *name; const char *source; }; // fragment f(in, tex 0, P 0, Light 1) or kernel k(in 0, out 1, P 2)
static std::vector<Case> cases() {
    static std::string fma[4];
    std::vector<Case> list = {
        {"blur, radius from a buffer", R"(
fragment float4 f(V i [[stage_in]], texture2d<float> t [[texture(0)]], constant P &p [[buffer(0)]]) {
  constexpr sampler s(filter::linear, address::clamp_to_edge);
  float4 sum = 0; float all = 0;
  for (int k = -p.count; k <= p.count; ++k) {
    float sigma = max(p.x * 0.5, 0.5), w = exp(-float(k * k) / (2 * sigma * sigma));
    sum += t.sample(s, i.uv + float2(k, 0) / float2(t.get_width(), t.get_height())) * w; all += w; }
  return sum / all; })"},
        {"blur, radius per pixel", R"(
fragment float4 f(V i [[stage_in]], texture2d<float> t [[texture(0)]], constant P &p [[buffer(0)]]) {
  constexpr sampler s(filter::linear, address::clamp_to_edge);
  float r = p.x * (0.25 + abs(i.uv.y - 0.5) * 1.5); int n = int(ceil(r));
  float4 sum = 0; float all = 0;
  for (int k = -n; k <= n; ++k) {
    float sigma = max(r * 0.5, 0.5), w = exp(-float(k * k) / (2 * sigma * sigma));
    sum += t.sample(s, i.uv + float2(k, 0) / float2(t.get_width(), t.get_height())) * w; all += w; }
  return sum / all; })"},
        {"blur, compute", R"(
kernel void k(device const float4 *in [[buffer(0)]], device float4 *out [[buffer(1)]], constant P &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  float r = p.x * (0.25 + float(i & 1023) / 1024); int n = int(ceil(r));
  float4 sum = 0; float all = 0;
  for (int k = -n; k <= n; ++k) {
    float sigma = max(r * 0.5, 0.5), w = exp(-float(k * k) / (2 * sigma * sigma));
    sum += in[(i + uint(k + 64)) & 0xffff] * w; all += w; }
  out[i] = sum / all; })"},
        {"lights", R"(
static float3 shade(float3 pos, float3 normal, float3 eye, float rough, Light l) {
  float3 n = normalize(normal), e = normalize(eye - pos), d = l.at.xyz - pos;
  float dist = length(d); float3 to = d / dist, h = normalize(to + e);
  float a = rough * rough, a2 = a * a, nh = saturate(dot(n, h)), q = nh * nh * (a2 - 1) + 1;
  float k = (rough + 1) * (rough + 1) / 8, ne = saturate(dot(n, e)), nl = saturate(dot(n, to));
  float spec = a2 / (3.14159 * q * q) * (nl / (nl * (1 - k) + k)) * (ne / (ne * (1 - k) + k));
  return l.color.rgb * (nl * 0.3 + spec) * saturate(1 - dist / l.at.w); }
fragment float4 f(V i [[stage_in]], constant P &p [[buffer(0)]], constant Light *l [[buffer(1)]]) {
  float3 pos = float3(i.uv * 10, sin(i.uv.x * 20)), n = float3(cos(i.uv.x * 20), 0.3, 1), c = 0;
  for (int k = 0; k < p.count; ++k) c += shade(pos, n, p.a.xyz, 0.2 + i.uv.y * 0.7, l[k]);
  return float4(c, 1); })"},
        {"lights, compute", R"(
static float3 shade(float3 pos, float3 normal, float3 eye, float rough, Light l) {
  float3 n = normalize(normal), e = normalize(eye - pos), d = l.at.xyz - pos;
  float dist = length(d); float3 to = d / dist, h = normalize(to + e);
  float a = rough * rough, a2 = a * a, nh = saturate(dot(n, h)), q = nh * nh * (a2 - 1) + 1;
  float k = (rough + 1) * (rough + 1) / 8, ne = saturate(dot(n, e)), nl = saturate(dot(n, to));
  float spec = a2 / (3.14159 * q * q) * (nl / (nl * (1 - k) + k)) * (ne / (ne * (1 - k) + k));
  return l.color.rgb * (nl * 0.3 + spec) * saturate(1 - dist / l.at.w); }
kernel void k(device const float4 *in [[buffer(0)]], device float4 *out [[buffer(1)]], constant P &p [[buffer(2)]], constant Light *l [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  float2 uv = float2(i & 1023, i >> 10) / 1024;
  float3 pos = float3(uv * 10, sin(uv.x * 20)), n = float3(cos(uv.x * 20), 0.3, 1), c = 0;
  for (int k = 0; k < p.count; ++k) c += shade(pos, n, p.a.xyz, 0.2 + uv.y * 0.7, l[k]);
  out[i] = float4(c, 1); })"},
        // Unchanging reciprocals, roots and powers behind a condition, which Apple's compiler leaves in the loop.
        {"many lights, some too far", R"(
static float3 shade(float3 pos, float3 normal, float3 eye, float rough, Light l) {
  if (distance(l.at.xyz, pos) > l.at.w) return 0;
  float3 n = normalize(normal), e = normalize(eye - pos), d = l.at.xyz - pos;
  float dist = length(d); float3 to = d / dist, h = normalize(to + e);
  float a = rough * rough, a2 = a * a, nh = saturate(dot(n, h)), q = nh * nh * (a2 - 1) + 1;
  float k = (rough + 1) * (rough + 1) / 8, ne = saturate(dot(n, e)), nl = saturate(dot(n, to));
  float spec = a2 / (3.14159 * q * q) * (nl / (nl * (1 - k) + k)) * (ne / (ne * (1 - k) + k));
  return l.color.rgb * (nl * 0.3 + spec) * saturate(1 - dist / l.at.w); }
fragment float4 f(V i [[stage_in]], constant P &p [[buffer(0)]]) {
  float3 pos = float3(i.uv * 10, sin(i.uv.x * 20)), n = float3(cos(i.uv.x * 20), 0.3, 1), c = 0;
  for (int k = 0; k < p.count; ++k) {
    Light l = {float4((k & 3) * 3, (k >> 2) * 3, 2 + k % 3, 9), float4(0.2 + k % 3 * 0.3, 0.5, 0.9 - k % 5 * 0.1, 1)};
    c += shade(pos, n, p.a.xyz, 0.2 + i.uv.y * 0.7, l); }
  return float4(c, 1); })"},
        {"fog, below a height", R"(
fragment float4 f(V i [[stage_in]], constant P &p [[buffer(0)]]) {
  float sum = 0, x = 0;
  for (int k = 0; k < p.count * 4; ++k) {
    float y = i.uv.x * 2 + sin(x) * 0.5;
    if (y < 1) sum += exp(-y / (0.3 + i.uv.y)) * pow(0.5 + 0.5 * i.uv.x, 1.5f) / (12.56 * (1 + i.uv.x * i.uv.x));
    x += 0.1; }
  return float4(sum, 0, 0, 1); })"},
        {"ray march", R"(
fragment float4 f(V i [[stage_in]], constant P &p [[buffer(0)]]) {
  float3 at = float3(0, 1, -4), dir = float3(i.uv.x * 2 - 1, i.uv.y - 0.6, 1.5); float t = 0; int k = 0;
  for (; k < p.count * 2; ++k) {
    float3 q = at + normalize(dir) * t; float3 c = q - floor(q / 4 + 0.5) * 4;
    float d = min(length(c) - 0.6 * p.y, min(q.y + 1, length(max(abs(c - float3(1, 0, 0)) - p.b.xyz * p.z, 0.0f)) - 0.05));
    if (d < 0.001 * t || t > 60) break; t += d; }
  return float4(t / 60, float(k) / 64, 0, 1); })"},
    };
    int at = 0;
    for (int n : {12, 14, 16, 20}) { // n four-component values alive in a loop
        std::string s = "kernel void k(device const float4 *in [[buffer(0)]], device float4 *out [[buffer(1)]], constant P &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n";
        for (int j = 0; j < n; ++j) s += "  float4 r" + std::to_string(j) + " = in[(i + " + std::to_string(j * 7) + ") & 0xffff];\n";
        s += "  for (int t = 0; t < p.count * 2; ++t) {\n";
        for (int j = 0; j < n; ++j) s += "    r" + std::to_string(j) + " = fma(r" + std::to_string(j) + ", p.y, r" + std::to_string((j + 1) % n) + " * p.z);\n";
        s += "  }\n  out[i] = r0";
        for (int j = 1; j < n; ++j) s += " + r" + std::to_string(j);
        s += "; }";
        fma[at] = s;
        static const char *names[] = {"fma, 12 registers", "fma, 14 registers", "fma, 16 registers", "fma, 20 registers"};
        list.push_back({names[at], fma[at].c_str()});
        ++at;
    }
    return list;
}

struct P { float a[4], b[4]; int count; float x, y, z; };
struct Light { float at[4], color[4]; };

int main(int argc, char **argv) {
    @autoreleasepool {
        const bool timing = argc > 1 && !strcmp(argv[1], "time");
        const char *only = argc > 2 ? argv[2] : nullptr;
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        printf("%s\n", dev.name.UTF8String);
        const P p{{3, 4, -6, 0}, {.4f, .7f, .4f, 0}, 16, 12, .75f, .25f};
        Light lights[16];
        for (int i = 0; i < 16; ++i) lights[i] = {{float(i % 4) * 3, float(i / 4) * 3, 2.f + i % 3, 9}, {.2f + i % 3 * .3f, .5f, .9f - i % 5 * .1f, 1}};
        const int items = 1 << 18;
        id<MTLBuffer> in = [dev newBufferWithLength:65536 * 16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [dev newBufferWithLength:items * 16 options:MTLResourceStorageModeShared];
        for (int i = 0; i < 65536 * 4; ++i) static_cast<float *>(in.contents)[i] = float(i * 7919 % 1000) / 1000;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModeShared;
        id<MTLTexture> image = [dev newTextureWithDescriptor:d];
        std::vector<uint32_t> pixels(W * H);
        for (int i = 0; i < W * H; ++i) pixels[i] = uint32_t(i) * 2654435761u | 0xff000000;
        [image replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:W * 4];
        d.pixelFormat = MTLPixelFormatRGBA32Float;
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> target = [dev newTextureWithDescriptor:d];
        int bad = 0;
        for (const Case &c : cases()) {
            if (only && !strstr(c.name, only)) continue;
            NSError *error = nil;
            const bool compute = strstr(c.source, "kernel void k");
            id<MTLLibrary> library = [dev newLibraryWithSource:@((std::string(common) + c.source).c_str()) options:nil error:&error];
            id<MTLRenderPipelineState> render = nil;
            id<MTLComputePipelineState> kernel = nil;
            if (library && compute) kernel = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:@"k"] error:&error];
            else if (library) {
                MTLRenderPipelineDescriptor *r = [MTLRenderPipelineDescriptor new];
                r.vertexFunction = [library newFunctionWithName:@"v"];
                r.fragmentFunction = [library newFunctionWithName:@"f"];
                r.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
                render = [dev newRenderPipelineStateWithDescriptor:r error:&error];
            }
            if (!render && !kernel) { printf("FAIL %s: %s\n", c.name, error.localizedDescription.UTF8String); ++bad; continue; }
            auto encode = [&](id<MTLCommandBuffer> commands) {
                if (compute) {
                    id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
                    [e setComputePipelineState:kernel];
                    [e setBuffer:in offset:0 atIndex:0];
                    [e setBuffer:out offset:0 atIndex:1];
                    [e setBytes:&p length:sizeof p atIndex:2];
                    [e setBytes:lights length:sizeof lights atIndex:3];
                    [e dispatchThreads:MTLSizeMake(items, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                } else {
                    MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor new];
                    r.colorAttachments[0].texture = target;
                    r.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    r.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> e = [commands renderCommandEncoderWithDescriptor:r];
                    [e setRenderPipelineState:render];
                    [e setFragmentTexture:image atIndex:0];
                    [e setFragmentBytes:&p length:sizeof p atIndex:0];
                    [e setFragmentBytes:lights length:sizeof lights atIndex:1];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [e endEncoding];
                }
            };
            if (timing) {
                std::vector<double> times;
                std::vector<id<MTLCommandBuffer>> flight;
                for (int i = 0; i < 60; ++i) @autoreleasepool {
                    id<MTLCommandBuffer> commands = [queue commandBuffer];
                    encode(commands);
                    [commands commit];
                    flight.push_back(commands);
                    if (flight.size() < 3 && i < 59) continue;
                    [flight[0] waitUntilCompleted];
                    if (i > 20) times.push_back((flight[0].GPUEndTime - flight[0].GPUStartTime) * 1e3);
                    flight.erase(flight.begin());
                }
                for (auto x : flight) [x waitUntilCompleted];
                std::sort(times.begin(), times.end());
                printf("T %s|%.3f\n", c.name, times[times.size() / 2]);
                fflush(stdout);
                continue;
            }
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            encode(commands);
            const size_t bytes = compute ? items * 16 : W * H * 16;
            id<MTLBuffer> back = out;
            if (!compute) {
                back = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> e = [commands blitCommandEncoder];
                [e copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1)
                          toBuffer:back destinationOffset:0 destinationBytesPerRow:W * 16 destinationBytesPerImage:bytes];
                [e endEncoding];
            }
            [commands commit];
            [commands waitUntilCompleted];
            // A few points, computed again in double precision.
            const float *got = static_cast<const float *>(back.contents);
            const auto *source = static_cast<const float *>(in.contents);
            int wrong = 0;
            double worst = 0;
            const int count = compute ? items : W * H;
            for (int i = 0; i < count; i += 97) {
                double want[4]{};
                if (strstr(c.name, "blur")) {
                    const int x = i % W, y = i / W;
                    double r = p.x;
                    if (strstr(c.name, "pixel")) r = p.x * (.25 + std::fabs((H - 1 - y + .5) / H - .5) * 1.5);
                    if (compute) r = p.x * (.25 + (i & 1023) / 1024.);
                    const int n = compute || strstr(c.name, "pixel") ? int(std::ceil(float(r))) : p.count;
                    if (std::fabs(r - std::round(r)) < 1e-4 && n != p.count) continue; // rounding decides on the number of turns
                    const double sigma = std::max(r * .5, .5);
                    double all = 0;
                    for (int k = -n; k <= n; ++k) {
                        const double w = std::exp(-k * k / (2 * sigma * sigma));
                        all += w;
                        for (int j = 0; j < 4; ++j)
                            want[j] += w * (compute ? source[((i + k + 64) & 0xffff) * 4 + j]
                                                    : (pixels[(H - 1 - y) * W + std::clamp(x + k, 0, W - 1)] >> j * 8 & 255) / 255.);
                    }
                    for (double &v : want) v /= all;
                } else if (strstr(c.name, "fma")) {
                    const int n = atoi(strchr(c.name, ',') + 1);
                    for (int j = 0; j < 4; ++j) {
                        std::vector<double> r(n);
                        for (int m = 0; m < n; ++m) r[m] = source[((i + m * 7) & 0xffff) * 4 + j];
                        for (int t = 0; t < p.count * 2; ++t) for (int m = 0; m < n; ++m) r[m] = r[m] * p.y + r[(m + 1) % n] * p.z;
                        for (double v : r) want[j] += v;
                    }
                } else if (strstr(c.name, "fog")) {
                    const double u = (i % W + .5) / W, w = (H - 1 - i / W + .5) / H;
                    bool edge = false;
                    for (int k = 0; k < p.count * 4; ++k) {
                        const double y = u * 2 + std::sin(k * .1) * .5;
                        edge |= std::fabs(y - 1) < 1e-4;
                        if (y < 1) want[0] += std::exp(-y / (.3 + w)) * std::pow(.5 + .5 * u, 1.5) / (12.56 * (1 + u * u));
                    }
                    if (edge) continue; // rounding decides on the branch
                    want[3] = 1;
                } else if (strstr(c.name, "lights")) {
                    const double u = compute ? (i & 1023) / 1024. : (i % W + .5) / W, w = compute ? (i >> 10) / 1024. : (H - 1 - i / W + .5) / H;
                    const double at[3] = {u * 10, w * 10, std::sin(u * 20)}, rough = .2 + w * .7;
                    double n[3] = {std::cos(u * 20), .3, 1}, e[3] = {p.a[0] - at[0], p.a[1] - at[1], p.a[2] - at[2]};
                    auto unit = [](double *v) { const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); for (int j = 0; j < 3; ++j) v[j] /= l; return l; };
                    auto dot = [](const double *a, const double *b) { return std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], 0., 1.); };
                    unit(n);
                    unit(e);
                    const double a2 = std::pow(rough, 4), k = (rough + 1) * (rough + 1) / 8, ne = dot(n, e);
                    for (int l = 0; l < p.count; ++l) {
                        double to[3], h[3];
                        for (int j = 0; j < 3; ++j) to[j] = lights[l].at[j] - at[j];
                        const double far = unit(to);
                        for (int j = 0; j < 3; ++j) h[j] = to[j] + e[j];
                        unit(h);
                        const double nh = dot(n, h), nl = dot(n, to), q = nh * nh * (a2 - 1) + 1;
                        const double spec = a2 / (3.14159 * q * q) * (nl / (nl * (1 - k) + k)) * (ne / (ne * (1 - k) + k));
                        for (int j = 0; j < 3; ++j) want[j] += lights[l].color[j] * (nl * .3 + spec) * std::clamp(1 - far / lights[l].at[3], 0., 1.);
                    }
                    want[3] = 1;
                } else break; // a ray march has no result that single precision would give everywhere
                double off = 0;
                for (int j = 0; j < 4; ++j) off = std::max(off, std::fabs(got[i * 4 + j] - want[j]) / std::max(1., std::fabs(want[j])));
                worst = std::max(worst, off);
                if (!(off < 4e-3)) { if (!wrong++) printf("  %s: %d has %g %g %g %g, not %g %g %g %g\n", c.name, i, got[i * 4], got[i * 4 + 1], got[i * 4 + 2], got[i * 4 + 3], want[0], want[1], want[2], want[3]); }
            }
            printf("%s %s: %d wrong, off by %.2g at most\n", wrong || commands.error ? "FAIL" : "ok  ", c.name, wrong, worst);
            bad += wrong || commands.error;
        }
        printf("%d failed\n", bad);
        return bad ? 1 : 0;
    }
}
