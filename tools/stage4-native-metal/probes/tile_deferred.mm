// SPDX-License-Identifier: MIT
// Tiled deferred lighting. A G-buffer (albedo, normal, depth) is drawn and lit in one pass, with the light list of
// each tile in persistent tile memory. The G-buffer is memoryless or private. Three ways to light it: a tile kernel,
// a tile fragment function and a full-screen draw with framebuffer fetch. A translucent draw follows and tests against
// the depth of the scene. The expected pixels are computed here.
// --bench WIDTH HEIGHT compares the GPU time with the traditional way, a G-buffer pass followed by a compute pass.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
constant bool kFromTextures [[function_constant(0)]];
struct Box { packed_float4 rect; packed_float4 albedo; packed_float3 normal; float depth; };
struct Light { packed_float3 position; float radius; packed_float3 color; float pad; };
struct Frame { uint2 size; uint lights; uint pad; };
struct V { float4 p [[position]]; float4 albedo [[flat]]; float3 normal [[flat]]; };
struct GBuffer {
    half4 lit [[color(0)]];
    half4 albedo [[color(1)]];
    half4 normal [[color(2)]];
    float depth [[color(3)]];
};
struct List { uint count; ushort index[254]; };
vertex V box(uint i [[vertex_id]], uint n [[instance_id]], constant Frame &f [[buffer(0)]], const device Box *boxes [[buffer(1)]]) {
    const device Box &b = boxes[n];
    float2 at = mix(b.rect.xy, b.rect.zw, float2(i == 1 || i == 4 || i == 5, i == 2 || i == 3 || i == 5));
    return {float4(at / float2(f.size) * float2(2, -2) + float2(-1, 1), b.depth, 1), b.albedo, b.normal};
}
fragment GBuffer geometry(V v [[stage_in]]) {
    return {half4(0, 0, 0, 1), half4(v.albedo), half4(half3(normalize(v.normal)), 0), v.p.z};
}
fragment half4 glass(V v [[stage_in]]) { return half4(v.albedo); }

static float3 lighting(float2 pixel, float depth, float3 normal, float3 albedo, const device Light &l) {
    float3 to = float3(l.position) - float3(pixel, depth * 100);
    float d2 = dot(to, to);
    float fall = max(0.f, 1 - d2 / (l.radius * l.radius));
    return albedo * float3(l.color) * (fall * max(0.f, dot(normal, to) / sqrt(max(d2, 1e-4f))));
}
static bool reaches(const device Light &l, float2 low, float2 high, float2 depths) {
    float3 p = l.position, near = clamp(p, float3(low, depths.x * 100), float3(high, depths.y * 100));
    return distance_squared(p, near) < l.radius * l.radius;
}
static void cull(float depth, threadgroup List &list, threadgroup atomic_uint &low, threadgroup atomic_uint &high,
                 threadgroup atomic_uint &count, ushort2 p, uint i, uint2 group, uint2 tile, constant Frame &f,
                 const device Light *lights, uint threads) {
    if (i == 0) {
        atomic_store_explicit(&low, 0xffffffff, memory_order_relaxed);
        atomic_store_explicit(&high, 0, memory_order_relaxed);
        atomic_store_explicit(&count, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 at = group * tile + uint2(p);
    if (all(at < f.size)) {
        uint z = as_type<uint>(depth);
        atomic_fetch_min_explicit(&low, z, memory_order_relaxed);
        atomic_fetch_max_explicit(&high, z, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 depths = float2(as_type<float>(atomic_load_explicit(&low, memory_order_relaxed)),
                           as_type<float>(atomic_load_explicit(&high, memory_order_relaxed)));
    for (uint n = i; n < f.lights; n += threads)
        if (reaches(lights[n], float2(group * tile), float2((group + 1) * tile), depths)) {
            uint slot = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
            if (slot < 254) list.index[slot] = ushort(n);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0) list.count = min(254u, atomic_load_explicit(&count, memory_order_relaxed));
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
template <typename L>
static half4 shade(float2 pixel, half3 albedo, half3 normal, float depth, L list, const device Light *lights) {
    float3 sum = float3(albedo) * 0.1f;
    for (uint n = 0; n < list->count; ++n)
        sum += lighting(pixel, depth, float3(normal), float3(albedo), lights[list->index[n]]);
    return half4(half3(sum), 1);
}
kernel void tile_cull(imageblock<GBuffer> block, ushort2 p [[thread_position_in_threadgroup]],
                      uint i [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]],
                      ushort2 size [[threads_per_threadgroup]], constant Frame &f [[buffer(0)]],
                      const device Light *lights [[buffer(1)]], threadgroup List *list [[threadgroup(0)]],
                      threadgroup atomic_uint *scratch [[threadgroup(1)]]) {
    cull(block.read(p).depth, *list, scratch[0], scratch[1], scratch[2], p, i, group, uint2(size), f, lights,
         size.x * size.y);
}
kernel void tile_light(imageblock<GBuffer> block, ushort2 p [[thread_position_in_threadgroup]],
                       uint2 at [[thread_position_in_grid]], const device Light *lights [[buffer(1)]],
                       threadgroup List *list [[threadgroup(0)]]) {
    GBuffer g = block.read(p);
    if (g.albedo.a == 0) return;
    g.lit = shade(float2(at) + .5f, g.albedo.rgb, g.normal.xyz, g.depth, list, lights);
    block.write(g, p);
}
struct Lit { half4 lit [[color(0)]]; };
vertex float4 screen(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
fragment Lit fetch_light(float4 at [[position]], GBuffer g, const device Light *lights [[buffer(1)]],
                         threadgroup List *list [[threadgroup(0)]]) {
    if (g.albedo.a == 0) return {g.lit};
    return {shade(at.xy, g.albedo.rgb, g.normal.xyz, g.depth, list, lights)};
}
kernel void texture_light(texture2d<half> albedo [[texture(0)]], texture2d<half> normal [[texture(1)]],
                          texture2d<float> depth [[texture(2)]], texture2d<half, access::write> out [[texture(3)]],
                          ushort2 p [[thread_position_in_threadgroup]], uint2 at [[thread_position_in_grid]],
                          uint i [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]],
                          ushort2 size [[threads_per_threadgroup]], constant Frame &f [[buffer(0)]],
                          const device Light *lights [[buffer(1)]], threadgroup List *list [[threadgroup(0)]],
                          threadgroup atomic_uint *scratch [[threadgroup(1)]]) {
    cull(depth.read(at).r, *list, scratch[0], scratch[1], scratch[2], p, i, group, uint2(size), f, lights,
         size.x * size.y);
    if (any(at >= f.size)) return;
    half4 a = albedo.read(at);
    out.write(a.a == 0 ? half4(0, 0, 0, 1)
                       : shade(float2(at) + .5f, a.rgb, normal.read(at).xyz, depth.read(at).r, list, lights), at);
}
)";

struct Box { float rect[4], albedo[4], normal[3], depth; };
struct Light { float position[3], radius, color[3], pad; };
struct Frame { uint32_t size[2], lights, pad; };
enum Way { TileKernel, TileFragment, FetchDraw, Compute };
static const char *const kNames[] = {"tile kernel", "tile fragment", "framebuffer fetch draw", "G-buffer, then compute"};
static const MTLPixelFormat kFormats[] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA16Float,
                                          MTLPixelFormatR32Float};

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static id<MTLRenderPipelineState> geometry, glass, cullPipe, lightPipes[2], fetchPipe;
static id<MTLComputePipelineState> computePipe;
static id<MTLDepthStencilState> writeDepth, testDepth;

struct Scene {
    int w, h;
    std::vector<Box> boxes; // the last one is the glass
    std::vector<Light> lights;
};

static Scene makeScene(int w, int h, int boxes, int lights) {
    srand48(7);
    Scene s{w, h, {}, {}};
    auto random = [](double a, double b) { return float(a + (b - a) * drand48()); };
    for (int i = 0; i <= boxes; ++i) {
        const float bw = random(.1, .4) * w, bh = random(.1, .4) * h, x = random(-.1, .9) * w, y = random(-.1, .9) * h;
        Box b{{floorf(x), floorf(y), floorf(x + bw), floorf(y + bh)}, {}, {random(-1, 1), random(-1, 1), 1.5f},
              random(.1, .9)};
        for (int c = 0; c < 3; ++c) b.albedo[c] = floorf(random(60, 255)) / 255;
        b.albedo[3] = 1;
        if (i == boxes) b = {{floorf(w * .2f), floorf(h * .2f), floorf(w * .8f), floorf(h * .7f)}, {.2f, .4f, .6f, .5f}, {0, 0, 1}, .4f};
        s.boxes.push_back(b);
    }
    const float reach = sqrtf(float(w) * h / lights) * 1.5f;
    for (int i = 0; i < lights; ++i)
        s.lights.push_back({{random(0, w), random(0, h), random(20, 200)}, reach * random(.7, 1.6),
                            {random(.2, 1), random(.2, 1), random(.2, 1)}, 0});
    return s;
}

static id<MTLRenderPipelineState> renderPipe(NSString *vs, NSString *fs, bool blend) {
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [library newFunctionWithName:vs];
    r.fragmentFunction = [library newFunctionWithName:fs];
    for (int i = 0; i < 4; ++i) r.colorAttachments[i].pixelFormat = kFormats[i];
    r.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    if (blend) {
        auto a = r.colorAttachments[0];
        a.blendingEnabled = YES;
        a.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        a.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        a.destinationAlphaBlendFactor = MTLBlendFactorOne;
    }
    NSError *error = nil;
    auto p = [device newRenderPipelineStateWithDescriptor:r error:&error];
    if (!p) printf("%s: %s\n", fs.UTF8String, error.description.UTF8String);
    return p;
}
static id<MTLRenderPipelineState> tilePipe(NSString *name) {
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [library newFunctionWithName:name];
    t.rasterSampleCount = 1;
    t.threadgroupSizeMatchesTileSize = YES;
    for (int i = 0; i < 4; ++i) t.colorAttachments[i].pixelFormat = kFormats[i];
    NSError *error = nil;
    auto p = [device newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil error:&error];
    if (!p) printf("%s: %s\n", name.UTF8String, error.description.UTF8String);
    return p;
}

struct Targets { id<MTLTexture> color[4], depth; };
static Targets makeTargets(int w, int h, bool memoryless) {
    Targets t;
    for (int i = 0; i < 5; ++i) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i < 4 ? kFormats[i] : MTLPixelFormatDepth32Float
                                                                   width:w height:h mipmapped:NO];
        d.storageMode = memoryless && i ? MTLStorageModeMemoryless : MTLStorageModePrivate;
        d.usage = memoryless && i ? MTLTextureUsageRenderTarget
                                  : MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | (i ? 0 : MTLTextureUsageShaderWrite);
        auto x = [device newTextureWithDescriptor:d];
        if (i < 4) t.color[i] = x;
        else t.depth = x;
    }
    return t;
}

static id<MTLCommandBuffer> render(const Scene &s, const Targets &t, Way way, int tile, bool overlay) {
    Frame f{{uint32_t(s.w), uint32_t(s.h)}, uint32_t(s.lights.size()), 0};
    auto boxes = [device newBufferWithBytes:s.boxes.data() length:s.boxes.size() * sizeof(Box) options:0];
    auto lights = [device newBufferWithBytes:s.lights.data() length:s.lights.size() * sizeof(Light) options:0];
    const bool memoryless = t.color[1].storageMode == MTLStorageModeMemoryless;
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    for (int i = 0; i < 4; ++i) {
        auto a = rp.colorAttachments[i];
        a.texture = t.color[i];
        a.loadAction = MTLLoadActionClear;
        a.clearColor = MTLClearColorMake(i == 3, 0, 0, i == 0);
        a.storeAction = i == 0 || (way == Compute && !memoryless) ? MTLStoreActionStore : MTLStoreActionDontCare;
    }
    rp.depthAttachment.texture = t.depth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = way == Compute ? MTLStoreActionStore : MTLStoreActionDontCare;
    rp.tileWidth = rp.tileHeight = tile;
    if (way != Compute) rp.threadgroupMemoryLength = 512 + 16;
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:rp];
    auto draw = [&](id<MTLRenderPipelineState> pipe, id<MTLDepthStencilState> state, int first, int count) {
        [e setRenderPipelineState:pipe];
        [e setDepthStencilState:state];
        [e setVertexBytes:&f length:sizeof(f) atIndex:0];
        [e setVertexBuffer:boxes offset:first * sizeof(Box) atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:count];
    };
    const int solid = int(s.boxes.size()) - 1;
    draw(geometry, writeDepth, 0, solid);
    if (way == Compute) {
        [e endEncoding];
        auto c = [cb computeCommandEncoder];
        [c setComputePipelineState:computePipe];
        for (int i = 0; i < 3; ++i) [c setTexture:t.color[i + 1] atIndex:i];
        [c setTexture:t.color[0] atIndex:3];
        [c setBytes:&f length:sizeof(f) atIndex:0];
        [c setBuffer:lights offset:0 atIndex:1];
        [c setThreadgroupMemoryLength:512 atIndex:0];
        [c setThreadgroupMemoryLength:16 atIndex:1];
        [c dispatchThreadgroups:MTLSizeMake((s.w + tile - 1) / tile, (s.h + tile - 1) / tile, 1)
            threadsPerThreadgroup:MTLSizeMake(tile, tile, 1)];
        [c endEncoding];
        if (overlay) {
            for (int i = 0; i < 4; ++i) rp.colorAttachments[i].loadAction = MTLLoadActionLoad;
            rp.depthAttachment.loadAction = MTLLoadActionLoad;
            e = [cb renderCommandEncoderWithDescriptor:rp];
        }
    } else {
        [e setThreadgroupMemoryLength:512 offset:0 atIndex:0];
        [e setThreadgroupMemoryLength:16 offset:512 atIndex:1];
        [e setTileBytes:&f length:sizeof(f) atIndex:0];
        [e setTileBuffer:lights offset:0 atIndex:1];
        [e setRenderPipelineState:cullPipe];
        [e dispatchThreadsPerTile:MTLSizeMake(tile, tile, 1)];
        if (way == FetchDraw) {
            [e setRenderPipelineState:fetchPipe];
            [e setDepthStencilState:testDepth];
            [e setFragmentBuffer:lights offset:0 atIndex:1];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        } else {
            [e setRenderPipelineState:lightPipes[way]];
            [e dispatchThreadsPerTile:MTLSizeMake(tile, tile, 1)];
        }
    }
    if (overlay) draw(glass, testDepth, solid, 1);
    if (way != Compute || overlay) [e endEncoding];
    return cb;
}

static bool check(const Scene &s, Way way, int tile, bool memoryless, bool overlay) {
    auto t = makeTargets(s.w, s.h, memoryless);
    auto cb = render(s, t, way, tile, overlay);
    const NSUInteger row = (s.w * 4 + 255) & ~255;
    auto b = [device newBufferWithLength:row * s.h options:MTLResourceStorageModeShared];
    auto e = [cb blitCommandEncoder];
    [e copyFromTexture:t.color[0] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
            sourceSize:MTLSizeMake(s.w, s.h, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:row
destinationBytesPerImage:row * s.h];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return printf("command: %s\n", cb.error.description.UTF8String), false;
    long bad = 0, lit = 0;
    for (int y = 0; y < s.h; ++y)
        for (int x = 0; x < s.w; ++x) {
            const Box *top = nullptr;
            const float px = x + .5f, py = y + .5f;
            auto inside = [&](const Box &q) { return px > q.rect[0] && px < q.rect[2] && py > q.rect[1] && py < q.rect[3]; };
            for (size_t i = 0; i + 1 < s.boxes.size(); ++i)
                if (inside(s.boxes[i]) && (!top || s.boxes[i].depth < top->depth)) top = &s.boxes[i];
            float want[3] = {};
            if (top) {
                const float *n = top->normal, length = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                float light[3] = {.1f, .1f, .1f};
                for (auto &l : s.lights) {
                    const float d[3] = {l.position[0] - px, l.position[1] - py, l.position[2] - top->depth * 100};
                    const float d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], fall = 1 - d2 / (l.radius * l.radius);
                    const float facing = (n[0] * d[0] + n[1] * d[1] + n[2] * d[2]) / length / sqrtf(d2);
                    if (fall <= 0 || facing <= 0) continue;
                    for (int c = 0; c < 3; ++c) light[c] += l.color[c] * fall * facing;
                    ++lit;
                }
                for (int c = 0; c < 3; ++c) want[c] = std::min(1.f, light[c] * top->albedo[c]);
            }
            const Box &g = s.boxes.back();
            if (overlay && inside(g) && (!top || g.depth < top->depth))
                for (int c = 0; c < 3; ++c) want[c] = want[c] * (1 - g.albedo[3]) + g.albedo[c] * g.albedo[3];
            auto p = (const uint8_t *)b.contents + y * row + x * 4;
            for (int c = 0; c < 3; ++c)
                if (fabsf(p[c] - want[c] * 255) > 1.6f && bad++ < 3)
                    printf("%d,%d channel %d is %d, want %.1f\n", x, y, c, p[c], want[c] * 255);
        }
    return !bad && lit > s.w * s.h / 2;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const bool bench = argc == 4 && !strcmp(argv[1], "--bench");
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) return printf("library: %s\n", error.description.UTF8String), 1;
        geometry = renderPipe(@"box", @"geometry", false);
        glass = renderPipe(@"box", @"glass", true);
        fetchPipe = renderPipe(@"screen", @"fetch_light", false);
        cullPipe = tilePipe(@"tile_cull");
        lightPipes[0] = tilePipe(@"tile_light");
        lightPipes[1] = tilePipe(@"fetch_light");
        computePipe = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"texture_light"] error:&error];
        if (!computePipe) printf("compute: %s\n", error.description.UTF8String);
        if (!geometry || !glass || !fetchPipe || !cullPipe || !lightPipes[0] || !lightPipes[1] || !computePipe) return 1;
        auto ds = [MTLDepthStencilDescriptor new];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        testDepth = [device newDepthStencilStateWithDescriptor:ds];
        ds.depthWriteEnabled = YES;
        writeDepth = [device newDepthStencilStateWithDescriptor:ds];
        if (bench) {
            const Scene s = makeScene(atoi(argv[2]), atoi(argv[3]), 60, 200);
            // The variants take turns, so that clock changes affect all of them alike.
            Targets t[2] = {makeTargets(s.w, s.h, false), makeTargets(s.w, s.h, true)};
            std::vector<double> times[14];
            for (int n = 0; n < 24 * 14; ++n)
                @autoreleasepool {
                    const int k = n % 14, v = k % 7;
                    auto cb = render(s, t[v < 3], v == 6 ? Compute : Way(v % 3), 32, k >= 7);
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) return printf("command: %s\n", cb.error.description.UTF8String), 1;
                    if (n >= 4 * 14) times[k].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                }
            for (int k = 0; k < 14; ++k) {
                const int v = k % 7;
                auto &x = times[k];
                std::sort(x.begin(), x.end());
                printf("%-24s %-10s %s: median %.2f ms, min %.2f ms\n", kNames[v == 6 ? Compute : v % 3],
                       v < 3 ? "memoryless" : "private", k >= 7 ? "with glass" : "opaque    ", x[x.size() / 2], x[0]);
            }
            return 0;
        }
        int cases = 0, failures = 0;
        const Scene scenes[] = {makeScene(97, 71, 12, 20), makeScene(320, 200, 30, 100)};
        for (auto &s : scenes)
            for (int tile : {16, 32})
                for (int way = 0; way < 4; ++way)
                    for (int m = 0; m < (way == Compute ? 1 : 2); ++m)
                        for (int overlay = 0; overlay < 2; ++overlay)
                            @autoreleasepool {
                                ++cases;
                                if (check(s, Way(way), tile, m, overlay)) continue;
                                ++failures;
                                printf("FAIL %dx%d %s, tile %d, %s%s\n", s.w, s.h, kNames[way], tile,
                                       m ? "memoryless" : "private", overlay ? ", glass" : "");
                            }
        printf("%s: %d cases, %d failures\n", device.name.UTF8String, cases, failures);
        return failures != 0;
    }
}
