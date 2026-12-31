// SPDX-License-Identifier: MIT
// Uses the features an application may assume once supportsFamily(MTLGPUFamilyMetal3) is YES.
// The reference is an Apple7 GPU. Every case compares output with values computed on the CPU.
//   metal3 [--list] [NAME...]     run all cases, or the ones whose name starts with NAME
// Cases marked "driver" describe this driver's own limits and answers, and are skipped on Apple GPUs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <string>
#include <thread>
#include <vector>

static id<MTLDevice> D;
static id<MTLCommandQueue> Q;
static bool apple;
static unsigned errors;
static void fail(const char *format, ...) __printflike(1, 2);
static void fail(const char *format, ...) {
    if (errors++ > 3) return;
    va_list args;
    va_start(args, format);
    printf("  ");
    vprintf(format, args);
    printf("\n");
    va_end(args);
}
static MTLSize S(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) { return MTLSizeMake(x, y, z); }

// Shared by all mesh cases: a group owns one rectangle given in pixels, and one id per primitive.
static NSString *prelude = @R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; };
struct P { uint id [[flat]]; };
struct F { uint id [[flat]]; };
static float4 clip(float2 xy, float2 size, float z = 0) { return float4(xy.x / size.x * 2 - 1, 1 - xy.y / size.y * 2, z, 1); }
template <typename M> void rect(M o, uint i, float4 r, float2 size, uint id, float z = 0) {
    if (i < 4) o.set_vertex(i, V{clip(r.xy + float2(i & 1, i >> 1) * r.zw, size, z)});
    if (i < 2) o.set_primitive(i, P{id});
    if (!i) {
        o.set_indices(0, uchar4(0, 1, 2, 2));
        o.set_indices(4, uchar2(1, 3));
        o.set_primitive_count(2);
    }
}
using Mesh = metal::mesh<V, P, 4, 2, topology::triangle>;
fragment uint show(F f [[stage_in]]) { return f.id; }
fragment float4 tone(F f [[stage_in]]) { return float4(f.id & 255, (f.id >> 8) & 255, (f.id >> 16) & 255, 255) / 255; }
struct Rect { float4 r; float2 size; float z; uint id; };
struct VO { float4 pos [[position]]; uint id [[flat]]; };
vertex VO plain(uint i [[vertex_id]], constant Rect &u [[buffer(0)]]) {
    return {clip(u.r.xy + float2(i & 1, i >> 1) * u.r.zw, u.size, u.z), u.id};
}
fragment uint vshow(VO f [[stage_in]]) { return f.id; }
fragment float4 vtone(VO f [[stage_in]]) { return float4(f.id & 255, (f.id >> 8) & 255, (f.id >> 16) & 255, 255) / 255; }
[[mesh, max_total_threads_per_threadgroup(8)]] void one(Mesh o, uint i [[thread_index_in_threadgroup]], constant Rect &u [[buffer(0)]]) {
    rect(o, i, u.r, u.size, u.id, u.z);
}
)";
struct Area {
    float r[4], size[2], z;
    uint32_t id;
};
static id<MTLLibrary> lib(NSString *source) {
    static NSMutableDictionary *known = [NSMutableDictionary new];
    if (id<MTLLibrary> l = known[source]) return l;
    NSError *e = nil;
    auto l = [D newLibraryWithSource:[prelude stringByAppendingString:source] options:[MTLCompileOptions new] error:&e];
    if (!l) fail("library: %s", e.localizedDescription.UTF8String);
    known[source] = l;
    return l;
}
// Optional function constants stay undefined unless a case sets them.
static id<MTLFunction> function(id<MTLLibrary> l, NSString *name, MTLFunctionConstantValues *values = nil) {
    NSError *e = nil;
    auto f = [l newFunctionWithName:name constantValues:values ?: [MTLFunctionConstantValues new] error:&e];
    if (l && !f) fail("function %s: %s", name.UTF8String, e.localizedDescription.UTF8String);
    return f;
}
using Setup = std::function<void(MTLMeshRenderPipelineDescriptor *)>;
static MTLMeshRenderPipelineDescriptor *meshDescriptor(id<MTLLibrary> l, NSString *object, NSString *mesh, NSString *fragment,
                                                       MTLPixelFormat format, Setup setup) {
    auto d = [MTLMeshRenderPipelineDescriptor new];
    if (object) d.objectFunction = function(l, object);
    d.meshFunction = function(l, mesh);
    if (fragment) d.fragmentFunction = function(l, fragment);
    d.colorAttachments[0].pixelFormat = format;
    if (setup) setup(d);
    return d;
}
static id<MTLRenderPipelineState> meshPipeline(id<MTLLibrary> l, NSString *object, NSString *mesh, NSString *fragment = @"show",
                                               MTLPixelFormat format = MTLPixelFormatR32Uint, Setup setup = nullptr) {
    if (!l) return nil;
    NSError *e = nil;
    auto p = [D newRenderPipelineStateWithMeshDescriptor:meshDescriptor(l, object, mesh, fragment, format, setup)
                                                 options:0 reflection:nil error:&e];
    if (!p) fail("mesh pipeline %s: %s", mesh.UTF8String, e.localizedDescription.UTF8String);
    return p;
}
static id<MTLRenderPipelineState> pipeline(id<MTLLibrary> l, NSString *vertex, NSString *fragment, MTLPixelFormat format = MTLPixelFormatR32Uint,
                                           std::function<void(MTLRenderPipelineDescriptor *)> setup = nullptr) {
    if (!l) return nil;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = function(l, vertex);
    if (fragment) d.fragmentFunction = function(l, fragment);
    d.colorAttachments[0].pixelFormat = format;
    if (setup) setup(d);
    NSError *e = nil;
    auto p = [D newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) fail("pipeline %s: %s", vertex.UTF8String, e.localizedDescription.UTF8String);
    return p;
}
static id<MTLComputePipelineState> kernel(id<MTLLibrary> l, NSString *name) {
    if (!l) return nil;
    NSError *e = nil;
    auto p = [D newComputePipelineStateWithFunction:function(l, name) error:&e];
    if (!p) fail("kernel %s: %s", name.UTF8String, e.localizedDescription.UTF8String);
    return p;
}
static id<MTLTexture> texture(MTLPixelFormat format, unsigned w, unsigned h, MTLTextureUsage usage = MTLTextureUsageRenderTarget,
                              unsigned samples = 1, unsigned layers = 1, MTLStorageMode mode = MTLStorageModeShared) {
    auto d = [MTLTextureDescriptor new];
    d.textureType = samples > 1 ? layers > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample
                                : layers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
    d.pixelFormat = format;
    d.width = w;
    d.height = h;
    d.sampleCount = samples;
    d.arrayLength = layers;
    d.usage = usage;
    d.storageMode = samples > 1 && mode == MTLStorageModeShared ? MTLStorageModePrivate : mode;
    return [D newTextureWithDescriptor:d];
}
static MTLRenderPassDescriptor *pass(id<MTLTexture> t, double clear = 0) {
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.colorAttachments[0].texture = t;
    p.colorAttachments[0].loadAction = MTLLoadActionClear;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    p.colorAttachments[0].clearColor = MTLClearColorMake(clear, clear, clear, clear);
    return p;
}
static bool finish(id<MTLCommandBuffer> c) {
    [c commit];
    [c waitUntilCompleted];
    if (c.status == MTLCommandBufferStatusCompleted) return true;
    fail("command buffer: %s", c.error.localizedDescription.UTF8String);
    return false;
}
struct Image {
    unsigned w, h;
    std::vector<uint32_t> px;
    Image(unsigned w, unsigned h, uint32_t v = 0) : w(w), h(h), px(w * h, v) {}
    void rect(float x, float y, float rw, float rh, uint32_t id) {
        for (unsigned j = 0; j < h; j++)
            for (unsigned i = 0; i < w; i++)
                if (i + .5f >= x && i + .5f < x + rw && j + .5f >= y && j + .5f < y + rh) px[j * w + i] = id;
    }
    void draw(const Area &u) { rect(u.r[0], u.r[1], u.r[2], u.r[3], u.id); }
};
static void compare(id<MTLTexture> t, const Image &want, unsigned slice = 0, unsigned tolerance = 0, const char *what = "") {
    std::vector<uint32_t> got(want.px.size());
    [t getBytes:got.data() bytesPerRow:want.w * 4 bytesPerImage:want.w * want.h * 4
     fromRegion:MTLRegionMake2D(0, 0, want.w, want.h) mipmapLevel:0 slice:slice];
    unsigned bad = 0, first = 0;
    for (unsigned i = 0; i < got.size(); i++) {
        bool same = got[i] == want.px[i];
        if (!same && tolerance) {
            same = true;
            for (unsigned c = 0; c < 32; c += 8)
                same &= abs(int(got[i] >> c & 255) - int(want.px[i] >> c & 255)) <= int(tolerance);
        }
        if (!same && !bad++) first = i;
    }
    if (bad) fail("%s slice %u: %u pixels differ, first (%u,%u) %08x want %08x", what, slice, bad, first % want.w, first / want.w,
                  got[first], want.px[first]);
}
template <typename T> static void compareWords(const char *what, const T *got, const T *want, size_t n) {
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; i++)
        if (memcmp(got + i, want + i, sizeof(T)) && !bad++) first = i;
    if (bad) fail("%s: %zu of %zu differ, first [%zu] %g want %g", what, bad, n, first, double(got[first]), double(want[first]));
}
static void drawMesh(id<MTLRenderCommandEncoder> e, MTLSize groups, MTLSize object = S(1), MTLSize mesh = S(8)) {
    [e drawMeshThreadgroups:groups threadsPerObjectThreadgroup:object threadsPerMeshThreadgroup:mesh];
}
static id<MTLBuffer> words(size_t n, uint32_t fill = 0, MTLResourceOptions options = 0) {
    auto b = [D newBufferWithLength:n * 4 options:options];
    for (size_t i = 0; b.contents && i < n; i++) ((uint32_t *)b.contents)[i] = fill;
    return b;
}
static uint32_t *u32(id<MTLBuffer> b) { return (uint32_t *)b.contents; }
static float *f32(id<MTLBuffer> b) { return (float *)b.contents; }

// ---- Mesh shading ----------------------------------------------------------------------------
static NSString *gridSource = @R"(
struct Pay { uint base; uint2 at; float w[4]; };
constant uint shift [[function_constant(0)]];
constant bool swap [[function_constant(1)]];
constant uint add = is_function_constant_defined(shift) ? shift : 0;
constant bool swapped = is_function_constant_defined(swap) && swap;
// 8x8 cells of 8x8 pixels.
[[mesh, max_total_threads_per_threadgroup(8)]] void cells(Mesh o, uint i [[thread_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]], uint3 n [[threadgroups_per_grid]], constant uint &base [[buffer(0)]]) {
    uint k = g.x + n.x * (g.y + n.y * g.z);
    rect(o, i, float4(k % 8 * 8, k / 8 * 8, 8, 8), 64, base + add + k);
}
// Each object covers one row and requests as many cells as its index says.
[[object, max_total_threads_per_threadgroup(4), max_total_threadgroups_per_mesh_grid(8)]] void rows(object_data Pay &p [[payload]],
    mesh_grid_properties m, uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    threadgroup atomic_uint &sum [[threadgroup(0)]], constant uint &base [[buffer(0)]]) {
    if (t == 0) atomic_store_explicit(&sum, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&sum, t + 1, memory_order_relaxed);
    p.w[t] = t * 10 + g.x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t) return;
    p.base = base + add + atomic_load_explicit(&sum, memory_order_relaxed);
    p.at = uint2(0, g.x);
    m.set_threadgroups_per_grid(uint3(g.x + 1, 1, 1));
}
[[mesh, max_total_threads_per_threadgroup(8)]] void row(Mesh o, const object_data Pay &p [[payload]], uint i [[thread_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
    uint2 at = p.at + g.xy;
    if (swapped) at = at.yx;
    rect(o, i, float4(at.x * 8, at.y * 8, 8, 8), 64, p.base + 100 * g.x + uint(p.w[3]));
}
kernel void args(device uint *o [[buffer(0)]], constant uint3 &n [[buffer(1)]]) { o[0] = 77; o[1] = n.x; o[2] = n.y; o[3] = n.z; }
)";
static void cellImage(Image &m, unsigned n, uint32_t base) {
    for (unsigned k = 0; k < n; k++) m.rect(k % 8 * 8, k / 8 * 8, 8, 8, base + k);
}
static void rowImage(Image &m, unsigned rows, uint32_t base, bool swapped = false) {
    for (unsigned y = 0; y < rows; y++)
        for (unsigned x = 0; x <= y; x++)
            m.rect((swapped ? y : x) * 8, (swapped ? x : y) * 8, 8, 8, base + 10 + 100 * x + 30 + y);
}
static void meshRun(id<MTLRenderPipelineState> p, uint32_t base, const Image &want, std::function<void(id<MTLRenderCommandEncoder>)> draw,
                    id<MTLBuffer> args = nil, MTLSize indirect = S(0)) {
    if (!p) return;
    auto t = texture(MTLPixelFormatR32Uint, 64, 64);
    auto c = [Q commandBuffer];
    if (args) {
        auto k = kernel(lib(gridSource), @"args");
        auto e = [c computeCommandEncoder];
        uint32_t n[4] = {(uint32_t)indirect.width, (uint32_t)indirect.height, (uint32_t)indirect.depth};
        [e setComputePipelineState:k];
        [e setBuffer:args offset:0 atIndex:0];
        [e setBytes:n length:16 atIndex:1];
        [e dispatchThreadgroups:S(1) threadsPerThreadgroup:S(1)];
        [e endEncoding];
    }
    auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
    [e setRenderPipelineState:p];
    [e setObjectBytes:&base length:4 atIndex:0];
    [e setMeshBytes:&base length:4 atIndex:0];
    [e setObjectThreadgroupMemoryLength:16 atIndex:0];
    draw(e);
    [e endEncoding];
    if (finish(c)) compare(t, want);
}
static void meshDirect() {
    Image m(64, 64);
    cellImage(m, 48, 5);
    meshRun(meshPipeline(lib(gridSource), nil, @"cells"), 5, m, [](auto e) { drawMesh(e, S(4, 3, 4)); });
}
static void meshObject() {
    Image m(64, 64);
    rowImage(m, 8, 1000);
    meshRun(meshPipeline(lib(gridSource), @"rows", @"row"), 1000, m, [](auto e) { drawMesh(e, S(8), S(4)); });
}
static void meshIndirect(bool object) {
    Image m(64, 64);
    object ? rowImage(m, 6, 1000) : cellImage(m, 30, 1000);
    auto args = words(4, 0, MTLResourceStorageModePrivate);
    meshRun(meshPipeline(lib(gridSource), object ? @"rows" : nil, object ? @"row" : @"cells"), 1000, m, [&](auto e) {
        [e drawMeshThreadgroupsWithIndirectBuffer:args indirectBufferOffset:4 threadsPerObjectThreadgroup:S(4) threadsPerMeshThreadgroup:S(8)];
    }, args, object ? S(6) : S(5, 3, 2));
}
static void meshThreads(bool object) {
    Image m(64, 64);
    object ? rowImage(m, 5, 9) : cellImage(m, 21, 9);
    meshRun(meshPipeline(lib(gridSource), object ? @"rows" : nil, object ? @"row" : @"cells"), 9, m, [&](auto e) {
        if (object) [e drawMeshThreads:S(20) threadsPerObjectThreadgroup:S(4) threadsPerMeshThreadgroup:S(8)];
        else [e drawMeshThreads:S(56, 3) threadsPerObjectThreadgroup:S(1) threadsPerMeshThreadgroup:S(8)];
    });
}
static id<MTLFunction> special(id<MTLLibrary> l, NSString *name, uint32_t shift, bool swap) {
    auto v = [MTLFunctionConstantValues new];
    [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:0];
    [v setConstantValue:&swap type:MTLDataTypeBool atIndex:1];
    return function(l, name, v);
}
static void meshConstants() {
    auto l = lib(gridSource);
    for (uint32_t shift : {0u, 4000u, 90000u})
        for (bool swap : {false, true}) {
            Image m(64, 64);
            rowImage(m, 8, 7 + shift, swap);
            auto p = meshPipeline(l, nil, @"row", @"show", MTLPixelFormatR32Uint, [&](MTLMeshRenderPipelineDescriptor *d) {
                d.objectFunction = special(l, @"rows", shift, swap);
                d.meshFunction = special(l, @"row", shift, swap);
            });
            meshRun(p, 7, m, [](auto e) { drawMesh(e, S(8), S(4)); });
        }
}
static void meshAsync() {
    auto l = lib(@R"(
struct Pay { uint base; };
struct Args { float4 k; uint base; };
[[object, max_total_threads_per_threadgroup(1), max_total_threadgroups_per_mesh_grid(64)]] void go(object_data Pay &p [[payload]],
    mesh_grid_properties m, constant Args &first [[buffer(3)]], texture2d<uint> map [[texture(1)]]) {
    p.base = first.base + map.read(uint2(1, 0)).x;
    m.set_threadgroups_per_grid(uint3(64, 1, 1));
}
[[mesh, max_total_threads_per_threadgroup(8)]] void cell(Mesh o, const object_data Pay &p [[payload]], uint i [[thread_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]], device const uint *extra [[buffer(5)]], texture2d<float> tint [[texture(2)]], sampler smp [[sampler(4)]]) {
    uint k = g.x;
    rect(o, i, float4(k % 8 * 8, k / 8 * 8, 8, 8), 64, p.base + extra[k] + uint(tint.sample(smp, float2(.5), level(0)).x * 255 + .5));
}
fragment uint keep(F f [[stage_in]], constant uint &mask [[buffer(7)]]) { return f.id ^ mask; }
)");
    if (!l) return;
    auto d = meshDescriptor(l, @"go", @"cell", @"keep", MTLPixelFormatR32Uint, nullptr);
    d.label = @"async mesh";
    __block id<MTLRenderPipelineState> p = nil;
    __block MTLRenderPipelineReflection *r = nil;
    __block NSError *problem = nil;
    auto done = dispatch_semaphore_create(0);
    [D newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                              completionHandler:^(id<MTLRenderPipelineState> s, MTLRenderPipelineReflection *info, NSError *e) {
                                  p = s;
                                  r = info;
                                  problem = e;
                                  dispatch_semaphore_signal(done);
                              }];
    // The descriptor belongs to the caller again as soon as the call returns.
    d.meshFunction = nil;
    d.fragmentFunction = nil;
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    if (!p || !r) return fail("async: %s", problem.localizedDescription.UTF8String);
    if (![p.label isEqualToString:@"async mesh"]) fail("label %s", p.label.UTF8String);
    auto text = [](NSArray<id<MTLBinding>> *list) {
        std::vector<std::string> names;
        for (id<MTLBinding> b in list)
            if (b.used && b.type != MTLBindingTypeObjectPayload)
                names.push_back(std::string(b.name.UTF8String) + ":" + std::to_string(b.type) + ":" + std::to_string(b.index));
        std::sort(names.begin(), names.end());
        std::string all;
        for (auto &n : names) all += n + " ";
        return all;
    };
    struct { const char *stage; std::string got, want; } stages[] = {
        {"object", text(r.objectBindings), "first:0:3 map:2:1 "},
        {"mesh", text(r.meshBindings), "extra:0:5 smp:3:4 tint:2:2 "},
        {"fragment", text(r.fragmentBindings), "mask:0:7 "}};
    for (auto &s : stages)
        if (s.got != s.want) fail("%s bindings '%s' want '%s'", s.stage, s.got.c_str(), s.want.c_str());
    for (id<MTLBinding> b in r.objectBindings)
        if ([b.name isEqualToString:@"first"]) {
            auto buf = (id<MTLBufferBinding>)b;
            if (buf.bufferDataSize != 32 || buf.bufferStructType.members.count != 2 || [buf.bufferStructType memberByName:@"base"].offset != 16)
                fail("struct reflection: size %lu members %lu", (unsigned long)buf.bufferDataSize, (unsigned long)buf.bufferStructType.members.count);
        }
    auto map = texture(MTLPixelFormatR32Uint, 2, 1, MTLTextureUsageShaderRead);
    uint32_t values[] = {1, 500};
    [map replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:values bytesPerRow:8];
    auto tint = texture(MTLPixelFormatRGBA8Unorm, 1, 1, MTLTextureUsageShaderRead);
    uint32_t color = 0xff000007;
    [tint replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&color bytesPerRow:4];
    auto extra = words(64);
    for (unsigned i = 0; i < 64; i++) u32(extra)[i] = i * i;
    struct { float k[4]; uint32_t base, pad[3]; } first = {{}, 20000};
    uint32_t mask = 0x40000;
    Image m(64, 64);
    for (unsigned k = 0; k < 64; k++) m.rect(k % 8 * 8, k / 8 * 8, 8, 8, (20000 + 500 + k * k + 7) ^ mask);
    meshRun(p, 0, m, [&](auto e) {
        [e setObjectBytes:&first length:32 atIndex:3];
        [e setObjectTexture:map atIndex:1];
        [e setMeshBuffer:extra offset:0 atIndex:5];
        [e setMeshTexture:tint atIndex:2];
        [e setMeshSamplerState:[D newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]] atIndex:4];
        [e setFragmentBytes:&mask length:4 atIndex:7];
        drawMesh(e, S(1), S(1));
    });
}
static void meshLayers(bool viewports) {
    auto l = lib(@R"(
struct PL { uint id [[flat]]; uint layer [[render_target_array_index]]; };
struct PV { uint id [[flat]]; uint view [[viewport_array_index]]; };
template <typename M> void full(M o, uint i, uint n) {
    if (i < 4) o.set_vertex(i, V{float4(float2(i & 1, i >> 1) * 2 - 1, 0, 1)});
    if (i < n * 2) o.set_indices(i * 3, uchar3(i & 1, 1 + (i & 1), 2 + (i & 1))) ;
    if (!i) o.set_primitive_count(n * 2);
}
[[mesh, max_total_threads_per_threadgroup(8)]] void layers(metal::mesh<V, PL, 4, 8, topology::triangle> o, uint i [[thread_index_in_threadgroup]]) {
    if (i < 4) o.set_vertex(i, V{float4(float2(i & 1, i >> 1) * 2 - 1, 0, 1)});
    o.set_index(i * 3, i & 1);
    o.set_index(i * 3 + 1, 1 + (i & 1));
    o.set_index(i * 3 + 2, 2 + (i & 1));
    o.set_primitive(i, PL{70 + i / 2, 3 - i / 2});
    if (!i) o.set_primitive_count(8);
}
[[mesh, max_total_threads_per_threadgroup(8)]] void views(metal::mesh<V, PV, 4, 8, topology::triangle> o, uint i [[thread_index_in_threadgroup]]) {
    if (i < 4) o.set_vertex(i, V{float4(float2(i & 1, i >> 1) * 2 - 1, 0, 1)});
    o.set_index(i * 3, i & 1);
    o.set_index(i * 3 + 1, 1 + (i & 1));
    o.set_index(i * 3 + 2, 2 + (i & 1));
    o.set_primitive(i, PV{70 + i / 2, 3 - i / 2});
    if (!i) o.set_primitive_count(8);
}
fragment uint layered(F f [[stage_in]], uint a [[render_target_array_index]]) { return f.id + 1000 * a; }
fragment uint viewed(F f [[stage_in]], uint a [[viewport_array_index]]) { return f.id + 1000 * a; }
)");
    if (!l) return;
    auto p = meshPipeline(l, nil, viewports ? @"views" : @"layers", viewports ? @"viewed" : @"layered", MTLPixelFormatR32Uint,
                          [&](MTLMeshRenderPipelineDescriptor *d) {
        // The mesh stage declares its topology, so only the pass has to name the layers.
    });
    if (!p) return;
    auto t = texture(MTLPixelFormatR32Uint, 64, 64, MTLTextureUsageRenderTarget, 1, viewports ? 1 : 4);
    auto rp = pass(t);
    if (!viewports) rp.renderTargetArrayLength = 4;
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:p];
    if (viewports) {
        MTLViewport v[4] = {{0, 0, 20, 30, 0, 1}, {24, 8, 32, 8, 0, 1}, {8, 40, 16, 16, 0, 1}, {40, 24, 24, 40, 0, 1}};
        MTLScissorRect s[4] = {{0, 0, 64, 64}, {24, 8, 16, 8}, {0, 0, 64, 64}, {40, 32, 8, 8}};
        [e setViewports:v count:4];
        [e setScissorRects:s count:4];
    }
    drawMesh(e, S(1));
    [e endEncoding];
    if (!finish(c)) return;
    if (!viewports) {
        for (unsigned a = 0; a < 4; a++) compare(t, Image(64, 64, 73 - a + 1000 * a), a);
        return;
    }
    Image m(64, 64);
    m.rect(0, 0, 20, 30, 73);
    m.rect(24, 8, 16, 8, 1072);
    m.rect(8, 40, 16, 16, 2071);
    m.rect(40, 32, 8, 8, 3070);
    compare(t, m);
}
static void meshAttributes() {
    auto l = lib(@R"(
struct VX { float4 pos [[position]]; float2 uv; float3 flat3 [[flat]]; half lin; float edge [[center_no_perspective]]; };
struct PX { uint id [[flat]]; float3 f [[flat]]; half2 h; int4 i; ushort s; bool cull [[primitive_culled]]; uint prim [[primitive_id]]; };
struct FX { float4 pos [[position]]; float2 uv; float3 flat3 [[flat]]; half lin; float edge [[center_no_perspective]];
            uint id [[flat]]; float3 f [[flat]]; half2 h [[flat]]; int4 i [[flat]]; ushort s [[flat]]; };
[[mesh, max_total_threads_per_threadgroup(32)]] void many(metal::mesh<VX, PX, 32, 16, topology::triangle> o, uint i [[thread_index_in_threadgroup]]) {
    uint q = i / 4, c = i & 3;
    float2 at = float2(q % 4 * 16, q / 4 * 32) + float2(c & 1, c >> 1) * float2(16, 32);
    VX v;
    v.pos = clip(at, 64);
    v.uv = float2(c & 1, c >> 1);
    v.flat3 = float3(q, q * 2, q * 3);
    v.lin = half(c >> 1);
    v.edge = c & 1;
    o.set_vertex(i, v);
    if (i < 16) {
        uint k = i / 2;
        PX p;
        p.id = 1000 + k;
        p.f = float3(k, -float(k), k * .5f);
        p.h = half2(k, k * 4);
        p.i = int4(k, -int(k), int(k) * 1000000, 5);
        p.s = 60000 + k;
        p.cull = k == 5 || (k == 2 && (i & 1));
        p.prim = 7 * i;
        o.set_primitive(i, p);
        o.set_index(i * 3, k * 4 + (i & 1));
        o.set_index(i * 3 + 1, k * 4 + 1 + (i & 1));
        o.set_index(i * 3 + 2, k * 4 + 2 + (i & 1));
    }
    if (!i) o.set_primitive_count(16);
}
struct Out { uint4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment Out look(FX f [[stage_in]], uint prim [[primitive_id]]) {
    int4 want = int4(f.id - 1000, -int(f.id - 1000), int(f.id - 1000) * 1000000, 5);
    uint ok = all(f.i == want) && f.h.y == f.h.x * 4 && f.f.y == -f.f.x && f.f.z == f.f.x * .5f && f.s == 60000 + uint(f.f.x);
    return {uint4(f.id, prim, ok, uint(f.flat3.x + f.flat3.y * 10 + f.flat3.z * 100)), float4(f.uv, f.lin, f.edge)};
}
)");
    auto p = meshPipeline(l, nil, @"many", @"look", MTLPixelFormatRGBA32Uint,
                          [](MTLMeshRenderPipelineDescriptor *d) { d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Float; });
    if (!p) return;
    auto a = texture(MTLPixelFormatRGBA32Uint, 64, 64), b = texture(MTLPixelFormatRGBA32Float, 64, 64);
    auto rp = pass(a);
    rp.colorAttachments[1].texture = b;
    rp.colorAttachments[1].loadAction = MTLLoadActionClear;
    rp.colorAttachments[1].storeAction = MTLStoreActionStore;
    rp.colorAttachments[1].clearColor = MTLClearColorMake(0, 0, 0, 0);
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:p];
    drawMesh(e, S(1), S(1), S(32));
    [e endEncoding];
    if (!finish(c)) return;
    std::vector<uint32_t> ga(64 * 64 * 4);
    std::vector<float> gb(64 * 64 * 4);
    [a getBytes:ga.data() bytesPerRow:1024 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    [b getBytes:gb.data() bytesPerRow:1024 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    for (unsigned y = 0; y < 64; y++)
        for (unsigned x = 0; x < 64; x++) {
            unsigned k = x / 16 + y / 32 * 4;
            float u = (x % 16 + .5f) / 16, v = (y % 32 + .5f) / 32;
            if (fabsf(u + v - 1) < 1e-3) continue;
            unsigned second = u + v > 1;
            uint32_t want[4] = {1000 + k, 7 * (2 * k + second), 1, k * 321};
            float uv[4] = {u, v, v, u};
            if (k == 5 || (k == 2 && second)) memset(want, 0, 16), memset(uv, 0, 16);
            const uint32_t *g = &ga[(y * 64 + x) * 4];
            const float *f = &gb[(y * 64 + x) * 4];
            if (memcmp(g, want, 16)) fail("(%u,%u) %u %u %u %u want %u %u %u %u", x, y, g[0], g[1], g[2], g[3], want[0], want[1], want[2], want[3]);
            for (unsigned i = 0; i < 4; i++)
                if (fabsf(f[i] - uv[i]) > 2e-3) fail("(%u,%u) varying %u: %f want %f", x, y, i, f[i], uv[i]);
        }
}
// Function constants also decide which outputs exist.
static void meshOptional() {
    auto l = lib(@R"(
constant bool layered [[function_constant(0)]];
constant bool culling [[function_constant(1)]];
constant int kind [[function_constant(2)]];
constant bool colored = kind > 2;
struct VO2 { float4 pos [[position]]; float color [[function_constant(colored)]]; float cut [[clip_distance, function_constant(culling)]]; };
struct PO2 { uint id [[flat]]; uchar small [[flat]]; uchar layer [[render_target_array_index, function_constant(layered)]]; bool cull [[primitive_culled, function_constant(culling)]]; };
struct FO2 { uint id [[flat]]; uchar small [[flat]]; float color [[function_constant(colored)]]; };
// Two rectangles. The second one goes to layer 1 and loses its second triangle, both lose their right quarter.
[[mesh, max_total_threads_per_threadgroup(8)]] void some(metal::mesh<VO2, PO2, 8, 4, topology::triangle> o, uint i [[thread_index_in_threadgroup]]) {
    VO2 v;
    v.pos = clip(float2(16, 32 * (i / 4)) + float2(i & 1, i >> 1 & 1) * 32, 64);
    if (colored) v.color = 3;
    if (culling) v.cut = i & 1 ? -8 : 24;
    o.set_vertex(i, v);
    if (i < 4) {
        PO2 p;
        p.id = 10 + i / 2;
        p.small = 200 + i / 2;
        if (layered) p.layer = i / 2;
        if (culling) p.cull = i == 3;
        o.set_primitive(i, p);
        for (uint k = 0; k < 3; k++) o.set_index(i * 3 + k, i / 2 * 4 + (i & 1) + k);
    }
    if (!i) o.set_primitive_count(4);
}
fragment uint optional_out(FO2 f [[stage_in]]) { return f.id + 1000 * uint(f.small) + (colored ? 1000000 * uint(f.color + .5) : 0); }
)");
    if (!l) return;
    for (unsigned bits = 0; bits < 8; bits++) {
        bool layered = bits & 1, culling = bits & 2;
        int kind = bits & 4 ? 3 : 0;
        auto v = [MTLFunctionConstantValues new];
        [v setConstantValue:&layered type:MTLDataTypeBool atIndex:0];
        [v setConstantValue:&culling type:MTLDataTypeBool atIndex:1];
        [v setConstantValue:&kind type:MTLDataTypeInt atIndex:2];
        auto d = [MTLMeshRenderPipelineDescriptor new];
        d.meshFunction = function(l, @"some", v);
        d.fragmentFunction = function(l, @"optional_out", v);
        d.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
        NSError *x = nil;
        auto p = [D newRenderPipelineStateWithMeshDescriptor:d options:0 reflection:nil error:&x];
        if (!p) return fail("constants %u: %s", bits, x.localizedDescription.UTF8String);
        auto t = texture(MTLPixelFormatR32Uint, 64, 64, MTLTextureUsageRenderTarget, 1, 2);
        auto rp = pass(t);
        rp.renderTargetArrayLength = 2;
        auto c = [Q commandBuffer];
        auto e = [c renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:p];
        drawMesh(e, S(1));
        [e endEncoding];
        if (!finish(c)) return;
        Image m[2] = {{64, 64}, {64, 64}};
        const uint32_t id = 200010 + (kind ? 3000000 : 0);
        m[0].rect(16, 0, culling ? 24 : 32, 32, id);
        auto &second = m[layered];
        second.rect(16, 32, culling ? 24 : 32, 32, id + 1001);
        if (culling)
            for (unsigned y = 32; y < 64; y++)
                for (unsigned x = 16; x < 48; x++)
                    if (x - 16 + y - 32 >= 31) second.px[y * 64 + x] = 0;
        std::vector<uint32_t> got(4096);
        for (unsigned a = 0; a < 2; a++) {
            // Whether the diagonal of the culled triangle is drawn depends on the fill rule.
            if (culling && a == unsigned(layered)) {
                [t getBytes:got.data() bytesPerRow:256 bytesPerImage:16384 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 slice:a];
                for (unsigned k = 0; k < 24; k++) m[a].px[(63 - k) * 64 + 16 + k] = got[(63 - k) * 64 + 16 + k];
            }
            unsigned before = errors;
            compare(t, m[a], a);
            if (errors != before) printf("  with layers %d culling %d color %d\n", layered, culling, kind);
        }
    }
}
// The largest payload, group count, vertex and primitive counts of the Metal feature table.
static void meshLimits() {
    auto l = lib(@R"(
struct Big { uint w[4096]; };
[[object, max_total_threads_per_threadgroup(32), max_total_threadgroups_per_mesh_grid(1024)]] void fill(object_data Big &p [[payload]],
    mesh_grid_properties m, uint t [[thread_index_in_threadgroup]]) {
    for (uint i = t; i < 4096; i += 32) p.w[i] = i * 3 + 1;
    if (!t) m.set_threadgroups_per_grid(uint3(32, 32, 1));
}
[[mesh, max_total_threads_per_threadgroup(8)]] void dot2(Mesh o, const object_data Big &p [[payload]], uint i [[thread_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
    rect(o, i, float4(float2(g.xy) * 2, 2, 2), 64, p.w[(g.x + g.y * 32) * 4 + 3]);
}
[[mesh, max_total_threads_per_threadgroup(128)]] void sheet(metal::mesh<V, P, 256, 512, topology::triangle> o, uint i [[thread_index_in_threadgroup]]) {
    for (uint v = i; v < 256; v += 128) o.set_vertex(v, V{clip(float2(v % 16, v / 16) * 4, 64)});
    // 15x15 cells, then triangles without area up to the limit.
    for (uint t = i; t < 512; t += 128) {
        uint cell = min(t / 2, 224u), s = t & 1, v = cell / 15 * 16 + cell % 15;
        bool real = t < 450;
        o.set_primitive(t, P{t / 2 + 1});
        o.set_index(t * 3, real ? v + s : 0);
        o.set_index(t * 3 + 1, real ? v + (s ? 16 : 1) : 0);
        o.set_index(t * 3 + 2, real ? v + 16 + s : 0);
    }
    if (!i) o.set_primitive_count(512);
}
)");
    Image m(64, 64), n(64, 64);
    for (unsigned g = 0; g < 1024; g++) m.rect(g % 32 * 2, g / 32 * 2, 2, 2, (g * 4 + 3) * 3 + 1);
    meshRun(meshPipeline(l, @"fill", @"dot2"), 0, m, [](auto e) { drawMesh(e, S(1), S(32)); });
    for (unsigned k = 0; k < 225; k++) n.rect(k % 15 * 4, k / 15 * 4, 4, 4, k + 1);
    meshRun(meshPipeline(l, nil, @"sheet"), 0, n, [](auto e) { drawMesh(e, S(1), S(1), S(128)); });
}
static void meshBarycentric() {
    auto l = lib(@R"(
[[mesh, max_total_threads_per_threadgroup(4)]] void tri(metal::mesh<V, P, 3, 1, topology::triangle> o, uint i [[thread_index_in_threadgroup]]) {
    if (i < 3) {
        float2 at = i == 0 ? float2(0, 0) : i == 1 ? float2(64, 0) : float2(0, 64);
        o.set_vertex(i, V{clip(at, 64)});
        o.set_index(i, i);
    }
    if (!i) { o.set_primitive(0, P{3}); o.set_primitive_count(1); }
}
fragment float4 weights(float3 b [[barycentric_coord]], F f [[stage_in]]) { return float4(b, f.id); }
)");
    auto p = meshPipeline(l, nil, @"tri", @"weights", MTLPixelFormatRGBA32Float);
    if (!p) return;
    auto t = texture(MTLPixelFormatRGBA32Float, 64, 64);
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
    [e setRenderPipelineState:p];
    drawMesh(e, S(1), S(1), S(4));
    [e endEncoding];
    if (!finish(c)) return;
    std::vector<float> g(64 * 64 * 4);
    [t getBytes:g.data() bytesPerRow:1024 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    for (unsigned y = 0; y < 64; y++)
        for (unsigned x = 0; x < 63 - y; x++) {
            float b = (x + .5f) / 64, d = (y + .5f) / 64, want[4] = {1 - b - d, b, d, 3};
            for (unsigned i = 0; i < 4; i++)
                if (fabsf(g[(y * 64 + x) * 4 + i] - want[i]) > 1e-3) fail("(%u,%u)[%u] %f want %f", x, y, i, g[(y * 64 + x) * 4 + i], want[i]);
        }
}
// Resources reached only through pointers and handles that the application stored itself.
static void meshBindless() {
    auto l = lib(@R"(
struct Pay { uint base; };
struct Table { device const uint *cells; texture2d<uint> map; device atomic_uint *count; };
[[object, max_total_threads_per_threadgroup(1), max_total_threadgroups_per_mesh_grid(64)]] void go(object_data Pay &p [[payload]],
    mesh_grid_properties m, constant Table &t [[buffer(0)]]) {
    p.base = t.map.read(uint2(3, 1)).x;
    m.set_threadgroups_per_grid(uint3(t.cells[64], 1, 1));
}
[[mesh, max_total_threads_per_threadgroup(8)]] void cell(Mesh o, const object_data Pay &p [[payload]], uint i [[thread_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]], constant Table &t [[buffer(0)]]) {
    atomic_fetch_add_explicit(t.count, 1, memory_order_relaxed);
    rect(o, i, float4(g.x % 8 * 8, g.x / 8 * 8, 8, 8), 64, p.base + t.cells[g.x]);
}
)");
    auto p = meshPipeline(l, @"go", @"cell");
    if (!p) return;
    auto cells = words(65), count = words(1);
    for (unsigned i = 0; i < 64; i++) u32(cells)[i] = i * 11;
    u32(cells)[64] = 50;
    auto map = texture(MTLPixelFormatR32Uint, 4, 2, MTLTextureUsageShaderRead);
    uint32_t texels[8] = {0, 0, 0, 0, 0, 0, 0, 4096};
    [map replaceRegion:MTLRegionMake2D(0, 0, 4, 2) mipmapLevel:0 withBytes:texels bytesPerRow:16];
    struct { uint64_t cells; MTLResourceID map; uint64_t count; } table = {cells.gpuAddress, map.gpuResourceID, count.gpuAddress};
    Image m(64, 64);
    for (unsigned k = 0; k < 50; k++) m.rect(k % 8 * 8, k / 8 * 8, 8, 8, 4096 + k * 11);
    meshRun(p, 0, m, [&](id<MTLRenderCommandEncoder> e) {
        id<MTLResource> reads[] = {cells, map};
        [e useResources:reads count:2 usage:MTLResourceUsageRead stages:MTLRenderStageObject | MTLRenderStageMesh];
        [e useResource:count usage:MTLResourceUsageRead | MTLResourceUsageWrite stages:MTLRenderStageMesh];
        [e setObjectBytes:&table length:sizeof table atIndex:0];
        [e setMeshBytes:&table length:sizeof table atIndex:0];
        drawMesh(e, S(1), S(1));
    });
    if (u32(count)[0] != 400) fail("mesh threads counted %u want 400", u32(count)[0]);
}
static void meshSubgroups() {
    auto l = lib(@R"(
[[mesh, max_total_threads_per_threadgroup(8)]] void cell(Mesh o, uint i [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]) {
    uint n = simd_sum(1u), first = simd_min(i);
    threadgroup_barrier(mem_flags::mem_none);
    rect(o, i, float4(g.x % 8 * 8, g.x / 8 * 8, 8, 8), 64, g.x * 10 + (n >= 1 && first <= i ? 1 : 0));
}
)");
    Image m(64, 64);
    for (unsigned k = 0; k < 64; k++) m.rect(k % 8 * 8, k / 8 * 8, 8, 8, k * 10 + 1);
    meshRun(meshPipeline(l, nil, @"cell"), 0, m, [](auto e) { drawMesh(e, S(64)); });
}
// No fragment stage output: the mesh stage only counts.
static void meshNoRaster() {
    auto l = lib(@R"(
[[mesh, max_total_threads_per_threadgroup(8)]] void count(Mesh o, uint i [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
    device atomic_uint *n [[buffer(1)]], texture2d<uint, access::write> t [[texture(0)]]) {
    atomic_fetch_add_explicit(&n[g.x], i + 1, memory_order_relaxed);
    if (!i) { t.write(uint4(g.x + 9), uint2(g.x, 0)); o.set_primitive_count(0); }
}
)");
    auto p = meshPipeline(l, nil, @"count", nil, MTLPixelFormatR32Uint, [](MTLMeshRenderPipelineDescriptor *d) { d.rasterizationEnabled = NO; });
    auto n = words(16);
    auto t = texture(MTLPixelFormatR32Uint, 16, 1, MTLTextureUsageShaderWrite);
    meshRun(p, 0, Image(64, 64), [&](auto e) {
        [e setMeshBuffer:n offset:0 atIndex:1];
        [e setMeshTexture:t atIndex:0];
        drawMesh(e, S(16));
    });
    Image row(16, 1);
    for (unsigned i = 0; i < 16; i++) {
        if (u32(n)[i] != 36) fail("group %u counted %u", i, u32(n)[i]);
        row.px[i] = i + 9;
    }
    compare(t, row, 0, 0, "written texture");
}
static Area box(float x, float y, float w, float h, uint32_t id, float z = 0, float sw = 64, float sh = 64) { return {{x, y, w, h}, {sw, sh}, z, id}; }
static void putMesh(id<MTLRenderCommandEncoder> e, id<MTLRenderPipelineState> p, const Area &r) {
    [e setRenderPipelineState:p];
    [e setMeshBytes:&r length:sizeof r atIndex:0];
    drawMesh(e, S(1));
}
static void putPlain(id<MTLRenderCommandEncoder> e, id<MTLRenderPipelineState> p, const Area &r) {
    [e setRenderPipelineState:p];
    [e setVertexBytes:&r length:sizeof r atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
}
static Area scattered(unsigned i) { return box((i * 7) % 48, (i * 13) % 50, 5 + i % 12, 4 + i % 9, 1 + i); }
// Overlapping rectangles, so a reused output buffer or a changed order shows up in the image.
static void meshMixed() {
    auto l = lib(@"");
    auto a = meshPipeline(l, nil, @"one"), b = pipeline(l, @"plain", @"vshow");
    if (!a || !b) return;
    std::vector<id<MTLTexture>> targets;
    std::vector<Image> want;
    auto c = [Q commandBuffer];
    for (unsigned pass_ = 0; pass_ < 4; pass_++) {
        targets.push_back(texture(MTLPixelFormatR32Uint, 64, 64));
        want.emplace_back(64, 64);
        auto e = [c renderCommandEncoderWithDescriptor:pass(targets.back())];
        for (unsigned i = 0; i < 150; i++) {
            Area r = scattered(i + 1000 * pass_);
            (i * 5 + pass_) % 3 ? putMesh(e, a, r) : putPlain(e, b, r);
            want.back().draw(r);
        }
        [e endEncoding];
    }
    if (finish(c))
        for (unsigned i = 0; i < 4; i++) compare(targets[i], want[i], 0, 0, "encoder");
}
static void meshThreadsRecord() {
    auto l = lib(@"");
    auto a = meshPipeline(l, nil, @"one"), b = pipeline(l, @"plain", @"vshow");
    if (!a || !b) return;
    constexpr unsigned n = 6, frames = 10;
    std::vector<id<MTLTexture>> targets(n * frames);
    std::vector<Image> want(n * frames, Image(64, 64));
    std::vector<id<MTLCommandBuffer>> done(n * frames);
    std::vector<std::thread> pool;
    for (unsigned k = 0; k < n; k++)
        pool.emplace_back([&, k] {
            @autoreleasepool {
                auto queue = k % 2 ? Q : [D newCommandQueue];
                for (unsigned f = 0; f < frames; f++) {
                    unsigned slot = k * frames + f;
                    targets[slot] = texture(MTLPixelFormatR32Uint, 64, 64);
                    auto c = [queue commandBuffer];
                    auto e = [c renderCommandEncoderWithDescriptor:pass(targets[slot])];
                    for (unsigned i = 0; i < 40; i++) {
                        Area r = scattered(i + 100 * slot);
                        i % 4 ? putMesh(e, a, r) : putPlain(e, b, r);
                        want[slot].draw(r);
                    }
                    [e endEncoding];
                    [c commit];
                    done[slot] = c;
                }
            }
        });
    for (auto &t : pool) t.join();
    for (unsigned i = 0; i < n * frames; i++) {
        [done[i] waitUntilCompleted];
        if (done[i].error) fail("command buffer %u: %s", i, done[i].error.localizedDescription.UTF8String);
        compare(targets[i], want[i], 0, 0, "thread");
    }
}
static void meshParallel() {
    auto l = lib([gridSource stringByAppendingString:@R"(
[[mesh, max_total_threads_per_threadgroup(8)]] void bound(Mesh o, uint i [[thread_index_in_threadgroup]], constant Rect &u [[buffer(2)]],
    device const uint *id [[buffer(1)]], texture2d<uint> t [[texture(1)]]) {
    rect(o, i, u.r, u.size, id[0] + t.read(uint2(0)).x);
}
)"]);
    auto a = meshPipeline(l, nil, @"one"), b = pipeline(l, @"plain", @"vshow"), o = meshPipeline(l, @"rows", @"row"), k = meshPipeline(l, nil, @"bound");
    if (!a || !b || !o || !k) return;
    auto t = texture(MTLPixelFormatR32Uint, 64, 64), map = texture(MTLPixelFormatR32Uint, 1, 1, MTLTextureUsageShaderRead);
    uint32_t extra = 100000;
    [map replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&extra bytesPerRow:4];
    auto ids = words(8);
    for (unsigned i = 0; i < 8; i++) u32(ids)[i] = 500 + i;
    auto args = words(3, 1);
    u32(args)[0] = 3;
    auto c = [Q commandBuffer];
    auto pe = [c parallelRenderCommandEncoderWithDescriptor:pass(t)];
    id<MTLRenderCommandEncoder> sub[4];
    Image parts[4] = {{64, 64}, {64, 64}, {64, 64}, {64, 64}};
    for (auto &e : sub) e = [pe renderCommandEncoder];
    std::vector<std::thread> pool;
    for (unsigned s = 0; s < 4; s++)
        pool.emplace_back([&, s] {
            @autoreleasepool {
                auto e = sub[s];
                for (unsigned i = 0; i < 30; i++) {
                    Area r = scattered(i + 77 * s);
                    if (i % 3 == 0) putPlain(e, b, r);
                    else if (i % 3 == 1) putMesh(e, a, r);
                    else {
                        // Every call copies its arguments.
                        id<MTLBuffer> buffers[1] = {ids};
                        NSUInteger offsets[1] = {4 * (i % 8)};
                        id<MTLTexture> textures[1] = {map};
                        [e setRenderPipelineState:k];
                        [e setMeshBuffers:buffers offsets:offsets withRange:NSMakeRange(1, 1)];
                        [e setMeshTextures:textures withRange:NSMakeRange(1, 1)];
                        [e setMeshBytes:&r length:sizeof r atIndex:2];
                        drawMesh(e, S(1));
                        r.id = 500 + i % 8 + 100000;
                    }
                    parts[s].draw(r);
                }
                if (s == 1 || s == 2) {
                    uint32_t base = 9000 * s;
                    [e setRenderPipelineState:o];
                    [e setObjectBytes:&base length:4 atIndex:0];
                    [e setObjectThreadgroupMemoryLength:16 atIndex:0];
                    if (s == 1) [e drawMeshThreads:S(8) threadsPerObjectThreadgroup:S(4) threadsPerMeshThreadgroup:S(8)];
                    else [e drawMeshThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerObjectThreadgroup:S(4) threadsPerMeshThreadgroup:S(8)];
                    rowImage(parts[s], s + 1, base);
                }
                [e endEncoding];
            }
        });
    for (auto &p : pool) p.join();
    [pe endEncoding];
    if (!finish(c)) return;
    Image m(64, 64);
    for (auto &p : parts)
        for (unsigned i = 0; i < 4096; i++)
            if (p.px[i]) m.px[i] = p.px[i];
    compare(t, m);
}
// The other stages of a parallel encoder. Metal 3 did not add them, but their calls take the same route.
static void parallelTessellation() {
    auto l = lib(@R"(
struct CP { float2 at [[attribute(0)]]; };
[[patch(quad, 4)]] vertex VO patch(patch_control_point<CP> cp [[stage_in]], float2 uv [[position_in_patch]], constant uint &id [[buffer(3)]]) {
    return {float4(mix(mix(cp[0].at, cp[1].at, uv.x), mix(cp[2].at, cp[3].at, uv.x), uv.y), .5, 1), id};
}
)");
    auto p = pipeline(l, @"patch", @"vshow", MTLPixelFormatR32Uint, [](MTLRenderPipelineDescriptor *d) {
        auto v = [MTLVertexDescriptor vertexDescriptor];
        v.attributes[0].format = MTLVertexFormatFloat2;
        v.layouts[0].stride = 8;
        v.layouts[0].stepFunction = MTLVertexStepFunctionPerPatchControlPoint;
        d.vertexDescriptor = v;
        d.maxTessellationFactor = 4;
    });
    if (!p) return;
    float corners[] = {-.5, .5, .5, .5, -.5, -.5, .5, -.5};
    uint16_t factors[6];
    for (auto &f : factors) f = 0x4000; // 2.0h
    auto fb = [D newBufferWithBytes:factors length:12 options:0];
    auto t = texture(MTLPixelFormatR32Uint, 64, 64);
    auto c = [Q commandBuffer];
    auto pe = [c parallelRenderCommandEncoderWithDescriptor:pass(t)];
    auto e = [pe renderCommandEncoder];
    uint32_t id = 31;
    [e setRenderPipelineState:p];
    [e setVertexBytes:corners length:sizeof corners atIndex:0];
    [e setVertexBytes:&id length:4 atIndex:3];
    [e setTessellationFactorBuffer:fb offset:0 instanceStride:0];
    [e drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    [e endEncoding];
    [pe endEncoding];
    Image m(64, 64);
    m.rect(16, 16, 32, 32, 31);
    if (finish(c)) compare(t, m);
}
static void meshManyGroups() {
    // A renderer usually starts one object per instance or per batch of meshlets, with room for
    // more meshlets than most objects need.
    auto l = lib(@R"(
struct Pay { uint at; };
struct Full { float4 pos [[position]]; float3 n; float2 uv; };
[[object, max_total_threads_per_threadgroup(1), max_total_threadgroups_per_mesh_grid(64)]] void go(object_data Pay &p [[payload]],
    mesh_grid_properties m, uint3 g [[threadgroup_position_in_grid]]) {
    p.at = g.x + g.y * 32;
    m.set_threadgroups_per_grid(uint3(p.at % 7 == 3 ? 0 : 1, 1, 1));
}
[[mesh, max_total_threads_per_threadgroup(8)]] void cell(metal::mesh<Full, P, 64, 126, topology::triangle> o, const object_data Pay &p [[payload]],
    uint i [[thread_index_in_threadgroup]]) {
    if (i < 4) o.set_vertex(i, Full{clip(float2(p.at % 32, p.at / 32) * 2 + float2(i & 1, i >> 1) * 2, 64), 0, 0});
    if (i < 2) o.set_primitive(i, P{p.at + 1});
    if (!i) {
        o.set_indices(0, uchar4(0, 1, 2, 2));
        o.set_indices(4, uchar2(1, 3));
        o.set_primitive_count(2);
    }
}
)");
    Image m(64, 64);
    for (unsigned k = 0; k < 1024; k++)
        if (k % 7 != 3) m.rect(k % 32 * 2, k / 32 * 2, 2, 2, k + 1);
    meshRun(meshPipeline(l, @"go", @"cell"), 0, m, [](auto e) { drawMesh(e, S(32, 32), S(1)); });
}
// driver: indirect grids, and direct ones that could emit a lot, use reserved memory. Too much
// output has to be reported, and must not affect the draws and command buffers around it.
static void meshOutputLimit() {
    auto l = lib(@R"(
struct Pay { uint at; };
[[object, max_total_threads_per_threadgroup(1), max_total_threadgroups_per_mesh_grid(256)]] void go(object_data Pay &p [[payload]],
    mesh_grid_properties m, uint3 g [[threadgroup_position_in_grid]], constant uint &n [[buffer(0)]]) {
    p.at = g.x;
    m.set_threadgroups_per_grid(uint3(n, 1, 1));
}
[[mesh, max_total_threads_per_threadgroup(8)]] void wide(metal::mesh<V, P, 256, 512, topology::triangle> o, const object_data Pay &p [[payload]],
    uint i [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]) {
    rect(o, i, float4(p.at % 64, g.x % 64, 1, 1), 64, p.at + 1);
}
)");
    auto p = meshPipeline(l, @"go", @"wide");
    if (!p) return;
    auto args = words(3, 1);
    u32(args)[0] = 64;
    for (uint32_t run = 0; run < 6; run++) {
        const uint32_t fan = run % 3 == 1 ? 256 : 8;
        auto t = texture(MTLPixelFormatR32Uint, 64, 64);
        auto c = [Q commandBuffer];
        auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
        [e setRenderPipelineState:p];
        [e setObjectBytes:&fan length:4 atIndex:0];
        if (run < 3) [e drawMeshThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerObjectThreadgroup:S(1) threadsPerMeshThreadgroup:S(8)];
        else drawMesh(e, S(64), S(1));
        [e endEncoding];
        [c commit];
        [c waitUntilCompleted];
        bool over = fan == 256;
        if ((c.error != nil) != over) fail("%s draw, fanout %u: %s", run < 3 ? "indirect" : "direct", fan, c.error ? c.error.localizedDescription.UTF8String : "no error");
        Image m(64, 64);
        if (!over)
            for (unsigned x = 0; x < 64; x++) m.rect(x, 0, 1, fan, x + 1);
        compare(t, m);
    }
}

// ---- Mesh stages that read what earlier draws of the same pass wrote --------------------------
static NSString *splitSource = @R"(
struct Pay { uint base; };
struct Link { device uint *p; };
// Draws u and stores an id for the mesh stage.
vertex VO produce(uint i [[vertex_id]], constant Rect &u [[buffer(0)]], device uint *out [[buffer(1)]], constant uint2 &w [[buffer(2)]]) {
    if (i < 4) out[w.x + i] = w.y + i;
    return {clip(u.r.xy + float2(i & 1, i >> 1) * u.r.zw, u.size, u.z), u.id};
}
vertex VO produce_args(uint i [[vertex_id]], constant Rect &u [[buffer(0)]], device uint *out [[buffer(1)]], constant uint4 &w [[buffer(2)]]) {
    if (i < 3) out[1 + i] = w[i];
    return {clip(u.r.xy + float2(i & 1, i >> 1) * u.r.zw, u.size, u.z), u.id};
}
vertex VO produce_link(uint i [[vertex_id]], constant Rect &u [[buffer(0)]], constant Link &l [[buffer(1)]], constant uint2 &w [[buffer(2)]]) {
    if (i < 4) l.p[w.x + i] = w.y + i;
    return {clip(u.r.xy + float2(i & 1, i >> 1) * u.r.zw, u.size, u.z), u.id};
}
vertex VO produce_texture(uint i [[vertex_id]], constant Rect &u [[buffer(0)]], texture2d<uint, access::write> t [[texture(0)]], constant uint2 &w [[buffer(2)]]) {
    if (i < 4) t.write(uint4(w.y + i), uint2(w.x + i, 0));
    return {clip(u.r.xy + float2(i & 1, i >> 1) * u.r.zw, u.size, u.z), u.id};
}
fragment uint store(VO f [[stage_in]], device uint *out [[buffer(1)]], constant uint2 &w [[buffer(2)]]) {
    for (uint i = 0; i < 4; i++) out[w.x + i] = w.y + i;
    return f.id;
}
vertex VO consume(uint i [[vertex_id]], constant Rect &u [[buffer(0)]], device const uint *in [[buffer(1)]]) {
    return {clip(u.r.xy + float2(i & 1, i >> 1) * u.r.zw, u.size, u.z), u.id + in[0]};
}
[[mesh, max_total_threads_per_threadgroup(8)]] void after(Mesh o, uint i [[thread_index_in_threadgroup]], constant Rect &u [[buffer(0)]],
    device const uint *in [[buffer(1)]], constant uint &at [[buffer(2)]]) {
    rect(o, i, u.r, u.size, u.id + in[at] + in[at + 3], u.z);
}
[[mesh, max_total_threads_per_threadgroup(8)]] void after_link(Mesh o, uint i [[thread_index_in_threadgroup]], constant Rect &u [[buffer(0)]],
    constant Link &l [[buffer(1)]], constant uint &at [[buffer(2)]]) {
    rect(o, i, u.r, u.size, u.id + l.p[at] + l.p[at + 3], u.z);
}
[[mesh, max_total_threads_per_threadgroup(8)]] void after_texture(Mesh o, uint i [[thread_index_in_threadgroup]], constant Rect &u [[buffer(0)]],
    texture2d<uint> t [[texture(0)]], constant uint &at [[buffer(2)]]) {
    rect(o, i, u.r, u.size, u.id + t.read(uint2(at, 0)).x + t.read(uint2(at + 3, 0)).x, u.z);
}
[[mesh, max_total_threads_per_threadgroup(8)]] void rewrite(Mesh o, uint i [[thread_index_in_threadgroup]], constant Rect &u [[buffer(0)]],
    device uint *out [[buffer(1)]], constant uint2 &w [[buffer(2)]]) {
    if (i < 4) out[w.x + i] = w.y + i;
    rect(o, i, u.r, u.size, u.id, u.z);
}
[[object, max_total_threads_per_threadgroup(1), max_total_threadgroups_per_mesh_grid(4)]] void oafter(object_data Pay &p [[payload]],
    mesh_grid_properties m, device const uint *in [[buffer(1)]], constant uint &at [[buffer(2)]]) {
    p.base = in[at] + in[at + 3];
    m.set_threadgroups_per_grid(uint3(1));
}
[[mesh, max_total_threads_per_threadgroup(8)]] void opaint(Mesh o, const object_data Pay &p [[payload]], uint i [[thread_index_in_threadgroup]],
    constant Rect &u [[buffer(0)]]) {
    rect(o, i, u.r, u.size, u.id + p.base, u.z);
}
[[mesh, max_total_threads_per_threadgroup(8)]] void columns(Mesh o, uint i [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
    constant Rect &u [[buffer(0)]]) {
    rect(o, i, u.r + float4(g.x * 8, 0, 0, 0), u.size, u.id + g.x, u.z);
}
)";
enum Route { Mesh, Object, Args, Link, Texture, Fragment };
struct Splitter {
    id<MTLLibrary> l;
    id<MTLRenderPipelineState> produce, show, plain;
    id<MTLBuffer> data, index;
    id<MTLTexture> tex;
    Route route;
    MTLRenderStages from = MTLRenderStageVertex;
    Splitter(Route route, MTLPixelFormat format = MTLPixelFormatR32Uint, Setup mesh = nullptr,
             std::function<void(MTLRenderPipelineDescriptor *)> vertex = nullptr) : route(route) {
        l = lib(splitSource);
        bool tone = format == MTLPixelFormatRGBA8Unorm;
        static NSString *const makers[] = {@"produce", @"produce", @"produce_args", @"produce_link", @"produce_texture", @"plain"};
        static NSString *const readers[] = {@"after", @"opaint", @"columns", @"after_link", @"after_texture", @"after"};
        produce = pipeline(l, makers[route], route == Fragment ? @"store" : tone ? @"vtone" : @"vshow", format, vertex);
        plain = pipeline(l, @"plain", tone ? @"vtone" : @"vshow", format, vertex);
        show = meshPipeline(l, route == Object ? @"oafter" : nil, readers[route], tone ? @"tone" : @"show", format, mesh);
        data = words(4096, 5);
        const uint16_t corners[] = {0, 1, 2, 2, 1, 3};
        index = [D newBufferWithBytes:corners length:sizeof corners options:0];
        tex = texture(MTLPixelFormatR32Uint, 1024, 1, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        if (route == Fragment) from = MTLRenderStageFragment;
    }
    explicit operator bool() const { return produce && plain && show; }
    // The producer draws r itself. The value it stores is unknown before this pass runs.
    void make(id<MTLRenderCommandEncoder> e, const Area &r, uint32_t at, uint32_t value) {
        uint32_t w[4] = {at, value};
        if (route == Args) w[0] = value, w[1] = w[2] = 1;
        uint64_t link = data.gpuAddress;
        if (route == Link) [e useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite stages:MTLRenderStageVertex | MTLRenderStageMesh];
        [e setRenderPipelineState:produce];
        if (route == Link) [e setVertexBytes:&link length:8 atIndex:1];
        else if (route == Texture) [e setVertexTexture:tex atIndex:0];
        else [e setVertexBuffer:data offset:0 atIndex:1];
        [e setVertexBytes:w length:16 atIndex:2];
        if (route == Fragment) {
            [e setFragmentBuffer:data offset:0 atIndex:1];
            [e setFragmentBytes:w length:8 atIndex:2];
        }
        [e setVertexBytes:&r length:sizeof r atIndex:0];
        // Two indexed draws without a state change. The second one stores the last word.
        for (NSUInteger half = 0; half < 2; half++)
            [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16 indexBuffer:index indexBufferOffset:6 * half];
    }
    // Draws r with the stored value added to its id. Args draws `value` columns instead.
    void use(id<MTLRenderCommandEncoder> e, const Area &r, uint32_t at) {
        // On M1 a barrier has no effect before the first mesh pipeline of the pass is set.
        [e setRenderPipelineState:show];
        [e memoryBarrierWithScope:route == Texture ? MTLBarrierScopeTextures : MTLBarrierScopeBuffers
                      afterStages:from beforeStages:MTLRenderStageMesh | MTLRenderStageObject];
        [e setMeshBytes:&r length:sizeof r atIndex:0];
        uint64_t link = data.gpuAddress;
        if (route == Link) [e setMeshBytes:&link length:8 atIndex:1];
        else if (route == Texture) [e setMeshTexture:tex atIndex:0];
        else [e setMeshBuffer:data offset:0 atIndex:1];
        [e setMeshBytes:&at length:4 atIndex:2];
        [e setObjectBuffer:data offset:0 atIndex:1];
        [e setObjectBytes:&at length:4 atIndex:2];
        if (route == Args) [e drawMeshThreadgroupsWithIndirectBuffer:data indirectBufferOffset:4 threadsPerObjectThreadgroup:S(1) threadsPerMeshThreadgroup:S(8)];
        else drawMesh(e, S(1));
    }
    Area result(Area r, uint32_t value) const {
        r.id += 2 * value + 3;
        return r;
    }
};
static void splitBasic(Route route) {
    Splitter s(route);
    if (!s) return;
    for (unsigned size : {64u, 1500u}) {
        auto t = texture(MTLPixelFormatR32Uint, size, size);
        auto at = [&](float x, float y, float w, float h, uint32_t id) { float k = size / 64; return box(x * k, y * k, w * k, h * k, id, 0, size, size); };
        Image m(size, size, 3);
        auto c = [Q commandBuffer];
        auto e = [c renderCommandEncoderWithDescriptor:pass(t, 3)];
        Area before = at(0, 0, 40, 40, 11), own = at(20, 20, 30, 30, 12), read = at(10, 30, 16, 16, 100), last = at(20, 40, 30, 10, 13);
        putPlain(e, s.plain, before);
        s.make(e, own, 64, 4);
        s.use(e, read, 64);
        putPlain(e, s.plain, last);
        [e endEncoding];
        m.draw(before);
        m.draw(own);
        if (route == Args) for (unsigned i = 0; i < 4; i++) m.rect(read.r[0] + 8 * i, read.r[1], read.r[2], read.r[3], 100 + i);
        else m.draw(s.result(read, 4));
        m.draw(last);
        if (finish(c)) compare(t, m, 0, 0, size > 64 ? "large" : "small");
    }
}
// Each step reads what the previous one wrote, so no two steps may be merged.
static void splitChain() {
    Splitter s(Mesh);
    if (!s) return;
    auto t = texture(MTLPixelFormatR32Uint, 64, 64);
    Image m(64, 64);
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
    for (unsigned i = 0; i < 24; i++) {
        Area own = scattered(i), read = scattered(i + 100);
        s.make(e, own, 16, 1000 * i);
        s.use(e, read, 16);
        m.draw(own);
        m.draw(s.result(read, 1000 * i));
    }
    [e endEncoding];
    if (finish(c)) compare(t, m);
}
// A mesh stage that overwrites what an earlier draw still had to read.
static void splitOverwrite() {
    Splitter s(Mesh);
    auto w = meshPipeline(s.l, nil, @"rewrite"), r = pipeline(s.l, @"consume", @"vshow");
    if (!s || !w || !r) return;
    auto t = texture(MTLPixelFormatR32Uint, 64, 64);
    Image m(64, 64);
    u32(s.data)[0] = 40;
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
    [e setVertexBuffer:s.data offset:0 atIndex:1];
    [e setMeshBuffer:s.data offset:0 atIndex:1];
    uint32_t value = 40;
    for (unsigned i = 0; i < 5; i++) {
        Area a = scattered(2 * i), b = scattered(2 * i + 1);
        putPlain(e, r, a);
        a.id += value;
        m.draw(a);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageVertex beforeStages:MTLRenderStageMesh];
        uint32_t next[2] = {0, value = 1000 * (i + 1)};
        [e setMeshBytes:next length:8 atIndex:2];
        putMesh(e, w, b);
        m.draw(b);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageMesh beforeStages:MTLRenderStageVertex];
    }
    [e endEncoding];
    if (finish(c)) compare(t, m);
}
// Samples of a pixel as the hardware places them, in sixteenths.
static const float spots[4][2] = {{6, 2}, {14, 6}, {2, 10}, {10, 14}};
struct Pixels {
    unsigned n, size;
    std::vector<uint32_t> id;
    std::vector<float> depth;
    std::vector<uint8_t> stencil;
    Pixels(unsigned samples, float z, uint8_t s, unsigned size = 64)
        : n(samples), size(size), id(size * size * n), depth(id.size(), z), stencil(id.size(), s) {}
    template <typename Test> unsigned draw(const Area &r, Test test) {
        unsigned passed = 0;
        for (unsigned k = 0; k < id.size(); k++) {
            unsigned px = k / n;
            float x = px % size + (n > 1 ? spots[k % n][0] / 16 : .5f), y = px / size + (n > 1 ? spots[k % n][1] / 16 : .5f);
            if (x < r.r[0] || x >= r.r[0] + r.r[2] || y < r.r[1] || y >= r.r[1] + r.r[3] || !test(k)) continue;
            id[k] = r.id;
            passed++;
        }
        return passed;
    }
    Image image() const {
        Image m(size, size);
        for (unsigned p = 0; p < size * size; p++) {
            unsigned sum[3] = {};
            for (unsigned s = 0; s < n; s++)
                for (unsigned c = 0; c < 3; c++) sum[c] += id[p * n + s] >> (8 * c) & 255;
            unsigned alpha = 0;
            for (unsigned s = 0; s < n; s++) alpha += id[p * n + s] ? 255 : 0;
            m.px[p] = (sum[0] + n / 2) / n | (sum[1] + n / 2) / n << 8 | (sum[2] + n / 2) / n << 16 | (alpha + n / 2) / n << 24;
        }
        return m;
    }
};
// Colour, depth and stencil have to survive the split, for every attachment set that Metal allows.
static void splitAttachments(unsigned samples, MTLPixelFormat depth, MTLPixelFormat stencil, bool keep, unsigned size = 64) {
    auto setMesh = [&](MTLMeshRenderPipelineDescriptor *d) {
        d.rasterSampleCount = samples;
        d.depthAttachmentPixelFormat = depth;
        d.stencilAttachmentPixelFormat = stencil;
    };
    auto setVertex = [&](MTLRenderPipelineDescriptor *d) {
        d.rasterSampleCount = samples;
        d.depthAttachmentPixelFormat = depth;
        d.stencilAttachmentPixelFormat = stencil;
    };
    unsigned before = errors;
    Splitter s(Mesh, MTLPixelFormatRGBA8Unorm, setMesh, setVertex);
    if (!s) return;
    const bool hasDepth = depth != MTLPixelFormatInvalid, hasStencil = stencil != MTLPixelFormatInvalid;
    auto out = texture(MTLPixelFormatRGBA8Unorm, size, size);
    auto color = samples > 1 ? texture(MTLPixelFormatRGBA8Unorm, size, size, MTLTextureUsageRenderTarget, samples, 1, MTLStorageModePrivate) : out;
    id<MTLTexture> d = hasDepth ? texture(depth, size, size, MTLTextureUsageRenderTarget, samples, 1, MTLStorageModePrivate) : nil;
    id<MTLTexture> st = hasStencil ? stencil == depth ? d : texture(stencil, size, size, MTLTextureUsageRenderTarget, samples, 1, MTLStorageModePrivate) : nil;
    auto rp = pass(color);
    if (samples > 1) {
        rp.colorAttachments[0].resolveTexture = out;
        rp.colorAttachments[0].storeAction = keep ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionMultisampleResolve;
    }
    if (hasDepth) {
        rp.depthAttachment.texture = d;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = keep ? MTLStoreActionUnknown : MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = .75;
    }
    if (hasStencil) {
        rp.stencilAttachment.texture = st;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = keep ? MTLStoreActionUnknown : MTLStoreActionDontCare;
        rp.stencilAttachment.clearStencil = 1;
    }
    auto state = [&](MTLCompareFunction depthTest, bool write, MTLCompareFunction stencilTest, MTLStencilOperation op) {
        auto ds = [MTLDepthStencilDescriptor new];
        if (hasDepth) {
            ds.depthCompareFunction = depthTest;
            ds.depthWriteEnabled = write;
        }
        if (hasStencil) {
            auto f = [MTLStencilDescriptor new];
            f.stencilCompareFunction = stencilTest;
            f.depthStencilPassOperation = op;
            ds.frontFaceStencil = ds.backFaceStencil = f;
        }
        return [D newDepthStencilStateWithDescriptor:ds];
    };
    auto mark = state(MTLCompareFunctionLess, true, MTLCompareFunctionAlways, MTLStencilOperationReplace);
    auto fill = state(MTLCompareFunctionLess, true, MTLCompareFunctionNotEqual, MTLStencilOperationIncrementClamp);
    auto last = state(MTLCompareFunctionGreater, false, MTLCompareFunctionEqual, MTLStencilOperationKeep);
    // Quarter pixel edges give different samples of a pixel different owners.
    auto at = [&](float x, float y, float w, float h, uint32_t id, float z) {
        float k = size / 64;
        return box(x * k + .25, y * k + .25, w * k, h * k, id, z, size, size);
    };
    Area a = at(4, 4, 30, 30, 0x2040f0, .5), b = at(20, 10, 30, 40, 0x100000, .6), e2 = at(10, 2, 50, 60, 0xff10, .65);
    Pixels px(samples, .75, 1, size);
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:rp];
    if (hasDepth || hasStencil) {
        [e setDepthStencilState:mark];
        [e setStencilReferenceValue:7];
    }
    s.make(e, a, 0, 100);
    px.draw(a, [&](unsigned k) {
        if (hasDepth && !(a.z < px.depth[k])) return false;
        px.depth[k] = a.z;
        px.stencil[k] = 7;
        return true;
    });
    if (hasDepth || hasStencil) [e setDepthStencilState:fill];
    s.use(e, b, 0);
    Area bw = s.result(b, 100);
    px.draw(bw, [&](unsigned k) {
        if (hasStencil && px.stencil[k] == 7) return false;
        if (hasDepth && !(b.z < px.depth[k])) return false;
        px.depth[k] = b.z;
        if (px.stencil[k] < 255) px.stencil[k]++;
        return true;
    });
    if (hasDepth || hasStencil) {
        [e setDepthStencilState:last];
        [e setStencilReferenceValue:2];
    }
    putPlain(e, s.plain, e2);
    px.draw(e2, [&](unsigned k) { return (!hasStencil || px.stencil[k] == 2) && (!hasDepth || e2.z > px.depth[k]); });
    if (keep) {
        if (hasDepth) [e setDepthStoreAction:MTLStoreActionStore];
        if (hasStencil) [e setStencilStoreAction:MTLStoreActionStore];
    }
    [e endEncoding];
    if (finish(c)) compare(out, px.image(), 0, samples > 1 ? 2 : 1);
    if (keep && errors == before) {
        // The stored attachments have to match too. Load them and draw where each value fits.
        auto next = [MTLRenderPassDescriptor renderPassDescriptor];
        next.colorAttachments[0].texture = color;
        next.colorAttachments[0].loadAction = MTLLoadActionLoad;
        next.colorAttachments[0].storeAction = samples > 1 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        if (samples > 1) next.colorAttachments[0].resolveTexture = out;
        next.depthAttachment.texture = d;
        next.depthAttachment.loadAction = MTLLoadActionLoad;
        next.stencilAttachment.texture = st;
        next.stencilAttachment.loadAction = MTLLoadActionLoad;
        c = [Q commandBuffer];
        e = [c renderCommandEncoderWithDescriptor:next];
        Area all = box(0, 0, size, size, 0x3377, .55, size, size);
        [e setDepthStencilState:state(MTLCompareFunctionLess, false, MTLCompareFunctionEqual, MTLStencilOperationKeep)];
        [e setStencilReferenceValue:2];
        putPlain(e, s.plain, all);
        [e endEncoding];
        px.draw(all, [&](unsigned k) { return (!hasStencil || px.stencil[k] == 2) && (!hasDepth || all.z < px.depth[k]); });
        if (finish(c)) compare(out, px.image(), 0, samples > 1 ? 2 : 1, "stored");
    }
    if (errors != before) printf("  with size %u samples %u depth %lu stencil %lu keep %d\n", size, samples, (unsigned long)depth, (unsigned long)stencil, keep);
}
static void splitAttachmentSets(unsigned samples) {
    struct { MTLPixelFormat d, s; } sets[] = {{MTLPixelFormatInvalid, MTLPixelFormatInvalid}, {MTLPixelFormatDepth32Float, MTLPixelFormatInvalid},
        {MTLPixelFormatDepth16Unorm, MTLPixelFormatInvalid}, {MTLPixelFormatDepth32Float_Stencil8, MTLPixelFormatDepth32Float_Stencil8},
        {MTLPixelFormatInvalid, MTLPixelFormatStencil8}, {MTLPixelFormatDepth32Float, MTLPixelFormatStencil8}};
    for (auto &f : sets)
        for (bool keep : {false, true}) splitAttachments(samples, f.d, f.s, keep);
    // Too large for one tile of any GPU.
    splitAttachments(samples, MTLPixelFormatDepth32Float_Stencil8, MTLPixelFormatDepth32Float_Stencil8, true, 1280);
}
// A pass that attaches one plane of a combined texture must leave the other one alone.
static void splitOnePlane() {
    const auto format = MTLPixelFormatDepth32Float_Stencil8;
    for (bool depth : {true, false}) {
        auto one = [&](auto d) {
            if (depth) d.depthAttachmentPixelFormat = format;
            else d.stencilAttachmentPixelFormat = format;
        };
        Splitter s(Mesh, MTLPixelFormatR32Uint, [&](MTLMeshRenderPipelineDescriptor *d) { one(d); }, [&](MTLRenderPipelineDescriptor *d) { one(d); });
        auto both = pipeline(s.l, @"plain", @"vshow", MTLPixelFormatR32Uint, [&](MTLRenderPipelineDescriptor *d) {
            d.depthAttachmentPixelFormat = d.stencilAttachmentPixelFormat = format;
        });
        if (!s || !both) return;
        auto t = texture(MTLPixelFormatR32Uint, 64, 64), ds = texture(format, 64, 64, MTLTextureUsageRenderTarget, 1, 1, MTLStorageModePrivate);
        auto c = [Q commandBuffer];
        auto attach = [&](bool d, bool st, MTLLoadAction load, MTLStoreAction store, double z, uint32_t v) {
            auto rp = pass(t);
            if (d) {
                rp.depthAttachment.texture = ds;
                rp.depthAttachment.loadAction = load;
                rp.depthAttachment.storeAction = store;
                rp.depthAttachment.clearDepth = z;
            }
            if (st) {
                rp.stencilAttachment.texture = ds;
                rp.stencilAttachment.loadAction = load;
                rp.stencilAttachment.storeAction = store;
                rp.stencilAttachment.clearStencil = v;
            }
            return [c renderCommandEncoderWithDescriptor:rp];
        };
        [attach(true, true, MTLLoadActionClear, MTLStoreActionStore, .3, 5) endEncoding];
        auto e = attach(depth, !depth, MTLLoadActionClear, MTLStoreActionDontCare, .9, 2);
        s.make(e, box(0, 0, 20, 20, 1), 0, 9);
        s.use(e, box(10, 10, 20, 20, 1), 0);
        [e endEncoding];
        e = attach(true, true, MTLLoadActionLoad, MTLStoreActionDontCare, 0, 0);
        auto d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = depth ? MTLCompareFunctionAlways : MTLCompareFunctionLess;
        if (depth) {
            d.frontFaceStencil = d.backFaceStencil = [MTLStencilDescriptor new];
            d.frontFaceStencil.stencilCompareFunction = d.backFaceStencil.stencilCompareFunction = MTLCompareFunctionEqual;
        }
        [e setDepthStencilState:[D newDepthStencilStateWithDescriptor:d]];
        [e setStencilReferenceValue:5];
        putPlain(e, both, box(0, 0, 64, 64, 70, .25));
        [e setStencilReferenceValue:4];
        putPlain(e, both, box(0, 0, 64, 64, 80, .35));
        [e endEncoding];
        if (finish(c)) compare(t, Image(64, 64, 70), 0, 0, depth ? "stencil" : "depth");
    }
}
static void splitQueries() {
    for (unsigned samples : {1u, 4u})
        for (bool accumulate : {false, true}) {
            Splitter s(Mesh, MTLPixelFormatRGBA8Unorm, [&](MTLMeshRenderPipelineDescriptor *d) { d.rasterSampleCount = samples; },
                       [&](MTLRenderPipelineDescriptor *d) { d.rasterSampleCount = samples; });
            if (!s) return;
            auto results = [D newBufferWithLength:64 options:0];
            auto *r = (uint64_t *)results.contents;
            for (unsigned i = 0; i < 8; i++) r[i] = 1000 + i;
            auto t = texture(MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageRenderTarget, samples, 1, MTLStorageModePrivate);
            auto rp = pass(t);
            rp.visibilityResultBuffer = results;
            if (@available(macOS 26.0, *)) rp.visibilityResultType = accumulate ? MTLVisibilityResultTypeAccumulate : MTLVisibilityResultTypeReset;
            else if (accumulate) continue;
            auto c = [Q commandBuffer];
            auto e = [c renderCommandEncoderWithDescriptor:rp];
            [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
            putPlain(e, s.plain, box(0, 0, 10, 10, 1));   // 100
            s.make(e, box(20, 0, 3, 3, 2), 0, 50);        // 9
            s.use(e, box(0, 20, 8, 8, 3), 0);             // 64, still the same query
            [e setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:16];
            putPlain(e, s.plain, box(100, 0, 8, 8, 1));   // outside
            [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:24];
            putPlain(e, s.plain, box(0, 0, 4, 5, 1));     // 20, starts after the split
            s.make(e, box(20, 0, 2, 2, 2), 0, 60);        // 4
            [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
            s.use(e, box(0, 20, 8, 8, 3), 0);             // not counted
            [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:32];
            putPlain(e, s.plain, box(5, 5, 6, 6, 1));     // 36
            [e setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:40];
            s.make(e, box(20, 0, 2, 2, 2), 0, 70);        // seen
            s.use(e, box(100, 20, 8, 8, 3), 0);           // outside
            [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:48];
            putPlain(e, s.plain, box(100, 5, 6, 6, 1));   // outside
            [e endEncoding];
            if (!finish(c)) continue;
            uint64_t k = samples, add = accumulate ? 1000 : 0;
            uint64_t want[8] = {1000, 173 * k + (accumulate ? 1001 : 0), accumulate ? 1002u : 0, 24 * k + (accumulate ? 1003 : 0),
                                36 * k + (accumulate ? 1004 : 0), accumulate ? 1005u : 1, accumulate ? 1006u : 0, 1007};
            (void)add;
            for (unsigned i = 0; i < 8; i++) {
                bool boolean = i == 2 || i == 5, same = boolean ? !r[i] == !want[i] : r[i] == want[i];
                if (!same) fail("samples %u accumulate %d result %u: %llu want %llu", samples, accumulate, i, r[i], want[i]);
            }
        }
}
static void splitLayers() {
    Splitter s(Mesh);
    auto l = lib([splitSource stringByAppendingString:@R"(
struct PL { uint id [[flat]]; uint layer [[render_target_array_index]]; };
struct VL { float4 pos [[position]]; uint id [[flat]]; uint layer [[render_target_array_index]]; };
[[mesh, max_total_threads_per_threadgroup(8)]] void lafter(metal::mesh<V, PL, 4, 2, topology::triangle> o, uint i [[thread_index_in_threadgroup]],
    constant Rect &u [[buffer(0)]], device const uint *in [[buffer(1)]], uint3 g [[threadgroup_position_in_grid]]) {
    if (i < 4) o.set_vertex(i, V{clip(u.r.xy + float2(i & 1, i >> 1) * u.r.zw, u.size, u.z)});
    if (i < 2) o.set_primitive(i, PL{u.id + in[0] + 1000 * g.x, g.x});
    if (!i) { o.set_indices(0, uchar4(0, 1, 2, 2)); o.set_indices(4, uchar2(1, 3)); o.set_primitive_count(2); }
}
vertex VL lproduce(uint i [[vertex_id]], uint k [[instance_id]], constant Rect &u [[buffer(0)]], device uint *out [[buffer(1)]], constant uint2 &w [[buffer(2)]]) {
    if (i < 4) out[w.x + i] = w.y + i;
    return {clip(u.r.xy + float2(i & 1, i >> 1) * u.r.zw, u.size, u.z), u.id + k, k};
}
fragment uint lshow(VL f [[stage_in]]) { return f.id; }
)"]);
    auto a = pipeline(l, @"lproduce", @"lshow", MTLPixelFormatR32Uint, [](MTLRenderPipelineDescriptor *d) { d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle; });
    auto b = meshPipeline(l, nil, @"lafter");
    if (!a || !b) return;
    auto t = texture(MTLPixelFormatR32Uint, 64, 64, MTLTextureUsageRenderTarget, 1, 5);
    auto rp = pass(t, 9);
    rp.renderTargetArrayLength = 5;
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:rp];
    Area r = box(4, 4, 40, 40, 100), q = box(20, 20, 40, 40, 200);
    uint32_t w[2] = {0, 5000};
    [e setRenderPipelineState:a];
    [e setVertexBytes:&r length:sizeof r atIndex:0];
    [e setVertexBuffer:s.data offset:0 atIndex:1];
    [e setVertexBytes:w length:8 atIndex:2];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:5];
    [e setRenderPipelineState:b];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageVertex beforeStages:MTLRenderStageMesh];
    [e setMeshBytes:&q length:sizeof q atIndex:0];
    [e setMeshBuffer:s.data offset:0 atIndex:1];
    drawMesh(e, S(4));
    [e endEncoding];
    if (!finish(c)) return;
    for (unsigned a = 0; a < 5; a++) {
        Image m(64, 64, 9);
        m.rect(4, 4, 40, 40, 100 + a);
        if (a < 4) m.rect(20, 20, 40, 40, 5200 + 1000 * a);
        compare(t, m, a);
    }
}
// State set before the split and not repeated has to apply after it.
static void splitState() {
    auto blend = [](MTLRenderPipelineColorAttachmentDescriptor *a) {
        a.blendingEnabled = YES;
        a.sourceRGBBlendFactor = a.sourceAlphaBlendFactor = MTLBlendFactorBlendColor;
        a.destinationRGBBlendFactor = a.destinationAlphaBlendFactor = MTLBlendFactorZero;
    };
    Splitter s(Mesh, MTLPixelFormatRGBA8Unorm, [&](MTLMeshRenderPipelineDescriptor *d) { d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float; blend(d.colorAttachments[0]); },
               [&](MTLRenderPipelineDescriptor *d) { d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float; blend(d.colorAttachments[0]); });
    if (!s) return;
    auto t = texture(MTLPixelFormatRGBA8Unorm, 64, 64), d = texture(MTLPixelFormatDepth32Float, 64, 64, MTLTextureUsageRenderTarget, 1, 1, MTLStorageModePrivate);
    auto rp = pass(t);
    rp.depthAttachment.texture = d;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = .5;
    auto ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLess;
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:rp];
    [e setViewport:MTLViewport{8, 16, 32, 32, 0, 1}];
    [e setScissorRect:MTLScissorRect{10, 10, 26, 40}];
    [e setBlendColorRed:.5 green:.25 blue:1 alpha:.5];
    [e setCullMode:MTLCullModeBack];
    [e setFrontFacingWinding:MTLWindingClockwise];
    [e setDepthStencilState:[D newDepthStencilStateWithDescriptor:ds]];
    [e setDepthBias:-2000000 slopeScale:0 clamp:0];
    // Strip order 0 1 2 is clockwise. Its depth of 0.55 only passes with the bias.
    Area a = box(0, 0, 64, 64, 0x646464, .55);
    s.make(e, a, 0, 10);
    Area b = box(0, 32, 64, 32, 0, .55);
    b.id = 0x0a6480 - 23;
    s.use(e, b, 0);
    // The vertex bytes at index 1 and 2 are still bound. Only the first ones change.
    [e setRenderPipelineState:s.produce];
    Area x = box(32, 0, 16, 16, 0xc8c8c8, .55);
    [e setVertexBytes:&x length:sizeof x atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [e endEncoding];
    if (!finish(c)) return;
    auto tone = [](unsigned r, unsigned g, unsigned b) { return uint32_t((r + 1) / 2 | (g + 2) / 4 << 8 | b << 16 | 128u << 24); };
    Image m(64, 64);
    m.rect(10, 16, 26, 32, tone(100, 100, 100));
    m.rect(10, 32, 26, 16, tone(0x80, 0x64, 0x0a));
    m.rect(24, 16, 8, 8, tone(200, 200, 200));
    compare(t, m, 0, 1);
}
static void splitParallel() {
    Splitter s(Object);
    if (!s) return;
    auto t = texture(MTLPixelFormatR32Uint, 64, 64);
    Image m(64, 64);
    auto c = [Q commandBuffer];
    auto pe = [c parallelRenderCommandEncoderWithDescriptor:pass(t)];
    id<MTLRenderCommandEncoder> e[3];
    for (auto &x : e) x = [pe renderCommandEncoder];
    for (unsigned k = 3; k--;) {
        s.make(e[k], scattered(k), 16 * k, 700 * k);
        s.use(e[k], scattered(k + 20), 16 * k);
        [e[k] endEncoding];
    }
    [pe endEncoding];
    for (unsigned k = 0; k < 3; k++) {
        m.draw(scattered(k));
        m.draw(s.result(scattered(k + 20), 700 * k));
    }
    if (finish(c)) compare(t, m);
}
// driver: this driver backs memoryless attachments, so they survive too. M1 fails the command buffer.
static void splitMemoryless() {
    auto depth = [](auto d) {
        d.rasterSampleCount = 4;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    };
    Splitter s(Mesh, MTLPixelFormatRGBA8Unorm, [&](MTLMeshRenderPipelineDescriptor *d) { depth(d); }, [&](MTLRenderPipelineDescriptor *d) { depth(d); });
    if (!s) return;
    auto out = texture(MTLPixelFormatRGBA8Unorm, 64, 64);
    auto color = texture(MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageRenderTarget, 4, 1, MTLStorageModeMemoryless);
    auto d = texture(MTLPixelFormatDepth32Float, 64, 64, MTLTextureUsageRenderTarget, 4, 1, MTLStorageModeMemoryless);
    if (!color || !d) return fail("no memoryless texture");
    auto rp = pass(color);
    rp.colorAttachments[0].resolveTexture = out;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.depthAttachment.texture = d;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 1;
    auto ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLess;
    ds.depthWriteEnabled = YES;
    Area a = box(4.25, 4.25, 30, 30, 0x2040f0, .5), b = box(20.5, 10.25, 30.25, 40, 0x100000, .6);
    Pixels px(4, 1, 0);
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:rp];
    [e setDepthStencilState:[D newDepthStencilStateWithDescriptor:ds]];
    s.make(e, a, 0, 100);
    s.use(e, b, 0);
    [e endEncoding];
    auto less = [&](const Area &r) { px.draw(r, [&](unsigned k) { return r.z < px.depth[k] ? px.depth[k] = r.z, true : false; }); };
    less(a);
    less(s.result(b, 100));
    if (finish(c)) compare(out, px.image(), 0, 2);
}

// ---- Vertex, fragment and compute features ----------------------------------------------------
static void primitiveIds() {
    auto l = lib(@R"(
struct W { float4 pos [[position]]; };
vertex W grid(uint i [[vertex_id]], uint k [[instance_id]]) { return {clip(float2(i / 2 * 8, k * 16 + i % 2 * 8), 64)}; }
fragment uint4 ids(uint p [[primitive_id]], float3 b [[barycentric_coord]], float3 n [[barycentric_coord, center_no_perspective]]) {
    return uint4(p + 1, uint(round((b.x + b.y + b.z) * 1000)), all(abs(b - n) < 1e-3), 0);
}
)");
    auto p = pipeline(l, @"grid", @"ids", MTLPixelFormatRGBA32Uint);
    if (!p) return;
    // One strip with a restart, drawn as three instances.
    uint16_t index[] = {0, 1, 2, 3, 4, 5, 0xffff, 8, 9, 10, 11};
    auto ib = [D newBufferWithBytes:index length:sizeof index options:0];
    auto t = texture(MTLPixelFormatRGBA32Uint, 64, 64);
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
    [e setRenderPipelineState:p];
    [e drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip indexCount:11 indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0 instanceCount:3];
    [e endEncoding];
    if (!finish(c)) return;
    std::vector<uint32_t> g(64 * 64 * 4);
    [t getBytes:g.data() bytesPerRow:1024 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    for (unsigned y = 0; y < 64; y++)
        for (unsigned x = 0; x < 64; x++) {
            float fx = x % 8 + .5f, fy = y % 16 + .5f;
            unsigned cell = x / 8, want = 0;
            // The vertices of an odd strip triangle still describe the lower right half here.
            if (y < 48 && fy < 8 && fabsf(fx + fy - 8) > .01f && (cell < 2 || cell == 4)) {
                unsigned first = cell < 2 ? cell * 2 : 4;
                want = first + (fx + fy > 8) + 1;
            } else if (y < 48 && fy < 8 && (cell < 2 || cell == 4)) continue;
            const uint32_t *q = &g[(y * 64 + x) * 4];
            if (q[0] != want || (want && (q[1] != 1000 || !q[2]))) fail("(%u,%u) id %u sum %u flat %u want id %u", x, y, q[0], q[1], q[2], want);
        }
}
static void vertexViewports() {
    auto l = lib(@R"(
struct W { float4 pos [[position]]; uint id [[flat]]; uint layer [[render_target_array_index]]; uint view [[viewport_array_index]]; };
vertex W corners(uint i [[vertex_id]], uint k [[instance_id]]) { return {float4(float2(i & 1, i >> 1) * 2 - 1, 0, 1), k + 1, k % 3, k % 16}; }
fragment uint where(F f [[stage_in]], uint a [[render_target_array_index]], uint v [[viewport_array_index]]) { return f.id + 100 * a + 1000 * v; }
)");
    auto p = pipeline(l, @"corners", @"where", MTLPixelFormatR32Uint, [](MTLRenderPipelineDescriptor *d) { d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle; });
    if (!p) return;
    auto t = texture(MTLPixelFormatR32Uint, 64, 64, MTLTextureUsageRenderTarget, 1, 3);
    auto rp = pass(t);
    rp.renderTargetArrayLength = 3;
    MTLViewport v[16];
    MTLScissorRect s[16];
    for (unsigned i = 0; i < 16; i++) {
        v[i] = {i % 4 * 16., i / 4 * 16., 16, 16, 0, 1};
        s[i] = {i % 4 * 16, i / 4 * 16, 4 + i % 13, 16};
    }
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:p];
    [e setViewports:v count:16];
    [e setScissorRects:s count:16];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:48];
    [e endEncoding];
    if (!finish(c)) return;
    for (unsigned a = 0; a < 3; a++) {
        Image m(64, 64);
        for (unsigned k = 0; k < 48; k++)
            if (k % 3 == a) m.rect(k % 16 % 4 * 16, k % 16 / 4 * 16, 4 + k % 16 % 13, 16, k + 1 + 100 * a + 1000 * (k % 16));
        compare(t, m, a);
    }
}
static void dispatch(id<MTLComputePipelineState> p, MTLSize groups, MTLSize size, std::function<void(id<MTLComputeCommandEncoder>)> bind) {
    if (!p) return;
    auto c = [Q commandBuffer];
    auto e = [c computeCommandEncoder];
    [e setComputePipelineState:p];
    bind(e);
    [e dispatchThreadgroups:groups threadsPerThreadgroup:size];
    [e endEncoding];
    finish(c);
}
static void floatAtomics() {
    auto l = lib(@R"(
struct Pay { uint base; };
kernel void sums(device atomic_float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&a[i % 7], float(i % 5) * .25f, memory_order_relaxed);
    atomic_fetch_sub_explicit(&a[7 + i % 3], .5f, memory_order_relaxed);
}
kernel void takes(device atomic_float *a [[buffer(0)]], device atomic_uint *seen [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    // Each value goes in once and comes out once.
    float old = atomic_exchange_explicit(&a[0], float(i + 1), memory_order_relaxed);
    atomic_fetch_add_explicit(&seen[uint(old)], 1, memory_order_relaxed);
    float v = atomic_load_explicit(&a[1], memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(&a[1], &v, max(v, float(i) * .5f), memory_order_relaxed, memory_order_relaxed)) {}
    if (i == 77) atomic_store_explicit(&a[2], -6.25f, memory_order_relaxed);
}
fragment uint drawn(VO f [[stage_in]], device atomic_float *a [[buffer(0)]]) { atomic_fetch_add_explicit(a, .5f, memory_order_relaxed); return f.id; }
[[mesh, max_total_threads_per_threadgroup(8)]] void msum(Mesh o, uint i [[thread_index_in_threadgroup]], constant Rect &u [[buffer(0)]], device atomic_float *a [[buffer(1)]]) {
    atomic_fetch_add_explicit(a, .25f, memory_order_relaxed);
    rect(o, i, u.r, u.size, u.id);
}
)");
    if (!l) return;
    auto a = words(10);
    dispatch(kernel(l, @"sums"), S(105), S(32), [&](auto e) { [e setBuffer:a offset:0 atIndex:0]; });
    float want[10] = {};
    for (unsigned i = 0; i < 105 * 32; i++) want[i % 7] += (i % 5) * .25f, want[7 + i % 3] -= .5f;
    compareWords("add and sub", f32(a), want, 10);
    auto b = words(3), seen = words(2049);
    dispatch(kernel(l, @"takes"), S(64), S(32), [&](auto e) { [e setBuffer:b offset:0 atIndex:0]; [e setBuffer:seen offset:0 atIndex:1]; });
    u32(seen)[unsigned(f32(b)[0])]++;
    for (unsigned i = 0; i < 2049; i++) if (u32(seen)[i] != 1) fail("exchange value %u seen %u times", i, u32(seen)[i]);
    if (f32(b)[1] != 1023.5f || f32(b)[2] != -6.25f) fail("compare exchange %g, store %g", f32(b)[1], f32(b)[2]);
    auto f = pipeline(l, @"plain", @"drawn"), m = meshPipeline(l, nil, @"msum");
    if (!f || !m) return;
    auto x = words(1), y = words(1);
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:pass(texture(MTLPixelFormatR32Uint, 64, 64))];
    [e setFragmentBuffer:x offset:0 atIndex:0];
    [e setMeshBuffer:y offset:0 atIndex:1];
    putPlain(e, f, box(3, 3, 50, 40, 1));
    putPlain(e, f, box(0, 0, 10, 10, 1));
    putMesh(e, m, box(0, 0, 10, 10, 1));
    [e endEncoding];
    if (finish(c) && (f32(x)[0] != 1050 || f32(y)[0] != 2)) fail("fragment %g want 1050, mesh %g want 2", f32(x)[0], f32(y)[0]);
}
template <typename T> static T combine(unsigned op, T a, T b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a & b;
        case 2: return a | b;
        case 3: return a ^ b;
        case 4: return std::min(a, b);
        case 5: return std::max(a, b);
        case 6: return a - b;
    }
    return b;
}
static void textureAtomics() {
    static const char *names[] = {"add", "and", "or", "xor", "min", "max", "sub"};
    for (int kind = 0; kind < 6; kind++)
        for (int sign = 0; sign < 2; sign++) {
            static const char *types[] = {"texture2d", "texture2d_array", "texture3d", "texture_buffer", "texture1d", "texture1d_array"};
            static const char *at[] = {"uint2(k, 1)", "uint2(k, 1), 2", "uint3(k, 1, 2)", "k", "k", "k, 2"};
            std::string t = sign ? "int" : "uint";
            std::string s = "kernel void ops(" + std::string(types[kind]) + "<" + t + ", access::read_write> x [[texture(0)]], device " + t +
                            " *o [[buffer(0)]], device atomic_uint *n [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n  uint k; " + t + " v = " + t + "(i * 37 + 5);\n";
            for (unsigned op = 0; op < 7; op++)
                s += "  k = " + std::to_string(op) + "; x.atomic_fetch_" + names[op] + "(" + at[kind] + ", " + t + "4(v));\n";
            s += "  k = 7; " + t + "4 old = x.atomic_exchange(" + at[kind] + ", " + t + "4(i + 1)); atomic_fetch_add_explicit(&n[uint(old.x)], 1, memory_order_relaxed);\n"
                 "  k = 8; " + t + "4 want = x.atomic_load(" + at[kind] + "); while (!x.atomic_compare_exchange_weak(" + at[kind] + ", &want, " + t + "4(want.x + 3))) {}\n"
                 "  k = 9; if (i == 3) x.atomic_store(" + t + "4(-9), " + at[kind] + ");\n"
                 "  k = 10; " + t + " got = x.atomic_fetch_add(" + at[kind] + ", " + t + "4(1)).x; o[i] = got;\n}\n"
                 "kernel void copy(" + types[kind] + "<" + t + ", access::read_write> x [[texture(0)]], device " + t +
                 " *o [[buffer(0)]], uint k [[thread_position_in_grid]]) { o[k] = x.read(" + at[kind] + ").x; }\n";
            auto l = lib([NSString stringWithUTF8String:s.c_str()]);
            auto run = kernel(l, @"ops"), copy = kernel(l, @"copy");
            if (!run || !copy) return;
            auto d = [MTLTextureDescriptor new];
            static const MTLTextureType shapes[] = {MTLTextureType2D, MTLTextureType2DArray, MTLTextureType3D, MTLTextureTypeTextureBuffer, MTLTextureType1D, MTLTextureType1DArray};
            d.textureType = shapes[kind];
            d.pixelFormat = sign ? MTLPixelFormatR32Sint : MTLPixelFormatR32Uint;
            d.width = 11;
            d.height = kind < 3 ? 2 : 1;
            d.depth = kind == 2 ? 3 : 1;
            d.arrayLength = kind == 1 || kind == 5 ? 3 : 1;
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic;
            d.storageMode = MTLStorageModeShared;
            uint32_t start[11] = {100, 0xffff, 0, 77, 0x7fffffff, 0, 4000, 0, 10, 1, 0};
            id<MTLTexture> x;
            if (kind == 3) {
                auto b = [D newBufferWithLength:256 options:0];
                memcpy(b.contents, start, sizeof start);
                x = [b newTextureWithDescriptor:d offset:0 bytesPerRow:std::max<NSUInteger>(64, [D minimumTextureBufferAlignmentForPixelFormat:d.pixelFormat])];
            } else {
                x = [D newTextureWithDescriptor:d];
                auto region = kind == 2 ? MTLRegionMake3D(0, 1, 2, 11, 1, 1) : kind < 2 ? MTLRegionMake2D(0, 1, 11, 1) : MTLRegionMake1D(0, 11);
                [x replaceRegion:region mipmapLevel:0 slice:kind == 1 || kind == 5 ? 2 : 0 withBytes:start bytesPerRow:44 bytesPerImage:44];
            }
            if (!x) return fail("no %s", types[kind]);
            constexpr unsigned n = 64 * 8;
            auto old = words(n), seen = words(n + 2), got = words(11);
            dispatch(run, S(8), S(64), [&](auto e) {
                [e setTexture:x atIndex:0];
                [e setBuffer:old offset:0 atIndex:0];
                [e setBuffer:seen offset:0 atIndex:1];
            });
            dispatch(copy, S(11), S(1), [&](auto e) { [e setTexture:x atIndex:0]; [e setBuffer:got offset:0 atIndex:0]; });
            uint32_t want[11];
            memcpy(want, start, sizeof want);
            for (unsigned i = 0; i < n; i++) {
                uint32_t v = i * 37 + 5;
                for (unsigned op = 0; op < 7; op++)
                    want[op] = sign ? uint32_t(combine<int32_t>(op, want[op], v)) : combine<uint32_t>(op, want[op], v);
            }
            u32(seen)[u32(got)[7]]++;
            want[7] = u32(got)[7];
            want[8] = 10 + 3 * n;
            want[9] = uint32_t(-9);
            want[10] = n;
            unsigned before = errors;
            compareWords("texels", u32(got), want, 11);
            std::vector<uint32_t> ones(n + 1, 1);
            compareWords("exchange", u32(seen), ones.data(), n + 1);
            std::vector<uint32_t> all(n), order(n);
            for (unsigned i = 0; i < n; i++) all[i] = u32(old)[i], order[i] = i;
            std::sort(all.begin(), all.end());
            compareWords("previous values", all.data(), order.data(), n);
            if (errors != before) printf("  with %s<%s>\n", types[kind], t.c_str());
        }
    // The fragment stage.
    auto l = lib(@R"(
fragment uint hits(VO f [[stage_in]], texture2d<uint, access::read_write> x [[texture(0)]]) { x.atomic_fetch_add(uint2(f.id, 0), 1u); x.atomic_fetch_max(uint2(f.id, 1), uint(f.pos.x)); return f.id; }
)");
    auto p = pipeline(l, @"plain", @"hits");
    if (!p) return;
    auto x = texture(MTLPixelFormatR32Uint, 4, 2, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic);
    uint32_t zero[8] = {};
    [x replaceRegion:MTLRegionMake2D(0, 0, 4, 2) mipmapLevel:0 withBytes:zero bytesPerRow:16];
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:pass(texture(MTLPixelFormatR32Uint, 64, 64))];
    [e setFragmentTexture:x atIndex:0];
    putPlain(e, p, box(3, 3, 50, 40, 1));
    putPlain(e, p, box(0, 0, 10, 10, 2));
    putPlain(e, p, box(5, 5, 30, 10, 1));
    [e endEncoding];
    Image m(4, 2);
    m.px = {0, 2300, 100, 0, 0, 52, 9, 0};
    if (finish(c)) compare(x, m, 0, 0, "fragment atomics");
}
// Records what every lane saw, then repeats each operation on the CPU with that lane layout.
static void groupOps(bool quads) {
    struct Type { const char *name; unsigned bytes; int kind; } types[] = {{"float", 4, 0}, {"int", 4, 1}, {"uint", 4, 2}, {"half", 2, 0}, {"short", 2, 1}, {"ushort", 2, 2}, {"char", 1, 1}, {"uchar", 1, 2}};
    static const char *ops[] = {"sum", "product", "min", "max", "and", "or", "xor", "prefix_inclusive_sum", "prefix_exclusive_sum",
                                "prefix_inclusive_product", "prefix_exclusive_product", "broadcast_first", "broadcast2", "shuffle", "shuffle_xor",
                                "shuffle_up", "shuffle_down", "shuffle_rotate_up", "shuffle_rotate_down", "shuffle_and_fill_up", "shuffle_and_fill_down"};
    constexpr unsigned count = 21, threads = 60, groups = 3, total = threads * groups;
    for (auto &type : types) {
        std::string t = type.name, g = quads ? "quad" : "simd", s;
        s = "kernel void go(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], device uint4 *lane [[buffer(2)]], uint i [[thread_position_in_grid]],"
            "uint li [[thread_index_in_" + g + "group]], uint gi [[" + g + "group_index_in_threadgroup]], " + (quads ? "" : "uint n [[threads_per_simdgroup]], ") + "uint tg [[threadgroup_position_in_grid]]) {\n"
            "  " + (quads ? "uint n = 4; " : "") + t + " v = " + t + "(in[i]); lane[i] = uint4(gi + tg * 100, li, n, 0); bool on = i % 5 != 3; device float *o = out + i * " + std::to_string(count) + ";\n"
            "  for (uint k = 0; k < " + std::to_string(count) + "; k++) o[k] = -1;\n  if (on) {\n";
        for (unsigned k = 0; k < 12; k++) {
            std::string name = ops[k];
            if ((name == "and" || name == "or" || name == "xor") && !type.kind) continue;
            std::string arg = name.find("product") != std::string::npos ? t + "(in[i] > 20 ? 2 : 1)" : "v";
            s += "    o[" + std::to_string(k) + "] = float(" + g + "_" + name + "(" + arg + "));\n";
        }
        s += "  }\n  uint high = " + g + "_max(li);\n  bool full = high + 1 == n;\n";
        for (unsigned k = 12; k < count; k++) {
            std::string name = ops[k], call = name == "broadcast2" ? g + "_broadcast(v, 0)" : name == "shuffle" ? g + "_shuffle(v, ushort(high - li))"
                : name == "shuffle_xor" ? g + "_shuffle_xor(v, ushort(1))" : k > 18 ? g + "_" + name + "(v, " + t + "(v + 50), ushort(1), ushort(4))" : g + "_" + name + "(v, ushort(1))";
            s += "  " + t + " s" + std::to_string(k) + " = " + call + "; o[" + std::to_string(k) + "] = float(s" + std::to_string(k) + ");\n";
        }
        s += "  lane[i].w = uint(" + g + "_any(in[i] > 40)) | uint(" + g + "_all(in[i] < 46)) << 1 | uint(" + g + "_is_first()) << 2 | uint(full) << 3 |"
             " uint(ulong(" + std::string(quads ? "quad_vote::vote_t(quad" : "simd_vote::vote_t(simd") + "_ballot(in[i] > 25))) & 0xff) << 8;\n}\n";
        auto l = lib([NSString stringWithUTF8String:s.c_str()]);
        auto p = kernel(l, @"go");
        if (!p) return;
        auto in = words(total), out = words(total * count), lane = words(total * 4);
        for (unsigned i = 0; i < total; i++) f32(in)[i] = (i * 17 + 3) % 47;
        dispatch(p, S(groups), S(threads), [&](auto e) {
            [e setBuffer:in offset:0 atIndex:0];
            [e setBuffer:out offset:0 atIndex:1];
            [e setBuffer:lane offset:0 atIndex:2];
        });
        auto wrap = [&](double v) -> double {
            if (!type.kind) return v;
            int64_t x = (int64_t)v;
            unsigned bits = type.bytes * 8;
            uint64_t m = uint64_t(x) & ((1ull << bits) - 1);
            return type.kind == 1 && m >> (bits - 1) ? double(int64_t(m) - (1ll << bits)) : double(m);
        };
        unsigned before = errors;
        for (unsigned i = 0; i < total; i++) {
            const uint32_t *me = u32(lane) + i * 4;
            unsigned n = me[2], high = 0;
            std::vector<int> member(n, -1);
            if (me[1] >= n || (quads && n != 4)) return fail("lane %u of %u", me[1], n);
            for (unsigned j = 0; j < total; j++)
                if (u32(lane)[j * 4] == me[0]) member[u32(lane)[j * 4 + 1]] = j, high = std::max(high, u32(lane)[j * 4 + 1]);
            auto val = [&](unsigned a) { return double(f32(in)[member[a]]); };
            auto active = [&](unsigned a) { return member[a] >= 0 && member[a] % 5 != 3; };
            const float *o = f32(out) + i * count;
            unsigned li = me[1];
            double sum = 0, product = 1, low = 1e9, top = -1e9, first = -1, pis = 0, pes = 0, pip = 1, pep = 1;
            int64_t all = -1, any = 0, odd = 0;
            for (unsigned a = 0; a < n; a++) {
                if (!active(a)) continue;
                double v = val(a), f = v > 20 ? 2 : 1;
                sum += v, product *= f, low = std::min(low, v), top = std::max(top, v);
                all &= (int64_t)v, any |= (int64_t)v, odd ^= (int64_t)v;
                if (first < 0) first = v;
                if (a < li) pes += v, pep *= f;
                if (a <= li) pis += v, pip *= f;
            }
            double want[count] = {sum, product, low, top, double(all), double(any), double(odd), pis, pes, pip, pep, first};
            for (unsigned k = 0; k < 12; k++) {
                if (k >= 4 && k <= 6 && !type.kind) continue;
                double w = i % 5 != 3 ? wrap(want[k]) : -1;
                if (type.kind == 0 && type.bytes == 2 && w > 65504) continue;
                if (o[k] != w) fail("%s_%s(%s) thread %u lane %u: %g want %g", g.c_str(), ops[k], t.c_str(), i, li, o[k], w);
            }
            int from[count] = {};
            from[12] = 0, from[13] = high - li, from[14] = li ^ 1, from[15] = int(li) - 1, from[16] = li + 1;
            from[17] = (li + n - 1) % n, from[18] = (li + 1) % n;
            from[19] = (li & ~3u) + (li + 3) % 4, from[20] = (li & ~3u) + (li + 1) % 4;
            for (unsigned k = 12; k < count; k++) {
                if (from[k] < 0 || from[k] >= int(n) || member[from[k]] < 0) continue;
                bool filled = (k == 19 && li % 4 == 0) || (k == 20 && li % 4 == 3);
                double w = val(from[k]) + (filled ? 50 : 0);
                if (o[k] != w) fail("%s_%s(%s) thread %u lane %u: %g want %g", g.c_str(), ops[k], t.c_str(), i, li, o[k], w);
            }
            uint32_t votes = 0, any_ = 0, all_ = 2, lowest = n;
            for (unsigned a = 0; a < n; a++)
                if (member[a] >= 0) {
                    lowest = std::min(lowest, a);
                    if (val(a) > 40) any_ = 1;
                    if (val(a) >= 46) all_ = 0;
                    if (val(a) > 25 && a < 8) votes |= 1u << a;
                }
            uint32_t flags = any_ | all_ | (li == lowest) << 2 | (high + 1 == n) << 3 | votes << 8;
            if (me[3] != flags) fail("%s votes thread %u: %x want %x", g.c_str(), i, me[3], flags);
        }
        if (errors != before) printf("  with %s\n", t.c_str());
    }
}

// Every lane of a draw has the same id, which gives each operation a known result in the fragment stage.
static void fragmentGroups() {
    auto l = lib(@R"(
fragment uint4 same(VO f [[stage_in]]) {
    int k = f.id, n = simd_sum(1), q = quad_sum(1);
    bool s = simd_sum(k) == k * n && simd_max(k) == k && simd_prefix_exclusive_sum(k) == k * simd_prefix_exclusive_sum(1) && simd_all(k > 0) && !simd_any(k < 0);
    bool d = quad_sum(k) == k * q && quad_min(k) == k && quad_all(k > 0) && !quad_any(k < 0) && quad_broadcast_first(k) == k && quad_prefix_inclusive_sum(k) == k * quad_prefix_inclusive_sum(1);
    return uint4(uint(float(simd_broadcast_first(k))), uint(float(simd_shuffle(k, 0))) + uint(float(simd_broadcast(k, 0))), s, d);
}
)");
    auto p = pipeline(l, @"plain", @"same", MTLPixelFormatRGBA32Uint);
    if (!p) return;
    auto t = texture(MTLPixelFormatRGBA32Uint, 64, 64);
    auto c = [Q commandBuffer];
    auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
    putPlain(e, p, box(0, 0, 64, 64, 77));
    [e endEncoding];
    if (!finish(c)) return;
    std::vector<uint32_t> g(64 * 64 * 4), want(64 * 64 * 4);
    for (unsigned i = 0; i < 4096; i++) want[i * 4] = 77, want[i * 4 + 1] = 154, want[i * 4 + 2] = want[i * 4 + 3] = 1;
    [t getBytes:g.data() bytesPerRow:1024 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    compareWords("fragment subgroups", g.data(), want.data(), g.size());
}

// ---- Resources and synchronisation ------------------------------------------------------------
static void heapsAndFences() {
    auto l = lib(@R"(
kernel void fill(device uint *o [[buffer(0)]], constant uint &k [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[i] = i * k + 1; }
kernel void total(device const uint *in [[buffer(0)]], texture2d<uint> t [[texture(0)]], device atomic_uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(o, in[i], memory_order_relaxed);
    atomic_fetch_add_explicit(o + 1, t.read(uint2(i % 64, i / 64)).x, memory_order_relaxed);
}
)");
    auto fill = kernel(l, @"fill"), total = kernel(l, @"total");
    auto draw = pipeline(l, @"plain", @"vshow"), mesh = meshPipeline(l, nil, @"one");
    if (!fill || !total || !draw || !mesh) return;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:64 height:64 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    auto size = [D heapTextureSizeAndAlignWithDescriptor:td];
    for (bool placed : {false, true}) {
        auto hd = [MTLHeapDescriptor new];
        hd.storageMode = MTLStorageModePrivate;
        hd.type = placed ? MTLHeapTypePlacement : MTLHeapTypeAutomatic;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = 2 * size.size + (1 << 18);
        auto heap = [D newHeapWithDescriptor:hd];
        id<MTLBuffer> b = placed ? [heap newBufferWithLength:16384 options:MTLResourceStorageModePrivate offset:0] : [heap newBufferWithLength:16384 options:MTLResourceStorageModePrivate];
        id<MTLTexture> t = placed ? [heap newTextureWithDescriptor:td offset:(65536 + size.align - 1) / size.align * size.align] : [heap newTextureWithDescriptor:td];
        if (!heap || !b || !t) return fail("heap %d: %p %p %p", placed, heap, b, t);
        if (b.heap != heap || t.heap != heap) fail("heap attributes");
        auto fence = [D newFence], drawn = [D newFence];
        auto out = words(2);
        auto c = [Q commandBuffer];
        auto e = [c computeCommandEncoder];
        uint32_t k = 3;
        [e setComputePipelineState:fill];
        [e setBuffer:b offset:0 atIndex:0];
        [e setBytes:&k length:4 atIndex:1];
        [e dispatchThreads:S(4096) threadsPerThreadgroup:S(64)];
        [e updateFence:fence];
        [e endEncoding];
        auto r = [c renderCommandEncoderWithDescriptor:pass(t, 5)];
        [r waitForFence:fence beforeStages:MTLRenderStageMesh];
        putPlain(r, draw, box(0, 0, 32, 32, 7));
        putMesh(r, mesh, box(32, 32, 32, 32, 9));
        [r updateFence:drawn afterStages:MTLRenderStageFragment];
        [r endEncoding];
        e = [c computeCommandEncoder];
        [e waitForFence:drawn];
        [e setComputePipelineState:total];
        [e setBuffer:b offset:0 atIndex:0];
        [e setBuffer:out offset:0 atIndex:1];
        [e setTexture:t atIndex:0];
        [e dispatchThreads:S(4096) threadsPerThreadgroup:S(64)];
        [e endEncoding];
        if (!finish(c)) return;
        uint32_t want[2] = {4096 * 4095 / 2 * 3 + 4096, 2048 * 5 + 1024 * 16};
        compareWords("heap sums", u32(out), want, 2);
        if (!placed) continue;
        // Reuse the memory of the texture for a buffer.
        [t makeAliasable];
        auto again = [heap newBufferWithLength:16384 options:MTLResourceStorageModePrivate offset:(65536 + size.align - 1) / size.align * size.align];
        auto shared = words(4096);
        c = [Q commandBuffer];
        e = [c computeCommandEncoder];
        k = 11;
        [e setComputePipelineState:fill];
        [e setBuffer:again offset:0 atIndex:0];
        [e setBytes:&k length:4 atIndex:1];
        [e dispatchThreads:S(4096) threadsPerThreadgroup:S(64)];
        [e updateFence:fence];
        [e endEncoding];
        auto blit = [c blitCommandEncoder];
        [blit waitForFence:fence];
        [blit copyFromBuffer:again sourceOffset:0 toBuffer:shared destinationOffset:0 size:16384];
        [blit endEncoding];
        if (!finish(c)) return;
        std::vector<uint32_t> line(4096);
        for (unsigned i = 0; i < 4096; i++) line[i] = i * 11 + 1;
        compareWords("aliased memory", u32(shared), line.data(), 4096);
    }
}
static void sharedEvents() {
    auto event = [D newSharedEvent];
    auto handle = [event newSharedEventHandle];
    auto twin = handle ? [D newSharedEventWithHandle:handle] : nil;
    if (!twin) return fail("no event from its handle");
    auto listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("events", nullptr)];
    auto seen = dispatch_semaphore_create(0);
    __block uint64_t value = 0;
    auto a = words(1, 1), b = words(1, 2);
    auto other = [D newCommandQueue];
    // Queue 2 waits for queue 1, which waits for the CPU, which waits for a notification.
    auto two = [other commandBuffer];
    [two encodeWaitForEvent:event value:3];
    auto e = [two blitCommandEncoder];
    [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:4];
    [e endEncoding];
    [two encodeSignalEvent:twin value:4];
    [two commit];
    auto one = [Q commandBuffer];
    [one encodeSignalEvent:event value:1];
    [one encodeWaitForEvent:event value:2];
    e = [one blitCommandEncoder];
    [e fillBuffer:a range:NSMakeRange(0, 4) value:0x5a];
    [e endEncoding];
    [one encodeSignalEvent:event value:3];
    [event notifyListener:listener atValue:1 block:^(id<MTLSharedEvent> x, uint64_t v) {
        value = v;
        x.signaledValue = 2;
        dispatch_semaphore_signal(seen);
    }];
    [one commit];
    if (dispatch_semaphore_wait(seen, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC))) return fail("no notification");
    if (![event waitUntilSignaledValue:4 timeoutMS:10000]) return fail("value 4 never came, at %llu", event.signaledValue);
    [two waitUntilCompleted];
    if (value != 1 || u32(b)[0] != 0x5a5a5a5a || twin.signaledValue != 4) fail("notified %llu, copied %x, value %llu", value, u32(b)[0], twin.signaledValue);
}
static NSURL *path(const char *name) {
    return [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingFormat:@"metal3-%d-%s", getpid(), name]];
}
static void archives() {
    auto l = lib(gridSource);
    auto d = meshDescriptor(l, @"rows", @"row", @"show", MTLPixelFormatR32Uint, nullptr);
    NSError *e = nil;
    auto a = [D newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&e];
    auto url = path("archive");
    if (![a addMeshRenderPipelineFunctionsWithDescriptor:d error:&e] || ![a serializeToURL:url error:&e]) return fail("archive: %s", e.localizedDescription.UTF8String);
    auto ad = [MTLBinaryArchiveDescriptor new];
    ad.url = url;
    a = [D newBinaryArchiveWithDescriptor:ad error:&e];
    if (!a) return fail("load archive: %s", e.localizedDescription.UTF8String);
    d.binaryArchives = @[a];
    auto p = [D newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&e];
    if (!p) fail("strict lookup: %s", e.localizedDescription.UTF8String);
    Image m(64, 64);
    rowImage(m, 8, 1000);
    meshRun(p, 1000, m, [](auto e) { drawMesh(e, S(8), S(4)); });
    auto miss = meshDescriptor(l, nil, @"cells", @"show", MTLPixelFormatR32Uint, nullptr);
    miss.binaryArchives = @[a];
    if ([D newRenderPipelineStateWithMeshDescriptor:miss options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&e]) fail("a missing pipeline was found");
    [NSFileManager.defaultManager removeItemAtURL:url error:nil];
}
static void fastLoading() {
    constexpr size_t n = 1 << 20;
    std::vector<uint32_t> data(n / 4);
    for (size_t i = 0; i < data.size(); i++) data[i] = uint32_t(i / 5 * 2654435761u);
    auto raw = path("raw");
    [[NSData dataWithBytes:data.data() length:n] writeToURL:raw atomically:NO];
    struct { const char *name; int method; } kinds[] = {{"raw", -1}, {"zlib", MTLIOCompressionMethodZlib}, {"lzfse", MTLIOCompressionMethodLZFSE},
                                                         {"lz4", MTLIOCompressionMethodLZ4}, {"lzma", MTLIOCompressionMethodLZMA}, {"lzbitmap", MTLIOCompressionMethodLZBitmap}};
    NSError *e = nil;
    for (auto type : {MTLIOCommandQueueTypeConcurrent, MTLIOCommandQueueTypeSerial}) {
        auto d = [MTLIOCommandQueueDescriptor new];
        d.type = type;
        d.priority = MTLIOPriorityHigh;
        auto q = [D newIOCommandQueueWithDescriptor:d error:&e];
        if (!q) return fail("queue: %s", e.localizedDescription.UTF8String);
        for (auto &k : kinds) {
            auto url = path(k.name);
            if (k.method >= 0) {
                auto ctx = MTLIOCreateCompressionContext(url.fileSystemRepresentation, (MTLIOCompressionMethod)k.method, 65536);
                if (!ctx) return fail("compression context %s", k.name);
                MTLIOCompressionContextAppendData(ctx, data.data(), n);
                if (MTLIOFlushAndDestroyCompressionContext(ctx) != MTLIOCompressionStatusComplete) return fail("compress %s", k.name);
            }
            auto h = k.method < 0 ? [D newIOFileHandleWithURL:url error:&e] : [D newIOFileHandleWithURL:url compressionMethod:(MTLIOCompressionMethod)k.method error:&e];
            if (!h) return fail("handle %s: %s", k.name, e.localizedDescription.UTF8String);
            auto secret = [D newBufferWithLength:n options:MTLResourceStorageModePrivate];
            auto open = words(n / 4), copy = words(n / 4);
            auto t = texture(MTLPixelFormatRGBA8Unorm, 128, 100, MTLTextureUsageShaderRead);
            auto hidden = texture(MTLPixelFormatRGBA8Unorm, 128, 100, MTLTextureUsageShaderRead, 1, 3, MTLStorageModePrivate);
            auto arrived = words(12800), status = words(4);
            std::vector<uint32_t> bytes(100);
            auto event = [D newSharedEvent];
            auto io = [q commandBuffer];
            [io waitForEvent:event value:1];
            [io loadBuffer:secret offset:0 size:n sourceHandle:h sourceHandleOffset:0];
            [io loadBuffer:open offset:4096 size:n / 2 sourceHandle:h sourceHandleOffset:1020];
            [io loadTexture:t slice:0 level:0 size:S(128, 100) sourceBytesPerRow:512 sourceBytesPerImage:51200 destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:h sourceHandleOffset:65536];
            [io loadTexture:hidden slice:2 level:0 size:S(128, 100) sourceBytesPerRow:512 sourceBytesPerImage:51200 destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:h sourceHandleOffset:4];
            [io loadBytes:bytes.data() size:400 sourceHandle:h sourceHandleOffset:40000];
            [io addBarrier];
            [io copyStatusToBuffer:status offset:4];
            [io signalEvent:event value:2];
            [io commit];
            auto c = [Q commandBuffer];
            [c encodeWaitForEvent:event value:2];
            auto b = [c blitCommandEncoder];
            [b copyFromBuffer:secret sourceOffset:0 toBuffer:copy destinationOffset:0 size:n];
            [b copyFromTexture:hidden sourceSlice:2 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:S(128, 100) toBuffer:arrived destinationOffset:0 destinationBytesPerRow:512 destinationBytesPerImage:51200];
            [b endEncoding];
            [c commit];
            event.signaledValue = 1;
            if (![event waitUntilSignaledValue:2 timeoutMS:20000]) {
                event.signaledValue = 2;
                return fail("%s: the load never signalled, status %ld %s", k.name, (long)io.status, io.error.localizedDescription.UTF8String);
            }
            [io waitUntilCompleted];
            [c waitUntilCompleted];
            if (io.status != MTLIOStatusComplete || io.error || c.error) fail("%s: status %ld %s %s", k.name, (long)io.status, io.error.localizedDescription.UTF8String, c.error.localizedDescription.UTF8String);
            unsigned before = errors;
            compareWords("private buffer", u32(copy), data.data(), n / 4);
            std::vector<uint32_t> want(n / 4);
            memcpy(want.data() + 1024, data.data() + 255, n / 2);
            compareWords("buffer with offsets", u32(open), want.data(), n / 4);
            Image m(128, 100);
            memcpy(m.px.data(), data.data() + 16384, 51200);
            compare(t, m, 0, 0, "loaded texture");
            compareWords("private texture", u32(arrived), data.data() + 1, 12800);
            compareWords("bytes", bytes.data(), data.data() + 10000, 100);
            if (u32(status)[1] != MTLIOStatusComplete) fail("copied status %u", u32(status)[1]);
            if (errors != before) printf("  with %s\n", k.name);
        }
        for (auto &k : kinds)
            if (k.method >= 0) [NSFileManager.defaultManager removeItemAtURL:path(k.name) error:nil];
    }
    [NSFileManager.defaultManager removeItemAtURL:raw error:nil];
    e = nil;
    if ([D newIOFileHandleWithURL:raw error:&e] || !e) fail("a handle for a file that does not exist");
}

// ---- Answers --------------------------------------------------------------------------------
static void family() {
    if (![D supportsFamily:MTLGPUFamilyMetal3]) fail("supportsFamily(Metal3) is NO");
    if (![D supportsFamily:MTLGPUFamilyCommon3]) fail("supportsFamily(Common3) is NO");
}
// driver: all other answers stay as they were.
static void otherFamilies() {
    struct { NSInteger family; bool want; } list[] = {{3001, 1}, {3002, 1}, {3003, 1}, {2001, 1}, {2002, 1}, {4001, 0}, {4002, 0}, {5002, 0}};
    for (auto &f : list)
        if ([D supportsFamily:(MTLGPUFamily)f.family] != f.want) fail("family %ld is no longer %d", (long)f.family, f.want);
    for (NSInteger f = 1001; f <= 1012; f++)
        if ([D supportsFamily:(MTLGPUFamily)f]) fail("claims Apple family %ld", (long)f - 1000);
}
static void answer(bool no, const char *what) { if (!no) fail("%s", what); }
// driver: features with their own query. The query says NO, and using them anyway yields nil or an error.
// Ray tracing is there unless NM_V2_ENABLE_RAYTRACING=0; the raytracing_ probes test it.
static void rayTracing() {
    const bool on = D.supportsRaytracing;
    answer(D.supportsRaytracingFromRender == on, "supportsRaytracingFromRender");
    answer(D.supportsPrimitiveMotionBlur == on, "supportsPrimitiveMotionBlur");
    auto g = [MTLAccelerationStructureTriangleGeometryDescriptor new];
    g.vertexBuffer = words(9);
    g.vertexStride = 12;
    g.triangleCount = 1;
    auto d = [MTLPrimitiveAccelerationStructureDescriptor new];
    d.geometryDescriptors = @[g];
    auto sizes = [D accelerationStructureSizesWithDescriptor:d];
    answer(!!sizes.accelerationStructureSize == on, "accelerationStructureSizes");
    answer(!![D newAccelerationStructureWithSize:65536] == on, "newAccelerationStructureWithSize");
    answer(!![D newAccelerationStructureWithDescriptor:d] == on, "newAccelerationStructureWithDescriptor");
    [D heapAccelerationStructureSizeAndAlignWithSize:65536];
    [D heapAccelerationStructureSizeAndAlignWithDescriptor:d];
    auto c = [Q commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [c accelerationStructureCommandEncoder];
    answer(!!e == on, "accelerationStructureCommandEncoder");
    [e endEncoding];
    e = [c accelerationStructureCommandEncoderWithDescriptor:[MTLAccelerationStructurePassDescriptor new]];
    answer(!!e == on, "accelerationStructureCommandEncoderWithDescriptor");
    [e endEncoding];
    auto ce = [c computeCommandEncoder];
    [ce setAccelerationStructure:nil atBufferIndex:0];
    [ce setIntersectionFunctionTable:nil atBufferIndex:1];
    [ce endEncoding];
    finish(c);
    static const char *sources[] = {
        "#include <metal_raytracing>\nusing namespace raytracing; kernel void go(primitive_acceleration_structure a [[buffer(0)]], device float *o [[buffer(1)]]) {"
        " intersector<triangle_data> i; o[0] = i.intersect(ray(float3(0), float3(0, 0, 1)), a).distance; }",
        "#include <metal_raytracing>\nusing namespace raytracing; kernel void go(instance_acceleration_structure a [[buffer(0)]], device float *o [[buffer(1)]]) {"
        " intersection_query<instancing, triangle_data> q(ray(float3(0), float3(0, 0, 1)), a); q.next(); o[0] = q.get_committed_distance(); }"};
    for (auto *s : sources) {
        NSError *x = nil;
        auto l = [D newLibraryWithSource:[prelude stringByAppendingString:@(s)] options:nil error:&x];
        auto f = [l newFunctionWithName:@"go"];
        x = nil;
        auto p = f ? [D newComputePipelineStateWithFunction:f error:&x] : nil;
        if (on) answer(p != nil, "a ray tracing kernel got no pipeline");
        if (f && !p) answer(x != nil, "a ray tracing kernel failed without an error");
    }
}
// One layer is supported and checked by rate_map.mm. More have to be refused.
static void rateMapLayers() {
    answer([D supportsRasterizationRateMapWithLayerCount:1], "supportsRasterizationRateMapWithLayerCount:1");
    answer(![D supportsRasterizationRateMapWithLayerCount:2], "supportsRasterizationRateMapWithLayerCount:2");
    auto d = [MTLRasterizationRateMapDescriptor new];
    d.screenSize = S(64, 64);
    for (unsigned n = 0; n < 2; n++) {
        auto layer = [[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:S(4, 4)];
        for (unsigned i = 0; i < 4; i++) layer.horizontal[i] = @(.5), layer.vertical[i] = @(1);
        [d setLayer:layer atIndex:n];
        id<MTLRasterizationRateMap> m = [D newRasterizationRateMapWithDescriptor:d];
        answer(!m == (n == 1), n ? "a map with two layers" : "a map with one layer");
    }
}
static void noSparseTextures() {
    if ([D respondsToSelector:@selector(supportsSparseTextures)])
        answer(!((BOOL(*)(id, SEL))objc_msgSend)(D, @selector(supportsSparseTextures)), "supportsSparseTextures");
    auto size = [D sparseTileSizeWithTextureType:MTLTextureType2D pixelFormat:MTLPixelFormatRGBA8Unorm sampleCount:1];
    answer(!size.width && !size.height, "sparseTileSize is not zero");
    MTLRegion px = MTLRegionMake2D(0, 0, 100, 100), tiles[1];
    [D convertSparsePixelRegions:&px toTileRegions:tiles withTileSize:size alignmentMode:MTLSparseTextureRegionAlignmentModeOutward numRegions:1];
    [D convertSparseTileRegions:&px toPixelRegions:tiles withTileSize:size numRegions:1];
    // sparseTileSizeInBytes is a constant of Metal itself.
    auto h = [MTLHeapDescriptor new];
    h.type = MTLHeapTypeSparse;
    h.storageMode = MTLStorageModePrivate;
    h.size = 1 << 20;
    id<MTLHeap> heap = [D newHeapWithDescriptor:h];
    answer(!heap, "newHeapWithDescriptor made a sparse heap");
    auto c = [Q commandBuffer];
    id<MTLResourceStateCommandEncoder> e = [c resourceStateCommandEncoder];
    answer(!e, "resourceStateCommandEncoder");
    [e endEncoding];
    e = [c resourceStateCommandEncoderWithDescriptor:[MTLResourceStatePassDescriptor new]];
    answer(!e, "resourceStateCommandEncoderWithDescriptor");
    finish(c);
}
// driver: Apple7 has neither mesh commands in indirect command buffers.
static void noMeshLists() {
    auto l = lib(gridSource);
    auto d = meshDescriptor(l, nil, @"cells", @"show", MTLPixelFormatR32Uint, nullptr);
    d.supportIndirectCommandBuffers = YES;
    NSError *e = nil;
    answer(![D newRenderPipelineStateWithMeshDescriptor:d options:0 reflection:nil error:&e] && e, "a mesh pipeline for indirect command buffers");
    auto i = [MTLIndirectCommandBufferDescriptor new];
    i.commandTypes = MTLIndirectCommandTypeDrawMeshThreadgroups;
    i.maxMeshBufferBindCount = 2;
    answer(![D newIndirectCommandBufferWithDescriptor:i maxCommandCount:4 options:0], "an indirect command buffer for mesh draws");
}
// MetalFX decides from the GPU family. If it offers a scaler, the scaler has to work.
static void upscaler() {
    if (!dlopen("/System/Library/Frameworks/MetalFX.framework/MetalFX", RTLD_NOW)) return fail("no MetalFX");
    Class k = NSClassFromString(@"MTLFXSpatialScalerDescriptor");
    bool offered = ((BOOL(*)(id, SEL, id))objc_msgSend)(k, NSSelectorFromString(@"supportsDevice:"), D);
    Class temporal = NSClassFromString(@"MTLFXTemporalScalerDescriptor");
    bool history = ((BOOL(*)(id, SEL, id))objc_msgSend)(temporal, NSSelectorFromString(@"supportsDevice:"), D);
    printf("  spatial scaler %d, temporal scaler %d\n", offered, history);
    if (!offered) return;
    id d = [k new];
    auto set = [&](const char *name, NSUInteger v) { ((void (*)(id, SEL, NSUInteger))objc_msgSend)(d, sel_registerName(name), v); };
    set("setInputWidth:", 64), set("setInputHeight:", 64), set("setOutputWidth:", 128), set("setOutputHeight:", 128);
    set("setColorTextureFormat:", MTLPixelFormatRGBA8Unorm), set("setOutputTextureFormat:", MTLPixelFormatRGBA8Unorm);
    set("setColorProcessingMode:", 0);
    id s = ((id(*)(id, SEL, id))objc_msgSend)(d, NSSelectorFromString(@"newSpatialScalerWithDevice:"), D);
    if (!s) return fail("no spatial scaler");
    auto from = texture(MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite);
    auto to = texture(MTLPixelFormatRGBA8Unorm, 128, 128, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite, 1, 1, MTLStorageModePrivate);
    std::vector<uint32_t> px(4096, 0xff804020);
    [from replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:px.data() bytesPerRow:256];
    ((void (*)(id, SEL, id))objc_msgSend)(s, NSSelectorFromString(@"setColorTexture:"), from);
    ((void (*)(id, SEL, id))objc_msgSend)(s, NSSelectorFromString(@"setOutputTexture:"), to);
    auto out = words(128 * 128);
    auto c = [Q commandBuffer];
    ((void (*)(id, SEL, id))objc_msgSend)(s, NSSelectorFromString(@"encodeToCommandBuffer:"), c);
    auto b = [c blitCommandEncoder];
    [b copyFromTexture:to sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:S(128, 128) toBuffer:out destinationOffset:0 destinationBytesPerRow:512 destinationBytesPerImage:65536];
    [b endEncoding];
    if (!finish(c)) return;
    for (unsigned i = 0; i < 128 * 128; i++)
        for (unsigned k = 0; k < 32; k += 8)
            if (abs(int(u32(out)[i] >> k & 255) - int(0xff804020 >> k & 255)) > 2) return fail("scaled pixel %u is %08x", i, u32(out)[i]);
}

struct Case {
    const char *name;
    std::function<void()> run;
    bool driver = false;
};
int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        D = MTLCreateSystemDefaultDevice();
        Q = [D newCommandQueue];
        apple = [D supportsFamily:MTLGPUFamilyApple1];
        printf("GPU %s\n", D.name.UTF8String);
        std::vector<Case> cases = {
            {"family", family},
            {"other-families", otherFamilies, true},
            {"mesh-direct", meshDirect},
            {"mesh-object", meshObject},
            {"mesh-indirect", [] { meshIndirect(false); }},
            {"mesh-indirect-object", [] { meshIndirect(true); }},
            {"mesh-threads", [] { meshThreads(false); }},
            {"mesh-threads-object", [] { meshThreads(true); }},
            {"mesh-constants", meshConstants},
            {"mesh-optional-outputs", meshOptional},
            {"mesh-async-reflection", meshAsync},
            {"mesh-layers", [] { meshLayers(false); }},
            {"mesh-viewports", [] { meshLayers(true); }},
            {"mesh-attributes-culling", meshAttributes},
            {"mesh-limits", meshLimits},
            {"mesh-barycentric", meshBarycentric},
            {"mesh-bindless", meshBindless},
            {"mesh-subgroups", meshSubgroups},
            {"mesh-no-raster", meshNoRaster},
            {"mesh-mixed-encoders", meshMixed},
            {"mesh-recording-threads", meshThreadsRecord},
            {"mesh-parallel-encoder", meshParallel},
            {"mesh-many-objects", meshManyGroups},
            {"mesh-output-limit", meshOutputLimit, true},
            {"split-mesh", [] { splitBasic(Mesh); }},
            {"split-object", [] { splitBasic(Object); }},
            {"split-arguments", [] { splitBasic(Args); }},
            {"split-pointer", [] { splitBasic(Link); }},
            {"split-texture", [] { splitBasic(Texture); }},
            {"split-fragment", [] { splitBasic(Fragment); }, true},
            {"split-chain", splitChain},
            {"split-overwrite", splitOverwrite},
            {"split-attachments", [] { splitAttachmentSets(1); }},
            {"split-attachments-msaa", [] { splitAttachmentSets(4); }},
            {"split-one-plane", splitOnePlane},
            {"split-queries", splitQueries},
            {"split-layers", splitLayers},
            {"split-state", splitState},
            {"split-parallel", splitParallel},
            {"split-memoryless", splitMemoryless, true},
            {"parallel-tessellation", parallelTessellation},
            {"primitive-id", primitiveIds},
            {"viewports-layers", vertexViewports},
            {"atomic-float", floatAtomics},
            {"atomic-texture", textureAtomics},
            {"simd-groups", [] { groupOps(false); }},
            {"quad-groups", [] { groupOps(true); }},
            {"fragment-groups", fragmentGroups},
            {"heaps-fences", heapsAndFences},
            {"shared-events", sharedEvents},
            {"mesh-archive", archives},
            {"fast-loading", fastLoading},
            {"ray-tracing", rayTracing, true},
            {"rate-map-layers", rateMapLayers, true},
            {"no-sparse-textures", noSparseTextures, true},
            {"no-mesh-lists", noMeshLists, true},
            {"metalfx", upscaler},
        };
        unsigned total = 0, failed = 0;
        for (auto &c : cases) {
            bool wanted = argc < 2;
            for (int i = 1; i < argc; i++) wanted |= !strncmp(c.name, argv[i], strlen(argv[i]));
            if (argc > 1 && !strcmp(argv[1], "--list")) {
                puts(c.name);
                continue;
            }
            if (!wanted || (c.driver && apple)) continue;
            errors = 0;
            auto start = CFAbsoluteTimeGetCurrent();
            @autoreleasepool {
                @try {
                    c.run();
                } @catch (NSException *x) {
                    fail("exception: %s", x.reason.UTF8String);
                }
            }
            printf("%s %s (%.0f ms)\n", errors ? "FAIL" : "PASS", c.name, 1000 * (CFAbsoluteTimeGetCurrent() - start));
            total++;
            failed += errors != 0;
        }
        printf("%u cases %u failed\n", total, failed);
        return failed != 0;
    }
}
