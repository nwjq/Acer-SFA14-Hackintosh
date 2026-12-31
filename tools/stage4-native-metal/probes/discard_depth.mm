// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -O2 -fobjc-arc discard_depth.mm -framework Foundation -framework Metal -o discard_depth
// ./discard_depth [check] [first seed] [count] [group]    random draws compared with an exact CPU model
// ./discard_depth time [width height]                     cost of hidden layers with and without discard
//
// A fragment that a shader discards must write neither depth nor stencil nor count in a query, and a hidden fragment
// that writes memory must still run. Drivers choose between early and late depth tests by those rules, so every group
// mixes the kinds of shaders that need a different choice.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
struct Rng {
    uint64_t s;
    uint32_t n() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t)(s >> 16);
    }
    int r(int a, int b) { return a + (int)(n() % (uint32_t)(b - a + 1)); }
    bool p(int pct) { return (int)(n() % 100) < pct; }
};
struct Args {
    float box[4], color[4];
    float z, dz;
    uint32_t seed, index;
};
enum Kind { Plain, Discard, Coverage, Mask, Sample, SampleDiscard, Memory, MemoryDiscard, Image, Depth, DepthDiscard, NeverDiscard };
static const char *names[] = {"plain", "discards", "covers", "masks", "sampled", "sampled_discards", "counts",
                              "counts_discards", "draws_image", "moves", "moves_discards", "never_discards"};
static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct A { float4 box, color; float z, dz; uint seed, index; };
vertex float4 vs(uint i [[vertex_id]], constant A &a [[buffer(0)]]) {
    return float4((i & 1) ? a.box.z : a.box.x, (i & 2) ? a.box.w : a.box.y, a.z, 1);
}
static uint pattern(float4 p, uint seed) { uint2 q = uint2(p.xy); return (q.x * 3 + q.y * 5 + (q.x / 9) * (q.y / 7) + seed) % 7; }
fragment float4 plain(constant A &a [[buffer(0)]]) { return a.color; }
fragment float4 discards(float4 p [[position]], constant A &a [[buffer(0)]]) {
    if (pattern(p, a.seed) < 3) discard_fragment();
    return a.color;
}
fragment float4 covers(float4 p [[position]], constant A &a [[buffer(0)]]) {
    return float4(a.color.rgb, pattern(p, a.seed) < 3 ? 0 : 1);
}
// Never true, which only the driver's own optimizer finds out.
fragment float4 never_discards(float4 p [[position]], constant A &a [[buffer(0)]]) {
    if (saturate(a.color.a * p.x) < 0) discard_fragment();
    return a.color;
}
struct M { float4 c [[color(0)]]; uint m [[sample_mask]]; };
fragment M masks(float4 p [[position]], constant A &a [[buffer(0)]]) { return {a.color, pattern(p, a.seed) * 2 + 1}; }
fragment float4 sampled(constant A &a [[buffer(0)]], uint s [[sample_id]]) {
    return float4(a.color.r, s * 20 / 255., a.color.ba);
}
fragment float4 sampled_discards(float4 p [[position]], constant A &a [[buffer(0)]], uint s [[sample_id]]) {
    if (pattern(p, a.seed + s) < 3) discard_fragment();
    return float4(a.color.r, s * 20 / 255., a.color.ba);
}
fragment float4 counts(constant A &a [[buffer(0)]], device atomic_uint *n [[buffer(1)]]) {
    atomic_fetch_add_explicit(n + a.index, 1, memory_order_relaxed);
    return a.color;
}
fragment float4 counts_discards(float4 p [[position]], constant A &a [[buffer(0)]], device atomic_uint *n [[buffer(1)]]) {
    atomic_fetch_add_explicit(n + a.index, 1, memory_order_relaxed);
    if (pattern(p, a.seed) < 3) discard_fragment();
    return a.color;
}
fragment float4 draws_image(float4 p [[position]], constant A &a [[buffer(0)]], texture2d<uint, access::write> t [[texture(0)]]) {
    t.write(a.index + 1, uint2(p.xy));
    return a.color;
}
struct Z { float4 c [[color(0)]]; float z [[depth(any)]]; };
fragment Z moves(float4 p [[position]], constant A &a [[buffer(0)]]) {
    return {a.color, pattern(p, a.seed) < 3 ? a.z + a.dz : a.z};
}
fragment Z moves_discards(float4 p [[position]], constant A &a [[buffer(0)]]) {
    uint n = pattern(p, a.seed);
    if (n == 6) discard_fragment();
    return {a.color, n < 3 ? a.z + a.dz : a.z};
}
kernel void read1(texture2d<float> c [[texture(0)]], depth2d<float> z [[texture(1)]], device uint *oc [[buffer(0)]],
                  device float *oz [[buffer(1)]], constant uint &hasZ [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * c.get_width() + p.x;
    oc[i] = pack_float_to_unorm4x8(c.read(p));
    if (hasZ) oz[i] = z.read(p);
}
kernel void read4(texture2d_ms<float> c [[texture(0)]], depth2d_ms<float> z [[texture(1)]], device uint *oc [[buffer(0)]],
                  device float *oz [[buffer(1)]], constant uint &hasZ [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    for (uint s = 0; s < 4; s++) {
        uint i = (p.y * c.get_width() + p.x) * 4 + s;
        oc[i] = pack_float_to_unorm4x8(c.read(p, s));
        if (hasZ) oz[i] = z.read(p, s);
    }
}
)";
static uint32_t pattern(int x, int y, uint32_t seed) {
    return (uint32_t(x) * 3 + uint32_t(y) * 5 + uint32_t(x / 9) * uint32_t(y / 7) + seed) % 7;
}
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
[[noreturn]] static void die(const char *what, NSError *e = nil) {
    printf("FAIL %s %s\n", what, e ? e.description.UTF8String : "");
    exit(1);
}
static id<MTLRenderPipelineState> pipeline(Kind kind, unsigned samples, MTLPixelFormat zf) {
    static std::map<std::tuple<int, unsigned, unsigned>, id<MTLRenderPipelineState>> cache;
    auto &p = cache[{kind, samples, (unsigned)zf}];
    if (p) return p;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vs"];
    d.fragmentFunction = [lib newFunctionWithName:@(names[kind])];
    NSError *e = nil;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.depthAttachmentPixelFormat = zf;
    if (zf == MTLPixelFormatDepth32Float_Stencil8) d.stencilAttachmentPixelFormat = zf;
    d.rasterSampleCount = samples;
    d.alphaToCoverageEnabled = kind == Coverage;
    p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) die(names[kind], e);
    return p;
}
static id<MTLTexture> target(MTLPixelFormat f, int w, int h, unsigned samples, MTLTextureUsage extra = 0) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | extra;
    if (samples > 1) {
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = samples;
    }
    auto t = [dev newTextureWithDescriptor:d];
    if (!t) die("texture");
    return t;
}
struct Draw {
    Kind kind;
    int x0, y0, x1, y1;
    float z, dz;
    uint32_t seed, color;
    MTLCompareFunction zf;
    bool zw, set; // set: a depth state is set at all
    bool stencil;
    MTLCompareFunction sf;
    MTLStencilOperation ops[3]; // stencil fail, depth fail, pass
    uint32_t ref, wmask;
    int query; // 0 off, 1 boolean, 2 counting
};
enum { Reverse = 1, AnyCompare = 2, Stencil = 4, Query = 8, Huge = 16 };
struct Group {
    const char *name;
    unsigned samples, features;
    std::vector<Kind> kinds;
};
static const std::vector<Group> groups = {
    {"discard", 1, 0, {Plain, Discard}},
    {"discard_greater", 1, Reverse, {Plain, Discard}},
    {"discard_any_compare", 1, AnyCompare, {Plain, Discard}},
    {"stencil", 1, Stencil, {Plain, Discard}},
    {"query", 1, Query | AnyCompare, {Plain, Discard}},
    {"query_stencil", 1, Query | Stencil | AnyCompare, {Plain, Discard}},
    {"large_target", 1, Huge, {Plain, Discard}},
    {"alpha_to_coverage", 4, 0, {Plain, Coverage}},
    {"alpha_to_coverage_query", 4, Query | Stencil, {Plain, Coverage}},
    {"discard_4x", 4, 0, {Plain, Discard, Mask}},
    {"discard_4x_query", 4, Query | Stencil | AnyCompare, {Plain, Discard, Mask}},
    {"per_sample", 4, 0, {Plain, Sample, SampleDiscard}},
    {"per_sample_query", 4, Query | Stencil, {Plain, Sample, SampleDiscard}},
    {"memory", 1, 0, {Plain, Discard, Memory, MemoryDiscard, Image}},
    {"memory_4x", 4, Query, {Plain, Discard, Memory, MemoryDiscard}},
    {"moved_depth", 1, 0, {Plain, Discard, Depth, DepthDiscard, NeverDiscard}},
    {"all", 1, Query | Stencil | AnyCompare, {Plain, Discard, Memory, MemoryDiscard, Depth, DepthDiscard}},
    {"all_4x", 4, Query | Stencil | AnyCompare,
     {Plain, Discard, Coverage, Mask, Sample, SampleDiscard, Memory, MemoryDiscard, Depth, DepthDiscard}},
};
static bool passes(MTLCompareFunction f, float a, float b) {
    switch (f) {
        case MTLCompareFunctionNever: return false;
        case MTLCompareFunctionLess: return a < b;
        case MTLCompareFunctionEqual: return a == b;
        case MTLCompareFunctionLessEqual: return a <= b;
        case MTLCompareFunctionGreater: return a > b;
        case MTLCompareFunctionNotEqual: return a != b;
        case MTLCompareFunctionGreaterEqual: return a >= b;
        default: return true;
    }
}
static uint8_t apply(MTLStencilOperation op, uint8_t v, uint8_t ref) {
    switch (op) {
        case MTLStencilOperationZero: return 0;
        case MTLStencilOperationReplace: return ref;
        case MTLStencilOperationIncrementClamp: return v == 255 ? 255 : v + 1;
        case MTLStencilOperationInvert: return ~v;
        default: return v;
    }
}
struct Model {
    int w, h;
    unsigned samples;
    std::vector<uint32_t> color;
    std::vector<float> depth;
    std::vector<uint8_t> stencil;
    std::vector<uint32_t> image;
    std::vector<uint64_t> counts, queries;
};
static void draw(Model &m, const Draw &d, unsigned index) {
    for (int y = d.y0; y < d.y1; y++)
        for (int x = d.x0; x < d.x1; x++) {
            const uint32_t n = pattern(x, y, d.seed);
            uint32_t cover = m.samples == 1 ? 1 : 15;
            float z = d.z;
            if (d.kind == Discard || d.kind == Coverage || d.kind == MemoryDiscard) cover = n < 3 ? 0 : cover;
            if (d.kind == Mask) cover &= n * 2 + 1;
            if (d.kind == SampleDiscard)
                for (unsigned s = 0; s < m.samples; s++)
                    if (pattern(x, y, d.seed + s) < 3) cover &= ~(1u << s);
            if (d.kind == Depth || d.kind == DepthDiscard) z = n < 3 ? d.z + d.dz : d.z;
            if (d.kind == DepthDiscard && n == 6) cover = 0;
            if (d.kind == Memory || d.kind == MemoryDiscard) m.counts[index]++;
            if (d.kind == Image) m.image[y * m.w + x] = index + 1;
            for (unsigned s = 0; s < m.samples; s++) {
                if (!(cover >> s & 1)) continue;
                const size_t i = (size_t(y) * m.w + x) * m.samples + s;
                const bool zpass = passes(d.zf, z, m.depth[i]);
                if (d.stencil) {
                    const uint8_t old = m.stencil[i];
                    const bool spass = passes(d.sf, d.ref & 255, old);
                    const uint8_t v = apply(d.ops[!spass ? 0 : !zpass ? 1 : 2], old, d.ref);
                    m.stencil[i] = (old & ~d.wmask) | (v & d.wmask);
                    if (!spass) continue;
                }
                if (!zpass) continue;
                if (d.zw) m.depth[i] = z;
                uint32_t c = d.color;
                if (d.kind == Sample || d.kind == SampleDiscard) c = (c & ~0xff00u) | (s * 20) << 8;
                m.color[i] = c;
                if (d.query) m.queries[index]++;
            }
        }
}
static MTLCompareFunction anyCompare(Rng &r) { return (MTLCompareFunction)r.r(0, 7); }
static Draw random(Rng &r, const Group &g, int w, int h, unsigned index, bool image) {
    Draw d{};
    do d.kind = g.kinds[r.r(0, (int)g.kinds.size() - 1)];
    while (d.kind == Image && image);
    if (index && r.p(25)) {
        d.x1 = w, d.y1 = h;
    } else {
        int a = r.r(0, w - 1), b = r.r(0, h - 1);
        d.x0 = a, d.y0 = b;
        d.x1 = std::min(w, a + r.r(4, w)), d.y1 = std::min(h, b + r.r(4, h));
    }
    d.z = r.r(2, 60) / 64.f;
    d.dz = r.r(-2, 3) / 64.f;
    d.seed = r.r(0, 6);
    d.color = (index + 1) | r.r(0, 255) << 8 | r.r(0, 255) << 16 | 255u << 24;
    const bool rev = g.features & Reverse;
    d.zf = rev ? (r.p(70) ? MTLCompareFunctionGreater : MTLCompareFunctionGreaterEqual)
               : (r.p(70) ? MTLCompareFunctionLess : MTLCompareFunctionLessEqual);
    if ((g.features & AnyCompare) && r.p(30)) d.zf = anyCompare(r);
    d.zw = r.p(65);
    if ((g.features & Stencil) && r.p(60)) {
        const MTLStencilOperation ops[] = {MTLStencilOperationKeep, MTLStencilOperationKeep, MTLStencilOperationZero,
                                           MTLStencilOperationReplace, MTLStencilOperationIncrementClamp,
                                           MTLStencilOperationInvert};
        d.stencil = true;
        d.sf = r.p(50) ? MTLCompareFunctionAlways : anyCompare(r);
        const bool onlyPass = r.p(50);
        for (int i = 0; i < 3; i++) d.ops[i] = onlyPass && i < 2 ? MTLStencilOperationKeep : ops[r.r(0, 5)];
        d.ref = r.r(0, 3);
        d.wmask = r.p(20) ? 0 : 255;
    }
    if ((g.features & Query) && r.p(60)) d.query = r.r(1, 2);
    return d;
}
static id<MTLDepthStencilState> state(const Draw &d) {
    auto s = [MTLDepthStencilDescriptor new];
    s.depthCompareFunction = d.zf;
    s.depthWriteEnabled = d.zw;
    if (d.stencil) {
        auto f = [MTLStencilDescriptor new];
        f.stencilCompareFunction = d.sf;
        f.stencilFailureOperation = d.ops[0];
        f.depthFailureOperation = d.ops[1];
        f.depthStencilPassOperation = d.ops[2];
        f.writeMask = d.wmask;
        s.frontFaceStencil = s.backFaceStencil = f;
    }
    return [dev newDepthStencilStateWithDescriptor:s];
}
static bool check(const Group &g, uint64_t seed) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 1};
    for (int i = 0; i < 4; i++) r.n();
    const bool huge = g.features & Huge, large = huge || seed % 4 == 3; // enough tiles to leave tile memory
    int w = large ? r.r(900, 1300) : r.r(40, 200), h = large ? r.r(700, 1000) : r.r(40, 160);
    if (huge) w = seed % 2 ? 4096 : 3840, h = seed % 2 ? 4096 : 2160;
    const unsigned n = large ? r.r(17, 24) : r.r(4, 24), S = g.samples;
    MTLPixelFormat zf = (g.features & Stencil) || r.p(30) ? MTLPixelFormatDepth32Float_Stencil8
                        : r.p(25)                         ? MTLPixelFormatDepth16Unorm
                                                          : MTLPixelFormatDepth32Float;
    const bool hasS = zf == MTLPixelFormatDepth32Float_Stencil8;
    const bool keepZ = r.p(60); // a transient depth buffer renders in tile memory
    const unsigned split = keepZ && r.p(40) ? r.r(1, n - 1) : n; // the second pass loads what the first one stored
    const float clear = g.features & Reverse ? 0.f : 1.f;
    std::vector<Draw> draws;
    bool image = false;
    for (unsigned i = 0; i < n; i++) {
        draws.push_back(random(r, g, w, h, i, image));
        image |= draws.back().kind == Image;
    }
    Model m{w, h, S, std::vector<uint32_t>(size_t(w) * h * S), std::vector<float>(size_t(w) * h * S, clear),
            std::vector<uint8_t>(size_t(w) * h * S, 1), std::vector<uint32_t>(size_t(w) * h),
            std::vector<uint64_t>(n), std::vector<uint64_t>(n)};
    for (unsigned i = 0; i < n; i++) draw(m, draws[i], i);

    auto color = target(MTLPixelFormatRGBA8Unorm, w, h, S), depth = target(zf, w, h, S);
    auto imageDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:w height:h mipmapped:NO];
    imageDesc.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    imageDesc.storageMode = MTLStorageModeShared;
    auto img = [dev newTextureWithDescriptor:imageDesc];
    std::vector<uint32_t> zero(size_t(w) * h);
    [img replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:zero.data() bytesPerRow:w * 4];
    auto counts = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    auto queries = [dev newBufferWithLength:n * 8 options:MTLResourceStorageModeShared];
    memset(counts.contents, 0, n * 4);
    memset(queries.contents, 0, n * 8);
    auto cb = [queue commandBuffer];
    for (unsigned first = 0; first < n;) {
        const unsigned end = first < split ? split : n;
        auto p = [MTLRenderPassDescriptor renderPassDescriptor];
        p.colorAttachments[0].texture = color;
        p.colorAttachments[0].loadAction = first ? MTLLoadActionLoad : MTLLoadActionClear;
        p.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
        p.colorAttachments[0].storeAction = MTLStoreActionStore;
        p.depthAttachment.texture = depth;
        p.depthAttachment.clearDepth = clear;
        p.depthAttachment.loadAction = first ? MTLLoadActionLoad : MTLLoadActionClear;
        p.depthAttachment.storeAction = keepZ ? MTLStoreActionStore : MTLStoreActionDontCare;
        if (hasS) {
            p.stencilAttachment.texture = depth;
            p.stencilAttachment.clearStencil = 1;
            p.stencilAttachment.loadAction = p.depthAttachment.loadAction;
            p.stencilAttachment.storeAction = p.depthAttachment.storeAction;
        }
        if (g.features & Query) p.visibilityResultBuffer = queries;
        auto e = [cb renderCommandEncoderWithDescriptor:p];
        for (unsigned i = first; i < end; i++) {
            const Draw &d = draws[i];
            Args a{{d.x0 * 2.f / w - 1, 1 - d.y0 * 2.f / h, d.x1 * 2.f / w - 1, 1 - d.y1 * 2.f / h}, {}, d.z, d.dz, d.seed, i};
            for (int c = 0; c < 4; c++) a.color[c] = (d.color >> 8 * c & 255) / 255.f;
            [e setRenderPipelineState:pipeline(d.kind, S, zf)];
            [e setDepthStencilState:state(d)];
            [e setStencilReferenceValue:d.ref];
            [e setVertexBytes:&a length:sizeof a atIndex:0];
            [e setFragmentBytes:&a length:sizeof a atIndex:0];
            [e setFragmentBuffer:counts offset:0 atIndex:1];
            [e setFragmentTexture:img atIndex:0];
            if (g.features & Query)
                [e setVisibilityResultMode:(MTLVisibilityResultMode)d.query offset:d.query ? i * 8 : 0];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
        [e endEncoding];
        first = end;
    }
    auto oc = [dev newBufferWithLength:size_t(w) * h * S * 4 options:MTLResourceStorageModeShared];
    auto oz = [dev newBufferWithLength:size_t(w) * h * S * 4 options:MTLResourceStorageModeShared];
    static id<MTLComputePipelineState> readers[2];
    auto &reader = readers[S > 1];
    if (!reader) {
        NSError *err = nil;
        reader = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:S > 1 ? @"read4" : @"read1"] error:&err];
        if (!reader) die("reader", err);
    }
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:reader];
    [e setTexture:color atIndex:0];
    [e setTexture:depth atIndex:1];
    [e setBuffer:oc offset:0 atIndex:0];
    [e setBuffer:oz offset:0 atIndex:1];
    uint32_t hasZ = keepZ;
    [e setBytes:&hasZ length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    id<MTLBuffer> os = nil;
    if (hasS && keepZ && S == 1) {
        os = [dev newBufferWithLength:size_t(w) * h options:MTLResourceStorageModeShared];
        auto b = [cb blitCommandEncoder];
        [b copyFromTexture:depth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                         sourceSize:MTLSizeMake(w, h, 1) toBuffer:os destinationOffset:0 destinationBytesPerRow:w
             destinationBytesPerImage:size_t(w) * h options:MTLBlitOptionStencilFromDepthStencil];
        [b endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer", cb.error);

    size_t badC = 0, badZ = 0, badS = 0, badN = 0, badQ = 0, badI = 0, at = 0;
    auto gc = (const uint32_t *)oc.contents;
    auto gz = (const float *)oz.contents;
    for (size_t i = 0; i < m.color.size(); i++) {
        const bool c = gc[i] != m.color[i], z = keepZ && std::fabs(gz[i] - m.depth[i]) > 1e-4;
        if ((c || z) && !badC && !badZ) at = i;
        badC += c;
        badZ += z;
        if (os) badS += ((const uint8_t *)os.contents)[i] != m.stencil[i];
    }
    [img getBytes:zero.data() bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    for (size_t i = 0; i < zero.size(); i++) badI += zero[i] != m.image[i];
    for (unsigned i = 0; i < n; i++) {
        const uint64_t c = ((const uint32_t *)counts.contents)[i], q = ((const uint64_t *)queries.contents)[i];
        // With 4 samples both triangles of a rectangle may run in the pixels of their common edge.
        const uint64_t twice = S > 1 && m.counts[i] ? draws[i].x1 - draws[i].x0 + draws[i].y1 - draws[i].y0 : 0;
        const bool bc = c < m.counts[i] || c > m.counts[i] + twice;
        const bool bq = draws[i].query == 2 ? q != m.queries[i] : draws[i].query && !q != !m.queries[i];
        if ((bc || bq) && getenv("LOG"))
            printf("  draw %u %s: runs %llu, expected %llu, query mode %d %llu, expected %llu\n", i, names[draws[i].kind], c,
                   m.counts[i], draws[i].query, q, m.queries[i]);
        badN += bc;
        badQ += bq;
    }
    if (!(badC | badZ | badS | badN | badQ | badI)) return true;
    const size_t px = at / S;
    printf("  %s seed %llu %dx%d format %lu %u draws split %u stored %d: wrong color %zu depth %zu stencil %zu runs %zu "
           "queries %zu image %zu, first at %zu,%zu sample %zu color %08x/%08x depth %g/%g\n",
           g.name, seed, w, h, (unsigned long)zf, n, split, keepZ, badC, badZ, badS, badN, badQ, badI, px % w, px / w,
           at % S, gc[at], m.color[at], keepZ ? gz[at] : 0.f, m.depth[at]);
    if (getenv("LOG"))
        for (unsigned i = 0; i < n; i++) {
            const Draw &d = draws[i];
            printf("  %2u %-16s [%d,%d %d,%d] z %g%+g compare %lu write %d stencil %d (%lu: %lu %lu %lu ref %u mask %u) query %d\n",
                   i, names[d.kind], d.x0, d.y0, d.x1, d.y1, d.z, d.dz, (unsigned long)d.zf, d.zw, d.stencil,
                   (unsigned long)d.sf, (unsigned long)d.ops[0], (unsigned long)d.ops[1], (unsigned long)d.ops[2], d.ref,
                   d.wmask, d.query);
        }
    return false;
}
static double cost(int w, int h, unsigned samples, MTLPixelFormat zf, const std::vector<std::pair<Kind, float>> &layers, bool corner) {
    auto color = target(MTLPixelFormatRGBA8Unorm, w, h, samples), depth = target(zf, w, h, samples);
    double best = 1e9;
    for (int run = 0; run < 3; run++) {
        auto cb = [queue commandBuffer];
        auto p = [MTLRenderPassDescriptor renderPassDescriptor];
        p.colorAttachments[0].texture = color;
        p.colorAttachments[0].loadAction = MTLLoadActionClear;
        p.colorAttachments[0].storeAction = MTLStoreActionStore;
        p.depthAttachment.texture = depth;
        p.depthAttachment.loadAction = MTLLoadActionClear;
        p.depthAttachment.storeAction = MTLStoreActionStore;
        if (zf == MTLPixelFormatDepth32Float_Stencil8) {
            p.stencilAttachment.texture = depth;
            p.stencilAttachment.loadAction = MTLLoadActionClear;
            p.stencilAttachment.storeAction = MTLStoreActionStore;
        }
        auto e = [cb renderCommandEncoderWithDescriptor:p];
        Draw s{};
        s.zf = MTLCompareFunctionLess;
        s.zw = true;
        [e setDepthStencilState:state(s)];
        auto put = [&](Kind k, float z, float right, float bottom) {
            Args a{{-1, 1, right, bottom}, {.2f, .4f, .6f, 1}, z, 0, 0, 0};
            [e setRenderPipelineState:pipeline(k, samples, zf)];
            [e setVertexBytes:&a length:sizeof a atIndex:0];
            [e setFragmentBytes:&a length:sizeof a atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        };
        if (corner) put(Discard, .05f, 16.f / w - 1, 1 - 16.f / h);
        for (auto [k, z] : layers) put(k, z, 1, -1);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer", cb.error);
        best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
    }
    return best;
}
static void times(int w, int h, MTLPixelFormat zf) {
    using Layers = std::vector<std::pair<Kind, float>>;
    auto hidden = [](Kind k) {
        Layers l{{Plain, .1f}};
        for (int i = 0; i < 16; i++) l.push_back({k, .5f + i * .01f});
        return l;
    };
    auto visible = [](Kind k) {
        Layers l;
        for (int i = 0; i < 16; i++) l.push_back({k, .9f - i * .01f});
        return l;
    };
    // In turns, because the clock rises during the first ones.
    std::vector<double> ms[6];
    for (int round = 0; round < 6; round++) {
        const double now[] = {cost(w, h, 1, zf, hidden(Plain), false), cost(w, h, 1, zf, hidden(Discard), false),
                              cost(w, h, 1, zf, hidden(Plain), true), cost(w, h, 1, zf, visible(Plain), false),
                              cost(w, h, 1, zf, visible(Discard), false),
                              cost(w, h, 1, zf, visible(NeverDiscard), false)};
        if (round)
            for (int i = 0; i < 6; i++) ms[i].push_back(now[i]);
    }
    for (auto &v : ms) std::sort(v.begin(), v.end());
    printf("%dx%d format %lu, 16 layers, ms: hidden plain %.2f, hidden discard %.2f, plain after an 8x8 discard %.2f, "
           "visible plain %.2f, visible discard %.2f, visible discard compiled out %.2f\n",
           w, h, (unsigned long)zf, ms[0][2], ms[1][2], ms[2][2], ms[3][2], ms[4][2], ms[5][2]);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *e = nil;
        lib = [dev newLibraryWithSource:source options:nil error:&e];
        if (!lib) die("library", e);
        if (argc > 1 && !strcmp(argv[1], "time")) {
            if (argc > 3) {
                times(atoi(argv[2]), atoi(argv[3]), MTLPixelFormatDepth32Float);
                return 0;
            }
            times(1920, 1200, MTLPixelFormatDepth32Float_Stencil8);
            times(3840, 2160, MTLPixelFormatDepth32Float);
            times(4096, 4096, MTLPixelFormatDepth32Float);
            return 0;
        }
        const uint64_t first = argc > 2 ? strtoull(argv[2], nullptr, 0) : 0, count = argc > 3 ? strtoull(argv[3], nullptr, 0) : 12;
        unsigned failed = 0;
        for (auto &g : groups) {
            if (argc > 4 && strcmp(argv[4], g.name)) continue;
            unsigned bad = 0;
            const uint64_t cases = g.features & Huge ? std::min<uint64_t>(count, 2) : count;
            for (uint64_t s = first; s < first + cases; s++)
                @autoreleasepool {
                    bad += !check(g, s);
                }
            printf("%s %s: %u of %llu cases wrong\n", bad ? "FAIL" : "PASS", g.name, bad, cases);
            failed += bad != 0;
        }
        printf("%s discard_depth\n", failed ? "FAIL" : "PASS");
        return failed != 0;
    }
}
