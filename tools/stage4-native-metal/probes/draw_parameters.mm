// Fragment functions that read the parameters of their draw as buffer[flat index], and functions that return early out of
// branches, switches and loops. The second kind is checked against the same source compiled for the processor.
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <cmath>
#include <cstdio>
#include <vector>
#define BODY(...) __VA_ARGS__
#define SHAPES BODY( \
static uint early(uint x, uint k) { \
    uint r = x * 3u + k; \
    if (k == 0u) return r; \
    if ((x & 7u) == 3u) { r ^= 0x55u; if (k > 5u) return r + 1u; r += 9u; } \
    else if ((x & 7u) == 5u && k != 2u) { r += 17u; if ((x >> 4u) == k) return r * 2u; } \
    for (uint i = 0u; i < k; ++i) { r = r * 33u + i; if ((r & 31u) == 7u) return r ^ i; if ((r & 63u) == 9u) break; if (r & 1u) continue; r += x; } \
    return r + 5u; } \
static uint cases(uint x, uint k) { \
    uint r = x ^ k; \
    switch (k & 7u) { \
        case 0u: if (x > 100u) return r + 1u; r += 2u; break; \
        case 1u: r *= 3u; \
        case 2u: r += 4u; if (x & 8u) break; return r; \
        case 3u: case 5u: if (!(x & 1u) || (x & 16u)) { r += 6u; if (k & 8u) return r * 5u; } else r ^= 77u; break; \
        default: if (x & 2u) return 3u; r -= 1u; } \
    return r * 7u; } \
static uint shared_tail(uint x, uint k) { \
    uint r = 0u; \
    if (x & 1u) { if (k & 1u) { r = 1u; if (x & 32u) return 11u; } else { r = 2u; if (k & 2u) return 12u + x; } } \
    else { if (k & 4u) { r = 3u; if (x & 64u) return 13u; } else r = 4u + (x >> 3u); } \
    if (r > 2u && (x ^ k) & 2u) return r * 100u + x; \
    return early(r + x, k & 3u) + cases(x, r); })
SHAPES
#define TEXT2(...) #__VA_ARGS__
#define TEXT(...) TEXT2(__VA_ARGS__)
enum { N = 512 };
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil;
    NSString *source = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n%s\n"
        "struct P { float4 a, b; uint4 c; float2 d; float e; int f; float4 g; };\n"
        "struct V { float4 p [[position]]; uint i [[user(i)]] [[flat]]; float2 u [[user(u)]]; };\n"
        "vertex V vs(uint v [[vertex_id]], uint n [[instance_id]], constant uint2 &grid [[buffer(0)]], const device uint *index [[buffer(1)]]) {"
        "    float2 c = float2(v & 1, v >> 1), o = (float2(n %% grid.x, n / grid.x) + c) / float2(grid) * 2 - 1;"
        "    return {float4(o.x, -o.y, .5, 1), index[n], c}; }\n"
        "fragment uint4 pick(V v [[stage_in]], const device P *p [[buffer(1)]]) {"
        "    return uint4(uint(p[v.i].a.x), uint(p[v.i].b.w) + p[v.i].c.y, uint(p[v.i].d.y * 2) + uint(p[v.i].f), uint(p[v.i].g.z + p[v.i].e)); }\n"
        "fragment uint4 shapes(float4 p [[position]], constant uint &k [[buffer(0)]]) {"
        "    uint x = uint(p.x), y = uint(p.y); return uint4(early(x, y & 15), cases(x, y), shared_tail(x, y), early(y, x & 7)); }\n", TEXT(SHAPES)];
    id<MTLLibrary> l = [d newLibraryWithSource:source options:nil error:&e];
    if (!l) { printf("%s\n", e.description.UTF8String); return 1; }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint width:N height:N mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate; id<MTLTexture> t = [d newTextureWithDescriptor:td];
    id<MTLBuffer> out = [d newBufferWithLength:N * N * 16 options:0];
    int bad = 0, count = 0;
    auto check = [&](const char *name, id<MTLRenderPipelineState> pso, auto draw, auto expected) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor new];
        r.colorAttachments[0].texture = t; r.colorAttachments[0].loadAction = MTLLoadActionClear; r.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> n = [cb renderCommandEncoderWithDescriptor:r]; [n setRenderPipelineState:pso]; draw(n); [n endEncoding];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:{} sourceSize:MTLSizeMake(N, N, 1) toBuffer:out destinationOffset:0 destinationBytesPerRow:N * 16 destinationBytesPerImage:0];
        [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const simd_uint4 *v = (const simd_uint4 *)out.contents; int wrong = 0;
        for (uint32_t y = 0; y < N; ++y) for (uint32_t x = 0; x < N; ++x) wrong += !simd_all(v[y * N + x] == expected(x, y));
        ++count; bad += wrong || cb.error; printf("%s %s: %d wrong\n", wrong || cb.error ? "FAIL" : "PASS", name, wrong); };
    auto pipeline = [&](NSString *f) { MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new]; p.vertexFunction = [l newFunctionWithName:@"vs"];
        p.fragmentFunction = [l newFunctionWithName:f]; p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Uint;
        id<MTLRenderPipelineState> s = [d newRenderPipelineStateWithDescriptor:p error:&e]; if (!s) printf("%s\n", e.description.UTF8String); return s; };
    struct P { simd_float4 a, b; simd_uint4 c; simd_float2 d; float e; int f; simd_float4 g; };
    const uint32_t elements = 9000; // some past the largest constant buffer
    id<MTLBuffer> params = [d newBufferWithLength:sizeof(P) * (elements + 4) options:0];
    P *p = (P *)params.contents;
    for (uint32_t i = 0; i < elements + 4; ++i) p[i] = {{float(i), 1, 2, 3}, {0, 0, 0, float(i % 251)}, {9, i * 7, 9, 9}, {1, float(i % 97)}, float(i & 15), int(i * 3), {0, 0, float(i % 1021), 0}};
    auto value = [&](uint32_t i) { return simd_uint4{i, i % 251 + i * 7, i % 97 * 2 + i * 3, i % 1021 + (i & 15)}; };
    id<MTLRenderPipelineState> pick = pipeline(@"pick");
    const struct { const char *name; uint32_t grid, first, step; } cases_[] = {
        {"one index for the target", 1, 5, 0}, {"index far into the buffer", 1, 8999, 0}, {"index around the limit", 2, 5459, 1},
        {"a few draws", 4, 0, 3}, {"small rectangles, several in a wave", 128, 1, 0}, {"rectangles of 2x2", 256, 0, 1}};
    for (const auto &c : cases_) for (uint32_t skip : {0u, 3u}) {
        std::vector<uint32_t> index(c.grid * c.grid);
        for (uint32_t i = 0; i < index.size(); ++i) index[i] = c.step || c.grid < 100 ? (c.first + i * c.step) % elements : (i * 2654435761u >> 7) % elements;
        id<MTLBuffer> ib = [d newBufferWithBytes:index.data() length:index.size() * 4 options:0];
        const uint32_t cell = N / c.grid; char name[90]; snprintf(name, sizeof name, "%s, buffer offset %u", c.name, skip);
        check(name, pick, [&](id<MTLRenderCommandEncoder> n) { simd_uint2 g = {c.grid, c.grid}; [n setVertexBytes:&g length:8 atIndex:0]; [n setVertexBuffer:ib offset:0 atIndex:1];
            [n setFragmentBuffer:params offset:skip * sizeof(P) atIndex:1]; [n drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:index.size()]; },
            [&](uint32_t x, uint32_t y) { return value(index[y / cell * c.grid + x / cell] + skip); });
    }
    const uint32_t zero = 0; simd_uint2 one = {1, 1};
    check("early returns, switches and loops", pipeline(@"shapes"), [&](id<MTLRenderCommandEncoder> n) { [n setVertexBytes:&one length:8 atIndex:0]; [n setVertexBytes:&zero length:4 atIndex:1];
        [n setFragmentBytes:&zero length:4 atIndex:0]; [n drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4]; },
        [&](uint32_t x, uint32_t y) { return simd_uint4{early(x, y & 15), cases(x, y), shared_tail(x, y), early(y, x & 7)}; });
    printf("%d of %d passed\n", count - bad, count); return bad != 0;
} }
