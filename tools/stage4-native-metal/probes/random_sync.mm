// SPDX-License-Identifier: MIT
// ./random_sync [seeds] [first seed]
//
// Finds waits that are missing between commands that depend on each other. Random command buffers write four buffers
// with kernels, fragments, a render target, fills and runs of small and large copies. The ranges of a run are apart,
// overlap, or chain from one copy to the next. All bytes are compared with the same commands on the CPU. A second part
// draws random numbers of triangles that read the color they replace, mostly one at a time.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
kernel void put(device uint *d [[buffer(0)]], constant uint &salt [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i] = salt + 3 * i; }
kernel void mixIn(device const uint *s [[buffer(0)]], device uint *d [[buffer(1)]], constant uint &salt [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) { d[i] = d[i] * 5 + s[i] + salt; }
struct Out { float4 p [[position]]; uint id [[flat]]; };
vertex Out all(uint v [[vertex_id]], uint n [[instance_id]], constant uint &id [[buffer(0)]]) {
    const float2 c = float2((v % 3 << 1) & 2, v % 3 & 2);
    return {float4(c * 2 - 1, 0, 1), id + v / 3 + n};
}
fragment void store(float4 p [[position]], device uint *d [[buffer(0)]], constant uint2 &a [[buffer(1)]]) {
    const uint2 c = uint2(p.xy);
    d[c.y * 64 + c.x] = a.x + 7 * (c.y * 64 + c.x);
}
fragment uint paint(float4 p [[position]], device const uint *s [[buffer(0)]]) { const uint2 c = uint2(p.xy); return s[c.y * 64 + c.x] + 11; }
fragment float4 fetch(Out in [[stage_in]], float4 d [[color(0)]]) { return float4((uint4(round(d * 255)) * 3 + in.id) % 251) / 255; }
fragment float4 plain(Out in [[stage_in]]) { return float4(in.id % 251) / 255; })";

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static constexpr uint32_t kWords = 32768, kBuffers = 4;

static id<MTLRenderPipelineState> pipeline(NSString *fragment, MTLPixelFormat format) {
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"all"];
    d.fragmentFunction = [library newFunctionWithName:fragment];
    d.colorAttachments[0].pixelFormat = format;
    if ([fragment isEqual:@"store"]) d.colorAttachments[0].writeMask = 0;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) printf("%s: %s\n", fragment.UTF8String, e.localizedDescription.UTF8String), exit(2);
    return p;
}
static id<MTLComputePipelineState> kernel(NSString *name) {
    NSError *e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&e];
    if (!p) printf("%s: %s\n", name.UTF8String, e.localizedDescription.UTF8String), exit(2);
    return p;
}

static bool buffers(uint32_t seed) {
    static id<MTLComputePipelineState> put = kernel(@"put"), mixIn = kernel(@"mixIn");
    static id<MTLRenderPipelineState> store = pipeline(@"store", MTLPixelFormatR32Uint), paint = pipeline(@"paint", MTLPixelFormatR32Uint);
    static id<MTLTexture> target = [] {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:64 height:64 mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModePrivate;
        return [dev newTextureWithDescriptor:d];
    }();
    std::mt19937 rng(seed);
    auto pick = [&](uint32_t n) { return uint32_t(rng() % n); };
    id<MTLBuffer> b[kBuffers];
    std::vector<uint32_t> want[kBuffers];
    // Half of the time two of them share a heap, which the driver tracks by ranges.
    id<MTLHeap> heap = nil;
    if (seed & 1) {
        auto h = [MTLHeapDescriptor new];
        h.size = kWords * 4 * 4;
        h.storageMode = MTLStorageModeShared;
        h.hazardTrackingMode = MTLHazardTrackingModeTracked;
        heap = [dev newHeapWithDescriptor:h];
    }
    for (uint32_t i = 0; i < kBuffers; ++i) {
        b[i] = heap && i < 2 ? [heap newBufferWithLength:kWords * 4 options:MTLResourceStorageModeShared]
                             : [dev newBufferWithLength:kWords * 4 options:MTLResourceStorageModeShared];
        if (!b[i]) return printf("no buffer\n"), false;
        want[i].resize(kWords);
        for (auto &w : want[i]) w = rng();
        memcpy(b[i].contents, want[i].data(), kWords * 4);
    }
    std::string log;
    char line[160];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> compute = nil;
    id<MTLBlitCommandEncoder> blit = nil;
    auto end = [&] { [compute endEncoding]; [blit endEncoding]; compute = nil; blit = nil; };
    auto asBlit = [&] { if (!blit) { end(); blit = [cb blitCommandEncoder]; } };
    auto copy = [&](uint32_t s, uint32_t from, uint32_t d, uint32_t to, uint32_t n) {
        if (from >= kWords || to >= kWords) return;
        n = std::min({n, kWords - from, kWords - to});
        if (!n || (s == d && from < to + n && to < from + n)) return;
        [blit copyFromBuffer:b[s] sourceOffset:from * 4 toBuffer:b[d] destinationOffset:to * 4 size:n * 4];
        std::copy_n(want[s].begin() + from, n, want[d].begin() + to);
        snprintf(line, sizeof line, "  copy %u[%u] -> %u[%u] words %u\n", s, from, d, to, n), log += line;
    };
    const uint32_t steps = 6 + pick(20);
    for (uint32_t step = 0; step < steps; ++step) {
        const uint32_t s = pick(kBuffers), d = pick(kBuffers), salt = rng();
        // Most ranges start near each other, so that they often overlap.
        const uint32_t from = pick(3) ? pick(3000) : pick(kWords - 5000), to = pick(3) ? pick(3000) : pick(kWords - 5000);
        const uint32_t count = 1 + (pick(2) ? pick(40) : pick(4096));
        switch (pick(8)) {
            case 0: case 1: {
                if (!compute) { end(); compute = [cb computeCommandEncoder]; }
                const bool two = pick(2) && s != d;
                [compute setComputePipelineState:two ? mixIn : put];
                if (two) [compute setBuffer:b[s] offset:from * 4 atIndex:0];
                [compute setBuffer:b[d] offset:to * 4 atIndex:two];
                [compute setBytes:&salt length:4 atIndex:1 + two];
                [compute dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                for (uint32_t i = 0; i < count; ++i) want[d][to + i] = two ? want[d][to + i] * 5 + want[s][from + i] + salt : salt + 3 * i;
                snprintf(line, sizeof line, "  kernel %s %u[%u] -> %u[%u] words %u\n", two ? "mix" : "put", s, from, d, to, count), log += line;
                break;
            }
            case 2: case 3: {
                // Fragments write the buffer, or read one into a target that is copied to the buffer.
                end();
                const bool direct = pick(2);
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = target;
                rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                const uint32_t args[2] = {salt, 0}, rows = 1 + pick(64);
                [e setRenderPipelineState:direct ? store : paint];
                [e setVertexBytes:&salt length:4 atIndex:0];
                [e setFragmentBuffer:direct ? b[d] : b[s] offset:(direct ? to : from) * 4 atIndex:0];
                [e setFragmentBytes:args length:8 atIndex:1];
                [e setScissorRect:MTLScissorRect{0, 0, 64, rows}];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
                std::vector<uint32_t> px(rows * 64);
                for (uint32_t i = 0; i < px.size(); ++i) px[i] = direct ? salt + 7 * i : want[s][from + i] + 11;
                if (!direct) {
                    asBlit();
                    [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, rows, 1)
                                 toBuffer:b[d] destinationOffset:(to & ~63u) * 4 destinationBytesPerRow:256 destinationBytesPerImage:256 * rows];
                }
                std::copy(px.begin(), px.end(), want[d].begin() + (direct ? to : to & ~63u));
                snprintf(line, sizeof line, "  draw %s %u[%u] -> %u[%u] rows %u\n", direct ? "store" : "paint", s, from, d, to, rows), log += line;
                break;
            }
            case 4: {
                asBlit();
                const uint8_t value = salt;
                [blit fillBuffer:b[d] range:NSMakeRange(to * 4, count * 4) value:value];
                std::fill_n(want[d].begin() + to, count, value * 0x01010101u);
                snprintf(line, sizeof line, "  fill %u[%u] words %u\n", d, to, count), log += line;
                break;
            }
            default: {
                asBlit();
                const uint32_t runs = 1 + pick(40), kind = pick(4), size = 1 + (pick(4) ? pick(64) : pick(2500));
                for (uint32_t i = 0; i < runs; ++i) {
                    const uint32_t n = pick(3) ? size : 1 + pick(size), at = i * size;
                    if (kind == 0) copy(s, from + at, d, to + at, n);                                   // apart
                    else if (kind == 1) copy(s, from + (runs - i) * size, d, to + (runs - i) * size, n); // apart, downwards
                    else if (kind == 2) copy(i & 1 ? d : s, from + pick(200), i & 1 ? s : d, to + pick(200), n); // chains
                    else copy(pick(kBuffers), pick(4000), pick(kBuffers), pick(4000), n);
                }
            }
        }
    }
    end();
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return printf("seed %u: %s\n", seed, cb.error.localizedDescription.UTF8String), false;
    for (uint32_t i = 0; i < kBuffers; ++i) {
        const auto *got = static_cast<const uint32_t *>(b[i].contents);
        uint32_t wrong = 0, first = 0;
        for (uint32_t w = kWords; w-- > 0;)
            if (got[w] != want[i][w]) ++wrong, first = w;
        if (wrong) {
            printf("seed %u: buffer %u, %u words wrong, first %u is %08x instead of %08x\n%s", seed, i, wrong, first, got[first],
                   want[i][first], getenv("VERBOSE") ? log.c_str() : "");
            return false;
        }
    }
    return true;
}

static bool fetches(uint32_t seed) {
    const MTLPixelFormat format = seed & 1 ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatRGBA8Unorm;
    static id<MTLRenderPipelineState> pipes[2][2] = {
        {pipeline(@"plain", MTLPixelFormatRGBA8Unorm), pipeline(@"fetch", MTLPixelFormatRGBA8Unorm)},
        {pipeline(@"plain", MTLPixelFormatBGRA8Unorm), pipeline(@"fetch", MTLPixelFormatBGRA8Unorm)}};
    std::mt19937 rng(seed);
    auto pick = [&](uint32_t n) { return uint32_t(rng() % n); };
    const uint32_t w = pick(2) ? 64 + pick(100) : 600, h = pick(2) ? 40 + pick(100) : 400, pitch = (w * 4 + 255) & ~255u;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    id<MTLBuffer> out = [dev newBufferWithLength:pitch * h options:MTLResourceStorageModeShared];
    const uint16_t order[6] = {0, 1, 2, 3, 4, 5};
    id<MTLBuffer> indices = [dev newBufferWithBytes:order length:sizeof order options:MTLResourceStorageModeShared];
    std::vector<uint8_t> want(w * h, 5);
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = t;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(5 / 255., 5 / 255., 5 / 255., 5 / 255.);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    for (uint32_t i = 0, n = 20 + pick(150); i < n; ++i) {
        const uint32_t x = pick(w), y = pick(h), rw = 1 + pick(w - x), rh = 1 + pick(h - y), id = pick(200), kind = pick(8);
        const bool fetch = pick(6) != 0;
        const uint32_t triangles = kind < 5 ? 1 : 2;
        [e setRenderPipelineState:pipes[seed & 1][fetch]];
        [e setScissorRect:MTLScissorRect{x, y, rw, rh}];
        [e setVertexBytes:&id length:4 atIndex:0];
        if (kind == 7) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:2];
        else if (kind & 1) [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:triangles * 3 indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:0];
        else [e drawPrimitives:kind == 0 ? MTLPrimitiveTypeTriangleStrip : MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:triangles * 3];
        for (uint32_t k = 0; k < triangles; ++k)
            for (uint32_t r = y; r < y + rh; ++r)
                for (uint32_t c = x; c < x + rw; ++c) want[r * w + c] = fetch ? (want[r * w + c] * 3 + id + k) % 251 : (id + k) % 251;
    }
    [e endEncoding];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:out
        destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:pitch * h];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    uint32_t wrong = 0;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w * 4; ++x) wrong += static_cast<const uint8_t *>(out.contents)[y * pitch + x] != want[y * w + x / 4];
    if (wrong || cb.error) printf("fetch seed %u: %u of %u channels wrong %s\n", seed, wrong, w * h * 4, cb.error.localizedDescription.UTF8String ?: "");
    return !wrong && !cb.error;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const uint32_t seeds = argc > 1 ? atoi(argv[1]) : 600, base = argc > 2 ? atoi(argv[2]) : 1;
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *error = nil;
        library = [dev newLibraryWithSource:kSource options:nil error:&error];
        if (!library) return printf("%s\n", error.localizedDescription.UTF8String), 2;
        uint32_t failed[2] = {0, 0};
        for (uint32_t i = 0; i < seeds; ++i) @autoreleasepool { failed[0] += !buffers(base + i); }
        for (uint32_t i = 0; i < seeds / 4; ++i) @autoreleasepool { failed[1] += !fetches(base + i); }
        printf("%s: buffers %u of %u failed, framebuffer fetch %u of %u failed\n", dev.name.UTF8String, failed[0], seeds, failed[1], seeds / 4);
        return failed[0] || failed[1];
    }
}
