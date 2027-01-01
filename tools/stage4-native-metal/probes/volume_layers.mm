// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation volume_layers.mm -o volume_layers
// Layered passes into 3D textures: random sizes, levels, first planes and scissors, with clear and load. One draw per
// plane in a color of its own. All voxels of all levels are compared after a blit.  volume_layers [seed] [--heap]
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char **argv) {
    @autoreleasepool {
        std::mt19937 rng(argc > 1 ? atoi(argv[1]) : 1);
        const bool heap = argc > 2 && !strcmp(argv[2], "--heap");
        const auto pick = [&](int lo, int hi) { return lo + int(rng() % unsigned(hi - lo + 1)); };
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> library = [device newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 position [[position]]; float4 color [[flat]]; uint layer [[render_target_array_index]]; };
vertex Vertex cover(uint i [[vertex_id]], uint n [[instance_id]], constant float4 *colors [[buffer(0)]]) {
    return {float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1), colors[n], n};
}
fragment float4 paint(Vertex in [[stage_in]]) { return in.color; }
)" options:nil error:nil];
        struct Format { const char *name; MTLPixelFormat mtl; int bytes; } formats[] = {
            {"r8", MTLPixelFormatR8Unorm, 1}, {"rgba8", MTLPixelFormatRGBA8Unorm, 4}, {"rgba16f", MTLPixelFormatRGBA16Float, 8}};
        int cases = 0, failed = 0;
        const double start = CFAbsoluteTimeGetCurrent();
        for (; cases < 150 && failed < 8 && CFAbsoluteTimeGetCurrent() - start < 8; ++cases) @autoreleasepool {
            const Format &f = formats[pick(0, 2)];
            const int w = pick(1, 90), h = pick(1, 90), d = pick(2, 40), full = 32 - __builtin_clz(std::max({w, h, d}));
            const int levels = pick(0, 2) ? pick(1, full) : 1;
            MTLTextureDescriptor *td = [MTLTextureDescriptor new];
            td.textureType = MTLTextureType3D; td.pixelFormat = f.mtl; td.width = w; td.height = h; td.depth = d; td.mipmapLevelCount = levels;
            td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            id<MTLTexture> t;
            if (heap) {
                MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                hd.storageMode = td.storageMode;
                hd.hazardTrackingMode = td.hazardTrackingMode = MTLHazardTrackingModeTracked;
                hd.size = [device heapTextureSizeAndAlignWithDescriptor:td].size;
                t = [[device newHeapWithDescriptor:hd] newTextureWithDescriptor:td];
                if (!t) { printf("FAIL heap allocation %dx%dx%d levels=%d\n", w, h, d, levels); return 1; }
            } else t = [device newTextureWithDescriptor:td];
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [library newFunctionWithName:@"cover"]; pd.fragmentFunction = [library newFunctionWithName:@"paint"];
            pd.colorAttachments[0].pixelFormat = f.mtl; pd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
            id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:nil];
            struct Level { int w, h, d; std::vector<uint8_t> bytes; };
            std::vector<Level> all;
            id<MTLCommandBuffer> c = [queue commandBuffer];
            id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
            for (int l = 0; l < levels; ++l) { // known contents first
                Level v{std::max(1, w >> l), std::max(1, h >> l), std::max(1, d >> l), {}};
                const size_t row = (size_t(v.w) * f.bytes + 255) & ~size_t(255);
                id<MTLBuffer> from = [device newBufferWithLength:row * v.h * v.d options:0];
                v.bytes.resize(size_t(v.w) * v.h * v.d * f.bytes);
                for (uint8_t &x : v.bytes) x = uint8_t(rng() % 100);
                for (int y = 0; y < v.h * v.d; ++y) memcpy((uint8_t *)from.contents + y * row, &v.bytes[size_t(y) * v.w * f.bytes], size_t(v.w) * f.bytes);
                [b copyFromBuffer:from sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * v.h sourceSize:MTLSizeMake(v.w, v.h, v.d)
                        toTexture:t destinationSlice:0 destinationLevel:l destinationOrigin:MTLOriginMake(0, 0, 0)];
                all.push_back(std::move(v));
            }
            [b endEncoding];
            char what[200] = ""; bool good = true;
            for (int n = 0; n < 3; ++n) {
                const int l = pick(0, 1) ? 0 : pick(0, levels - 1); Level &v = all[l];
                const int base = pick(0, 1) ? 0 : pick(0, v.d - 1), count = pick(1, v.d - base); const bool clear = pick(0, 1);
                const int x = pick(0, v.w - 1), y = pick(0, v.h - 1), sw = pick(1, v.w - x), sh = pick(1, v.h - y);
                snprintf(what + strlen(what), sizeof what - strlen(what), " level %d planes %d+%d%s;", l, base, count, clear ? " clear" : "");
                MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
                auto a = p.colorAttachments[0];
                a.texture = t; a.level = l; a.depthPlane = base; a.loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
                a.storeAction = MTLStoreActionStore; a.clearColor = MTLClearColorMake(1, 0, 1, 0); p.renderTargetArrayLength = count;
                std::vector<float> colors(size_t(count) * 4); for (float &q : colors) q = float(pick(0, 1));
                const auto fill = [&](int z, int x0, int y0, int w0, int h0, const float *color) {
                    uint8_t one[8]; for (int k = 0; k < 4; ++k) { const uint16_t half = color[k] ? 0x3c00 : 0; if (f.bytes == 8) memcpy(one + 2 * k, &half, 2); else one[k] = color[k] ? 255 : 0; }
                    for (int j = y0; j < y0 + h0; ++j) for (int i = x0; i < x0 + w0; ++i) memcpy(&v.bytes[((size_t(z) * v.h + j) * v.w + i) * f.bytes], one, f.bytes);
                };
                const float cleared[4] = {1, 0, 1, 0};
                for (int z = 0; z < count; ++z) { if (clear) fill(base + z, 0, 0, v.w, v.h, cleared); fill(base + z, x, y, sw, sh, &colors[size_t(z) * 4]); }
                id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:p];
                if (!e) { good = false; printf("  no encoder: %s\n", c.error.localizedDescription.UTF8String); break; }
                [e setRenderPipelineState:pipeline];
                [e setScissorRect:MTLScissorRect{NSUInteger(x), NSUInteger(y), NSUInteger(sw), NSUInteger(sh)}];
                [e setVertexBytes:colors.data() length:colors.size() * 4 atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:count];
                [e endEncoding];
            }
            std::vector<id<MTLBuffer>> out;
            b = [c blitCommandEncoder];
            for (int l = 0; good && l < levels; ++l) {
                const Level &v = all[l]; const size_t row = (size_t(v.w) * f.bytes + 255) & ~size_t(255);
                out.push_back([device newBufferWithLength:row * v.h * v.d options:0]);
                [b copyFromTexture:t sourceSlice:0 sourceLevel:l sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(v.w, v.h, v.d)
                          toBuffer:out.back() destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * v.h];
            }
            [b endEncoding]; [c commit]; [c waitUntilCompleted];
            if (c.status != MTLCommandBufferStatusCompleted) good = false;
            for (int l = 0; good && l < levels; ++l) {
                const Level &v = all[l]; const size_t row = (size_t(v.w) * f.bytes + 255) & ~size_t(255); int bad = 0, at[3] = {};
                for (int z = 0; z < v.d; ++z) for (int y = 0; y < v.h; ++y) for (int x = 0; x < v.w; ++x)
                    if (memcmp((const uint8_t *)out[l].contents + (size_t(z) * v.h + y) * row + size_t(x) * f.bytes, &v.bytes[((size_t(z) * v.h + y) * v.w + x) * f.bytes], f.bytes) && !bad++) at[0] = x, at[1] = y, at[2] = z;
                if (bad) { good = false; printf("  level %d: %d voxels wrong, first %d,%d,%d\n", l, bad, at[0], at[1], at[2]); }
            }
            if (!good) { ++failed; printf("  FAIL %s %dx%dx%d %d levels:%s\n", f.name, w, h, d, levels, what); }
        }
        printf("%s volume_layers: %d cases %d failed\n", failed ? "FAIL" : "PASS", cases, failed);
        return failed != 0;
    }
}
