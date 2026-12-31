// SPDX-License-Identifier: MIT
// GPU time of a pass with hundreds of draws at 1 and 4 samples, and a checksum of the picture.
// Arguments: [frames per case] [only cases whose name contains this].
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
struct Out { float4 pos [[position]]; float4 color; float2 uv; };
struct Draw { float4 rect; float4 color; float z; float turn; };
// A grid of cells x cells quads inside the rectangle, turned a little so that the edges are not axis aligned.
vertex Out mesh_vertex(uint vid [[vertex_id]], constant Draw &d [[buffer(0)]], constant uint &cells [[buffer(1)]]) {
    const uint2 corner[6] = {{0,0},{1,0},{0,1},{1,0},{1,1},{0,1}};
    const uint cell = vid / 6;
    const float2 uv = float2(uint2(cell % cells, cell / cells) + corner[vid % 6]) / float(cells);
    const float2 p = (uv - 0.5) * d.rect.zw;
    const float2 q = float2(p.x * cos(d.turn) - p.y * sin(d.turn), p.x * sin(d.turn) + p.y * cos(d.turn));
    return {float4(d.rect.xy + q, d.z, 1), d.color, uv};
}
fragment float4 mesh_fragment(Out in [[stage_in]], texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::repeat);
    return float4(in.color.rgb * t.sample(s, in.uv * 4).rgb, 1) * in.color.a;
}
)msl";

struct Draw { float rect[4], color[4], z, turn, pad[2]; };
struct Case { const char *name; int w, h, draws, cells; float size; bool depth, blend, keep; };

static const Case cases[] = {
    // Like a map: many small meshes, a few hundred triangles each.
    {"map-small", 2844, 1830, 660, 10, 0.12f, false, false, false},
    {"map-small-depth", 2844, 1830, 660, 10, 0.12f, true, false, false},
    // Larger blended areas on top of each other.
    {"map-blend", 2844, 1830, 660, 4, 0.40f, false, true, false},
    {"map-blend-depth", 2844, 1830, 660, 4, 0.40f, true, true, false},
    {"few-draws", 2844, 1830, 12, 4, 1.20f, true, false, false},
    // A WebGL canvas.
    {"web-depth", 1280, 800, 300, 10, 0.25f, true, false, false},
    {"web-blend", 1280, 800, 300, 4, 0.40f, false, true, false},
    {"web-few", 1280, 800, 6, 4, 1.20f, true, false, false},
    {"web-keep", 1280, 800, 300, 10, 0.25f, true, false, true},
    // Rows of small triangles across all tiles: the visibility stream of each tile grows long.
    {"overflow", 1280, 800, 200, 40, 1.60f, true, false, false},
};

int main(int argc, char **argv) {
    @autoreleasepool {
        const int frames = argc > 1 ? atoi(argv[1]) : 4;
        const char *only = argc > 2 ? argv[2] : "";
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(source) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
        id<MTLTexture> pattern = [dev newTextureWithDescriptor:td];
        std::vector<uint8_t> px(64 * 64 * 4);
        for (int i = 0; i < 64 * 64; ++i) {
            px[i * 4] = 128 + (i * 7) % 128; px[i * 4 + 1] = 128 + (i / 64) * 2; px[i * 4 + 2] = 255 - i % 64; px[i * 4 + 3] = 255;
        }
        [pattern replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:px.data() bytesPerRow:256];
        int bad = 0;
        for (const Case &c : cases) {
            if (!strstr(c.name, only)) continue;
            double single = 0;
            for (int samples : {1, 4}) {
                auto pd = [MTLRenderPipelineDescriptor new];
                pd.vertexFunction = [lib newFunctionWithName:@"mesh_vertex"];
                pd.fragmentFunction = [lib newFunctionWithName:@"mesh_fragment"];
                pd.rasterSampleCount = samples;
                auto ca = pd.colorAttachments[0];
                ca.pixelFormat = MTLPixelFormatBGRA8Unorm;
                if (c.blend) {
                    ca.blendingEnabled = YES;
                    ca.sourceRGBBlendFactor = ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
                    ca.destinationRGBBlendFactor = ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                }
                if (c.depth) pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
                if (!pso) { NSLog(@"%@", error); return 2; }
                auto dd = [MTLDepthStencilDescriptor new];
                dd.depthCompareFunction = MTLCompareFunctionLess;
                dd.depthWriteEnabled = !c.blend;
                id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dd];

                auto rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:c.w height:c.h mipmapped:NO];
                rd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                rd.storageMode = MTLStorageModePrivate;
                id<MTLTexture> target = [dev newTextureWithDescriptor:rd], color = target, depth = nil;
                rd.usage = MTLTextureUsageRenderTarget;
                if (samples > 1) {
                    rd.textureType = MTLTextureType2DMultisample;
                    rd.sampleCount = samples;
                    color = [dev newTextureWithDescriptor:rd];
                }
                if (c.depth) {
                    rd.pixelFormat = MTLPixelFormatDepth32Float;
                    depth = [dev newTextureWithDescriptor:rd];
                }
                const NSUInteger row = c.w * 4;
                id<MTLBuffer> out = [dev newBufferWithLength:row * c.h options:MTLResourceStorageModeShared];
                std::vector<double> ms;
                for (int f = 0; f < frames; ++f) {
                    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = color;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.9, 0.88, 0.8, 1);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    if (samples > 1) {
                        rp.colorAttachments[0].resolveTexture = target;
                        rp.colorAttachments[0].storeAction =
                            c.keep ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionMultisampleResolve;
                    }
                    if (depth) {
                        rp.depthAttachment.texture = depth;
                        rp.depthAttachment.loadAction = MTLLoadActionClear;
                        rp.depthAttachment.clearDepth = 1;
                        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
                    }
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                    [e setRenderPipelineState:pso];
                    if (depth) [e setDepthStencilState:dss];
                    [e setFragmentTexture:pattern atIndex:0];
                    const uint32_t cells = c.cells;
                    [e setVertexBytes:&cells length:4 atIndex:1];
                    uint32_t seed = 12345;
                    auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return float(seed >> 8) / float(1 << 24); };
                    for (int i = 0; i < c.draws; ++i) {
                        Draw d{};
                        d.rect[0] = rnd() * 2 - 1; d.rect[1] = rnd() * 2 - 1;
                        d.rect[2] = c.size * (0.5f + rnd()); d.rect[3] = c.size * (0.5f + rnd());
                        d.color[0] = rnd(); d.color[1] = rnd(); d.color[2] = rnd(); d.color[3] = c.blend ? 0.5f : 1.0f;
                        d.z = rnd() * 0.9f + 0.05f; d.turn = rnd();
                        [e setVertexBytes:&d length:sizeof(d) atIndex:0];
                        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 * c.cells * c.cells];
                    }
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%s: %@", c.name, cb.error); return 3; }
                    ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
                [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(c.w, c.h, 1) toBuffer:out destinationOffset:0
                    destinationBytesPerRow:row destinationBytesPerImage:row * c.h];
                [b endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                uint64_t sum = 1469598103934665603ull;
                const uint32_t *p = (const uint32_t *)out.contents;
                for (NSUInteger i = 0; i < row / 4 * c.h; ++i) sum = (sum ^ p[i]) * 1099511628211ull;
                std::sort(ms.begin(), ms.end());
                const double mid = ms[ms.size() / 2];
                if (samples == 1) single = mid;
                printf("%-16s %dx %7.2f ms (min %.2f) %5.1f us/draw  x%.2f  sum %016llx\n", c.name, samples, mid, ms[0],
                       mid * 1e3 / c.draws, mid / single, sum);
                fflush(stdout);
            }
        }
        return bad;
    }
}
