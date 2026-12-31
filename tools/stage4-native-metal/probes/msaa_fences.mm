// SPDX-License-Identifier: MIT
// Multisampled passes over the same attachments, ordered only by fences around untracked resources. A kernel writes the colour
// that the second pass reads in its vertex function, and another kernel reads the resolved picture. A last pass loads the depth
// that the joined passes kept. Every pixel is checked.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
static const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void fill(device float4 *out [[buffer(0)]], constant uint &seed [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint h = seed + i;
    for (uint k = 0; k < 20000; ++k) h = h * 1664525u + 1013904223u; // slow, so that a missing wait shows
    out[i] = float4(seed % 251, (seed / 251) % 251, 7, 255) / 255 + (h == 12345u ? 1e-9f : 0.0f);
}
struct Out { float4 pos [[position]]; float4 color [[flat]]; };
vertex Out rectangle(uint i [[vertex_id]], constant float4 &rect [[buffer(0)]], const device float4 *colors [[buffer(1)]], constant uint &at [[buffer(2)]]) {
    const float2 c(i & 1, (i >> 1) & 1);
    return {float4(mix(rect.xy, rect.zw, c), at ? 0.25 : 0.5, 1), colors[at ? 4000 : 0]};
}
fragment float4 paint(Out in [[stage_in]]) { return in.color; }
kernel void read(texture2d<float, access::read> t [[texture(0)]], device uint *out [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    out[p.y * t.get_width() + p.x] = pack_float_to_unorm4x8(t.read(p));
}
)msl";
int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(source) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        auto kernel = [&](NSString *n) { return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:nil]; };
        id<MTLComputePipelineState> fill = kernel(@"fill"), read = kernel(@"read");
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"rectangle"]; pd.fragmentFunction = [lib newFunctionWithName:@"paint"];
        pd.rasterSampleCount = 4; pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
        auto dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionLess; dd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> ds = [dev newDepthStencilStateWithDescriptor:dd];
        const NSUInteger w = 1920, h = 1200;
        const MTLResourceOptions untracked = MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> colors = [dev newBufferWithLength:4096 * 16 options:MTLResourceStorageModePrivate | untracked];
        id<MTLBuffer> out = [dev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared | untracked];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
        td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> target = [dev newTextureWithDescriptor:td];
        td.textureType = MTLTextureType2DMultisample; td.sampleCount = 4; td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> color = [dev newTextureWithDescriptor:td];
        td.pixelFormat = MTLPixelFormatDepth32Float;
        id<MTLTexture> depth = [dev newTextureWithDescriptor:td];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLFence> filled = [dev newFence], drawn = [dev newFence];
        id<MTLBuffer> visible = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        int bad = 0;
        for (uint32_t round = 0; round < 24; ++round) {
            const uint32_t seed = 1000 + round * 777;
            // A visibility buffer on every pass: rounds 0-11 count nothing, and later ones count in the pass round % 4.
            memset(visible.contents, 0xA5, 256);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
            [c setComputePipelineState:fill]; [c setBuffer:colors offset:0 atIndex:0]; [c setBytes:&seed length:4 atIndex:1];
            [c dispatchThreads:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [c updateFence:filled]; [c endEncoding];
            // Pass 0: a grid of quads at depth 0.5, with colours of its own. 1: the kernel's colour on the left half at 0.25.
            // 2: nothing, resolves. 3: loads depth, covers everything at 0.5, and only shows where depth was never written.
            for (int pass = 0; pass < 4; ++pass) {
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                auto a = rp.colorAttachments[0];
                a.texture = color; a.clearColor = MTLClearColorMake(0, 0, 1, 1);
                a.loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear;
                a.storeAction = pass == 2 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
                if (pass == 3) { a.loadAction = MTLLoadActionClear; a.clearColor = MTLClearColorMake(0, 1, 0, 1); a.storeAction = MTLStoreActionMultisampleResolve; }
                if (pass >= 2) a.resolveTexture = target;
                rp.depthAttachment.texture = depth; rp.depthAttachment.clearDepth = 1;
                rp.depthAttachment.loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear; rp.depthAttachment.storeAction = MTLStoreActionStore;
                if (pass == 3 && round % 2 == 0) continue; // odd rounds check the depth instead of the colour
                rp.visibilityResultBuffer = visible;
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                if (round >= 12 && pass == int(round % 4)) [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8 * pass];
                if (pass) [e waitForFence:drawn beforeStages:MTLRenderStageVertex];
                if (pass == 1 || pass == 3) [e waitForFence:filled beforeStages:MTLRenderStageVertex];
                [e setRenderPipelineState:pso]; [e setDepthStencilState:ds];
                [e setVertexBuffer:colors offset:0 atIndex:1];
                auto draw = [&](float x0, float y0, float x1, float y1, uint32_t at) {
                    const float r[4] = {x0, y0, x1, y1};
                    [e setVertexBytes:r length:16 atIndex:0]; [e setVertexBytes:&at length:4 atIndex:2];
                    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                };
                if (pass == 0) {
                    const float own[4] = {1, 1, 1, 1};
                    [e setVertexBytes:own length:16 atIndex:1];
                    for (int i = 0; i < 8; ++i) draw(0.5f, -1 + i * 0.25f, 1, -0.75f + i * 0.25f, 0); // the right quarter
                }
                if (pass == 1) for (int i = 0; i < 8; ++i) draw(-1, -1 + i * 0.25f, 0, -0.75f + i * 0.25f, 1); // the left half
                if (pass == 3) draw(-1, -1, 1, 1, 0);
                [e updateFence:drawn afterStages:MTLRenderStageFragment];
                [e endEncoding];
            }
            c = [cb computeCommandEncoder];
            [c waitForFence:drawn]; [c setComputePipelineState:read]; [c setTexture:target atIndex:0]; [c setBuffer:out offset:0 atIndex:0];
            [c dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [c endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 3; }
            const uint32_t kernelColor = 0xFF070000u | (seed / 251 % 251) << 8 | seed % 251, *p = (const uint32_t *)out.contents;
            NSUInteger wrong = 0, first = 0;
            for (NSUInteger i = 0; i < w * h; ++i) {
                const NSUInteger x = i % w;
                const int part = x < w / 2 ? 0 : x < w * 3 / 4 ? 1 : 2;
                const uint32_t want = round % 2 ? (part == 1 ? kernelColor : 0xFF00FF00u)
                                                : (part == 0 ? kernelColor : part == 1 ? 0xFFFF0000u : 0xFFFFFFFFu);
                if (p[i] != want && !wrong++) first = i;
            }
            const uint64_t *seen = (const uint64_t *)visible.contents;
            // Samples: the right quarter, the left half, no draw, and the quarter that no pass had covered.
            const uint64_t counts[4] = {w * h, w * h * 2, 0, w * h};
            for (int i = 0; i < 32; ++i) {
                const bool counted = round >= 12 && i == int(round % 4) && (i != 3 || round % 2) && i != 2;
                const uint64_t want = counted ? counts[i] : 0xA5A5A5A5A5A5A5A5ull;
                if (seen[i] != want && !(round >= 12 && i == 2 && round % 4 == 2)) { ++bad; printf("round %u: result %d is %llx, not %llx\n", round, i, seen[i], want); }
            }
            if (wrong) { ++bad; printf("round %u: %lu wrong, first at %lu,%lu %08x\n", round, wrong, first % w, first / w, p[first]); }
        }
        printf("24 rounds, %d wrong\n", bad);
        return bad != 0;
    }
}
