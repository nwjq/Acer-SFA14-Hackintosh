// SPDX-License-Identifier: MIT
// Passes that an application builds from MTLStorageModeMemoryless attachments, whether or not the device reports
// supportsMemorylessRenderTargets: depth and stencil tests, multisample color and depth resolve, store actions that are
// given late, one set of attachments used by several passes, layered targets and very long passes. The expected pixels
// are computed here. Two threads then render at the same time, each with its own queue and content: a G-buffer in one or
// two memoryless attachments that framebuffer fetch composites, and a multisample resolve. WS=1 takes the code paths that
// the bundle uses only for WindowServer, where memoryless color targets share memory. Exit status 0: every case is right.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct Quad { float4 box; float4 color; float depth; uint layer; uint2 size; };
struct V { float4 p [[position]]; float4 color; uint layer [[render_target_array_index]]; };
vertex V vs(uint i [[vertex_id]], constant Quad &r [[buffer(0)]]) {
    const float2 corner = float2((i == 1 || i == 4 || i == 5) ? r.box.z : r.box.x, (i == 2 || i == 3 || i == 5) ? r.box.w : r.box.y);
    return {float4(corner.x / r.size.x * 2 - 1, 1 - corner.y / r.size.y * 2, r.depth, 1), r.color, r.layer};
}
fragment float4 fs(V v [[stage_in]]) { return v.color; }
)";

struct Quad { float box[4], color[4]; float depth; uint32_t layer, size[2]; };

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

static id<MTLTexture> texture(MTLPixelFormat format, int w, int h, int layers, int samples, MTLStorageMode mode) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.textureType = samples > 1 ? (layers > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample)
                                : (layers > 1 ? MTLTextureType2DArray : MTLTextureType2D);
    d.arrayLength = layers;
    d.sampleCount = samples;
    d.storageMode = mode;
    d.usage = mode == MTLStorageModeMemoryless ? MTLTextureUsageRenderTarget : MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [device newTextureWithDescriptor:d];
}

struct Variant { const char *name; int samples, layers, passes, repeat; bool late, discard; };

// Red everywhere at depth 0.6; green left of `edge` at depth 0.3, which writes stencil 1; blue everywhere at depth 0.45,
// so it replaces only red; white in the lower half where the stencil is 1. With four samples the edge cuts one column in two.
static bool run(const Variant &v, int w, int h, id<MTLRenderPipelineState> pipeline, id<MTLDepthStencilState> less,
                id<MTLDepthStencilState> mark, id<MTLDepthStencilState> equal) {
    const MTLPixelFormat cf = MTLPixelFormatRGBA8Unorm, df = MTLPixelFormatDepth32Float_Stencil8;
    const bool ms = v.samples > 1;
    const int column = w / 2, half = h / 2;
    const float edge = column + (ms ? 0.5f : 0.0f);
    id<MTLTexture> color = ms ? texture(cf, w, h, v.layers, v.samples, MTLStorageModeMemoryless) : nil;
    id<MTLTexture> depth = texture(df, w, h, v.layers, v.samples, MTLStorageModeMemoryless);
    if (!depth || (ms && !color)) return printf("no memoryless texture\n"), false;
    NSMutableArray<id<MTLTexture>> *colorOut = [NSMutableArray array], *depthOut = [NSMutableArray array];
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    for (int pass = 0; pass < v.passes; ++pass) {
        [colorOut addObject:texture(cf, w, h, v.layers, 1, MTLStorageModePrivate)];
        if (ms) [depthOut addObject:texture(df, w, h, v.layers, 1, MTLStorageModePrivate)];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        auto a = rp.colorAttachments[0];
        a.texture = ms ? color : colorOut[pass];
        a.resolveTexture = ms ? colorOut[pass] : nil;
        a.loadAction = v.discard ? MTLLoadActionDontCare : MTLLoadActionClear;
        a.clearColor = MTLClearColorMake(1, 1, 0, 1);
        a.storeAction = v.late ? MTLStoreActionUnknown : ms ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        rp.depthAttachment.texture = depth;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = 1;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.stencilAttachment.texture = depth;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        if (ms) {
            rp.depthAttachment.resolveTexture = depthOut[pass];
            rp.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterMin;
            rp.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
        }
        if (v.layers > 1) rp.renderTargetArrayLength = v.layers;
        id<MTLRenderCommandEncoder> e = [cmd renderCommandEncoderWithDescriptor:rp];
        if (!e) return printf("no encoder: %s\n", cmd.error.description.UTF8String), false;
        [e setRenderPipelineState:pipeline];
        for (int layer = 0; layer < v.layers; ++layer) {
            const float tint = (pass + layer) % 2 ? 1.0f : 0.0f;
            auto draw = [&](float x0, float y0, float x1, float y1, float r, float g, float b, float z) {
                const Quad rect = {{x0, y0, x1, y1}, {r, g, b, 1}, z, uint32_t(layer), {uint32_t(w), uint32_t(h)}};
                [e setVertexBytes:&rect length:sizeof(rect) atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            };
            [e setStencilReferenceValue:1];
            [e setDepthStencilState:less];
            draw(0, 0, w, h, 1, 0, tint, 0.6f);
            [e setDepthStencilState:mark];
            draw(0, 0, edge, h, 0, 1, tint, 0.3f);
            [e setDepthStencilState:less];
            for (int i = 0; i < v.repeat; ++i) draw(0, 0, w, h, tint, 0, 1, 0.45f);
            [e setDepthStencilState:equal];
            draw(0, half, w, h, 1, 1, 1, 0.1f);
        }
        if (v.late) [e setColorStoreAction:ms ? MTLStoreActionMultisampleResolve : MTLStoreActionStore atIndex:0];
        [e endEncoding];
    }
    const size_t row = (size_t(w) * 4 + 255) & ~size_t(255), image = row * h, count = v.passes * v.layers;
    id<MTLBuffer> pixels = [device newBufferWithLength:image * count options:MTLResourceStorageModeShared];
    id<MTLBuffer> depths = [device newBufferWithLength:image * count options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    for (int i = 0; i < int(count); ++i) {
        [blit copyFromTexture:colorOut[i / v.layers] sourceSlice:i % v.layers sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toBuffer:pixels destinationOffset:i * image destinationBytesPerRow:row
                   destinationBytesPerImage:image];
        if (ms)
            [blit copyFromTexture:depthOut[i / v.layers] sourceSlice:i % v.layers sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(w, h, 1) toBuffer:depths destinationOffset:i * image destinationBytesPerRow:row
                       destinationBytesPerImage:image options:MTLBlitOptionDepthFromDepthStencil];
    }
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return printf("GPU: %s\n", cmd.error.description.UTF8String), false;
    long wrong = 0, wrongDepth = 0;
    for (int i = 0; i < int(count); ++i) {
        const float tint = (i / v.layers + i % v.layers) % 2 ? 1.0f : 0.0f;
        const auto *p = static_cast<const uint8_t *>(pixels.contents) + i * image;
        const auto *z = static_cast<const uint8_t *>(depths.contents) + i * image;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const bool lower = y >= half;
                const float green[3] = {lower ? 1.0f : 0.0f, 1, lower ? 1.0f : tint}, blue[3] = {tint, 0, 1};
                const float cover = x < column ? 1.0f : (x == column && ms) ? 0.5f : 0.0f;
                for (int c = 0; c < 3; ++c) {
                    const float expected = (cover * green[c] + (1 - cover) * blue[c]) * 255;
                    if (std::fabs(p[y * row + x * 4 + c] - expected) > 0.75f) {
                        if (!wrong) printf("pass/layer %d (%d,%d) channel %d: %d, want %.1f; ", i, x, y, c, p[y * row + x * 4 + c], expected);
                        ++wrong;
                    }
                }
                if (ms) {
                    const float got = reinterpret_cast<const float *>(z + y * row)[x], expected = cover > 0 ? 0.3f : 0.45f;
                    if (std::fabs(got - expected) > 1e-5f) {
                        if (!wrongDepth) printf("depth %d (%d,%d): %f, want %f; ", i, x, y, got, expected);
                        ++wrongDepth;
                    }
                }
            }
    }
    if (wrong || wrongDepth) printf("%ld color and %ld depth values wrong\n", wrong, wrongDepth);
    return !wrong && !wrongDepth;
}

static NSString *const kThreadSource = @R"(#include <metal_stdlib>
using namespace metal;
vertex float4 cover(uint i [[vertex_id]], constant float4 &k [[buffer(0)]]) {
    // k.x: right edge in clip space
    return float4((i & 1) ? k.x : -1, (i & 2) ? -1 : 1, 0, 1);
}
struct One { float4 out [[color(0)]]; float4 a [[color(1)]]; };
struct Two { float4 out [[color(0)]]; float4 a [[color(1)]]; float4 b [[color(2)]]; };
fragment One gbuffer1(float4 p [[position]], constant float4 &k [[buffer(0)]]) {
    return {0, k + float4(fmod(floor(p.x), 16.0), fmod(floor(p.y), 16.0), 0, 0)};
}
fragment Two gbuffer2(float4 p [[position]], constant float4 &k [[buffer(0)]]) {
    return {0, k + float4(fmod(floor(p.x), 16.0), 0, 0, 0), k * 2 + float4(0, fmod(floor(p.y), 16.0), 0, 0)};
}
fragment One compose1(One in) { return {in.a + float4(1, 2, 3, 4), in.a}; }
fragment Two compose2(Two in) { return {in.a + in.b, in.a, in.b}; }
fragment float4 flat(constant float4 &k [[buffer(0)]]) { return k; }
)";

struct ThreadPipelines { id<MTLRenderPipelineState> write[2], read[2], flat; };

// Returns the number of wrong passes. Every iteration has its own size and constants.
static int render(const ThreadPipelines &p, int thread, int iterations) {
    id<MTLCommandQueue> own = [device newCommandQueue];
    int bad = 0;
    for (int n = 0; n < iterations; ++n) {
        @autoreleasepool {
            const int w = 300 + (n * 97 + thread * 311) % 900, h = 200 + (n * 61 + thread * 173) % 700;
            const int two = (n / 2 + thread) & 1;
            const float k[4] = {float(thread * 32 + n % 8), float(n % 5 + thread), float(thread + 1), float(n % 3)};
            const float full[4] = {1, 0, 0, 0};
            id<MTLTexture> out = texture(MTLPixelFormatRGBA32Float, w, h, 1, 1, MTLStorageModePrivate);
            id<MTLCommandBuffer> cmd = [own commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = out;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            for (int a = 1; a < 2 + two; ++a) {
                rp.colorAttachments[a].texture = texture(MTLPixelFormatRGBA16Float, w, h, 1, 1, MTLStorageModeMemoryless);
                rp.colorAttachments[a].loadAction = MTLLoadActionDontCare;
                rp.colorAttachments[a].storeAction = MTLStoreActionDontCare;
            }
            id<MTLRenderCommandEncoder> e = [cmd renderCommandEncoderWithDescriptor:rp];
            if (!e) return printf("no G-buffer encoder\n"), iterations;
            [e setVertexBytes:full length:sizeof full atIndex:0];
            [e setFragmentBytes:k length:sizeof k atIndex:0];
            [e setRenderPipelineState:p.write[two]];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [e setRenderPipelineState:p.read[two]];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [e endEncoding];

            // Four samples: background, then a second color up to the middle of one column.
            const int column = w / 2;
            const float edge[4] = {(column + 0.5f) / w * 2 - 1, 0, 0, 0};
            const float back[4] = {thread ? 1.0f : 0.0f, n % 2 ? 1.0f : 0.0f, 0, 1}, front[4] = {0, n % 3 ? 1.0f : 0.0f, 1, 1};
            id<MTLTexture> resolved = texture(MTLPixelFormatRGBA8Unorm, w, h, 1, 1, MTLStorageModePrivate);
            rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = texture(MTLPixelFormatRGBA8Unorm, w, h, 1, 4, MTLStorageModeMemoryless);
            rp.colorAttachments[0].resolveTexture = resolved;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            e = [cmd renderCommandEncoderWithDescriptor:rp];
            if (!e) return printf("no multisample encoder\n"), iterations;
            [e setRenderPipelineState:p.flat];
            [e setVertexBytes:full length:sizeof full atIndex:0];
            [e setFragmentBytes:back length:sizeof back atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [e setVertexBytes:edge length:sizeof edge atIndex:0];
            [e setFragmentBytes:front length:sizeof front atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [e endEncoding];

            const size_t row = size_t(w) * 16, small = (size_t(w) * 4 + 255) & ~size_t(255);
            id<MTLBuffer> pixels = [device newBufferWithLength:row * h options:MTLResourceStorageModeShared];
            id<MTLBuffer> ms = [device newBufferWithLength:small * h options:MTLResourceStorageModeShared];
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromTexture:out sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(w, h, 1) toBuffer:pixels destinationOffset:0 destinationBytesPerRow:row
                destinationBytesPerImage:row * h];
            [blit copyFromTexture:resolved sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(w, h, 1) toBuffer:ms destinationOffset:0 destinationBytesPerRow:small
                destinationBytesPerImage:small * h];
            [blit endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                printf("thread %d GPU: %s\n", thread, cmd.error.description.UTF8String);
                ++bad;
                continue;
            }
            long wrong = 0, wrongResolve = 0;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const float *got = reinterpret_cast<const float *>(static_cast<const char *>(pixels.contents) + y * row) + x * 4;
                    const float fx = x % 16, fy = y % 16;
                    const float one[4] = {k[0] + fx + 1, k[1] + fy + 2, k[2] + 3, k[3] + 4};
                    const float both[4] = {3 * k[0] + fx, 3 * k[1] + fy, 3 * k[2], 3 * k[3]};
                    for (int c = 0; c < 4; ++c) wrong += got[c] != (two ? both[c] : one[c]);
                    const auto *m = static_cast<const uint8_t *>(ms.contents) + y * small + x * 4;
                    const float cover = x < column ? 1.0f : x == column ? 0.5f : 0.0f;
                    for (int c = 0; c < 4; ++c)
                        wrongResolve += std::fabs(m[c] - (cover * front[c] + (1 - cover) * back[c]) * 255) > 0.75f;
                }
            if (wrong || wrongResolve) {
                printf("thread %d, iteration %d, %dx%d, %d memoryless: %ld G-buffer and %ld resolve values wrong\n", thread, n,
                       w, h, 1 + two, wrong, wrongResolve);
                ++bad;
            }
        }
    }
    return bad;
}

static int threads() {
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:kThreadSource options:nil error:&error];
    if (!library) return printf("FAIL library: %s\n", error.description.UTF8String), 1;
    auto pipeline = [&](NSString *fragment, int attachments, int samples) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [library newFunctionWithName:@"cover"];
        d.fragmentFunction = [library newFunctionWithName:fragment];
        d.colorAttachments[0].pixelFormat = samples > 1 ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatRGBA32Float;
        for (int a = 1; a < attachments; ++a) d.colorAttachments[a].pixelFormat = MTLPixelFormatRGBA16Float;
        d.rasterSampleCount = samples;
        return [device newRenderPipelineStateWithDescriptor:d error:&error];
    };
    const ThreadPipelines p = {{pipeline(@"gbuffer1", 2, 1), pipeline(@"gbuffer2", 3, 1)},
                               {pipeline(@"compose1", 2, 1), pipeline(@"compose2", 3, 1)},
                               pipeline(@"flat", 1, 4)};
    if (!p.write[0] || !p.write[1] || !p.read[0] || !p.read[1] || !p.flat)
        return printf("FAIL pipeline: %s\n", error.description.UTF8String), 1;
    const int iterations = 40;
    int counts[2] = {};
    int *bad = counts;
    dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
        bad[t] = render(p, int(t), iterations);
    });
    printf("two threads: %d of %d iterations wrong\n", bad[0] + bad[1], 2 * iterations);
    return bad[0] + bad[1];
}

int main() {
    @autoreleasepool {
        if (getenv("WS")) setprogname("WindowServer");
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) return printf("FAIL library: %s\n", error.description.UTF8String), 1;
        const Variant variants[] = {
            {"1x", 1, 1, 1, 1, false, false},
            {"1x, late store action", 1, 1, 1, 1, true, false},
            {"1x, load don't care", 1, 1, 1, 1, false, true},
            {"1x, attachments reused by 5 passes", 1, 1, 5, 1, false, false},
            {"1x, 3000 draws", 1, 1, 1, 3000, false, false},
            {"4x resolve", 4, 1, 1, 1, false, false},
            {"4x resolve, late store action", 4, 1, 1, 1, true, false},
            {"4x resolve, attachments reused by 5 passes", 4, 1, 5, 1, false, false},
            {"4x resolve, 3000 draws", 4, 1, 1, 3000, false, false},
            {"1x, 3 layers", 1, 3, 1, 1, false, false},
            {"4x resolve, 3 layers", 4, 3, 1, 1, false, false}};
        const int sizes[][2] = {{8, 8}, {15, 40}, {64, 64}, {641, 359}, {2048, 1280}};
        int failed = 0, total = 0;
        for (const Variant &v : variants) {
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [library newFunctionWithName:@"vs"];
            pd.fragmentFunction = [library newFunctionWithName:@"fs"];
            pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            pd.depthAttachmentPixelFormat = pd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
            pd.rasterSampleCount = v.samples;
            pd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
            id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&error];
            if (!pipeline) return printf("FAIL pipeline: %s\n", error.description.UTF8String), 1;
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionLess;
            dd.depthWriteEnabled = YES;
            id<MTLDepthStencilState> less = [device newDepthStencilStateWithDescriptor:dd];
            dd.frontFaceStencil.depthStencilPassOperation = dd.backFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
            id<MTLDepthStencilState> mark = [device newDepthStencilStateWithDescriptor:dd];
            dd = [MTLDepthStencilDescriptor new];
            dd.frontFaceStencil.stencilCompareFunction = dd.backFaceStencil.stencilCompareFunction = MTLCompareFunctionEqual;
            id<MTLDepthStencilState> equal = [device newDepthStencilStateWithDescriptor:dd];
            for (const auto &s : sizes) {
                // Keep the long and the repeated cases to sizes that finish quickly.
                if (s[0] > 1000 && (v.repeat > 1 || v.passes > 1 || v.layers > 1)) continue;
                @autoreleasepool {
                    ++total;
                    if (!run(v, s[0], s[1], pipeline, less, mark, equal)) {
                        ++failed;
                        printf("FAIL %s, %dx%d\n", v.name, s[0], s[1]);
                    }
                }
            }
        }
        printf("%s: %d of %d cases wrong, supportsMemorylessRenderTargets %d\n", device.name.UTF8String, failed, total,
               int([[(NSObject *)device valueForKey:@"supportsMemorylessRenderTargets"] boolValue]));
        const int wrong = threads();
        return failed != 0 || wrong != 0;
    }
}
