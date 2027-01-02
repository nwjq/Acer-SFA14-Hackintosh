// Passes that clear the depth of a whole window and draw in a part of it, one after the other, as Chrome composites glass.
// What a later pass reads or keeps must be as if every clear covered the whole target.
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <algorithm>
#include <cstdio>
#include <vector>
static NSString *const source = @"#include <metal_stdlib>\nusing namespace metal;\n"
"vertex float4 vs(uint i [[vertex_id]], constant float4 &r [[buffer(0)]], constant float &z [[buffer(1)]]) {"
"    return float4(mix(r.xy, r.zw, float2(i & 1, i >> 1)), z, 1); }\n"
"fragment float4 fs(constant float4 &c [[buffer(0)]]) { return c; }";
enum { W = 2638, H = 1830 };
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil;
    id<MTLLibrary> l = [d newLibraryWithSource:source options:nil error:&e];
    int bad = 0, count = 0;
    for (MTLPixelFormat format : {MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float}) {
        MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
        p.vertexFunction = [l newFunctionWithName:@"vs"]; p.fragmentFunction = [l newFunctionWithName:@"fs"];
        p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm; p.depthAttachmentPixelFormat = format;
        id<MTLRenderPipelineState> pso = [d newRenderPipelineStateWithDescriptor:p error:&e];
        auto texture = [&](MTLPixelFormat f) {
            MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:W height:H mipmapped:NO];
            t.usage = MTLTextureUsageRenderTarget; t.storageMode = MTLStorageModePrivate; return [d newTextureWithDescriptor:t]; };
        id<MTLTexture> color = texture(MTLPixelFormatRGBA8Unorm), depth = texture(format);
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new]; dd.depthCompareFunction = MTLCompareFunctionLess; dd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> less = [d newDepthStencilStateWithDescriptor:dd];
        auto pass = [&](id<MTLCommandBuffer> cb, MTLLoadAction load, MTLLoadAction colorLoad, MTLScissorRect cut, float z, simd_float4 c) {
            MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor new];
            r.colorAttachments[0].texture = color; r.colorAttachments[0].loadAction = colorLoad; r.colorAttachments[0].storeAction = MTLStoreActionStore;
            r.depthAttachment.texture = depth; r.depthAttachment.loadAction = load; r.depthAttachment.clearDepth = 1; r.depthAttachment.storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> n = [cb renderCommandEncoderWithDescriptor:r];
            [n setRenderPipelineState:pso]; [n setDepthStencilState:less];
            if (cut.width) { simd_float4 all = {-1, -1, 1, 1}; [n setScissorRect:cut]; [n setVertexBytes:&all length:16 atIndex:0];
                [n setVertexBytes:&z length:4 atIndex:1]; [n setFragmentBytes:&c length:16 atIndex:0];
                [n drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4]; }
            [n endEncoding]; };
        const MTLScissorRect all{0, 0, W, H}, a{301, 449, 1230, 1380}, b{77, 33, 515, 901}, c{1201, 801, 90, 70};
        const simd_float4 red{1, 0, 0, 1}, green{0, 1, 0, 1}, blue{0, 0, 1, 1};
        id<MTLBuffer> out = [d newBufferWithLength:W * H * 4 options:0];
        auto check = [&](const char *name, auto expected, auto record) {
            id<MTLCommandBuffer> cb = [q commandBuffer]; record(cb);
            id<MTLBlitCommandEncoder> n = [cb blitCommandEncoder];
            [n copyFromTexture:color sourceSlice:0 sourceLevel:0 sourceOrigin:{} sourceSize:MTLSizeMake(W, H, 1) toBuffer:out destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:0];
            [n endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const uint32_t *v = (const uint32_t *)out.contents; int wrong = 0;
            for (uint32_t y = 0; y < H; ++y) for (uint32_t x = 0; x < W; ++x) wrong += v[y * W + x] != expected(x, y);
            ++count; bad += wrong != 0 || cb.error != nil;
            printf("%s %s %s: %d wrong\n", wrong || cb.error ? "FAIL" : "PASS", format == MTLPixelFormatDepth16Unorm ? "D16" : "D32", name, wrong); };
        const uint32_t R = 0xff0000ffu, G = 0xff00ff00u, B = 0xffff0000u;
        auto in = [](MTLScissorRect r, uint32_t x, uint32_t y) { return x >= r.x && y >= r.y && x < r.x + r.width && y < r.y + r.height; };
        // Old depth of 0.1 everywhere first, so that a place that was not cleared shows.
        auto dirty = [&] { id<MTLCommandBuffer> cb = [q commandBuffer]; pass(cb, MTLLoadActionClear, MTLLoadActionClear, all, .1f, red); [cb commit]; };
        dirty();
        check("parts, then a pass that keeps", [&](uint32_t x, uint32_t y) { return in(c, x, y) ? B : G; }, [&](id<MTLCommandBuffer> cb) {
            pass(cb, MTLLoadActionClear, MTLLoadActionClear, a, .5f, red); pass(cb, MTLLoadActionClear, MTLLoadActionLoad, b, .5f, red);
            pass(cb, MTLLoadActionClear, MTLLoadActionLoad, c, .2f, blue); pass(cb, MTLLoadActionLoad, MTLLoadActionLoad, all, .5f, green); });
        dirty();
        check("parts, then the whole", [&](uint32_t, uint32_t) { return G; }, [&](id<MTLCommandBuffer> cb) {
            pass(cb, MTLLoadActionClear, MTLLoadActionClear, a, .2f, red); pass(cb, MTLLoadActionClear, MTLLoadActionLoad, {}, .2f, red);
            pass(cb, MTLLoadActionClear, MTLLoadActionLoad, all, .5f, green); });
        dirty();
        check("each part against its own clear", [&](uint32_t x, uint32_t y) { return in(c, x, y) ? G : in(b, x, y) ? B : in(a, x, y) ? R : 0xff000000u; }, [&](id<MTLCommandBuffer> cb) {
            pass(cb, MTLLoadActionClear, MTLLoadActionClear, a, .3f, red); pass(cb, MTLLoadActionClear, MTLLoadActionLoad, b, .5f, blue);
            pass(cb, MTLLoadActionClear, MTLLoadActionLoad, c, .7f, green); });
        dirty();
        { id<MTLCommandBuffer> cb = [q commandBuffer]; pass(cb, MTLLoadActionClear, MTLLoadActionClear, a, .3f, red); pass(cb, MTLLoadActionClear, MTLLoadActionLoad, c, .3f, blue); [cb commit]; }
        check("kept for the next command buffer", [&](uint32_t x, uint32_t y) { return in(c, x, y) ? B : G; }, [&](id<MTLCommandBuffer> cb) {
            pass(cb, MTLLoadActionLoad, MTLLoadActionLoad, all, .5f, green); });
        std::vector<double> times;
        for (int k = 0; k < 12; ++k) { id<MTLCommandBuffer> cb = [q commandBuffer];
            for (int i = 0; i < 12; ++i) pass(cb, MTLLoadActionClear, MTLLoadActionLoad, a, .5f, red);
            [cb commit]; [cb waitUntilCompleted]; times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / 12); }
        std::sort(times.begin(), times.end()); printf("a part of the window: %.0f us for a pass\n", times[6]);
    }
    printf("%d of %d passed\n", count - bad, count); return bad != 0;
} }
