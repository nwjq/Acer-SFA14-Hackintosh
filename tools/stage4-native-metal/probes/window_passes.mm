// Many passes over one surface in a command buffer, as Chrome composites a page with glass elements. The driver may draw them
// to a copy of the surface. The same work on a private texture has to give the same pixels, whatever happens in between.
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <cstdio>
#include <cstring>
enum { W = 1678, H = 1010 };
static NSString *const source = @"#include <metal_stdlib>\nusing namespace metal; struct V { float4 p [[position]]; float2 u; };\n"
"vertex V vs(uint i [[vertex_id]], constant float4 &r [[buffer(0)]]) { float2 c(i & 1, i >> 1); return {float4(mix(r.xy, r.zw, c), .5, 1), c}; }\n"
"fragment float4 flat_color(V v [[stage_in]], constant float4 &c [[buffer(0)]]) { return c; }\n"
"fragment float4 look(V v [[stage_in]], texture2d<float> t [[texture(0)]]) { return t.read(uint2(v.u * 64)) * .5; }\n"
"kernel void sum(texture2d<float> t [[texture(0)]], device uint *o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) { o[p.y * 64 + p.x] = pack_float_to_unorm4x8(t.read(p + 300)); }";
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError *e = nil; id<MTLLibrary> l = [d newLibraryWithSource:source options:nil error:&e];
    if (!l) { printf("%s\n", e.description.UTF8String); return 1; }
    auto pipeline = [&](NSString *f) { MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new]; p.vertexFunction = [l newFunctionWithName:@"vs"]; p.fragmentFunction = [l newFunctionWithName:f];
        auto c = p.colorAttachments[0]; c.pixelFormat = MTLPixelFormatBGRA8Unorm; c.blendingEnabled = YES; c.sourceRGBBlendFactor = c.sourceAlphaBlendFactor = MTLBlendFactorOne;
        c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha; return [d newRenderPipelineStateWithDescriptor:p error:nil]; };
    id<MTLRenderPipelineState> color = pipeline(@"flat_color"), look = pipeline(@"look");
    id<MTLComputePipelineState> sum = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"sum"] error:nil];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    IOSurfaceRef surface = IOSurfaceCreate((CFDictionaryRef)@{(id)kIOSurfaceWidth: @(W), (id)kIOSurfaceHeight: @(H), (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA')});
    MTLTextureDescriptor *sd = [td copy]; sd.storageMode = MTLStorageModeShared;
    id<MTLTexture> targets[2] = {[d newTextureWithDescriptor:sd iosurface:surface plane:0], nil};
    td.storageMode = MTLStorageModePrivate; targets[1] = [d newTextureWithDescriptor:td];
    id<MTLCommandQueue> queues[2] = {[d newCommandQueue], [d newCommandQueue]};
    id<MTLBuffer> seed = [d newBufferWithLength:W * 4 * H options:0]; for (int i = 0; i < W * H; ++i) ((uint32_t *)seed.contents)[i] = i * 2654435761u | 0xff000000u;
    id<MTLBuffer> image[2], part[2], sums[2];
    for (int i : {0, 1}) { image[i] = [d newBufferWithLength:W * 4 * H options:0]; part[i] = [d newBufferWithLength:200 * 4 * 200 options:0];
        sums[i] = [d newBufferWithLength:64 * 64 * 4 options:0]; }
    int bad = 0, count = 0; double busy = 0;
    enum { Copy = 1, Sample = 2, Write = 4, Signal = 8, View = 16, Clear = 32, Compute = 64 };
    const struct { const char *name; int passes, what; } tests[] = {{"passes only", 6, 0}, {"copies out of the surface", 8, Copy}, {"the surface as a texture", 6, Sample}, {"a write in between", 7, Write},
        {"a signal in between", 9, Signal}, {"a pass over a view", 8, View}, {"cleared first", 6, Clear}, {"a compute pass reads it", 6, Compute}, {"two passes", 2, Copy}, {"all of it", 12, 127}};
    for (const auto &t : tests) for (int frame = 0; frame < 3; ++frame) {
        for (int i : {0, 1}) {
            id<MTLTexture> target = targets[i]; id<MTLCommandBuffer> cb = [queues[i] commandBuffer]; id<MTLSharedEvent> event = [d newSharedEvent];
            auto blit = [&](auto f) { id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder]; f(b); [b endEncoding]; };
            if (frame == 0) blit([&](id<MTLBlitCommandEncoder> b) { [b copyFromBuffer:seed sourceOffset:0 sourceBytesPerRow:W * 4 sourceBytesPerImage:0 sourceSize:MTLSizeMake(W, H, 1) toTexture:target destinationSlice:0 destinationLevel:0 destinationOrigin:{}]; });
            for (int n = 0; n < t.passes; ++n) {
                MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor new]; r.colorAttachments[0].texture = target; r.colorAttachments[0].storeAction = MTLStoreActionStore;
                r.colorAttachments[0].loadAction = n == 0 && (t.what & Clear) ? MTLLoadActionClear : MTLLoadActionLoad; r.colorAttachments[0].clearColor = MTLClearColorMake(.2, .4, .6, 1);
                if ((t.what & View) && n == 5) r.colorAttachments[0].texture = [target newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
                id<MTLRenderCommandEncoder> p = [cb renderCommandEncoderWithDescriptor:r]; [p setRenderPipelineState:color]; [p setScissorRect:MTLScissorRect{NSUInteger(31 * n), NSUInteger(17 * n), 900, 700}];
                simd_float4 all = {-1, 1, 1, -1}, c = {.1f * (n % 5), .3f / (n + 1), .2f, .4f}; [p setVertexBytes:&all length:16 atIndex:0]; [p setFragmentBytes:&c length:16 atIndex:0];
                [p drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4]; [p endEncoding];
                if ((t.what & Copy) && n % 2) blit([&](id<MTLBlitCommandEncoder> b) { [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(100 + n, 50, 0) sourceSize:MTLSizeMake(200, 200, 1) toBuffer:part[i] destinationOffset:0 destinationBytesPerRow:800 destinationBytesPerImage:0]; });
                if ((t.what & Write) && n == 3) blit([&](id<MTLBlitCommandEncoder> b) { [b copyFromBuffer:seed sourceOffset:0 sourceBytesPerRow:W * 4 sourceBytesPerImage:0 sourceSize:MTLSizeMake(333, 222, 1) toTexture:target destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(99, 88, 0)]; });
                if ((t.what & Sample) && n == 2) {
                    MTLTextureDescriptor *td2 = [td copy]; td2.width = td2.height = 64; id<MTLTexture> small = [d newTextureWithDescriptor:td2]; MTLRenderPassDescriptor *s = [MTLRenderPassDescriptor new];
                    s.colorAttachments[0].texture = small; s.colorAttachments[0].loadAction = MTLLoadActionClear; s.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> k = [cb renderCommandEncoderWithDescriptor:s]; [k setRenderPipelineState:look]; [k setVertexBytes:&all length:16 atIndex:0]; [k setFragmentTexture:target atIndex:0];
                    [k drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4]; [k endEncoding];
                    blit([&](id<MTLBlitCommandEncoder> b) { [b copyFromTexture:small sourceSlice:0 sourceLevel:0 sourceOrigin:{} sourceSize:MTLSizeMake(64, 64, 1) toTexture:target destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(700, 600, 0)]; });
                }
                if ((t.what & Compute) && n == 4) { id<MTLComputeCommandEncoder> k = [cb computeCommandEncoder]; [k setComputePipelineState:sum]; [k setTexture:target atIndex:0]; [k setBuffer:sums[i] offset:0 atIndex:0];
                    [k dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [k endEncoding]; }
                if ((t.what & Signal) && n == 4) [cb encodeSignalEvent:event value:1];
            }
            [cb commit]; [cb waitUntilCompleted]; if (!i) busy += cb.GPUEndTime - cb.GPUStartTime; if (cb.error) { printf("%s\n", cb.error.description.UTF8String); ++bad; }
            id<MTLCommandBuffer> rb = [queues[i] commandBuffer]; id<MTLBlitCommandEncoder> b = [rb blitCommandEncoder];
            [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:{} sourceSize:MTLSizeMake(W, H, 1) toBuffer:image[i] destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:0]; [b endEncoding]; [rb commit]; [rb waitUntilCompleted];
        }
        auto differ = [](const __strong id<MTLBuffer> *b) { int n = 0; const uint32_t *x = (const uint32_t *)b[0].contents, *y = (const uint32_t *)b[1].contents; for (size_t i = 0; i < b[0].length / 4; ++i) n += x[i] != y[i]; return n; };
        // What another process, or the processor, finds in the surface.
        int memory = 0; IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nil); for (int y = 0; y < H; ++y) memory += memcmp((char *)IOSurfaceGetBaseAddress(surface) + y * IOSurfaceGetBytesPerRow(surface), (char *)image[1].contents + y * W * 4, W * 4) != 0;
        IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nil);
        const int a = differ(image), b = differ(part), c = differ(sums); ++count; bad += a || b || c || memory;
        printf("%s %s, frame %d: image %d, copied part %d, compute %d, rows in memory %d\n", a || b || c || memory ? "FAIL" : "PASS", t.name, frame, a, b, c, memory);
    }
    printf("%.1f ms on the GPU for the surface\n", busy * 1e3); printf("%d of %d passed\n", count - bad, count); return bad != 0;
} }
