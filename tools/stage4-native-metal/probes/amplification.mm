// SPDX-License-Identifier: MIT
// Verify routing by reading every pixel, including untouched layers and
// pixels outside the mapped viewports. No window or headset is needed.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Out {
    float4 position [[position]];
    uint4 tag [[flat]];
#if BASE
    uint layer [[render_target_array_index]];
    uint vp [[viewport_array_index]];
#endif
};
vertex Out vert(uint v [[vertex_id]], uint i [[instance_id]], ushort a [[amplification_id]],
                ushort count [[amplification_count]]) {
    Out o;
    o.position=float4(v%3==1 ? 3 : -1,v%3==2 ? 3 : -1,.25,1);
    o.tag=uint4(a,count,i,v/3);
#if BASE
    o.layer=1; o.vp=1;
#endif
    return o;
}
fragment uint4 frag(Out in [[stage_in]], ushort a [[amplification_id]], ushort count [[amplification_count]]) {
    if(in.tag.z == 8 && uint(in.position.x)%12 < 6) discard_fragment();
    uint4 result = in.tag + uint4(32*a,16*count,0,0);
#if BASE
    result.zw += 16*uint2(in.layer,in.vp);
#endif
    return result;
}
)";
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static unsigned cases, failures;
static constexpr unsigned clear = 0x2c21160b;
enum Draw { Direct, Indexed, Indirect, IndexedIndirect };
static id<MTLRenderPipelineState> build(id<MTLLibrary> lib, unsigned maximum, bool depth) {
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vert"];
    d.fragmentFunction = [lib newFunctionWithName:@"frag"];
    d.maxVertexAmplificationCount = maximum;
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Uint;
    if (depth)
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    NSError *e = nil;
    auto p = [device newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p)
        fprintf(stderr, "pipeline %s\n", e.localizedDescription.UTF8String);
    return p;
}
static id<MTLTexture> array(MTLPixelFormat fmt, unsigned w, unsigned height, unsigned slices, unsigned level,
                            bool priv) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                width:w << level
                                                               height:height << level
                                                            mipmapped:level != 0];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = priv ? MTLStorageModePrivate : MTLStorageModeShared;
    d.textureType = slices == 1 ? MTLTextureType2D : MTLTextureType2DArray;
    d.arrayLength = slices;
    return [device newTextureWithDescriptor:d];
}
struct Config {
    unsigned base, views;
    Draw kind;
    bool priv = false;
    unsigned mip = 0, slice = 0;
    bool depth = false, parallel = false, unmapped = false, reset = false;
    bool flat = false, instanced = false;
};
static bool run(const Config &cfg, id<MTLRenderPipelineState> p) {
    const unsigned w = 48, h = 13, layers = cfg.flat ? 1 : 4;
    const unsigned instances = cfg.instanced ? 2 : 1;
    auto t = array(MTLPixelFormatRGBA8Uint, w, h, layers + cfg.slice, cfg.mip, cfg.priv);
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.renderTargetArrayLength = layers;
    auto att = pass.colorAttachments[0];
    att.texture = t;
    att.level = cfg.mip;
    att.slice = cfg.slice;
    att.loadAction = MTLLoadActionClear;
    att.storeAction = MTLStoreActionStore;
    att.clearColor = MTLClearColorMake(11, 22, 33, 44);
    if (!p || !t)
        return false;
    if (cfg.depth) {
        pass.depthAttachment.texture = array(MTLPixelFormatDepth32Float, w, h, layers, 0, true);
        pass.depthAttachment.clearDepth = 1.0;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        if (!pass.depthAttachment.texture)
            return false;
    }
    auto cb = [queue commandBuffer];
    auto group = cfg.parallel ? [cb parallelRenderCommandEncoderWithDescriptor:pass] : nil;
    auto enc = cfg.parallel ? [group renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:pass];
    if (!enc)
        return false;
    [enc setRenderPipelineState:p];
    if (cfg.depth) {
        auto ds = [MTLDepthStencilDescriptor new];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        [enc setDepthStencilState:[device newDepthStencilStateWithDescriptor:ds]];
    }
    MTLViewport vp[4];
    MTLScissorRect sc[4];
    for (unsigned j = 0; j < 4; ++j) {
        vp[j] = {12. * j, 0, 12, h, 0, 1};
        sc[j] = {12 * j, 0, 12, h};
    }
    [enc setViewports:vp count:4];
    [enc setScissorRects:sc count:4];
    MTLVertexAmplificationViewMapping m[8]{};
    std::vector<uint32_t> expected(w * h * layers, clear);
    auto mark = [&](unsigned v, unsigned l, unsigned i, unsigned count) {
        uint32_t value = 33 * i + (17 * count << 8) + (7u << 16) + (1u << 24);
        if (cfg.base)
            value += (l << 20) + (v << 28);
        for (unsigned y = 0; y < h; ++y)
            for (unsigned x = 0; x < 12; ++x)
                expected[(l * h + y) * w + v * 12 + x] = value + (cfg.instanced && x >= 6 ? 1u << 16 : 0);
    };
    unsigned views = std::max(1u, cfg.views);
    for (unsigned i = 0; i < views; i++) {
        if (cfg.views && !cfg.unmapped)
            m[i] = {(2 * i + 1) % 3, cfg.flat ? 0 : (i / 3 + 1) % 3};
        mark(m[i].viewportArrayIndexOffset + cfg.base, m[i].renderTargetArrayIndexOffset + cfg.base, i, views);
    }
    if (cfg.views)
        [enc setVertexAmplificationCount:cfg.views viewMappings:cfg.unmapped ? nullptr : m];
    memset(m, 0, sizeof m); // The encoder must snapshot the caller's mapping.
    uint16_t indices[] = {99, 0, 1, 2};
    auto ib = [device newBufferWithBytes:indices length:sizeof indices options:0];
    uint32_t args[] = {99, 3, instances, 3, 7, 0};
    if (cfg.kind == IndexedIndirect) {
        args[3] = 1;
        args[4] = 3;
        args[5] = 7;
    }
    auto buf = [device newBufferWithBytes:args length:sizeof args options:0];
    switch (cfg.kind) {
    case Direct:
        [enc drawPrimitives:MTLPrimitiveTypeTriangle
                vertexStart:3
                vertexCount:3
              instanceCount:instances
               baseInstance:7];
        break;
    case Indexed:
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:3
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:ib
                 indexBufferOffset:2
                     instanceCount:instances
                        baseVertex:3
                      baseInstance:7];
        break;
    case Indirect:
        [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:buf indirectBufferOffset:4];
        break;
    case IndexedIndirect:
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:ib
                 indexBufferOffset:0
                    indirectBuffer:buf
              indirectBufferOffset:4];
        break;
    }
    if (cfg.reset) {
        [enc setVertexAmplificationCount:1 viewMappings:nullptr];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle
                vertexStart:3
                vertexCount:3
              instanceCount:instances
               baseInstance:7];
        mark(cfg.base, cfg.base, 0, 1);
    }
    [enc endEncoding];
    [group endEncoding];
    const unsigned pitch = 256, stride = pitch * h;
    auto out = [device newBufferWithLength:layers * stride options:MTLResourceStorageModeShared];
    if (!out)
        return false;
    auto blit = [cb blitCommandEncoder];
    for (unsigned i = 0; i < layers; ++i)
        [blit copyFromTexture:t
                         sourceSlice:i + cfg.slice
                         sourceLevel:cfg.mip
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(w, h, 1)
                            toBuffer:out
                   destinationOffset:stride * i
              destinationBytesPerRow:pitch
            destinationBytesPerImage:stride];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU %s\n", cb.error.localizedDescription.UTF8String);
        return false;
    }
    auto data = static_cast<const uint32_t *>(out.contents);
    for (unsigned y = 0; y < h * layers; y++)
        for (unsigned x = 0; x < w; x++) {
            uint32_t got = data[y * (pitch / 4) + x], want = expected[y * w + x];
            if (got != want) {
                printf("x=%u y=%u layer=%u got=%08x wanted=%08x ", x, y % h, y / h, got, want);
                return false;
            }
        }
    return true;
}
static void test(const Config &cfg, id<MTLRenderPipelineState> p) {
    @autoreleasepool {
        bool ok = run(cfg, p);
        cases++;
        failures += !ok;
        if (!ok)
            printf("FAIL base=%u views=%u draw=%d private=%u mip=%u first=%u depth=%u parallel=%u nil=%u reset=%u "
                   "flat=%u instances=%u\n",
                   cfg.base, cfg.views, cfg.kind, cfg.priv, cfg.mip, cfg.slice, cfg.depth, cfg.parallel,
                   cfg.unmapped, cfg.reset, cfg.flat, cfg.instanced);
        fflush(stdout);
    }
}
int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        if (!queue)
            return 2;
        for (unsigned i = 1; i <= 8; i++)
            if (![device supportsVertexAmplificationCount:i]) {
                printf("unsupported %u\n", i);
                return 2;
            }
        for (unsigned base : {0u, 1u}) {
            auto opts = [MTLCompileOptions new];
            opts.preprocessorMacros = @{@"BASE" : @(base)};
            NSError *e = nil;
            auto lib = [device newLibraryWithSource:source options:opts error:&e];
            if (!lib) {
                fprintf(stderr, "MSL %s\n", e.localizedDescription.UTF8String);
                return 2;
            }
            auto single = build(lib, 1, false), multi = build(lib, 8, false), depth = build(lib, 8, true);
            test({base, 0, Direct}, single);
            for (auto path : {Direct, Indexed, Indirect, IndexedIndirect})
                for (unsigned i = 0; i <= 8; i++)
                    test({base, i, path}, multi);
            for (bool priv : {false, true}) {
                test({base, 2, Direct, priv, 1}, multi);
                test({base, 4, Indexed, priv, 0, 1}, multi);
                test({base, 3, IndexedIndirect, priv, 1, 1}, multi);
                test({base, 2, Direct, priv, 0, 0, true}, depth);
                test({base, 2, Direct, priv, 0, 0, false, true}, multi);
                test({base, 2, Direct, priv, 0, 0, false, false, true}, multi);
                test({base, 2, Indexed, priv, 0, 0, false, false, false, true}, multi);
            }
            for (auto kind : {Direct, Indexed, Indirect, IndexedIndirect}) {
                auto cfg = Config{base, 3, kind};
                cfg.instanced = true;
                test(cfg, multi);
                if (!base) {
                    cfg.flat = true;
                    test(cfg, multi);
                }
            }
            test({base, 0, Indexed}, single);
        }
        printf("%u cases %u failed\n", cases, failures);
        return failures ? 1 : 0;
    }
}
