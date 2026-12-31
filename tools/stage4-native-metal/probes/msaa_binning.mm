// SPDX-License-Identifier: MIT
// Multisampled passes over many tiles with many draws and mixed state, one checksum per scene. Run it with
// NATIVE_METAL_MSAA_BINNING=0 and =2: the lines must be the same.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <vector>
static const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
struct In { float2 pos [[attribute(0)]]; float4 color [[attribute(1)]]; };
struct Out { float4 pos [[position]]; float4 color; float size [[point_size]]; float clip [[clip_distance]] [1]; };
struct Draw { float2 at; float2 scale; float z; float clip; };
vertex Out vs(In in [[stage_in]], constant Draw &d [[buffer(1)]], uint i [[instance_id]]) {
    Out o;
    o.pos = float4(d.at + in.pos * d.scale + float2(i % 5, i / 5) * 0.11, d.z + i * 0.003, 1);
    o.color = in.color; o.size = 9; o.clip[0] = in.pos.x + d.clip;
    return o;
}
struct FIn { float4 pos [[position]]; float4 color; };
fragment float4 fs(FIn in [[stage_in]], constant float4 &tint [[buffer(0)]]) { return in.color * tint; }
fragment float4 holes(FIn in [[stage_in]], constant float4 &tint [[buffer(0)]]) {
    if ((uint(in.pos.x) / 7 + uint(in.pos.y) / 5) % 3 == 0) discard_fragment();
    return in.color * tint;
}
)msl";
struct Vertex { float pos[2], color[4]; };
struct Draw { float at[2], scale[2], z, clip; };

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(source) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        uint32_t seed = 77;
        auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return float(seed >> 8) / float(1 << 24); };
        std::vector<Vertex> v(96);
        for (auto &x : v) x = {{rnd() * 2 - 1, rnd() * 2 - 1}, {rnd(), rnd(), rnd(), 0.3f + rnd() * 0.7f}};
        std::vector<uint16_t> idx(96);
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = i % 13 == 12 ? 0xFFFF : uint16_t(rnd() * 95);
        std::vector<uint32_t> list(96);
        for (auto &x : list) x = uint32_t(rnd() * 95);
        id<MTLBuffer> vb = [dev newBufferWithBytes:v.data() length:v.size() * sizeof(Vertex) options:0];
        id<MTLBuffer> strip = [dev newBufferWithBytes:idx.data() length:idx.size() * 2 options:0];
        id<MTLBuffer> lists = [dev newBufferWithBytes:list.data() length:list.size() * 4 options:0];
        auto vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[0].format = MTLVertexFormatFloat2;
        vd.attributes[1].format = MTLVertexFormatFloat4; vd.attributes[1].offset = 8;
        vd.layouts[0].stride = sizeof(Vertex);
        const struct { int w, h, samples; MTLPixelFormat color, depth; bool load; } scenes[] = {
            {1600, 1200, 4, MTLPixelFormatBGRA8Unorm, MTLPixelFormatDepth32Float, false},
            {1600, 1200, 4, MTLPixelFormatBGRA8Unorm, MTLPixelFormatDepth32Float_Stencil8, false},
            {2844, 1830, 4, MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, false},
            {2844, 1830, 2, MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, false},
            {1999, 1501, 4, MTLPixelFormatBGRA8Unorm_sRGB, MTLPixelFormatDepth32Float_Stencil8, true},
            {3840, 2160, 4, MTLPixelFormatBGRA8Unorm, MTLPixelFormatDepth32Float_Stencil8, false},
        };
        int scene = 0;
        for (auto &s : scenes) {
            const bool stencil = s.depth == MTLPixelFormatDepth32Float_Stencil8, depth = s.depth != MTLPixelFormatInvalid;
            id<MTLRenderPipelineState> pso[4];
            for (int i = 0; i < 4; ++i) {
                auto pd = [MTLRenderPipelineDescriptor new];
                pd.vertexDescriptor = vd;
                pd.vertexFunction = [lib newFunctionWithName:@"vs"];
                pd.fragmentFunction = [lib newFunctionWithName:i & 1 ? @"holes" : @"fs"];
                pd.rasterSampleCount = s.samples;
                auto ca = pd.colorAttachments[0];
                ca.pixelFormat = s.color;
                if (i & 2) {
                    ca.blendingEnabled = YES;
                    ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                    ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                }
                pd.depthAttachmentPixelFormat = s.depth;
                if (stencil) pd.stencilAttachmentPixelFormat = s.depth;
                pso[i] = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
                if (!pso[i]) { NSLog(@"%@", error); return 2; }
            }
            id<MTLDepthStencilState> ds[4];
            for (int i = 0; i < 4; ++i) {
                auto dd = [MTLDepthStencilDescriptor new];
                if (depth) { dd.depthCompareFunction = i & 1 ? MTLCompareFunctionLess : MTLCompareFunctionAlways; dd.depthWriteEnabled = i != 3; }
                if (stencil) {
                    auto st = [MTLStencilDescriptor new];
                    st.stencilCompareFunction = i == 2 ? MTLCompareFunctionEqual : MTLCompareFunctionAlways;
                    st.depthStencilPassOperation = i == 1 ? MTLStencilOperationIncrementClamp : MTLStencilOperationKeep;
                    dd.frontFaceStencil = dd.backFaceStencil = st;
                }
                ds[i] = [dev newDepthStencilStateWithDescriptor:dd];
            }
            auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:s.color width:s.w height:s.h mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModePrivate;
            id<MTLTexture> target = [dev newTextureWithDescriptor:td], zs = nil;
            td.textureType = MTLTextureType2DMultisample; td.sampleCount = s.samples;
            id<MTLTexture> color = [dev newTextureWithDescriptor:td];
            td.usage = MTLTextureUsageRenderTarget;
            if (depth) { td.pixelFormat = s.depth; zs = [dev newTextureWithDescriptor:td]; }
            const NSUInteger row = s.w * (s.color == MTLPixelFormatRGBA16Float ? 8 : 4);
            id<MTLBuffer> out = [dev newBufferWithLength:row * s.h options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            for (int pass = 0; pass < (s.load ? 2 : 1); ++pass) {
                const bool last = !s.load || pass == 1;
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                auto a = rp.colorAttachments[0];
                a.texture = color; a.resolveTexture = last ? target : nil;
                a.loadAction = pass ? MTLLoadActionLoad : MTLLoadActionClear;
                a.clearColor = MTLClearColorMake(0.1, 0.2, 0.3, 1);
                a.storeAction = last ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
                if (depth) {
                    rp.depthAttachment.texture = zs; rp.depthAttachment.clearDepth = 1;
                    rp.depthAttachment.loadAction = a.loadAction;
                    rp.depthAttachment.storeAction = last ? MTLStoreActionDontCare : MTLStoreActionStore;
                }
                if (stencil) {
                    rp.stencilAttachment.texture = zs;
                    rp.stencilAttachment.loadAction = a.loadAction;
                    rp.stencilAttachment.storeAction = rp.depthAttachment.storeAction;
                }
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                [e setVertexBuffer:vb offset:0 atIndex:0];
                for (int i = 0; i < 160; ++i) {
                    [e setRenderPipelineState:pso[int(rnd() * 4)]];
                    if (depth) [e setDepthStencilState:ds[int(rnd() * 4)]];
                    if (stencil) [e setStencilReferenceValue:uint32_t(rnd() * 3)];
                    if (depth && i % 9 == 0) [e setDepthBias:rnd() * 100 slopeScale:rnd() clamp:0];
                    [e setCullMode:MTLCullMode(int(rnd() * 3))];
                    [e setFrontFacingWinding:i & 1 ? MTLWindingClockwise : MTLWindingCounterClockwise];
                    [e setTriangleFillMode:i % 11 == 10 ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
                    const NSUInteger x = NSUInteger(rnd() * s.w * 0.6), y = NSUInteger(rnd() * s.h * 0.6);
                    const MTLScissorRect full = {0, 0, NSUInteger(s.w), NSUInteger(s.h)};
                    const MTLScissorRect part = {x, y, NSUInteger((s.w - x) * (0.2 + 0.8 * rnd())), NSUInteger((s.h - y) * (0.2 + 0.8 * rnd()))};
                    [e setScissorRect:i % 3 ? full : part];
                    [e setViewport:i % 5 ? MTLViewport{0, 0, double(s.w), double(s.h), 0, 1}
                                         : MTLViewport{x * 0.5, y * 0.5, s.w * 0.6, s.h * 0.7, 0.1, 0.9}];
                    const float scale = i % 4 ? 0.12f : 0.7f;
                    Draw d{{rnd() * 2 - 1, rnd() * 2 - 1}, {scale, scale}, rnd() * 0.8f, i % 7 ? 2.0f : 0.2f};
                    [e setVertexBytes:&d length:sizeof(d) atIndex:1];
                    const float tint[4] = {rnd(), rnd(), rnd(), 0.4f + 0.6f * rnd()};
                    [e setFragmentBytes:tint length:16 atIndex:0];
                    const NSUInteger instances = i % 6 == 5 ? 13 : 1;
                    switch (i % 5) {
                    case 0: [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:i % 30 vertexCount:60 instanceCount:instances]; break;
                    case 1: [e drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip indexCount:96 indexType:MTLIndexTypeUInt16 indexBuffer:strip indexBufferOffset:0 instanceCount:instances]; break;
                    case 2: [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:90 indexType:MTLIndexTypeUInt32 indexBuffer:lists indexBufferOffset:8 instanceCount:instances]; break;
                    case 3: [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:96 instanceCount:instances]; break;
                    default: [e drawPrimitives:MTLPrimitiveTypeLineStrip vertexStart:0 vertexCount:96 instanceCount:instances]; break;
                    }
                }
                [e endEncoding];
            }
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(s.w, s.h, 1)
                      toBuffer:out destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * s.h];
            [b endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 3; }
            uint64_t sum = 1469598103934665603ull, same = 0;
            const uint32_t *p = (const uint32_t *)out.contents;
            for (NSUInteger i = 0; i < row / 4 * s.h; ++i) { sum = (sum ^ p[i]) * 1099511628211ull; same += p[i] == p[0]; }
            fprintf(stderr, "scene %d %.2f ms\n", scene, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            printf("scene %d %dx%d %dx sum %016llx background %.0f%%\n", scene++, s.w, s.h, s.samples, sum, same * 100.0 / (row / 4 * s.h));
            fflush(stdout);
        }
    }
}
