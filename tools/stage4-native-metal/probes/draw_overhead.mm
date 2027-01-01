// SPDX-License-Identifier: MIT
// WS=1 ./draw_overhead [size] [draws]     GPU time of a draw by what changes before it
//
// Draws small quads into a 512x512 target with a memoryless color(1), as CoreAnimation does, and changes one kind of state between them.
// Times are per draw, on the clock of the GPU, best of 12.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct In { float2 p [[attribute(0)]]; float2 t [[attribute(1)]]; };
struct Out { float4 p [[position]]; float2 t; };
vertex Out corner(In in [[stage_in]], constant float4x4 &m [[buffer(1)]]) { return {m * float4(in.p, 0, 1), in.t}; }
struct Params { half4 color; half4x4 m; };
fragment half4 plainA(Out in [[stage_in]], constant Params &q [[buffer(0)]]) { return q.color; }
fragment half4 plainB(Out in [[stage_in]], constant Params &q [[buffer(0)]]) { return q.color.bgra * 0.5h; }
fragment half4 texA(Out in [[stage_in]], constant Params &q [[buffer(0)]], texture2d<half> t [[texture(3)]], sampler s [[sampler(3)]]) { return q.m * t.sample(s, in.t); }
fragment half4 texB(Out in [[stage_in]], constant Params &q [[buffer(0)]], texture2d<half> t [[texture(3)]], sampler s [[sampler(3)]]) { return t.sample(s, in.t) * q.color; }
struct Two { half4 a [[color(0)]]; half4 b [[color(1)]]; };
struct Second { half4 b [[color(1)]]; };
fragment half4 fetch(Out in [[stage_in]], constant Params &q [[buffer(0)]], Two d) { return d.a * 0.5h + d.b * q.color; }
fragment Second second(Out in [[stage_in]], constant Params &q [[buffer(0)]]) { return {q.color}; }
)";

int main(int argc, char **argv) {
    @autoreleasepool {
        if (getenv("WS")) setprogname("WindowServer");
        setenv("NM_GPU_TIMESTAMPS", "1", 0);
        const int size = argc > 1 ? atoi(argv[1]) : 2, draws = argc > 2 ? atoi(argv[2]) : 400;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&error];
        if (!lib) return printf("%s\n", error.localizedDescription.UTF8String), 2;
        auto vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[0].format = vd.attributes[1].format = MTLVertexFormatFloat2;
        vd.attributes[1].offset = 8;
        vd.attributes[0].bufferIndex = vd.attributes[1].bufferIndex = 2;
        vd.layouts[2].stride = 16;
        auto pipe = [&](NSString *fs, int blend, bool two) {
            auto d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [lib newFunctionWithName:@"corner"];
            d.fragmentFunction = [lib newFunctionWithName:fs];
            d.vertexDescriptor = vd;
            d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            d.colorAttachments[two ? 0 : 1].writeMask = 0;
            if (blend) {
                auto a = d.colorAttachments[two ? 1 : 0];
                a.blendingEnabled = YES;
                a.destinationRGBBlendFactor = a.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            }
            NSError *e = nil;
            id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
            if (!p) printf("%s\n", e.localizedDescription.UTF8String), exit(2);
            return p;
        };
        id<MTLRenderPipelineState> plainA = pipe(@"plainA", 0, false), plainB = pipe(@"plainB", 0, false), texA = pipe(@"texA", 1, false),
                                   texB = pipe(@"texB", 1, false), fetch = pipe(@"fetch", 0, false), second = pipe(@"second", 0, true);
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:512 height:512 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> target = [dev newTextureWithDescriptor:td], source = [dev newTextureWithDescriptor:td], source2 = [dev newTextureWithDescriptor:td];
        td.pixelFormat = MTLPixelFormatRGBA16Float;
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeMemoryless;
        id<MTLTexture> spare = [dev newTextureWithDescriptor:td];
        id<MTLSamplerState> sampler = [dev newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
        // A quad for each draw at its own place
        std::vector<float> v;
        for (int i = 0; i < draws; ++i) {
            const float x = (i % 20) * 25, y = (i / 20 % 20) * 25, w = size;
            const float q[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
            for (auto &c : q) for (float f : {x + c[0] * w, y + c[1] * w, c[0], c[1]}) v.push_back(f);
        }
        id<MTLBuffer> vertices = [dev newBufferWithBytes:v.data() length:v.size() * 4 options:0];
        const float matrix[16] = {2 / 512.f, 0, 0, 0, 0, -2 / 512.f, 0, 0, 0, 0, 1, 0, -1, 1, 0, 1};
        struct { __fp16 color[4], m[16]; } params = {{.1, .2, .3, 1}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
        struct Case { const char *name; id<MTLRenderPipelineState> a, b; bool vertex, bytes, texture, scissor, barrier; };
        const Case cases[] = {{"nothing", plainA, plainA}, {"vertex buffer offset", plainA, plainA, true}, {"fragment bytes", plainA, plainA, false, true},
                              {"scissor", plainA, plainA, false, false, false, true},
                              {"pipeline", plainA, plainB}, {"pipeline with texture", texA, texB}, {"texture", texA, texA, false, false, true},
                              {"pipeline, bytes, vertices, texture", texA, texB, true, true, true},
                              {"fetch, one pipeline", fetch, fetch}, {"fetch after color(1)", second, fetch}};
        for (const Case &c : cases) {
            double best = 1e9;
            for (int n : {draws, 0}) {
                double t = 1e9;
                for (int r = 0; r < 12; ++r) {
                    @autoreleasepool {
                        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = target;
                        rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        rp.colorAttachments[1].texture = spare;
                        rp.colorAttachments[1].loadAction = MTLLoadActionDontCare;
                        rp.colorAttachments[1].storeAction = MTLStoreActionDontCare;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                        [e setRenderPipelineState:c.a];
                        [e setVertexBytes:matrix length:64 atIndex:1];
                        [e setVertexBuffer:vertices offset:0 atIndex:2];
                        [e setFragmentBytes:&params length:sizeof params atIndex:0];
                        [e setFragmentTexture:source atIndex:3];
                        [e setFragmentSamplerState:sampler atIndex:3];
                        for (int i = 0; i < n; ++i) {
                            if (c.a != c.b) [e setRenderPipelineState:i & 1 ? c.b : c.a];
                            if (c.vertex) [e setVertexBufferOffset:i * 96 atIndex:2];
                            if (c.bytes) params.color[0] = i / 1000.f, [e setFragmentBytes:&params length:sizeof params atIndex:0];
                            if (c.texture) [e setFragmentTexture:i & 1 ? source : source2 atIndex:3];
                            if (c.scissor) [e setScissorRect:MTLScissorRect{0, 0, 512, NSUInteger(511 + (i & 1))}];
                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:c.vertex ? 0 : i * 6 vertexCount:6];
                        }
                        [e endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        t = std::min(t, (cb.GPUEndTime - cb.GPUStartTime) * 1e6);
                    }
                }
                best = n ? t : best - t;
            }
            printf("%-38s %6.3f us\n", c.name, best / draws);
        }
    }
}
