// SPDX-License-Identifier: MIT
// Which pixels one-pixel lines cover (UniXNU/NativeMetal PR 164). Draws one line in each 16x16 cell and prints
// the coverage as hex rows; run it on both machines and compare the logs. Argument 4 uses 4x multisampling and
// prints the resolved level of every pixel. A second argument draws the same vertices another way: 1 sets a depth
// bias after the pipeline, 2 as one line strip per cell pair, 3 as wireframe triangles.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

int main(int argc, char **argv) {
    @autoreleasepool {
        const int samples = argc > 1 ? atoi(argv[1]) : 1;
        const int mode = argc > 2 ? atoi(argv[2]) : 0;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 vs(uint i [[vertex_id]], const device float2 *p [[buffer(0)]]) {
    return float4(p[i].x / 128.0 - 1.0, 1.0 - p[i].y / 128.0, 0, 1);
}
fragment float4 fs() { return float4(1); }
)" options:nil error:&error];
        std::vector<float> p;
        auto line = [&](float x0, float y0, float x1, float y1) {
            const int cell = int(p.size() / 4);
            const float cx = (cell % 16) * 16, cy = (cell / 16) * 16;
            p.insert(p.end(), {cx + x0, cy + y0, cx + x1, cy + y1});
        };
        // Axis aligned and diagonal lines ending on centres, corners and quarters.
        for (float o : {0.0f, 0.25f, 0.5f, 0.75f}) {
            line(2 + o, 4.5f, 12 + o, 4.5f);
            line(4.5f, 2 + o, 4.5f, 12 + o);
            line(2, 4 + o, 12, 4 + o);
            line(4 + o, 2, 4 + o, 12);
            line(2 + o, 2 + o, 12 + o, 12 + o);
            line(12 + o, 2 + o, 2 + o, 12 + o);
            line(12 + o, 4.5f, 2 + o, 4.5f);
            line(4.5f, 12 + o, 4.5f, 2 + o);
        }
        // Arbitrary endpoints in sixteenths of a pixel.
        uint32_t seed = 12345;
        auto next = [&] {
            seed = seed * 1103515245u + 12345u;
            return 1 + ((seed >> 16) % 224) / 16.0f;
        };
        while (p.size() < 256 * 4) {
            const float x0 = next(), y0 = next(), x1 = next(), y1 = next();
            line(x0, y0, x1, y1);
        }
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                      width:256 height:256 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> target = [dev newTextureWithDescriptor:td];
        id<MTLTexture> multisample = nil;
        if (samples > 1) {
            td.textureType = MTLTextureType2DMultisample;
            td.sampleCount = samples;
            td.storageMode = MTLStorageModePrivate;
            multisample = [dev newTextureWithDescriptor:td];
        }
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vs"];
        pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
        pd.rasterSampleCount = samples;
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = multisample ?: target;
        rp.colorAttachments[0].resolveTexture = multisample ? target : nil;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = multisample ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:pso];
        [e setVertexBytes:p.data() length:p.size() * 4 atIndex:0];
        if (mode == 1)
            [e setDepthBias:1 slopeScale:1 clamp:0];
        if (mode == 3) {
            [e setTriangleFillMode:MTLTriangleFillModeLines];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:510];
        } else if (mode == 2) {
            for (int i = 0; i < 512; i += 4)
                [e drawPrimitives:MTLPrimitiveTypeLineStrip vertexStart:i vertexCount:4];
        } else {
            [e drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:512];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::vector<uint8_t> pixels(256 * 256);
        [target getBytes:pixels.data() bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0];
        for (int y = 0; y < 256; y++) {
            printf("row %3d ", y);
            for (int x = 0; x < 256; x++)
                putchar("0123456789abcdef"[pixels[y * 256 + x] >> 4]);
            printf("\n");
        }
        printf("status %d samples %d\n", int(cb.status), samples);
        return cb.status == MTLCommandBufferStatusCompleted ? 0 : 1;
    }
}
