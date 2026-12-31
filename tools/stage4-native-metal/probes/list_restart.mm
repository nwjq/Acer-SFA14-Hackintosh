// SPDX-License-Identifier: MIT
// Index 0xFFFF / 0xFFFFFFFF in indexed draws (UniXNU/NativeMetal PR 164). Apple GPUs restart line and triangle
// strips, and treat the value as an ordinary vertex in lists. Direct and indirect draws, both index sizes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <initializer_list>

@protocol RestartOverride
- (void)setPrimitiveRestartEnabled:(BOOL)enabled;
@end

static id<MTLDevice> dev;
static int failures, checks;

int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 position [[position]]; float size [[point_size]]; };
vertex V vs(uint i [[vertex_id]], constant float2 *p [[buffer(0)]]) {
    // Slot 6 holds the position of the vertex whose index equals the restart value.
    return {float4((p[i < 6 ? i : 6] + 0.5) / 16.0 - 1.0, 0, 1), 1.0};
}
fragment float4 fs() { return float4(1); }
)" options:nil error:&error];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vs"];
        pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                      width:32 height:32 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> target = [dev newTextureWithDescriptor:td];
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        // Positions in pixels from the bottom left corner.
        struct Case {
            const char *name;
            MTLPrimitiveType type;
            float p[7][2];
            int index[8], count; // -1 is the restart value
            int lit[3][2], dark[2][2];
        };
        const Case cases[] = {
            {"triangle list", MTLPrimitiveTypeTriangle,
             {{2, 2}, {13, 2}, {0, 0}, {18, 18}, {29, 18}, {18, 29}, {2, 13}},
             {0, 1, -1, 3, 4, 5}, 6, {{4, 4}, {20, 20}, {4, 9}}, {{16, 16}, {27, 4}}},
            {"line list", MTLPrimitiveTypeLine,
             {{2, 4}, {0, 0}, {0, 0}, {2, 24}, {29, 24}, {0, 0}, {29, 4}},
             {0, -1, 3, 4}, 4, {{16, 4}, {16, 24}, {8, 4}}, {{16, 14}, {16, 29}}},
            {"point list", MTLPrimitiveTypePoint,
             {{4, 4}, {0, 0}, {0, 0}, {20, 20}, {0, 0}, {0, 0}, {26, 6}},
             {0, -1, 3}, 3, {{4, 4}, {26, 6}, {20, 20}}, {{16, 16}, {6, 26}}},
            {"triangle strip", MTLPrimitiveTypeTriangleStrip,
             {{2, 2}, {13, 2}, {2, 13}, {18, 18}, {29, 18}, {18, 29}, {29, 2}},
             {0, 1, 2, -1, 3, 4, 5}, 7, {{4, 4}, {20, 20}, {4, 9}}, {{14, 14}, {20, 8}}},
            {"line strip", MTLPrimitiveTypeLineStrip,
             {{2, 4}, {29, 4}, {0, 0}, {2, 24}, {29, 24}, {0, 0}, {16, 14}},
             {0, 1, -1, 3, 4}, 5, {{16, 4}, {16, 24}, {8, 4}}, {{16, 14}, {22, 14}}},
        };
        for (int indirect = 0; indirect < 2; indirect++)
            for (MTLIndexType indexType : {MTLIndexTypeUInt16, MTLIndexTypeUInt32})
                for (const Case &c : cases) {
                    id<MTLBuffer> indices = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                    for (int i = 0; i < c.count; i++) {
                        if (indexType == MTLIndexTypeUInt16)
                            ((uint16_t *)indices.contents)[i] = uint16_t(c.index[i]);
                        else
                            ((uint32_t *)indices.contents)[i] = uint32_t(c.index[i]);
                    }
                    const MTLDrawIndexedPrimitivesIndirectArguments args = {uint32_t(c.count), 1, 0, 0, 0};
                    id<MTLBuffer> arguments = [dev newBufferWithBytes:&args length:sizeof(args)
                                                              options:MTLResourceStorageModeShared];
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = target;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                    [e setRenderPipelineState:pso];
                    [e setVertexBytes:c.p length:sizeof(c.p) atIndex:0];
                    if (indirect)
                        [e drawIndexedPrimitives:c.type indexType:indexType indexBuffer:indices indexBufferOffset:0
                                  indirectBuffer:arguments indirectBufferOffset:0];
                    else
                        [e drawIndexedPrimitives:c.type indexCount:c.count indexType:indexType indexBuffer:indices
                               indexBufferOffset:0];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    uint8_t pixels[32][32];
                    [target getBytes:pixels bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0];
                    int missing = 0, extra = 0;
                    for (auto &at : c.lit)
                        missing += pixels[31 - at[1]][at[0]] != 255;
                    for (auto &at : c.dark)
                        extra += pixels[31 - at[1]][at[0]] != 0;
                    const bool ok = cb.status == MTLCommandBufferStatusCompleted && !missing && !extra;
                    printf("%s %-14s uint%d %-8s", ok ? "PASS" : "FAIL", c.name,
                           indexType == MTLIndexTypeUInt16 ? 16 : 32, indirect ? "indirect" : "direct");
                    if (!ok)
                        printf(" missing %d extra %d status %d", missing, extra, int(cb.status));
                    printf("\n");
                    checks++;
                    failures += !ok;
                }
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
