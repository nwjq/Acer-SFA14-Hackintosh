// SPDX-License-Identifier: MIT
// Compare GPU-authored patch commands with the same GPU's direct draws.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Table {command_buffer list [[id(0)]]; render_pipeline_state pipe [[id(1)]];render_pipeline_state plain [[id(2)]];};
kernel void generate(constant Table &t [[buffer(0)]],device uint *ids [[buffer(1)]],
                   device uint *control [[buffer(2)]],device float *vertices [[buffer(3)]],
                   device half *factors [[buffer(4)]],constant uint4 &ctl [[buffer(5)]],
                   device uint *ranges [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    if(i==0){ranges[4]=0;ranges[5]=4;}
    render_command c(t.list,i);
    // Slot 2 can be published by the CPU before this dispatch.
    if((ctl.z&32)&&i==2)return;
    c.reset();
    if(i==ctl.w)return;
    if((ctl.z&16)&&i==3){
        c.set_render_pipeline_state(t.plain);
        c.draw_primitives(primitive_type::triangle,0,3,1,0);
        return;
    }
    if(ctl.z&1)c.set_render_pipeline_state(t.pipe);
    if(ctl.z&2)c.set_vertex_buffer(vertices+i*32,0);
    device uint *map=(ctl.z&4)?ids+4:(device uint*)nullptr;
    float scale=1.f;
    if(ctl.x==4) {
        auto f=(device MTLQuadTessellationFactorsHalf *)(factors+8);
        if(ctl.y)c.draw_indexed_patches(ctl.x,i,1,map,control+4,1,ctl.w,f,48,scale);
        else c.draw_patches(ctl.x,i,1,map,1,ctl.w,f,48,scale);
    } else {
        auto f=(device MTLTriangleTessellationFactorsHalf *)(factors+8);
        if(ctl.y)c.draw_indexed_patches(ctl.x,i,1,map,control+4,1,ctl.w,f,48,scale);
        else c.draw_patches(ctl.x,i,1,map,1,ctl.w,f,48,scale);
    }
}
struct A {float x [[attribute(0)]];};
struct B {patch_control_point<A> cp;};
struct V {float4 pos [[position]];float4 color;};
inline V make(float2 uv,uint id,float x,float y,float z){
    float2 xy=uv*.875f+float2((id&1u)?.0625f:-.9375f,(id&2u)?.0625f:-.9375f);
    return V{float4(xy,.5f,1.f), float4(uv.x*uv.x*.5f+x*.5f,uv.y*uv.y*.5f+y*.5f,z,1.f)};
}
[[patch(triangle,3)]] vertex V tri(B a [[stage_in]],float3 p [[position_in_patch]],uint id [[patch_id]]) {
    return make(p.xy,id,a.cp[0].x,a.cp[1].x,a.cp[2].x);
}
[[patch(quad,4)]] vertex V quadVS(B a [[stage_in]],float2 p [[position_in_patch]],uint id [[patch_id]]) {
    return make(p.xy,id,a.cp[0].x,a.cp[1].x,a.cp[3].x);
}
vertex V plainVS(uint vid [[vertex_id]]) {
    float2 xy[3]={float2(-.5,-.4),float2(.5,-.4),float2(0,.5)};
    return V{float4(xy[vid],.5,1),float4(1,0,0,1)};
}
fragment float4 shade(V v [[stage_in]]) {return v.color;}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static id<MTLFunction> fn;
static id<MTLComputePipelineState> writer;
static constexpr unsigned width = 80;
using Pixels = std::array<uint32_t, width * width>;
static id<MTLRenderPipelineState> pipeline(bool quad, unsigned index, unsigned limit) {
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:quad ? @"quadVS" : @"tri"];
    d.fragmentFunction = [lib newFunctionWithName:@"shade"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.maxTessellationFactor = limit;
    d.tessellationPartitionMode =
        quad ? MTLTessellationPartitionModeFractionalEven : MTLTessellationPartitionModeInteger;
    d.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatchAndPerInstance;
    d.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
    d.tessellationOutputWindingOrder = MTLWindingCounterClockwise;
    d.supportIndirectCommandBuffers = YES;
    auto vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[0].bufferIndex = 0;
    vd.attributes[0].format = MTLVertexFormatFloat;
    vd.layouts[0].stride = 4;
    vd.layouts[0].stepFunction = MTLVertexStepFunctionPerPatchControlPoint;
    d.vertexDescriptor = vd;
    if (index == 1)
        d.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeUInt16;
    if (index == 2)
        d.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeUInt32;
    NSError *err = nil;
    auto p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p)
        NSLog(@"pipeline %@", err);
    return p;
}
static bool test(bool quad, unsigned index, unsigned flags) {
    auto p = pipeline(quad, index, flags & 8 ? 64 : 8);
    if (!p)
        return false;
    bool select = flags & 1, bind = flags & 2, remap = flags & 4, copy = flags & 8;
    bool mixed = flags & 16, cpu = flags & 32;
    id<MTLRenderPipelineState> plain = nil;
    if (mixed) {
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"plainVS"];
        pd.fragmentFunction = [lib newFunctionWithName:@"shade"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.supportIndirectCommandBuffers = YES;
        plain = [dev newRenderPipelineStateWithDescriptor:pd error:nil];
        if (!plain)
            return false;
    }
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.inheritPipelineState = !select;
    d.inheritBuffers = !bind;
    d.maxVertexBufferBindCount = bind ? 1 : 0;
    d.commandTypes = index ? MTLIndirectCommandTypeDrawIndexedPatches : MTLIndirectCommandTypeDrawPatches;
    if (mixed)
        d.commandTypes |= MTLIndirectCommandTypeDraw;
    auto make = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:4
                                                   options:cpu ? MTLResourceStorageModeShared
                                                               : MTLResourceStorageModePrivate];
    };
    auto list = make(), dest = copy ? make() : list;
    auto ab = [fn newArgumentEncoderWithBufferIndex:0];
    if (!list || !dest || !ab.encodedLength)
        return false;
    auto table = [dev newBufferWithLength:ab.encodedLength options:MTLResourceStorageModeShared];
    [ab setArgumentBuffer:table offset:0];
    [ab setIndirectCommandBuffer:list atIndex:0];
    [ab setRenderPipelineState:p atIndex:1];
    if (mixed)
        [ab setRenderPipelineState:plain atIndex:2];
    uint32_t ids[] = {0, 0, 0, 0, 2, 0, 3, 1};
    uint32_t large[36] = {};
    uint16_t small[72] = {};
    float data[4 * 32];
    __fp16 tess[8 + 48] = {};
    for (unsigned i = 0; i < 32; i++)
        small[8 + i] = large[4 + i] = (17 + 3 * i) % 32;
    for (unsigned i = 0; i < 128; i++)
        data[i] = float(1 + ((i * 39) % 127)) / 128.f;
    for (unsigned i = 0; i < 48; i++)
        tess[8 + i] = __fp16(1.4f + (i * 3 % 7) * .75f);
    auto makeBuffer = [](const void *bytes, NSUInteger n) {
        return [dev newBufferWithBytes:bytes length:n options:MTLResourceStorageModeShared];
    };
    auto indices = makeBuffer(ids, sizeof(ids));
    auto points = index == 1 ? makeBuffer(small, sizeof(small)) : makeBuffer(large, sizeof(large));
    auto factors = makeBuffer(tess, sizeof(tess));
    auto verts = makeBuffer(data, sizeof(data));
    auto ranges = [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:width
                                                                height:width
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto target = [dev newTextureWithDescriptor:td];
    if (!indices || !points || !factors || !verts || !ranges || !target)
        return false;
    unsigned cp = quad ? 4 : 3;
    for (unsigned phase = 0; phase < 2; phase++) {
        Pixels expected{};
        for (unsigned indirect = 0; indirect < 2; indirect++) {
            auto cb = [queue commandBuffer];
            if (indirect) {
                if (cpu) {
                    auto cmd = [list indirectRenderCommandAtIndex:2];
                    [cmd reset];
                    if (select)
                        [cmd setRenderPipelineState:p];
                    if (bind)
                        [cmd setVertexBuffer:verts offset:256 atIndex:0];
                    if (index)
                        [cmd drawIndexedPatches:cp
                                                        patchStart:2
                                                        patchCount:1
                                                  patchIndexBuffer:remap ? indices : nil
                                            patchIndexBufferOffset:remap ? 16 : 0
                                           controlPointIndexBuffer:points
                                     controlPointIndexBufferOffset:16
                                                     instanceCount:1
                                                      baseInstance:phase
                                          tessellationFactorBuffer:factors
                                    tessellationFactorBufferOffset:16
                            tessellationFactorBufferInstanceStride:48];
                    else
                        [cmd drawPatches:cp
                                                        patchStart:2
                                                        patchCount:1
                                                  patchIndexBuffer:remap ? indices : nil
                                            patchIndexBufferOffset:remap ? 16 : 0
                                                     instanceCount:1
                                                      baseInstance:phase
                                          tessellationFactorBuffer:factors
                                    tessellationFactorBufferOffset:16
                            tessellationFactorBufferInstanceStride:48];
                }
                auto cs = [cb computeCommandEncoder];
                [cs setComputePipelineState:writer];
                [cs setBuffer:table offset:0 atIndex:0];
                [cs setBuffer:indices offset:0 atIndex:1];
                [cs setBuffer:points offset:0 atIndex:2];
                [cs setBuffer:verts offset:0 atIndex:3];
                [cs setBuffer:factors offset:0 atIndex:4];
                uint32_t ctl[] = {cp, index, flags, phase};
                [cs setBytes:ctl length:sizeof(ctl) atIndex:5];
                [cs setBuffer:ranges offset:0 atIndex:6];
                [cs useResource:list usage:MTLResourceUsageWrite];
                [cs dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
                [cs endEncoding];
                if (copy) {
                    auto blit = [cb blitCommandEncoder];
                    [blit copyIndirectCommandBuffer:list
                                        sourceRange:NSMakeRange(0, 4)
                                        destination:dest
                                   destinationIndex:0];
                    [blit endEncoding];
                }
            }
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = target;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            auto e = [cb renderCommandEncoderWithDescriptor:pass];
            if (!select || !indirect)
                [e setRenderPipelineState:p];
            if (!bind)
                [e setVertexBuffer:verts offset:0 atIndex:0];
            if (indirect) {
                for (id<MTLBuffer> b in @[ verts, indices, points, factors ])
                    [e useResource:b usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                if (phase)
                    [e executeCommandsInBuffer:dest indirectBuffer:ranges indirectBufferOffset:16];
                else
                    [e executeCommandsInBuffer:dest withRange:NSMakeRange(0, 4)];
            } else {
                [e setTessellationFactorBuffer:factors offset:16 instanceStride:48];
                for (unsigned i = 0; i < 4; i++)
                    if (i != phase) {
                        if (mixed && i == 3) {
                            [e setRenderPipelineState:plain];
                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                            continue;
                        }
                        if (bind)
                            [e setVertexBuffer:verts offset:i * 128 atIndex:0];
                        if (index)
                            [e drawIndexedPatches:cp
                                                   patchStart:i
                                                   patchCount:1
                                             patchIndexBuffer:remap ? indices : nil
                                       patchIndexBufferOffset:remap ? 16 : 0
                                      controlPointIndexBuffer:points
                                controlPointIndexBufferOffset:16
                                                instanceCount:1
                                                 baseInstance:phase];
                        else
                            [e drawPatches:cp
                                            patchStart:i
                                            patchCount:1
                                      patchIndexBuffer:remap ? indices : nil
                                patchIndexBufferOffset:remap ? 16 : 0
                                         instanceCount:1
                                          baseInstance:phase];
                    }
            }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"patch %@", cb.error);
                return false;
            }
            Pixels got;
            [target getBytes:got.data()
                 bytesPerRow:width * 4
                  fromRegion:MTLRegionMake2D(0, 0, width, width)
                 mipmapLevel:0];
            auto lit = std::count_if(got.begin(), got.end(), [](auto x) { return x != 0; });
            if (!indirect)
                expected = got;
            if (lit < (mixed ? 1000 : 1300) || expected != got) {
                size_t diff = 0;
                for (unsigned j = 0; j < got.size(); j++)
                    diff += got[j] != expected[j];
                fprintf(stderr, "quad=%d idx=%u flags=%u phase=%u indirect=%d lit=%td different=%zu\n", quad, index,
                        flags, phase, indirect, lit, diff);
                return false;
            }
        }
    }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!lib) {
            NSLog(@"library %@", err);
            return 2;
        }
        fn = [lib newFunctionWithName:@"generate"];
        writer = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!writer) {
            NSLog(@"writer %@", err);
            return 2;
        }
        unsigned passed = 0, failed = 0;
        for (unsigned quad = 0; quad < 2; quad++)
            for (unsigned index = 0; index < 3; index++)
                // All regular combinations, plus mixed pipelines and shared
                // lists recorded by both host and device.
                for (unsigned flags : {0u,  1u,  2u,  3u,  4u,  5u,  6u,  7u,  8u,  9u,  10u, 11u,
                                       12u, 13u, 14u, 15u, 17u, 23u, 25u, 31u, 32u, 38u, 57u, 63u})
                    @autoreleasepool {
                        if (test(quad, index, flags))
                            passed++;
                        else
                            failed++;
                    }
        printf("Passed %u failed %u\n", passed, failed);
        return failed ? 1 : 0;
    }
}
