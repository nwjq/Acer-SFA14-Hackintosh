// SPDX-License-Identifier: MIT
// Each GPU-authored command reads its own vertex and fragment data.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <initializer_list>
static NSString *const msl = @R"(
#include <metal_stdlib>
using namespace metal;
struct List { command_buffer list [[id(0)]]; };
kernel void fill(constant List &output [[buffer(0)]],device float4 *vertices [[buffer(1)]],
                 device uint4 *colors [[buffer(2)]],device ushort *indices [[buffer(3)]],
                 constant uint3 &mode [[buffer(4)]],device uint *marks [[buffer(5)]],uint i [[thread_position_in_grid]]) {
    render_command cmd(output.list,i);
    cmd.reset();
    if(i==mode.y)return;
    cmd.set_fragment_buffer(marks+600*i,0);
    if(mode.z)cmd.set_vertex_buffer(vertices+3*i,16,1);
    else cmd.set_vertex_buffer(vertices+3*i,1);
    cmd.set_fragment_buffer(colors+i,3);
    if (mode.x) cmd.draw_indexed_primitives(primitive_type::triangle,3,indices,1,0,0);
    else cmd.draw_primitives(primitive_type::triangle,0,3,1,0);
}
struct Attr {float4 pos [[attribute(2)]];};
vertex float4 deviceVS(device const float4 *pos [[buffer(1)]],uint i [[vertex_id]]) {return pos[i];}
vertex float4 attrVS(Attr v [[stage_in]]) {return v.pos;}
fragment uint deviceFS(device const uint4 *color [[buffer(3)]],device uint *marks [[buffer(0)]],float4 p [[position]]) {
    marks[uint(p.y)*20+uint(p.x)%20]=color->x;
    return color->x;
}
fragment uint constantFS(constant uint4 &color [[buffer(3)]],device uint *marks [[buffer(0)]],float4 p [[position]]) {
    marks[uint(p.y)*20+uint(p.x)%20]=color.x;
    return color.x;
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static id<MTLFunction> fn;
static id<MTLComputePipelineState> cs;
static bool test(unsigned attr, bool constant, bool indexed, bool copy) {
    bool dynamic = attr == 2;
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:attr ? @"attrVS" : @"deviceVS"];
    pd.fragmentFunction = [lib newFunctionWithName:constant ? @"constantFS" : @"deviceFS"];
    pd.supportIndirectCommandBuffers = YES;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
    if (attr) {
        auto vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[2].format = MTLVertexFormatFloat4;
        vd.attributes[2].bufferIndex = 1;
        vd.layouts[1].stride = dynamic ? MTLBufferLayoutStrideDynamic : 16;
        pd.vertexDescriptor = vd;
    }
    NSError *err = nil;
    auto draw = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!draw) {
        NSLog(@"pso %@", err);
        return false;
    }
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.inheritPipelineState = YES;
    d.inheritBuffers = NO;
    d.supportDynamicAttributeStride = dynamic;
    d.maxVertexBufferBindCount = 2;
    d.maxFragmentBufferBindCount = 4;
    d.commandTypes = indexed ? MTLIndirectCommandTypeDrawIndexed : MTLIndirectCommandTypeDraw;
    auto make = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:6
                                                   options:MTLResourceStorageModePrivate];
    };
    auto list = make(), dest = copy ? make() : list;
    auto ab = [fn newArgumentEncoderWithBufferIndex:0];
    if (!list || !dest || !ab.encodedLength)
        return false;
    auto table = [dev newBufferWithLength:ab.encodedLength options:MTLResourceStorageModeShared];
    [ab setArgumentBuffer:table offset:0];
    [ab setIndirectCommandBuffer:list atIndex:0];
    float verts[5][3][4];
    uint32_t colors[5][4] = {};
    uint16_t idx[] = {1, 2, 0, 0};
    for (unsigned i = 0; i < 5; i++) {
        for (unsigned j = 0; j < 3; j++) {
            float *v = verts[i][j];
            v[0] = ((2 * i + 1) + (j == 0 ? -.875f : j == 1 ? .875f : 0)) * .2f - 1.f;
            v[1] = j == 2 ? .8f : -.8f;
            v[2] = .5f;
            v[3] = 1;
        }
        colors[i][0] = 0x01020304 + i * 7907;
    }
    auto positions = [dev newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];
    auto palette = [dev newBufferWithBytes:colors length:sizeof(colors) options:MTLResourceStorageModeShared];
    auto marks = [dev newBufferWithLength:12000 options:MTLResourceStorageModeShared];
    auto indices = [dev newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:100
                                                                height:30
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto image = [dev newTextureWithDescriptor:td];
    if (!marks.contents || !palette || !positions || !indices || !image || !table)
        return false;
    for (unsigned skip : {1u, 2u}) {
        auto cb = [queue commandBuffer];
        auto c = [cb computeCommandEncoder];
        memset(marks.contents, 0xcc, marks.length);
        uint32_t params[] = {indexed, skip, dynamic, 0};
        [c setComputePipelineState:cs];
        [c setBuffer:table offset:0 atIndex:0];
        [c setBuffer:positions offset:0 atIndex:1];
        [c setBuffer:palette offset:0 atIndex:2];
        [c setBuffer:indices offset:0 atIndex:3];
        [c setBytes:params length:sizeof(params) atIndex:4];
        [c setBuffer:marks offset:0 atIndex:5];
        [c useResource:list usage:MTLResourceUsageWrite];
        [c dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        [c endEncoding];
        if (copy) {
            auto b = [cb blitCommandEncoder];
            [b copyIndirectCommandBuffer:list sourceRange:NSMakeRange(0, 4) destination:dest destinationIndex:1];
            [b endEncoding];
        }
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto att = pass.colorAttachments[0];
        att.texture = image;
        att.loadAction = MTLLoadActionClear;
        att.storeAction = MTLStoreActionStore;
        auto e = [cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:draw];
        [e setFragmentBuffer:marks offset:9600 atIndex:0];
        if (dynamic)
            [e setVertexBuffer:positions offset:4 * 48 attributeStride:16 atIndex:1];
        else
            [e setVertexBuffer:positions offset:4 * 48 atIndex:1];
        [e useResource:marks usage:MTLResourceUsageWrite stages:MTLRenderStageFragment];
        [e setFragmentBuffer:palette offset:4 * 16 atIndex:3];
        [e useResource:positions usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        [e useResource:palette usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        if (indexed)
            [e useResource:indices usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        [e executeCommandsInBuffer:dest withRange:NSMakeRange(copy, 4)];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"execute %@", cb.error);
            return false;
        }
        uint32_t pixels[30][100] = {};
        [image getBytes:pixels bytesPerRow:400 fromRegion:MTLRegionMake2D(0, 0, 100, 30) mipmapLevel:0];
        for (unsigned k = 0; k < 5; k++) {
            unsigned lit = 0, bad = 0;
            for (unsigned y = 0; y < 30; y++)
                for (unsigned x = k * 20; x < k * 20 + 20; x++) {
                    auto v = pixels[y][x];
                    if (v) {
                        ++lit;
                        bad += v != colors[k][0];
                    }
                    const auto *observed = static_cast<const uint32_t *>(marks.contents);
                    bad += observed[k * 600 + y * 20 + x % 20] != (v ? v : 0xccccccccu);
                }
            if (bad || (k == skip ? lit != 0 : lit < 180 || lit > 230)) {
                printf("skip=%u slot=%u lit=%u wrong=%u center=%x expected=%x\n", skip, k, lit, bad,
                       pixels[15][k * 20 + 10], colors[k][0]);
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
        lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib) {
            NSLog(@"MSL %@", err);
            return 2;
        }
        fn = [lib newFunctionWithName:@"fill"];
        cs = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!cs) {
            NSLog(@"fill %@", err);
            return 2;
        }
        unsigned good = 0, bad = 0;
        for (unsigned i = 0; i < 24; i++)
            @autoreleasepool {
                if (test(i / 8, i & 1, i & 2, i & 4))
                    ++good;
                else {
                    printf("FAIL %u\n", i);
                    ++bad;
                }
            }
        printf("Passed %u failed %u\n", good, bad);
        return bad != 0;
    }
}
