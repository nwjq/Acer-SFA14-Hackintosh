// SPDX-License-Identifier: MIT
// A GPU-written list feeds a draw in the same command buffer. Every vertex
// writes to a distinct address. Check holes and both ends of each range.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>

static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct List {
    command_buffer list [[id(0)]];
};
kernel void build(device List &out [[buffer(0)]], constant uint2 &params [[buffer(1)]],
                  device uint *range [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (!i) {range[4]=params.y;range[5]=5;}
    render_command cmd(out.list,i);
    cmd.reset();
    if (i!=params.x) cmd.draw_primitives(primitive_type::triangle, 2+i*4,3,2,1);
}
kernel void shapes(constant List &out [[buffer(0)]],constant uint2 &params [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    render_command cmd(out.list,i);
    if (i==1) cmd.reset();
    else cmd.draw_primitives(primitive_type(params.x),1,params.y,1,i);
}
kernel void mixed(constant List &out [[buffer(0)]], constant uint2 &params [[buffer(1)]],
                  device ushort *indices [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    render_command cmd(out.list,i);
    if (i==1) cmd.reset();
    else if(!i)cmd.draw_primitives(primitive_type(params.x),1,params.y,1,i);
    else cmd.draw_indexed_primitives(primitive_type(params.x),params.y,indices+2,1,-1,i);
}
struct Result { float4 pos [[position]]; float size [[point_size]]; float4 color; };
vertex Result points(uint i [[vertex_id]],uint slot [[instance_id]]) {
    const float2 xy[]={float2(0),float2(-0.72,-0.6),float2(0.3,-0.4),float2(-0.55,0.4),float2(0.28,0.62)};
    return {float4(xy[i]+float2(0.13*slot,0),0.5,1), 4, float4(slot==0,slot==1,slot==2,1)};
}
fragment float4 color(Result r [[stage_in]]) {return r.color;}
vertex void draw(device uint *out [[buffer(0)]],uint id [[vertex_id]],uint inst [[instance_id]]) {
    out[64*inst+id]=12345u+1000*inst+id;
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> build, shapeBuild;
static id<MTLRenderPipelineState> draw, shapeDraw;
static id<MTLFunction> fn, shapeFn, mixedFn;
static id<MTLComputePipelineState> mixedBuild;
static bool setup() {
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
    NSError *error = nil;
    auto lib = [dev newLibraryWithSource:source options:nil error:&error];
    if (!lib) {
        NSLog(@"MSL %@", error);
        return false;
    }
    fn = [lib newFunctionWithName:@"build"];
    auto desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    MTLComputePipelineReflection *info = nil;
    build =
        [dev newComputePipelineStateWithDescriptor:desc
                                           options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                        reflection:&info
                                             error:&error];
    bool reflected = false;
    for (id<MTLBinding> arg in info.bindings) {
        if (arg.type != MTLBindingTypeBuffer || arg.index != 0)
            continue;
        auto ty = ((id<MTLBufferBinding>)arg).bufferStructType;
        for (MTLStructMember *m in ty.members)
            if (m.offset == 0 && m.dataType == MTLDataTypeIndirectCommandBuffer && m.argumentIndex == 0)
                reflected = true;
    }
    if (!reflected) {
        NSLog(@"missing command_buffer reflection %@ %@", error, info);
        return false;
    }
    if (!build) {
        NSLog(@"build %@", error);
        return false;
    }
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"draw"];
    d.rasterizationEnabled = NO;
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    d.supportIndirectCommandBuffers = YES;
    draw = [dev newRenderPipelineStateWithDescriptor:d error:&error];
    if (!draw)
        NSLog(@"draw %@", error);
    mixedFn = [lib newFunctionWithName:@"mixed"];
    mixedBuild = [dev newComputePipelineStateWithFunction:mixedFn error:&error];
    if (!mixedBuild) {
        NSLog(@"mixed %@", error);
        return false;
    }
    shapeFn = [lib newFunctionWithName:@"shapes"];
    shapeBuild = [dev newComputePipelineStateWithFunction:shapeFn error:&error];
    if (!shapeBuild) {
        NSLog(@"shapes %@", error);
        return false;
    }
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"points"];
    pd.fragmentFunction = [lib newFunctionWithName:@"color"];
    pd.supportIndirectCommandBuffers = YES;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    shapeDraw = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
    if (!shapeDraw)
        NSLog(@"shapeDraw %@", error);
    return draw != nil && shapeDraw != nil;
}
static bool test(bool copy, bool gpuRange, bool privateStorage) {
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeDraw;
    d.inheritBuffers = YES;
    d.inheritPipelineState = YES;
    auto make = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:9
                                                   options:privateStorage ? MTLResourceStorageModePrivate
                                                                          : MTLResourceStorageModeShared];
    };
    auto list = make(), dest = copy ? make() : list;
    auto enc = [fn newArgumentEncoderWithBufferIndex:0];
    if (!list || !dest || !enc || !enc.encodedLength) {
        puts("no ICB or argument encoder");
        return false;
    }
    auto arg = [dev newBufferWithLength:enc.encodedLength options:MTLResourceStorageModeShared];
    [enc setArgumentBuffer:arg offset:0];
    [enc setIndirectCommandBuffer:list atIndex:0];
    auto out = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    auto ranges = [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    if (!arg || !out || !ranges)
        return false;
    for (unsigned phase = 0; phase < 3; phase++) {
        memset(out.contents, 0xcd, 1024);
        auto cb = [queue commandBuffer];
        uint32_t params[] = {phase + 2, 1 + phase};
        auto cs = [cb computeCommandEncoder];
        [cs setComputePipelineState:build];
        [cs setBuffer:arg offset:0 atIndex:0];
        [cs setBytes:params length:sizeof(params) atIndex:1];
        [cs setBuffer:ranges offset:0 atIndex:2];
        [cs useResource:list usage:MTLResourceUsageWrite];
        [cs dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        [cs endEncoding];
        if (copy || phase == 2) {
            auto blit = [cb blitCommandEncoder];
            if (copy)
                [blit copyIndirectCommandBuffer:list
                                    sourceRange:NSMakeRange(0, 8)
                                    destination:dest
                               destinationIndex:1];
            if (phase == 2)
                [blit resetCommandsInBuffer:dest withRange:NSMakeRange(6, 1)];
            [blit endEncoding];
        }
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.renderTargetWidth = 8;
        rp.renderTargetHeight = 8;
        rp.defaultRasterSampleCount = 1;
        auto e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:draw];
        [e setVertexBuffer:out offset:0 atIndex:0];
        if (gpuRange)
            [e executeCommandsInBuffer:dest indirectBuffer:ranges indirectBufferOffset:16];
        else
            [e executeCommandsInBuffer:dest withRange:NSMakeRange(params[1], 5)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"GPU %@", cb.error);
            return false;
        }
        uint32_t expected[256];
        memset(expected, 0xcd, sizeof(expected));
        for (unsigned slot = params[1]; slot < params[1] + 5; slot++) {
            auto i = slot - unsigned(copy);
            if (i == params[0] || (phase == 2 && slot == 6))
                continue;
            for (unsigned inst = 1; inst <= 2; inst++)
                for (unsigned j = 0; j < 3; j++) {
                    auto id = 2 + i * 4 + j;
                    expected[inst * 64 + id] = 12345 + 1000 * inst + id;
                }
        }
        for (unsigned i = 0; i < 256; i++)
            if (((uint32_t *)out.contents)[i] != expected[i]) {
                printf("phase %u at %u got %08x expected %08x ", phase, i, ((uint32_t *)out.contents)[i],
                       expected[i]);
                return false;
            }
    }
    return true;
}
// Compare actual rasterization with direct draws on the same GPU. The
// overlap also checks order. Slot 1 starts with a command the GPU must clear.
static bool shapes(unsigned primitive, bool manual, bool mixed) {
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeDraw;
    if (mixed)
        d.commandTypes |= MTLIndirectCommandTypeDrawIndexed;
    uint16_t values[] = {0, 0, 2, 3, 4, 5};
    auto indices = [dev newBufferWithBytes:values length:sizeof(values) options:MTLResourceStorageModeShared];
    d.inheritBuffers = YES;
    d.inheritPipelineState = YES;
    auto list = [dev newIndirectCommandBufferWithDescriptor:d
                                            maxCommandCount:3
                                                    options:MTLResourceStorageModeShared];
    uint32_t params[] = {primitive, primitive == 3 ? 3u : 4u};
    auto cmd = [list indirectRenderCommandAtIndex:1];
    [cmd drawPrimitives:MTLPrimitiveType(primitive)
            vertexStart:1
            vertexCount:params[1]
          instanceCount:1
           baseInstance:1];
    auto enc = [(mixed ? mixedFn : shapeFn) newArgumentEncoderWithBufferIndex:0];
    if (!list || !cmd || !enc || enc.encodedLength < 8)
        return false;
    auto arg = [dev newBufferWithLength:enc.encodedLength options:MTLResourceStorageModeShared];
    if (!arg)
        return false;
    if (manual) {
        auto handle = list.gpuResourceID;
        memcpy(arg.contents, &handle, sizeof(handle));
    } else {
        [enc setArgumentBuffer:arg offset:0];
        id<MTLIndirectCommandBuffer> inputs[] = {list};
        [enc setIndirectCommandBuffers:inputs withRange:NSMakeRange(0, 1)];
    }
    auto cb = [queue commandBuffer];
    auto cs = [cb computeCommandEncoder];
    [cs setComputePipelineState:mixed ? mixedBuild : shapeBuild];
    if (mixed)
        [cs setBuffer:indices offset:0 atIndex:2];
    [cs setBuffer:arg offset:0 atIndex:0];
    [cs setBytes:params length:sizeof(params) atIndex:1];
    [cs useResource:list usage:MTLResourceUsageWrite];
    [cs dispatchThreads:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(3, 1, 1)];
    [cs endEncoding];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:64
                                                                height:64
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> targets[2];
    for (unsigned j = 0; j < 2; j++) {
        targets[j] = [dev newTextureWithDescriptor:td];
        if (!targets[j])
            return false;
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = targets[j];
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:shapeDraw];
        if (j && mixed)
            [e useResource:indices usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        if (j)
            [e executeCommandsInBuffer:list withRange:NSMakeRange(0, 3)];
        else
            for (unsigned i = 0; i < 3; i += 2)
                [e drawPrimitives:MTLPrimitiveType(primitive)
                      vertexStart:1
                      vertexCount:params[1]
                    instanceCount:1
                     baseInstance:i];
        [e endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"GPU %@", cb.error);
        return false;
    }
    uint32_t pixels[2][4096] = {};
    for (unsigned j = 0; j < 2; j++)
        [targets[j] getBytes:pixels[j] bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    unsigned red = 0, blue = 0, bad = 0;
    for (unsigned i = 0; i < 4096; i++) {
        red += pixels[0][i] == 0xff0000ff;
        blue += pixels[0][i] == 0xffff0000;
        bad += pixels[0][i] != pixels[1][i];
    }
    printf("red=%u blue=%u bad=%u ", red, blue, bad);
    return !bad && red && blue;
}
int main() {
    @autoreleasepool {
        if (!setup())
            return 2;
        unsigned fail = 0;
        for (unsigned i = 0; i < 8; i++)
            @autoreleasepool {
                bool ok = test(i & 1, i & 2, i & 4);
                printf("case %u %s\n", i, ok ? "ok" : "FAIL");
                fflush(stdout);
                fail += !ok;
            }
        for (unsigned i = 0; i < 20; i++)
            @autoreleasepool {
                bool ok = shapes(i % 5, (i / 5) % 2, i >= 10);
                printf("shape %u %s\n", i, ok ? "ok" : "FAIL");
                fail += !ok;
            }
        printf("Passed %u failed %u\n", 28 - fail, fail);
        return fail != 0;
    }
}
