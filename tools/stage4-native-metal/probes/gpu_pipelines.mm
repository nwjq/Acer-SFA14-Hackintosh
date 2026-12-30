// SPDX-License-Identifier: MIT
// The two PSOs intentionally share the vertex program. The GPU changes
// the fragment program for every strip, without CPU access to the list.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Programs {command_buffer list [[id(0)]];
                 render_pipeline_state a [[id(1)]];
                 render_pipeline_state b [[id(2)]]; };
kernel void fill(constant Programs &out [[buffer(0)]],device ushort *indices [[buffer(1)]],
                 device uint4 *colors [[buffer(2)]],constant uint4 &mode [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
   render_command cmd(out.list,i);
   cmd.reset();
   if(i==mode.w)return;
   if((i+mode.z)%2)cmd.set_render_pipeline_state(out.b);
   else cmd.set_render_pipeline_state(out.a);
   if(!mode.y)cmd.set_fragment_buffer(colors+i,1);
   if(mode.x)cmd.draw_indexed_primitives(primitive_type::triangle_strip,4,indices,1,0,i);
   else cmd.draw_primitives(primitive_type::triangle_strip,0,4,1,i);
}
struct Output {command_buffer list [[id(0)]];};
kernel void sequential(constant Output &out [[buffer(0)]],constant uint &n [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    render_command cmd(out.list,i);
    cmd.reset();
    cmd.draw_primitives(primitive_type::triangle,0,n,1,i);
    cmd.set_barrier();
}
vertex void append(device uint *values [[buffer(0)]],uint v [[vertex_id]],uint k [[instance_id]]) {
    values[v] = values[v]*31+k+1;
}
vertex float4 position(uint i [[vertex_id]],uint band [[instance_id]]) {
    return float4(-1.f+float(band+(i&1u))*.25f,i<2?-1.f:1.f,0.5f,1.f);
}
fragment uint red(constant uint4 &color [[buffer(1)]]){return 0xab000000u|color.x;}
fragment uint green(constant uint4 &color [[buffer(1)]]){return 0xcd000000u|color.x;}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLRenderPipelineState> red, green;
static id<MTLFunction> fn;
static id<MTLComputePipelineState> cs;
static bool test(bool indexed, bool inherit, bool manual, bool copy, bool prior) {
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.inheritPipelineState = NO;
    d.inheritBuffers = inherit;
    if (!inherit)
        d.maxFragmentBufferBindCount = 2;
    d.commandTypes = indexed ? MTLIndirectCommandTypeDrawIndexed : MTLIndirectCommandTypeDraw;
    auto make = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:8
                                                   options:MTLResourceStorageModePrivate];
    };
    auto list = make(), dest = copy ? make() : list;
    auto ab = [fn newArgumentEncoderWithBufferIndex:0];
    if (!list || !dest || ab.encodedLength < 24)
        return false;
    auto table = [dev newBufferWithLength:ab.encodedLength options:MTLResourceStorageModeShared];
    if (manual) {
        MTLResourceID ids[] = {list.gpuResourceID, red.gpuResourceID, green.gpuResourceID};
        if (!ids[1]._impl || ids[1]._impl == ids[2]._impl)
            return false;
        memcpy(table.contents, ids, sizeof(ids));
    } else {
        [ab setArgumentBuffer:table offset:0];
        [ab setIndirectCommandBuffer:list atIndex:0];
        id<MTLRenderPipelineState> psos[] = {red, green};
        [ab setRenderPipelineStates:psos withRange:NSMakeRange(1, 2)];
    }
    uint16_t idx[] = {0, 1, 2, 3};
    auto indices = [dev newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
    uint32_t colors[8][4] = {};
    for (unsigned i = 0; i < 8; i++)
        colors[i][0] = 0x10101u * (i + 1);
    auto palette = [dev newBufferWithBytes:colors length:sizeof(colors) options:MTLResourceStorageModeShared];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:64
                                                                height:8
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto image = [dev newTextureWithDescriptor:td];
    if (!image || !indices || !palette || !table)
        return false;
    for (uint32_t flip = 0; flip < 2; flip++) {
        auto cb = [queue commandBuffer];
        auto c = [cb computeCommandEncoder];
        uint32_t params[] = {indexed, inherit, flip, flip + 2};
        [c setComputePipelineState:cs];
        [c setBuffer:table offset:0 atIndex:0];
        [c setBuffer:indices offset:0 atIndex:1];
        [c setBuffer:palette offset:0 atIndex:2];
        [c setBytes:params length:sizeof(params) atIndex:3];
        [c useResource:list usage:MTLResourceUsageWrite];
        [c dispatchThreads:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(7, 1, 1)];
        [c endEncoding];
        if (copy) {
            auto b = [cb blitCommandEncoder];
            [b copyIndirectCommandBuffer:list sourceRange:NSMakeRange(0, 7) destination:dest destinationIndex:1];
            [b endEncoding];
        }
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        auto a = rp.colorAttachments[0];
        a.texture = image;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        auto e = [cb renderCommandEncoderWithDescriptor:rp];
        if (prior)
            [e setRenderPipelineState:red];
        [e setFragmentBuffer:palette offset:7 * 16 atIndex:1];
        [e useResource:palette usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        if (indexed)
            [e useResource:indices usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        [e executeCommandsInBuffer:dest withRange:NSMakeRange(copy, 7)];
        if (!prior)
            [e setRenderPipelineState:red];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:1 baseInstance:7];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"execute %@", cb.error);
            return false;
        }
        uint32_t pixels[8][64] = {};
        [image getBytes:pixels bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 8) mipmapLevel:0];
        for (unsigned y = 0; y < 8; y++)
            for (unsigned x = 0; x < 64; x++) {
                unsigned i = x / 8;
                uint32_t expected =
                    (i != 7 && (i + flip) % 2 ? 0xcd000000u : 0xab000000u) | colors[inherit ? 7 : i][0];
                if (i == params[3])
                    expected = 0;
                if (pixels[y][x] != expected) {
                    printf("x=%u y=%u flip=%u got=%x want=%x\n", x, y, flip, pixels[y][x], expected);
                    return false;
                }
            }
    }
    return true;
}
static bool barriers(id<MTLLibrary> lib, uint32_t n, bool copy, bool late) {
    NSError *err = nil;
    auto program = [lib newFunctionWithName:@"sequential"];
    auto fill = [dev newComputePipelineStateWithFunction:program error:&err];
    if (!fill) {
        NSLog(@"barrier %@", err);
        return false;
    }
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"append"];
    pd.supportIndirectCommandBuffers = YES;
    pd.rasterizationEnabled = NO;
    pd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    auto draw = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!draw) {
        NSLog(@"barrier draw %@", err);
        return false;
    }
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.inheritPipelineState = YES;
    d.inheritBuffers = YES;
    d.commandTypes = MTLIndirectCommandTypeDraw;
    auto make = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:19
                                                   options:MTLResourceStorageModePrivate];
    };
    auto list = make(), dest = copy ? make() : list;
    auto ab = [program newArgumentEncoderWithBufferIndex:0];
    if (!list || !dest || !ab.encodedLength)
        return false;
    auto table = [dev newBufferWithLength:ab.encodedLength options:MTLResourceStorageModeShared];
    [ab setArgumentBuffer:table offset:0];
    [ab setIndirectCommandBuffer:list atIndex:0];
    auto values = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    if (!values.contents || !table)
        return false;
    auto data = static_cast<uint32_t *>(values.contents);
    for (unsigned i = 0; i < n; ++i)
        data[i] = i * 73 + 11;
    auto cb = [queue commandBuffer];
    auto c = [cb computeCommandEncoder];
    if (!late)
        [c setComputePipelineState:fill];
    [c useResource:list usage:MTLResourceUsageWrite];
    if (late)
        [c setComputePipelineState:fill];
    [c setBuffer:table offset:0 atIndex:0];
    [c setBytes:&n length:4 atIndex:1];
    [c dispatchThreads:MTLSizeMake(19, 1, 1) threadsPerThreadgroup:MTLSizeMake(19, 1, 1)];
    [c endEncoding];
    if (copy) {
        auto b = [cb blitCommandEncoder];
        [b copyIndirectCommandBuffer:list sourceRange:NSMakeRange(0, 19) destination:dest destinationIndex:0];
        [b endEncoding];
    }
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.renderTargetWidth = 8;
    rp.renderTargetHeight = 8;
    rp.defaultRasterSampleCount = 1;
    auto e = [cb renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:draw];
    [e setVertexBuffer:values offset:0 atIndex:0];
    [e executeCommandsInBuffer:dest withRange:NSMakeRange(0, 19)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"barriers %@", cb.error);
        return false;
    }
    for (unsigned i = 0; i < n; ++i) {
        uint32_t v = i * 73 + 11;
        for (uint32_t k = 1; k <= 19; k++)
            v = v * 31 + k;
        if (data[i] != v) {
            printf("barrier i=%u got=%x expected=%x\n", i, data[i], v);
            return false;
        }
    }
    return true;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        bool extra = argc == 2 && !strcmp(argv[1], "--barriers");
        if (argc != 1 && !extra)
            return 2;
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!lib) {
            NSLog(@"MSL %@", err);
            return 2;
        }
        fn = [lib newFunctionWithName:@"fill"];
        auto desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        MTLComputePipelineReflection *reflection = nil;
        cs = [dev
            newComputePipelineStateWithDescriptor:desc
                                          options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                       reflection:&reflection
                                            error:&err];
        unsigned types = 0;
        for (id<MTLBinding> arg in reflection.bindings) {
            if (arg.type != MTLBindingTypeBuffer || arg.index != 0)
                continue;
            for (MTLStructMember *m in ((id<MTLBufferBinding>)arg).bufferStructType.members)
                if (m.argumentIndex < 3 && m.offset == 8 * m.argumentIndex &&
                    m.dataType == (m.argumentIndex ? MTLDataTypeRenderPipeline : MTLDataTypeIndirectCommandBuffer))
                    types |= 1u << m.argumentIndex;
        }
        if (types != 7) {
            fprintf(stderr, "invalid render pipeline reflection mask %u\n", types);
            return 2;
        }
        if (!cs) {
            NSLog(@"fill %@", err);
            return 2;
        }
        auto d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"position"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
        d.supportIndirectCommandBuffers = YES;
        d.fragmentFunction = [lib newFunctionWithName:@"red"];
        red = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        d.fragmentFunction = [lib newFunctionWithName:@"green"];
        green = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!red || !green) {
            NSLog(@"pso %@", err);
            return 2;
        }
        // A live handle for a different attachment format must not be bound.
        d.colorAttachments[0].pixelFormat = MTLPixelFormatR16Uint;
        auto other = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!other || !other.gpuResourceID._impl) {
            NSLog(@"other PSO %@", err);
            return 2;
        }
        unsigned good = 0, bad = 0;
        for (unsigned i = 0; i < 32; i++)
            @autoreleasepool {
                if (test(i & 1, i & 2, i & 4, i & 8, i & 16))
                    ++good;
                else {
                    printf("FAIL %u\n", i);
                    ++bad;
                }
            }
        // AGX G13X rejects air.set_barrier_render_command. Validate the
        // ordering separately against the host recurrence on Adreno.
        if (extra)
            for (unsigned i = 0; i < 8; i++)
                @autoreleasepool {
                    if (barriers(lib, i & 1 ? 3u : 513u, i & 2, i & 4))
                        ++good;
                    else {
                        printf("FAIL barrier %u\n", i);
                        ++bad;
                    }
                }
        printf("Passed %u failed %u\n", good, bad);
        return bad != 0;
    }
}
