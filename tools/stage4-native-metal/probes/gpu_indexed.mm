// SPDX-License-Identifier: MIT
// Validate index buffer selection, signed base vertex and instance numbers
// by comparing every vertex store including gaps, in the same command buffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct List { command_buffer list [[id(0)]]; };
kernel void encode(device List &out [[buffer(0)]], device ushort *i16 [[buffer(1)]],
                   device uint *i32 [[buffer(2)]], constant uint2 &params [[buffer(3)]],
                   device uint *ranges [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    render_command cmd(out.list,i);
    if(!i){ranges[4]=params.y; ranges[5]=6;}
    cmd.reset();
    if(i==params.x)return;
    if(i&1) cmd.draw_indexed_primitives(primitive_type::triangle,3,i16+i*6,2,-3,1);
    else cmd.draw_indexed_primitives(primitive_type::triangle,3,i32+i*5,1,2,3);
}
struct Args { command_buffer list [[id(0)]]; device ushort *small [[id(1)]]; device uint *large [[id(2)]]; };
kernel void encodeTable(constant Args &table [[buffer(0)]],constant uint2 &params [[buffer(3)]],
                        device uint *ranges [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if(!i){ranges[4]=params.y; ranges[5]=6;}
    render_command cmd(table.list,i);
    if(i==params.x)cmd.reset();
    else if(i&1)cmd.draw_indexed_primitives(primitive_type::triangle,3,table.small+i*6,2,-3,1);
    else cmd.draw_indexed_primitives(primitive_type::triangle,3,table.large+i*5,1,2,3);
}
vertex void draw(uint v [[vertex_id]],uint instance [[instance_id]],device uint *dst [[buffer(0)]]) {
    dst[(instance%4)*64+(v%64)] = 1234+v+1000*instance;
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLRenderPipelineState> p;
static id<MTLFunction> fn, fnTable;
static id<MTLComputePipelineState> build, buildTable;
static bool test(bool copy, bool indirect, bool priv, bool table, bool heap) {
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeDrawIndexed;
    d.inheritBuffers = YES;
    d.inheritPipelineState = YES;
    auto make = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:10
                                                   options:priv ? MTLResourceStorageModePrivate
                                                                : MTLResourceStorageModeShared];
    };
    auto list = make(), dst = copy ? make() : list;
    auto arg = [(table ? fnTable : fn) newArgumentEncoderWithBufferIndex:0];
    if (!arg || !arg.encodedLength || !list || !dst)
        return false;
    auto inputs = [dev newBufferWithLength:arg.encodedLength options:MTLResourceStorageModeShared];
    [arg setArgumentBuffer:inputs offset:0];
    [arg setIndirectCommandBuffer:list atIndex:0];
    auto out = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    auto ranges = [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    uint16_t small[80] = {};
    uint32_t large[80] = {};
    for (unsigned i = 0; i < 9; i++)
        for (unsigned j = 0; j < 3; j++) {
            small[8 + i * 6 + j] = i * 6 + 3 + (2 - j);
            large[4 + i * 5 + j] = i * 6 + 1 + j;
        }
    id<MTLBuffer> a = nil, b = nil;
    id<MTLHeap> pool = nil;
    if (heap) {
        auto h = [MTLHeapDescriptor new];
        h.storageMode = MTLStorageModeShared;
        h.size = 65536;
        pool = [dev newHeapWithDescriptor:h];
        a = [pool newBufferWithLength:sizeof(small) options:MTLResourceStorageModeShared];
        b = [pool newBufferWithLength:sizeof(large) options:MTLResourceStorageModeShared];
        if (!a.contents || !b.contents)
            return false;
        memcpy(a.contents, small, sizeof(small));
        memcpy(b.contents, large, sizeof(large));
    } else {
        a = [dev newBufferWithBytes:small length:sizeof(small) options:MTLResourceStorageModeShared];
        b = [dev newBufferWithBytes:large length:sizeof(large) options:MTLResourceStorageModeShared];
    }
    if (!inputs || !out || !ranges || !a || !b)
        return false;
    if (table) {
        [arg setBuffer:a offset:16 atIndex:1];
        [arg setBuffer:b offset:16 atIndex:2];
    }
    for (unsigned phase = 0; phase < 3; ++phase) {
        uint32_t params[] = {3 + phase, 1u + copy};
        memset(out.contents, 0xcd, 1024);
        auto cb = [q commandBuffer];
        auto cs = [cb computeCommandEncoder];
        [cs setComputePipelineState:table ? buildTable : build];
        [cs setBuffer:inputs offset:0 atIndex:0];
        if (table) {
            [cs useResource:a usage:MTLResourceUsageRead];
            [cs useResource:b usage:MTLResourceUsageRead];
        } else {
            if (table) {
                [cs useResource:a usage:MTLResourceUsageRead];
                [cs useResource:b usage:MTLResourceUsageRead];
            } else {
                [cs setBuffer:a offset:16 atIndex:1];
                [cs setBuffer:b offset:16 atIndex:2];
            }
        }
        [cs setBytes:params length:sizeof(params) atIndex:3];
        [cs setBuffer:ranges offset:0 atIndex:4];
        [cs useResource:list usage:MTLResourceUsageWrite];
        [cs dispatchThreads:MTLSizeMake(9, 1, 1) threadsPerThreadgroup:MTLSizeMake(9, 1, 1)];
        [cs endEncoding];
        if (copy || phase == 2) {
            auto blit = [cb blitCommandEncoder];
            if (copy)
                [blit copyIndirectCommandBuffer:list
                                    sourceRange:NSMakeRange(0, 9)
                                    destination:dst
                               destinationIndex:1];
            if (phase == 2)
                [blit resetCommandsInBuffer:dst withRange:NSMakeRange(2 + copy, 1)];
            [blit endEncoding];
        }
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.renderTargetWidth = 8;
        rp.renderTargetHeight = 8;
        rp.defaultRasterSampleCount = 1;
        auto e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:p];
        [e setVertexBuffer:out offset:0 atIndex:0];
        if (heap)
            [e useHeap:pool stages:MTLRenderStageVertex];
        else {
            [e useResource:b usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            [e useResource:b usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
            [e useResource:a usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        }
        if (indirect)
            [e executeCommandsInBuffer:dst indirectBuffer:ranges indirectBufferOffset:16];
        else
            [e executeCommandsInBuffer:dst withRange:NSMakeRange(params[1], 6)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"command %@", cb.error);
            return false;
        }
        std::vector<uint32_t> expected(256, 0xcdcdcdcdu);
        for (unsigned i = 1; i <= 6; i++)
            if (i != params[0] && !(phase == 2 && i == 2)) {
                for (unsigned n = (i & 1) ? 1 : 3; n <= ((i & 1) ? 2 : 3); n++)
                    for (unsigned j = 0; j < 3; ++j) {
                        unsigned v = i * 6 + ((i & 1) ? 0 : 3) + j;
                        expected[n * 64 + v] = 1234 + v + 1000 * n;
                    }
            }
        unsigned errors = 0;
        for (unsigned i = 0; i < expected.size(); i++)
            if (expected[i] != ((uint32_t *)out.contents)[i]) {
                if (errors < 2)
                    printf("phase=%u i=%u got=%x expected=%x ", phase, i, ((uint32_t *)out.contents)[i],
                           expected[i]);
                errors++;
            }
        if (errors) {
            printf("mismatches=%u\n", errors);
            return false;
        }
    }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!lib) {
            NSLog(@"compile %@", err);
            return 2;
        }
        fn = [lib newFunctionWithName:@"encode"];
        build = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!build) {
            NSLog(@"encode %@", err);
            return 2;
        }
        fnTable = [lib newFunctionWithName:@"encodeTable"];
        buildTable = [dev newComputePipelineStateWithFunction:fnTable error:&err];
        if (!buildTable) {
            NSLog(@"encodeTable %@", err);
            return 2;
        }
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [lib newFunctionWithName:@"draw"];
        desc.supportIndirectCommandBuffers = YES;
        desc.rasterizationEnabled = NO;
        desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        p = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
        if (!p) {
            NSLog(@"render %@", err);
            return 2;
        }
        unsigned good = 0, bad = 0;
        for (unsigned bits = 0; bits < 32; bits++)
            @autoreleasepool {
                if (test(bits & 1, bits & 2, bits & 4, bits & 8, bits & 16))
                    ++good;
                else {
                    printf("FAIL %u\n", bits);
                    ++bad;
                }
            }
        printf("Passed %u failed %u\n", good, bad);
        return bad != 0;
    }
}
