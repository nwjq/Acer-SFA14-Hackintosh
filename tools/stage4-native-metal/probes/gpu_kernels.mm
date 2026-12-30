// SPDX-License-Identifier: MIT
// Per-dispatch compute pipelines, device/constant buffers and stage input.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Commands {command_buffer list [[id(0)]];compute_pipeline_state a [[id(1)]];compute_pipeline_state b [[id(2)]];};
kernel void recordList(constant Commands &c [[buffer(0)]],device uint *dst [[buffer(1)]],
                       constant uint4 *values [[buffer(2)]],device uint *attr [[buffer(3)]],
                       constant uint4 &params [[buffer(4)]],device uint *range [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    compute_command cmd(c.list,i);
    if(i==0){range[4]=1;range[5]=5;}
    cmd.reset();
    if(i==2+params.z)return;
    if(params.y) {
        if((i+params.z)&1)cmd.set_compute_pipeline_state(c.b);
        else cmd.set_compute_pipeline_state(c.a);
    }
    if(params.x>=4){
        if(params.x==5) cmd.set_barrier();
        cmd.concurrent_dispatch_threadgroups(uint3(1),uint3(1));
        return;
    }
    cmd.set_kernel_buffer(dst+i*64,0);
    cmd.set_kernel_buffer(values+i,1);
    if(params.x==1){
        cmd.set_threadgroup_memory_length(5120+i*16,2);
        cmd.set_threadgroup_memory_length(128,5);
    }
    if(params.x>=2) {
        if(params.x==3)cmd.set_kernel_buffer(attr+128*i,8+8*(i%2),3);
        else cmd.set_kernel_buffer(attr+128*i,3);
        cmd.set_stage_in_region(uint3(i+params.z,0,0),uint3(16,1,1));
    }
    cmd.concurrent_dispatch_threadgroups(uint3(2,1,1),uint3(8,1,1));
}
kernel void sumA(device atomic_uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]]) {
    atomic_fetch_add_explicit(out,v.x+3,memory_order_relaxed);
}
kernel void sumB(device atomic_uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]]) {
    atomic_fetch_add_explicit(out,v.x+7,memory_order_relaxed);
}
kernel void orderA(device uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]]) { *out=73*(*out)+v.x+3; }
kernel void orderB(device uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]]) { *out=73*(*out)+v.x+7; }
kernel void simpleA(device uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    out[i]=v.x+3*i;
}
kernel void simpleB(device uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    out[i]=v.x+7*i;
}
inline uint fromGroup(uint x,uint t,threadgroup uint *a,threadgroup uint *b){
    a[1024+t]=x;
    b[t]=1000+x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return a[1024+(7-t)]+b[t];
}
kernel void sharedA(device uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]],uint i [[thread_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]],threadgroup uint *a [[threadgroup(2)]],threadgroup uint *b [[threadgroup(5)]]) {
    out[i]=fromGroup(v.x+3*i,t,a,b);
}
kernel void sharedB(device uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]],uint i [[thread_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]],threadgroup uint *a [[threadgroup(2)]],threadgroup uint *b [[threadgroup(5)]]) {
    out[i]=fromGroup(v.x+7*i,t,a,b);
}
struct Data {uint pos [[attribute(0)]];};
kernel void stageA(Data a [[stage_in]],device uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    out[i]=v.x+3*i+a.pos;
}
kernel void stageB(Data a [[stage_in]],device uint *out [[buffer(0)]],constant uint4 &v [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    out[i]=v.x+7*i+a.pos;
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static id<MTLFunction> fn;
static id<MTLComputePipelineState> writer;
static bool start() {
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
    NSError *err = nil;
    lib = [dev newLibraryWithSource:source options:nil error:&err];
    if (!lib) {
        NSLog(@"library %@", err);
        return false;
    }
    fn = [lib newFunctionWithName:@"recordList"];
    auto pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = fn;
    MTLComputePipelineReflection *refl = nil;
    writer =
        [dev newComputePipelineStateWithDescriptor:pd
                                           options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                        reflection:&refl
                                             error:&err];
    if (!writer) {
        NSLog(@"writer %@", err);
        return false;
    }
    unsigned seen = 0;
    for (id<MTLBinding> a in refl.bindings)
        if (a.type == MTLBindingTypeBuffer && a.index == 0) {
            for (MTLStructMember *m in ((id<MTLBufferBinding>)a).bufferStructType.members) {
                if (m.argumentIndex < 3 && m.offset == m.argumentIndex * 8 &&
                    m.dataType == (m.argumentIndex ? MTLDataTypeComputePipeline : MTLDataTypeIndirectCommandBuffer))
                    seen |= 1u << m.argumentIndex;
            }
        }
    if (seen != 7)
        fprintf(stderr, "missing pipeline argument types (mask %u)\n", seen);
    return seen == 7;
}
static id<MTLComputePipelineState> make(unsigned mode, bool second) {
    auto p = [MTLComputePipelineDescriptor new];
    NSString *name = mode == 0   ? @"simple"
                     : mode == 1 ? @"shared"
                     : mode < 4  ? @"stage"
                     : mode == 4 ? @"sum"
                                 : @"order";
    p.computeFunction = [lib newFunctionWithName:[name stringByAppendingString:second ? @"B" : @"A"]];
    if (mode == 2 || mode == 3) {
        auto sd = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
        sd.attributes[0].format = MTLAttributeFormatUInt;
        sd.attributes[0].bufferIndex = 3;
        sd.layouts[3].stepFunction = MTLStepFunctionThreadPositionInGridX;
        sd.layouts[3].stepRate = 1;
        sd.layouts[3].stride = mode == 3 ? MTLBufferLayoutStrideDynamic : 4;
        p.stageInputDescriptor = sd;
    }
    p.supportIndirectCommandBuffers = YES;
    NSError *err = nil;
    auto obj = [dev newComputePipelineStateWithDescriptor:p
                                                  options:MTLPipelineOptionNone
                                               reflection:nullptr
                                                    error:&err];
    if (!obj)
        NSLog(@"pipeline %@", err);
    return obj;
}
static bool test(unsigned mode, bool select, bool indirect, bool copy) {
    auto a = make(mode, false), b = make(mode, true);
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.inheritPipelineState = !select;
    d.inheritBuffers = mode >= 4;
    d.maxKernelBufferBindCount = mode >= 4 ? 0 : 4;
    d.maxKernelThreadgroupMemoryBindCount = 6;
    d.supportDynamicAttributeStride = mode == 3;
    d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    auto alloc = [&] {
        return [dev newIndirectCommandBufferWithDescriptor:d
                                           maxCommandCount:7
                                                   options:MTLResourceStorageModePrivate];
    };
    auto list = alloc(), dest = copy ? alloc() : list;
    auto ab = [fn newArgumentEncoderWithBufferIndex:0];
    if (!list || !dest || !ab.encodedLength || !a || !b)
        return false;
    auto table = [dev newBufferWithLength:ab.encodedLength options:MTLResourceStorageModeShared];
    [ab setArgumentBuffer:table offset:0];
    [ab setIndirectCommandBuffer:list atIndex:0];
    [ab setComputePipelineState:a atIndex:1];
    [ab setComputePipelineState:b atIndex:2];
    uint32_t values[7][4] = {}, attr[7][128];
    for (unsigned i = 0; i < 7; i++) {
        values[i][0] = 3000 + i * 317;
        for (unsigned j = 0; j < 128; j++)
            attr[i][j] = i * 397 + j * 83 + 13;
    }
    auto v = [dev newBufferWithBytes:values length:sizeof(values) options:MTLResourceStorageModeShared];
    auto input = [dev newBufferWithBytes:attr length:sizeof(attr) options:MTLResourceStorageModeShared];
    auto range = [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    auto out = [dev newBufferWithLength:7 * 256 options:MTLResourceStorageModeShared];
    if (!table || !range || !out || !input || !v)
        return false;
    for (unsigned phase = 0; phase < 2; phase++) {
        memset(out.contents, 0xcd, out.length);
        auto cb = [queue commandBuffer];
        auto cs = [cb computeCommandEncoder];
        [cs setComputePipelineState:writer];
        [cs setBuffer:table offset:0 atIndex:0];
        [cs setBuffer:out offset:0 atIndex:1];
        [cs setBuffer:v offset:0 atIndex:2];
        [cs setBuffer:input offset:0 atIndex:3];
        uint32_t params[] = {mode, select, phase, 0};
        [cs setBytes:params length:sizeof(params) atIndex:4];
        [cs setBuffer:range offset:0 atIndex:5];
        [cs useResource:list usage:MTLResourceUsageWrite];
        [cs dispatchThreads:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(7, 1, 1)];
        [cs endEncoding];
        if (copy) {
            auto e = [cb blitCommandEncoder];
            [e copyIndirectCommandBuffer:list sourceRange:NSMakeRange(0, 7) destination:dest destinationIndex:0];
            [e endEncoding];
        }
        cs = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!select)
            [cs setComputePipelineState:a];
        if (mode >= 4) {
            [cs setBuffer:out offset:0 atIndex:0];
            [cs setBuffer:v offset:0 atIndex:1];
        }
        [cs useResource:out usage:MTLResourceUsageWrite];
        [cs useResource:v usage:MTLResourceUsageRead];
        [cs useResource:input usage:MTLResourceUsageRead];
        if (indirect)
            [cs executeCommandsInBuffer:dest indirectBuffer:range indirectBufferOffset:16];
        else
            [cs executeCommandsInBuffer:dest withRange:NSMakeRange(1, 5)];
        [cs endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"commands %@", cb.error);
            return false;
        }
        for (unsigned i = 0; i < 7; i++)
            for (unsigned j = 0; j < 64; j++) {
                unsigned expected = 0xcdcdcdcd;
                if (mode >= 4) {
                    if (!i && !j)
                        for (unsigned slot = 1; slot <= 5; slot++) {
                            if (slot == phase + 2)
                                continue;
                            unsigned step = select && ((slot + phase) % 2) ? 7 : 3;
                            expected = (mode == 4 ? 1u : 73u) * expected + values[0][0] + step;
                        }
                } else if (i && i <= 5 && i != phase + 2 && j < 16) {
                    unsigned step = select && ((i + phase) % 2) ? 7 : 3;
                    expected = values[i][0] + step * j;
                    if (mode == 1)
                        expected += 1000 + values[i][0] + step * (j ^ 7);
                    if (mode >= 2)
                        expected += attr[i][(mode == 3 ? 2 + 2 * (i % 2) : 1) * (phase + i + j)];
                }
                unsigned got = ((uint32_t *)out.contents)[i * 64 + j];
                if (got != expected) {
                    fprintf(stderr, "mode=%u select=%d indirect=%d copy=%d phase=%u i=%u j=%u expected=%u got=%u\n",
                            mode, select, indirect, copy, phase, i, j, expected, got);
                    return false;
                }
            }
    }
    return true;
}
int main() {
    @autoreleasepool {
        if (!start())
            return 2;
        unsigned passed = 0, failed = 0;
        for (unsigned mode = 0; mode < 6; mode++)
            for (unsigned flags = 0; flags < 8; flags++)
                @autoreleasepool {
                    if (test(mode, flags & 1, flags & 2, flags & 4))
                        passed++;
                    else
                        failed++;
                }
        printf("Passed %u failed %u\n", passed, failed);
        return failed ? 1 : 0;
    }
}
