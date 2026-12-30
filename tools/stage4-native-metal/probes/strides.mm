// SPDX-License-Identifier: MIT
// Change only stride, only offset, both, and mix inline, static and dynamic
// buffers in the same dispatch. Compare against individual source bytes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLFunction> fn;
static bool run(unsigned mode, unsigned axis, bool indexed, unsigned bias) {
    auto sd = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
    sd.attributes[0].format = MTLAttributeFormatUChar;
    sd.attributes[0].bufferIndex = 4;
    sd.attributes[0].offset = 1;
    sd.attributes[1].format = MTLAttributeFormatUInt;
    sd.attributes[1].bufferIndex = 5;
    sd.attributes[1].offset = 4;
    sd.layouts[4].stepFunction =
        indexed ? (axis ? MTLStepFunctionThreadPositionInGridYIndexed : MTLStepFunctionThreadPositionInGridXIndexed)
                : (axis ? MTLStepFunctionThreadPositionInGridY : MTLStepFunctionThreadPositionInGridX);
    sd.layouts[4].stepRate = 1;
    sd.layouts[4].stride = MTLBufferLayoutStrideDynamic;
    sd.layouts[5].stepFunction = MTLStepFunctionThreadPositionInGridX;
    sd.layouts[5].stride = 8;
    if (indexed) {
        sd.indexBufferIndex = 6;
        sd.indexType = MTLIndexTypeUInt16;
    }
    auto pd = [MTLComputePipelineDescriptor new];
    pd.stageInputDescriptor = sd;
    pd.computeFunction = fn;
    pd.supportIndirectCommandBuffers = mode != 0;
    NSError *err = nil;
    auto p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!p) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto alloc = [&](unsigned n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    auto out = alloc(5 * 512), x = alloc(512), y = alloc(128), ix = alloc(32);
    if (!out || !x || !y || !ix)
        return false;
    auto bytes = (uint8_t *)x.contents;
    auto words = (uint32_t *)y.contents;
    auto indices = (uint16_t *)ix.contents;
    memset(out.contents, 0xcd, out.length);
    for (unsigned i = 0; i < x.length; i++)
        bytes[i] = i * 31 + 7;
    for (unsigned i = 0; i < 32; i++)
        words[i] = i * 163 + 9;
    for (unsigned i = 0; i < 16; i++)
        indices[i] = 15 - i;
    const NSUInteger step[] = {4, 8, 8, 12, 16}, offset[] = {bias, bias, bias + 16, bias + 16, 0};
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoderWithDispatchType:mode ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
    if (!e || ![e respondsToSelector:@selector(setBuffer:offset:attributeStride:atIndex:)])
        return false;
    [e setComputePipelineState:p];
    [e setBuffer:y offset:0 atIndex:5];
    if (indexed)
        [e setBuffer:ix offset:0 atIndex:6];
    id<MTLIndirectCommandBuffer> list = nil;
    if (mode) {
        auto desc = [MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritPipelineState = YES;
        desc.inheritBuffers = mode == 1;
        if (mode != 1)
            desc.maxKernelBufferBindCount = 7;
        list = [dev newIndirectCommandBufferWithDescriptor:desc
                                           maxCommandCount:5
                                                   options:MTLResourceStorageModeShared];
        if (!list)
            return false;
        [e useResource:x usage:MTLResourceUsageRead];
        [e useResource:y usage:MTLResourceUsageRead];
        if (indexed)
            [e useResource:ix usage:MTLResourceUsageRead];
        [e useResource:out usage:MTLResourceUsageWrite];
    }
    for (unsigned phase = 0; phase < 5; phase++) {
        if (mode != 2) {
            [e setBuffer:out offset:phase * 512 atIndex:0];
            if (phase == 0)
                [e setBuffer:x offset:offset[phase] attributeStride:step[phase] atIndex:4];
            else if (phase < 3)
                [e setBufferOffset:offset[phase] attributeStride:step[phase] atIndex:4];
            else if (phase == 3) {
                const NSUInteger offsets[] = {offset[phase], 0},
                                 strides[] = {step[phase], MTLAttributeStrideStatic};
                id<MTLBuffer> buffers[] = {x, y};
                [e setBuffers:buffers offsets:offsets attributeStrides:strides withRange:NSMakeRange(4, 2)];
            } else
                [e setBytes:bytes length:x.length attributeStride:step[phase] atIndex:4];
        }
        MTLSize grid = MTLSizeMake(2, 2, 1), group = MTLSizeMake(4, 2, 1);
        if (!mode) {
            if (!phase) {
                // Force descriptor reuse except for the stride. Only the
                // second serial dispatch should remain in the output.
                [e setBuffer:x offset:offset[phase] attributeStride:20 atIndex:4];
                [e dispatchThreadgroups:grid threadsPerThreadgroup:group];
                [e setBufferOffset:offset[phase] attributeStride:step[phase] atIndex:4];
            }
            [e dispatchThreadgroups:grid threadsPerThreadgroup:group];
        } else {
            auto c = [list indirectComputeCommandAtIndex:phase];
            if (mode == 2) {
                [c setKernelBuffer:x offset:offset[phase] attributeStride:step[phase] atIndex:4];
                [c setKernelBuffer:y offset:0 atIndex:5];
                if (indexed)
                    [c setKernelBuffer:ix offset:0 atIndex:6];
                [c setKernelBuffer:out offset:phase * 512 atIndex:0];
            }
            [c concurrentDispatchThreadgroups:grid threadsPerThreadgroup:group];
            [e executeCommandsInBuffer:list withRange:NSMakeRange(phase, 1)];
        }
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"GPU %@", cb.error);
        return false;
    }
    for (unsigned phase = 0; phase < 5; phase++)
        for (unsigned i = 0; i < 32; i++) {
            const unsigned j = axis ? i / 8 : i % 8;
            const unsigned pos = indexed ? indices[j] : j;
            const auto dst = (uint32_t *)out.contents + phase * 128 + 2 * i;
            auto a = bytes[offset[phase] + 1 + step[phase] * pos];
            auto b = words[2 * (i % 8) + 1];
            if (dst[0] != a || dst[1] != b) {
                printf("p%u at %u got %u,%u want %u,%u ", phase, i, dst[0], dst[1], a, b);
                return false;
            }
        }
    for (unsigned phase = 0; phase < 5; phase++)
        for (unsigned i = 64; i < 128; i++)
            if (((uint32_t *)out.contents)[128 * phase + i] != 0xcdcdcdcd)
                return false;
    return true;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
struct Data {uint x [[attribute(0)]];uint y [[attribute(1)]];};
kernel void readInput(Data v [[stage_in]],device uint2 *out [[buffer(0)]],uint2 i [[thread_position_in_grid]]) {
    out[i.x+i.y*8]=uint2(v.x,v.y);
}
)" options:nil error:&err];
        fn = [lib newFunctionWithName:@"readInput"];
        if (!fn) {
            NSLog(@"%@", err);
            return 2;
        }
        unsigned fail = 0;
        // On the M1 Pro the explicit ICB setter reuses element zero.
        // Test it separately against the byte-address calculation above.
        const bool recorded = argc == 2 && !strcmp(argv[1], "--recorded");
        if (argc != 1 && !recorded)
            return 2;
        unsigned first = recorded ? 16 : 0, count = recorded ? 8 : 16;
        for (unsigned i = first; i < first + count; i++)
            @autoreleasepool {
                bool ok = run(i / 8, i & 1, i & 2, (i >> 2) & 1);
                printf("test %u %s\n", i, ok ? "ok" : "FAIL");
                fflush(stdout);
                fail += !ok;
            }
        printf("Passed %u failed %u\n", count - fail, fail);
        return fail != 0;
    }
}
