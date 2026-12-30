// SPDX-License-Identifier: MIT
// Validate 8x8 tiles with padding, offsets, transposes and mixed SIMD work.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>

#include <vector>
using U = uint32_t;
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static NSString *const msl = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
kernel void matrix(device const Source *a [[buffer(0)]],device const Source *b [[buffer(1)]],
                   device float *out [[buffer(2)]],device uint4 *misc [[buffer(3)]],
                   constant uint &mask [[buffer(4)]],
                   uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
                   uint width [[threads_per_simdgroup]],uint tid [[thread_index_in_threadgroup]]) {
    simdgroup_matrix<Source,8,8> x,y;
    simdgroup_float8x8 z;
    simdgroup_load(x,a+128*sg,11,ulong2(2,1),bool(mask&1));
    simdgroup_load(y,b+128*sg,11,ulong2(2,1),bool(mask&2));
    z=make_filled_simdgroup_matrix<float,8,8>(1.f);
    simdgroup_multiply_accumulate(z,x,y,z);
    simdgroup_store(z,out+128*sg,11,ulong2(2,1),bool(mask&4));
    uint v=tid+1;
    misc[tid*7]=uint4(sg,lane,width,simd_sum(v));
    misc[tid*7+1]=uint4(simd_prefix_inclusive_sum(v),simd_prefix_exclusive_sum(v),simd_min(v),simd_max(v));
    misc[tid*7+2]=uint4(simd_shuffle(v,31-lane),simd_broadcast_first(v),simd_all(sg%2==0),simd_any(tid==33));
    misc[tid*7+3]=uint4(uint(ulong(simd_ballot((tid%3)==0))),uint(ulong(simd_active_threads_mask())),simd_is_first(),simd_xor(v));
    misc[tid*7+4]=uint4(simd_or(v),simd_and(v),simd_prefix_inclusive_product(lane==1?sg+2:1u),simd_product(lane==3?sg+3:1u));
    // A different set of inactive lanes in each tile, including lane zero.
    if((lane+sg)%3!=0){
       misc[tid*7+5]=uint4(simd_sum(v),simd_prefix_exclusive_sum(v),
                           simd_broadcast_first(v),uint(ulong(simd_active_threads_mask())));
       misc[tid*7+6]=uint4(simd_is_first(),simd_all(lane>0),simd_any(lane==31),
                           uint(ulong(simd_ballot((lane&2)!=0))));
    }
}

kernel void localTiles(device const float *a [[buffer(0)]],device const float *b [[buffer(1)]],
                    device float *out [[buffer(2)]], device uint4 *misc [[buffer(3)]],
                    constant uint &mask [[buffer(4)]],
                    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared[3*1024];
    uint start=128*sg;
    for(uint j=lane;j<128;j+=32){
        shared[start+j]=a[start+j];
        shared[1024+start+j]=b[start+j];
        shared[2048+start+j]=-123.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 x,y,z(2.f);
    simdgroup_load(x,shared+start,11,ulong2(2,1),bool(mask&1));
    simdgroup_load(y,shared+1024+start,11,ulong2(2,1),bool(mask&2));
    simdgroup_multiply_accumulate(z,x,y,z);
    simdgroup_store(z,shared+2048+start,11,ulong2(2,1),bool(mask&4));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=lane;j<128;j+=32)out[start+j]=shared[2048+start+j];
}
)";
static bool test(id<MTLComputePipelineState> p, U flags, U n, U type) {
    const U cells = n * 128;
    auto make = [](size_t len) { return [dev newBufferWithLength:len options:MTLResourceStorageModeShared]; };
    auto a = make(cells * 4), b = make(cells * 4), out = make(cells * 4), misc = make(n * 32 * 28 * 4);
    if (!a || !b || !out || !misc)
        return false;
    std::vector<float> A(cells), B(cells);
    auto C = (float *)out.contents;
    auto encode = [&](void *base, U i, float v) {
        if (type == 0 || type == 3)
            ((float *)base)[i] = v;
        else if (type == 1)
            ((__fp16 *)base)[i] = __fp16(v);
        else
            ((uint16_t *)base)[i] = uint16_t(std::bit_cast<U>(v) >> 16);
    };
    std::vector<float> ref(cells, -123);
    for (U i = 0; i < cells; i++) {
        A[i] = float(int((i * 13) % 17) - 5) * .25f;
        B[i] = float(int((i * 19 + 1) % 13) - 6) * .125f;
        encode(a.contents, i, A[i]);
        encode(b.contents, i, B[i]);
        C[i] = -123;
    }
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e setBuffer:misc offset:0 atIndex:3];
    [e setBytes:&flags length:4 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(n * 32, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"execution %@", cb.error);
        return false;
    }
    for (U i = 0; i < n; ++i) {
        auto pos = [&](U r, U c, U tr) { return i * 128 + 13 + (tr ? c : r) * 11 + (tr ? r : c); };
        for (U y = 0; y < 8; y++)
            for (U x = 0; x < 8; x++) {
                float value = type == 3 ? (x == y ? 2 : 0) : 1;
                for (U j = 0; j < 8; ++j)
                    value += A[pos(y, j, flags & 1)] * B[pos(j, x, flags & 2)];
                ref[pos(y, x, flags & 4)] = value;
            }

        if (type == 3)
            continue;
        U start = i * 32, sum = 0, mask = 0, xorv = 0, orv = 0, andv = ~0u;
        for (U j = 0; j < 32; j++) {
            U v = start + j + 1;
            sum += v;
            mask |= U(!((v - 1) % 3)) << j;
            xorv ^= v;
            orv |= v;
            andv &= v;
        }
        U acc = 0, active = 0, part = 0, prev = 0;
        for (U j = 0; j < 32; j++)
            if ((i + j) % 3) {
                active |= 1u << j;
                part += start + j + 1;
            }
        U first = std::countr_zero(active);
        for (U l = 0; l < 32; l++) {
            U t = start + l, v = t + 1;
            const U want[] = {i,
                              l,
                              32,
                              sum,
                              acc + v,
                              acc,
                              start + 1,
                              start + 32,
                              start + 32 - l,
                              start + 1,
                              U(i % 2 == 0),
                              U(i == 1),
                              mask,
                              ~0u,
                              U(!l),
                              xorv,
                              orv,
                              andv,
                              l ? i + 2 : 1,
                              i + 3,
                              part,
                              prev,
                              start + first + 1,
                              active,
                              U(l == first),
                              U((active & 1) == 0),
                              active >> 31,
                              active & 0xccccccccu};
            acc += v;
            bool enabled = (i + l) % 3;
            if (enabled)
                prev += v;
            auto got = (U *)misc.contents + t * 28;
            for (U k = 0; k < (enabled ? 28 : 20); k++)
                if (want[k] != got[k]) {
                    fprintf(stderr, "flags=%u n=%u tid=%u field=%u got=%u expected=%u\n", flags, n, t, k, got[k],
                            want[k]);
                    return false;
                }
        }
    }
    for (U i = 0; i < cells; i++)
        if (ref[i] != C[i]) {
            fprintf(stderr, "flags=%u n=%u element=%u got=%g expected=%g\n", flags, n, i, C[i], ref[i]);
            return false;
        }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        U errors = 0, total = 0;
        for (U type = 0; type < 4; type++) {
            auto opts = [MTLCompileOptions new];
            opts.preprocessorMacros = @{@"Source" : type == 1 ? @"half" : type == 2 ? @"bfloat" : @"float"};
            auto lib = [dev newLibraryWithSource:msl options:opts error:&err];
            if (!lib) {
                NSLog(@"lib %u %@", type, err);
                return 2;
            }
            auto p = [dev
                newComputePipelineStateWithFunction:[lib newFunctionWithName:type == 3 ? @"localTiles" : @"matrix"]
                                              error:&err];
            if (!p) {
                NSLog(@"pso %u %@", type, err);
                return 2;
            }
            if (p.threadExecutionWidth != 32) {
                fprintf(stderr, "bad width %lu\n", p.threadExecutionWidth);
                return 2;
            }
            U before = errors;
            for (U n : {1, 2, 3, 4, 5, 8})
                for (U i = 0; i < 8; i++)
                    @autoreleasepool {
                        if (!test(p, i, n, type))
                            errors++;
                        total++;
                    }
            printf("type=%u failed %u\n", type, errors - before);
        }
        printf("Passed %u failed %u\n", total - errors, errors);
        return !!errors;
    }
}
