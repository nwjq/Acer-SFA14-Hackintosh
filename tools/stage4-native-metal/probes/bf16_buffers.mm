// SPDX-License-Identifier: MIT
// Test BF16 conversion, rounding at ties and vector operations.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib;
static NSString *const msl = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void pack(device const float4 *in [[buffer(0)]],
                 device bfloat4 *out [[buffer(1)]],uint tid [[thread_position_in_grid]]){
    out[tid]=bfloat4(in[tid]);
}
kernel void unpack(device const bfloat4 *in [[buffer(0)]],
                   device float4 *out [[buffer(1)]],uint tid [[thread_position_in_grid]]){
    out[tid]=float4(in[tid]);
}
kernel void algebra(device const bfloat4 *in [[buffer(0)]],
                    device bfloat4 *out [[buffer(1)]],uint tid [[thread_position_in_grid]]){
    bfloat4 v=in[tid];
    out[tid]=bfloat4(v.x+v.y,v.y-v.z,v.z*v.w,-v.w);
}
kernel void cast_int(device const bfloat4 *in [[buffer(0)]],
                     device int4 *out [[buffer(1)]],uint tid [[thread_position_in_grid]]){
    out[tid]=int4(in[tid]);
}

kernel void integers(device const int4 *in [[buffer(0)]],device bfloat4 *out [[buffer(1)]],uint i [[thread_position_in_grid]]){
    out[i]=bfloat4(in[i]);
}
kernel void uints(device const uint4 *in [[buffer(0)]],device bfloat4 *out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]){
    out[i]=bfloat4(in[i]);
}
kernel void halves(device const half4 *in [[buffer(0)]],device bfloat4 *out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]){
    out[i]=bfloat4(in[i]);
}
kernel void tohalf(device const bfloat4 *in [[buffer(0)]],device half4 *out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]){
    out[i]=half4(in[i]);
}

kernel void longints(device const long4 *in [[buffer(0)]],device bfloat4 *out [[buffer(1)]],uint i [[thread_position_in_grid]]){
    out[i]=bfloat4(in[i]);
}

kernel void ulongs(device const ulong4 *in [[buffer(0)]],device bfloat4 *out [[buffer(1)]],uint i [[thread_position_in_grid]]){
    out[i]=bfloat4(in[i]);
}
)";
using U = uint32_t;
using H = uint16_t;
constexpr U count = 65536;
static H rounded(U bits) {
    if ((bits & 0x7fffffff) > 0x7f800000u)
        return (bits >> 16) | 64;
    return H((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}
static H fromInteger(uint64_t u, bool sign) {
    if (!u)
        return 0;
    unsigned p = std::bit_width(u) - 1;
    unsigned shift = p > 7 ? p - 7 : 0;
    U bits = (127 + p) * 128 + (U((u << (p < 7 ? 7 - p : 0)) >> shift) & 127);
    if (shift) {
        uint64_t tail = u & ((1ull << shift) - 1), half = 1ull << (shift - 1);
        if (tail > half || (tail == half && (bits & 1)))
            bits++;
    }
    return H(bits | (sign ? 0x8000 : 0));
}
static bool test(NSString *name, U offset, U mode) {
    constexpr U extra = 512;
    auto a = [dev newBufferWithLength:count * 32 + extra options:MTLResourceStorageModeShared];
    auto b = [dev newBufferWithLength:count * 16 + extra options:MTLResourceStorageModeShared];
    if (!a || !b)
        return false;
    auto src = (char *)a.contents + offset;
    auto dst = (char *)b.contents + offset;
    constexpr U ends[] = {0, 0x7fff, 0x8000, 0x8001};
    for (U i = 0; i < count * 4; i++) {
        if (!mode)
            ((U *)src)[i] = (i >> 2) << 16 | ends[i & 3];
        else if (mode == 1)
            ((H *)src)[i] = H(i * 1777);
        else if (mode == 4 || mode == 5) {
            constexpr U edge[] = {0, 1, ~0u, 0x80000000, 0x7fffffff, 255, 257, 259, 0x17d00013, 0xd97ffffb};
            ((U *)src)[i] = i < 10 ? edge[i] : 0x9e3779b9u * i;
        } else if (mode >= 8) {
            constexpr uint64_t edge[] = {0,
                                         1,
                                         ~0ull,
                                         1ull << 63,
                                         (1ull << 63) - 1,
                                         1ull << 32,
                                         (1ull << 32) - 1,
                                         257,
                                         259,
                                         0x17d0000000000001ull};
            ((uint64_t *)src)[i] = i < 10 ? edge[i] : 0x9e3779b97f4a7c15ull * i;
        } else if (mode == 6)
            ((__fp16 *)src)[i] = __fp16(float(int(i % 8191) - 4095) * .0625f);
        else {
            float v = float(int((i * 23) % 127) - 63) * .125f;
            ((H *)src)[i] = rounded(std::bit_cast<U>(v));
        }
    }
    memset(b.contents, 0xCD, b.length);
    NSError *err = nil;
    auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
    if (!pso) {
        NSLog(@"pso %@ %@", name, err);
        return false;
    }
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:a offset:offset atIndex:0];
    [e setBuffer:b offset:offset atIndex:1];
    [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"execute %@", cb.error);
        return false;
    }
    U fail = 0;
    for (U i = 0; i < count * 4; i++) {
        U got = mode != 1 && mode != 3 ? ((H *)dst)[i] : ((U *)dst)[i], want;
        if (!mode)
            want = rounded(((U *)src)[i]);
        else if (mode == 1)
            want = U(((H *)src)[i]) << 16;
        else if (mode == 4 || mode == 5 || mode >= 8) {
            uint64_t v = mode >= 8 ? ((uint64_t *)src)[i] : ((U *)src)[i];
            bool neg = (mode == 4 && (v >> 31)) || (mode == 8 && (v >> 63));
            if (neg)
                v = mode == 4 ? U(0 - U(v)) : 0 - v;
            want = fromInteger(v, neg);
        } else if (mode >= 4) {
            if (mode == 7)
                want = std::bit_cast<H>(__fp16(std::bit_cast<float>(U(((H *)src)[i]) << 16)));
            else {
                float v = float(((__fp16 *)src)[i]);
                want = rounded(std::bit_cast<U>(v));
            }
        } else {
            auto read = [&](U j) { return std::bit_cast<float>(U(((H *)src)[(i & ~3) + j]) << 16); };
            if (mode == 2) {
                float ops[] = {read(0) + read(1), read(1) - read(2), read(2) * read(3), -read(3)};
                want = rounded(std::bit_cast<U>(ops[i & 3]));
            } else
                want = U(int(read(i & 3)));
        }
        if (got == want)
            continue;
        U exp = mode == 0 ? 0x7f80 : 0x7f800000, frac = mode == 0 ? 0x7f : 0x7fffff;
        if (mode < 2 && (want & exp) == exp && (got & exp) == exp && (want & frac) && (got & frac))
            continue;
        if (fail++ < 3)
            fprintf(stderr, "%s idx=%u got=%x want=%x\n", name.UTF8String, i, got, want);
    }
    if (fail)
        fprintf(stderr, "%s wrong=%u\n", name.UTF8String, fail);
    U end = offset + count * ((mode != 1 && mode != 3) ? 8 : 16);
    for (U i = 0; i < b.length; i++)
        if ((i < offset || i >= end) && ((uint8_t *)b.contents)[i] != 0xcd)
            return false;
    return fail == 0;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        auto opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        lib = [dev newLibraryWithSource:msl options:opts error:&err];
        if (!lib) {
            NSLog(@"lib %@", err);
            return 2;
        }
        U fail = 0;
        for (U offset : {0, 256}) {
            U m = 0;
            for (NSString *n in @[
                     @"pack", @"unpack", @"algebra", @"cast_int", @"integers", @"uints", @"halves", @"tohalf",
                     @"longints", @"ulongs"
                 ])
                @autoreleasepool {
                    if (!test(n, offset, m++))
                        fail++;
                }
        }
        printf("Passed %u failed %u\n", 20 - fail, fail);
        return !!fail;
    }
}
