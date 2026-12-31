// SPDX-License-Identifier: MIT
// clang++ -O2 -std=c++17 -fobjc-arc compiler_cases.mm -framework Foundation -framework Metal -o compiler_cases
// ./compiler_cases [name]
//
// Small kernels for wrong results that upstream NativeMetal fixes in PR #108, #121, #160 and #162, and for SIMD-group operations of groups 32 wide as on Apple GPUs. The wanted values
// are computed here.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

static constexpr int N = 256;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static int bad;
static const char *only;

// Runs the kernel k over N threads in one threadgroup: in at 0, out at 1. Returns the number of wrong floats.
static void check(const char *name, NSString *source, const std::function<float(int)> &input, int outputs,
                  const std::function<float(int)> &want) {
    if (only && !strstr(name, only)) return;
    NSString *full = [@"#include <metal_stdlib>\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
        stringByAppendingString:source];
    NSError *error = nil;
    id<MTLLibrary> library = [dev newLibraryWithSource:full options:nil error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"k"];
    id<MTLComputePipelineState> state = function ? [dev newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!state) {
        printf("FAIL %-28s %s\n", name, error.localizedDescription.UTF8String);
        ++bad;
        return;
    }
    id<MTLBuffer> in = [dev newBufferWithLength:N * 16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [dev newBufferWithLength:outputs * 4 + 16 options:MTLResourceStorageModeShared];
    for (int i = 0; i < N * 4; ++i) static_cast<float *>(in.contents)[i] = input(i);
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:state];
    [encoder setBuffer:in offset:0 atIndex:0];
    [encoder setBuffer:out offset:0 atIndex:1];
    [encoder dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(N, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    const float *got = static_cast<const float *>(out.contents);
    int wrong = 0, first = -1;
    for (int i = 0; i < outputs; ++i) {
        const float w = want(i);
        const bool same = std::isinf(w) ? got[i] == w : std::fabs(got[i] - w) <= 1e-4f * std::max(1.0f, std::fabs(w));
        if (!same) { ++wrong; if (first < 0) first = i; }
    }
    if (wrong || commands.error)
        printf("FAIL %-28s wrong=%d, out[%d]=%g not %g\n", name, wrong, first, got[first < 0 ? 0 : first], want(first < 0 ? 0 : first));
    else
        printf("ok   %-28s wrong=0\n", name);
    bad += wrong || commands.error;
}

#define SIG "kernel void k(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], uint i [[thread_position_in_grid]]"

int main(int argc, char **argv) {
    @autoreleasepool {
        only = argc > 1 ? argv[1] : nullptr;
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        printf("%s\n", dev.name.UTF8String);
        auto ramp = [](int i) { return float(i % 97 + 1); };

        // #108: kernels written for Apple GPUs add one partial result for every 32 threads.
        check("simd_sum, parts of 32", @SIG ", uint lane [[thread_index_in_simdgroup]]) {\n"
              "  threadgroup float part[8];\n  float s = simd_sum(in[i]);\n"
              "  if ((i & 31) == 0) part[i / 32] = s;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
              "  if (i < 8) out[i] = part[i]; }", ramp, 8,
              [&](int g) { float s = 0; for (int i = g * 32; i < g * 32 + 32; ++i) s += ramp(i); return s; });
        check("simd_max, parts of 32", @SIG ") {\n  out[i] = simd_max(in[i]); }", ramp, N,
              [&](int i) { float s = 0; for (int j = i & ~31; j < (i & ~31) + 32; ++j) s = std::max(s, ramp(j)); return s; });

        // Lanes of a group of 32 (or of a quad). Metal leaves the lanes without a source as they are.
        auto lanes = [&](const char *name, NSString *expression, int width, const std::function<float(int, int)> &f) {
            check(name, [NSString stringWithFormat:@SIG ", uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {\n"
                  "  float x = in[i];\n  out[i] = %@; }", expression], ramp, N,
                  [&, width](int i) { return f(i & ~(width - 1), i & (width - 1)); });
        };
        auto over = [&](int base, int count, const std::function<float(float, float)> &op, float start) {
            for (int j = 0; j < count; ++j) start = op(start, ramp(base + j));
            return start;
        };
        auto add = [](float a, float b) { return a + b; };
        lanes("threads_per_simdgroup", @"float(width)", 32, [](int, int) { return 32.0f; });
        lanes("thread_index_in_simdgroup", @"float(lane)", 32, [](int, int l) { return float(l); });
        lanes("simd_sum", @"simd_sum(x)", 32, [&](int b, int) { return over(b, 32, add, 0); });
        lanes("simd_min", @"simd_min(x)", 32, [&](int b, int) { return over(b, 32, [](float a, float c) { return std::min(a, c); }, 1e9f); });
        lanes("simd_sum, int", @"float(simd_sum(int(x)))", 32, [&](int b, int) { return over(b, 32, add, 0); });
        lanes("prefix inclusive", @"simd_prefix_inclusive_sum(x)", 32, [&](int b, int l) { return over(b, l + 1, add, 0); });
        lanes("prefix exclusive", @"simd_prefix_exclusive_sum(x)", 32, [&](int b, int l) { return over(b, l, add, 0); });
        lanes("prefix product", @"simd_prefix_exclusive_product(fmod(x, 3.0f) == 0.0f ? 2.0f : 1.0f)", 32,
              [&](int b, int l) { return over(b, l, [](float a, float c) { return std::fmod(c, 3.0f) == 0 ? a * 2 : a; }, 1); });
        lanes("simd_shuffle", @"simd_shuffle(x, ushort(31 - lane))", 32, [&](int b, int l) { return ramp(b + 31 - l); });
        lanes("simd_shuffle_xor", @"simd_shuffle_xor(x, ushort(5))", 32, [&](int b, int l) { return ramp(b + (l ^ 5)); });
        lanes("simd_shuffle_down", @"simd_shuffle_down(x, ushort(3))", 32, [&](int b, int l) { return ramp(b + (l + 3 < 32 ? l + 3 : l)); });
        lanes("simd_shuffle_up", @"simd_shuffle_up(x, ushort(3))", 32, [&](int b, int l) { return ramp(b + (l >= 3 ? l - 3 : l)); });
        lanes("simd_broadcast", @"simd_broadcast(x, ushort(7))", 32, [&](int b, int) { return ramp(b + 7); });
        lanes("simd_broadcast_first", @"(lane > 3 ? simd_broadcast_first(x) : -1.0f)", 32, [&](int b, int l) { return l > 3 ? ramp(b + 4) : -1.0f; });
        lanes("simd_is_first", @"float(simd_is_first())", 32, [](int, int l) { return float(l == 0); });
        lanes("simd_all, one group", @"float(simd_all(i >= 32))", 32, [](int b, int) { return float(b >= 32); });
        lanes("simd_any, one lane", @"float(simd_any(i == 70))", 32, [](int b, int) { return float(b == 64); });
        lanes("simd_ballot", @"float(uint(uint64_t(simd_ballot(lane < 3 || lane == 9))))", 32, [](int, int) { return float(7 | 1 << 9); });
        lanes("quad_sum", @"quad_sum(x)", 4, [&](int b, int) { return over(b, 4, add, 0); });
        lanes("quad_shuffle_down", @"quad_shuffle_down(x, ushort(1))", 4, [&](int b, int l) { return ramp(b + (l + 1 < 4 ? l + 1 : l)); });
        lanes("quad_shuffle_up", @"quad_shuffle_up(x, ushort(1))", 4, [&](int b, int l) { return ramp(b + (l >= 1 ? l - 1 : l)); });
        lanes("quad_shuffle_rotate_down", @"quad_shuffle_rotate_down(x, ushort(1))", 4, [&](int b, int l) { return ramp(b + ((l + 1) & 3)); });
        lanes("quad_shuffle_rotate_up", @"quad_shuffle_rotate_up(x, ushort(1))", 4, [&](int b, int l) { return ramp(b + ((l + 3) & 3)); });
        lanes("simd_shuffle_rotate_down", @"simd_shuffle_rotate_down(x, ushort(3))", 32, [&](int b, int l) { return ramp(b + ((l + 3) & 31)); });
        lanes("simd_shuffle_rotate_up", @"simd_shuffle_rotate_up(x, ushort(3))", 32, [&](int b, int l) { return ramp(b + ((l + 29) & 31)); });

        auto small = [](int i) { return float(i % 29 + 1); };
        // #121: arithmetic on the elements a thread holds of a simdgroup_matrix.
        for (int half = 0; half < 2; ++half) {
            NSString *t = half ? @"half" : @"float";
            auto matrix = [&](NSString *body) {
                return [NSString stringWithFormat:@SIG ", uint sg [[simdgroup_index_in_threadgroup]]) {\n"
                    "  threadgroup %@ a[64], b[64];\n  if (i < 64) a[i] = in[i];\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                    "  if (sg == 0) { simdgroup_matrix<%@, 8, 8> m;\n    simdgroup_load(m, a);\n    %@\n    simdgroup_store(m, b); }\n"
                    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (i < 64) out[i] = b[i]; }", t, t, body];
            };
            check(half ? "matrix * constant, half" : "matrix * constant, float",
                  matrix([NSString stringWithFormat:@"m.thread_elements() = m.thread_elements() * %@(0.5) + %@(3.0);", t, t]),
                  small, 64, [&](int i) { return small(i) * 0.5f + 3.0f; });
            check(half ? "matrix * buffer, half" : "matrix * buffer, float",
                  matrix([NSString stringWithFormat:@"%@ f = in[64];\n    m.thread_elements() *= f;", t]), small, 64,
                  [&](int i) { return small(i) * small(64); });
        }

        // #162: edges of functions.
        auto edge = [](int i) { static const float v[] = {-1e-8f, -0.25f, 1.5f, 1.0f, 2.0f, -3.0f, 0.5f, -0.5f}; return v[i % 8]; };
        check("fract below zero", @SIG ") { out[i] = fract(in[i]); }", edge, 8,
              [&](int i) { return std::min(edge(i) - std::floor(edge(i)), 0.99999994f); });
        check("tanpi, whole numbers", @SIG ") { out[i] = precise::tanpi(in[i]); }", [](int i) { return float(i - 4); }, 8,
              [](int) { return 0.0f; });
        check("fdim", @SIG ") { out[i] = fdim(in[i], in[i + 1]); }", edge, 8,
              [&](int i) { return std::max(edge(i) - edge(i + 1), 0.0f); });
        // #160: an atomic through a pointer that may be null must leave the buffer alone.
        check("atomic, selected null", @SIG ") {\n"
              "  device atomic_uint *p = in[i] > 0.0f ? (device atomic_uint *)(out + 1) : nullptr;\n"
              "  if (i == 0) atomic_store_explicit((device atomic_uint *)out, 0, memory_order_relaxed);\n"
              "  threadgroup_barrier(mem_flags::mem_device);\n"
              "  uint old = 0;\n  if (p) old = atomic_fetch_add_explicit(p, 1, memory_order_relaxed);\n"
              "  atomic_fetch_add_explicit((device atomic_uint *)out, old > 1000u ? 1 : 0, memory_order_relaxed); }",
              [](int i) { return i & 1 ? 1.0f : -1.0f; }, 1, [](int) { return 0.0f; });
        check("atomic, unguarded null", @SIG ") {\n"
              "  device atomic_uint *p = in[i] > 0.0f ? (device atomic_uint *)(out + 1) : nullptr;\n"
              "  atomic_fetch_add_explicit(p, 1, memory_order_relaxed);\n  if (i == 0) out[0] = 0; }",
              [](int) { return -1.0f; }, 2, [](int) { return 0.0f; });
    }
    printf(bad ? "%d failed\n" : "all passed\n", bad);
    return bad != 0;
}
