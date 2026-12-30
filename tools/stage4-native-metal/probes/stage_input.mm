// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation stage_input.mm -o stage_input
// ./stage_input
// Analytic offscreen checks. Run the same binary on Apple Silicon and Adreno.
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static unsigned passed, failed;
static void result(bool ok, const char *test, unsigned variant) {
    if (ok)
        ++passed;
    else {
        ++failed;
        printf("FAIL %s %u\n", test, variant);
    }
}
static id<MTLLibrary> compile(NSString *code) {
    NSError *error = nil;
    auto lib = [gpu newLibraryWithSource:code options:nil error:&error];
    if (!lib)
        NSLog(@"MSL %@", error);
    return lib;
}
static id<MTLComputePipelineState> pipeline(id<MTLFunction> fn, MTLStageInputOutputDescriptor *desc) {
    if (!fn)
        return nil;
    auto d = [MTLComputePipelineDescriptor new];
    d.computeFunction = fn;
    d.stageInputDescriptor = desc;
    NSError *error = nil;
    auto p = [gpu newComputePipelineStateWithDescriptor:d
                                                options:MTLPipelineOptionNone
                                             reflection:nil
                                                  error:&error];
    if (!p)
        NSLog(@"pipeline %@", error);
    return p;
}
static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    NSLog(@"dispatch %@", cb.error);
    return false;
}
static id<MTLBuffer> buffer(size_t n) {
    auto b = [gpu newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b)
        abort();
    memset(b.contents, 0xa6, n);
    return b;
}

// Produce both kinds of indirect arguments on the GPU. An offset of 4
// exercises the Metal contract without relying on a 16-byte aligned region.
static bool regions(id<MTLFunction> fn, id<MTLComputePipelineState> writer, MTLStepFunction step, unsigned rate,
                    unsigned indexWidth, unsigned bias) {
    auto d = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
    d.attributes[5].bufferIndex = 4;
    d.attributes[5].format = MTLAttributeFormatUChar;
    d.layouts[4].stride = 3;
    d.layouts[4].stepFunction = step;
    d.layouts[4].stepRate = rate;
    if (indexWidth) {
        d.indexType = indexWidth == 2 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
        d.indexBufferIndex = 7;
    }
    auto p = pipeline(fn, d);
    if (!writer || !p)
        return false;
    auto input = buffer(512), indices = buffer(256), output = buffer(4 * 1024);
    auto data = (uint8_t *)input.contents;
    for (unsigned i = 0; i < 512; ++i)
        data[i] = uint8_t(i * 61 + 11);
    for (unsigned i = 0; i < 16; ++i) {
        unsigned ix = 45 - i * 2;
        if (indexWidth == 2)
            ((uint16_t *)indices.contents)[i] = ix;
        else
            ((uint32_t *)indices.contents)[i] = ix;
    }
    auto args = [gpu newBufferWithLength:128 options:MTLResourceStorageModePrivate];
    auto cb = [queue commandBuffer];
    auto producer = [cb computeCommandEncoder];
    [producer setComputePipelineState:writer];
    [producer setBuffer:args offset:0 atIndex:0];
    [producer dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [producer endEncoding];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:input offset:bias atIndex:4];
    if (indexWidth)
        [e setBuffer:indices offset:0 atIndex:7];
    const MTLRegion r[] = {MTLRegionMake3D(0, 0, 0, 0, 0, 0), MTLRegionMake3D(3, 5, 0, 2, 3, 1),
                           MTLRegionMake3D(9, 6, 2, 5, 2, 4), MTLRegionMake3D(1, 4, 1, 9, 5, 2)};
    for (unsigned k = 0; k < 4; k++) {
        [e setBuffer:output offset:k * 1024 atIndex:0];
        if (k == 2) {
            [e setStageInRegionWithIndirectBuffer:args indirectBufferOffset:4];
            [e dispatchThreadgroupsWithIndirectBuffer:args
                                 indirectBufferOffset:32
                                threadsPerThreadgroup:MTLSizeMake(4, 2, 1)];
        } else {
            if (k)
                [e setStageInRegion:r[k]];
            [e dispatchThreadgroups:MTLSizeMake(2, 2, 1) threadsPerThreadgroup:MTLSizeMake(4, 2, 1)];
        }
    }
    [e endEncoding];
    if (!finish(cb))
        return false;
    bool y = step == MTLStepFunctionThreadPositionInGridY || step == MTLStepFunctionThreadPositionInGridYIndexed;
    for (unsigned k = 0; k < 4; k++) {
        auto o = r[k].origin;
        auto s = r[k].size;
        auto words = (const uint32_t *)output.contents + 256 * k;
        for (unsigned i = 0; i < 32; i++) {
            unsigned pos = rate ? (y ? i / 8 : i % 8) / rate : 0;
            unsigned size = y ? s.height : s.width;
            if (size)
                pos = std::min(pos, size - 1);
            if (indexWidth)
                pos = 45 - 2 * pos;
            if (rate)
                pos += y ? o.y : o.x;
            uint32_t expected[] = {data[bias + 3 * pos], i, uint32_t(o.x + 16 * o.y + 256 * o.z),
                                   uint32_t(s.width + 16 * s.height + 256 * s.depth)};
            for (unsigned j = 0; j < 4; j++)
                if (words[4 * i + j] != expected[j]) {
                    printf(
                        "step=%lu rate=%u index=%u bias=%u region=%u position=%u lane=%u expected=%u actual=%u\n",
                        (unsigned long)step, rate, indexWidth, bias, k, i, j, expected[j], words[4 * i + j]);
                    return false;
                }
        }
        for (unsigned i = 128; i < 256; i++)
            if (words[i] != 0xa6a6a6a6)
                return false;
    }
    return true;
}
static void grids() {
    auto lib = compile(@"#include <metal_stdlib>\nusing namespace metal;\n"
                        "kernel void setup(device uint *a "
                        "[[buffer(0)]]){a[1]=9;a[2]=6;a[3]=2;a[4]=5;a[5]=2;a[6]=4;a[8]=2;a[9]=2;a[10]=1;}"
                        "struct A { uint v [[attribute(5)]]; };"
                        "kernel void collect(A a [[stage_in]], device uint4 *out [[buffer(0)]], uint2 p "
                        "[[thread_position_in_grid]],"
                        "uint3 o [[grid_origin]],uint3 s [[grid_size]]) {uint i=p.x+8*p.y;"
                        "out[i]=uint4(a.v,i,o.x+16*o.y+256*o.z,s.x+16*s.y+256*s.z); }");
    auto fn = [lib newFunctionWithName:@"collect"];
    auto writer = pipeline([lib newFunctionWithName:@"setup"], nil);
    unsigned n = 0;
    for (unsigned step : {0, 5, 6, 7, 8})
        for (unsigned rate : {1, 2, 3})
            for (unsigned width : {0, 2, 4})
                for (unsigned bias : {0, 1}) {
                    if ((step >= 7) != (width > 0) || (!step && rate != 1))
                        continue;
                    @autoreleasepool {
                        result(regions(fn, writer, (MTLStepFunction)step, step ? rate : 0, width, bias), "region",
                               n++);
                    }
                }
    printf("Grid: %u variants, 4 dispatches each\n", n);
}
// A single layout per format with independently decoded CPU reference values.
// Integral storage is converted to floats only after the shader's typed load.
struct Format {
    unsigned bits, lanes;
    const char *type;
    bool normalized;
};
static Format formatInfo(unsigned f) {
    if (f <= 24 || (f >= 45 && f <= 52)) {
        unsigned group = f <= 24 ? (f - 1) / 3 : f - 45;
        return {group >= 4 ? 16u : 8u, f <= 24 ? 2 + (f - 1) % 3 : 1u,
                group & 2   ? "float"
                : group & 1 ? "int"
                            : "uint",
                (group & 2) != 0};
    }
    if (f <= 27 || f == 53)
        return {16, f == 53 ? 1u : f - 23, "float", false};
    if (f <= 39)
        return {32, 1 + (f - 28) % 4, f < 32 ? "float" : f < 36 ? "int" : "uint", false};
    return {32, f >= 54 ? 3u : 4u, "float", true};
}
static float decode(unsigned f, Format fmt, uint32_t *words, unsigned lane) {
    unsigned v = words[0];
    if (f == 54) {
        unsigned width = lane == 2 ? 5 : 6;
        unsigned u = (v >> (lane * 11)) & ((1u << (width + 5)) - 1);
        unsigned exp = u >> width;
        unsigned mant = u & ((1u << width) - 1);
        if (exp == 31)
            return mant ? NAN : INFINITY;
        return ldexpf(float(mant + (exp ? 1u << width : 0u)), int(exp ? exp : 1) - 15 - int(width));
    }
    if (f == 55)
        return ldexpf(float((v >> (lane * 9)) & 511), int(v >> 27) - 24);
    if (f == 42) {
        const unsigned bgra[] = {2, 1, 0, 3};
        return float((v >> (bgra[lane] * 8)) & 255) / 255;
    }
    if (f == 53 || (f >= 25 && f <= 27)) {
        __fp16 h;
        memcpy(&h, (const char *)words + 2 * lane, 2);
        return h;
    }
    if (f >= 28 && f <= 31) {
        float x;
        memcpy(&x, &words[lane], 4);
        return x;
    }
    bool sign =
        f == 40 || (f <= 24 && ((f - 1) / 3 & 1)) || (f >= 45 && f <= 52 && !(f & 1)) || (f >= 32 && f <= 35);
    unsigned w = fmt.bits;
    if (f == 40 || f == 41) {
        w = lane == 3 ? 2 : 10;
        v = (v >> (lane * 10)) & ((1u << w) - 1);
    } else {
        v = 0;
        memcpy(&v, (const char *)words + lane * w / 8, w / 8);
    }
    float z = sign ? float(int32_t(v << (32 - w)) >> (32 - w)) : float(v);
    if (fmt.normalized)
        z = std::max(-1.0f, z / float((1u << (w - sign)) - 1));
    return z;
}
static bool oneFormat(unsigned format, unsigned width) {
    auto info = formatInfo(format);
    constexpr const char *suffix[] = {"", "", "2", "3", "4"};
    constexpr const char *fill[] = {"", ",0,0,1", ",0,1", ",1", ""};
    auto code = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n"
                                            "struct A { %s%s v [[attribute(1)]]; };"
                                            "kernel void decode(A a [[stage_in]], device float4 *out "
                                            "[[buffer(0)]],uint id [[thread_position_in_grid]])"
                                            "{out[id]=float4(float%s(a.v)%s);}",
                                           info.type, suffix[width], suffix[width], fill[width]];
    auto desc = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
    desc.attributes[1].format = (MTLAttributeFormat)format;
    desc.attributes[1].bufferIndex = 30;
    desc.layouts[30].stride = 16;
    desc.layouts[30].stepRate = 1;
    desc.layouts[30].stepFunction = MTLStepFunctionThreadPositionInGridX;
    auto pipe = pipeline([compile(code) newFunctionWithName:@"decode"], desc);
    if (!pipe)
        return false;
    uint32_t words[][4] = {{0x40813f01, 0x3f00ba00, 0x3ff00b79, 0xbba01010},
                           {0x80808080, 0x81ff7b00, 0x42f0ffff, 0xc77ff020},
                           {0xc18300fe, 0x34003800, 0xc1234567, 0x40b27e7e},
                           {0x3d3f0011, 0x30f00800, 0x3f000080, 0x3ef70011}};
    auto src = [gpu newBufferWithBytes:words length:sizeof(words) options:MTLResourceStorageModeShared];
    auto dst = buffer(128);
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setBuffer:src offset:0 atIndex:30];
    [e setBuffer:dst offset:0 atIndex:0];
    [e setStageInRegion:MTLRegionMake1D(0, 4)];
    [e dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    [e endEncoding];
    if (!finish(cb))
        return false;
    auto res = (float *)dst.contents;
    for (unsigned i = 0; i < 4; i++)
        for (unsigned j = 0; j < 4; j++) {
            float expected =
                j >= std::min(info.lanes, width) ? (j == 3 ? 1.f : 0.f) : decode(format, info, words[i], j);
            float actual = res[4 * i + j];
            if (expected == actual || (std::isnan(expected) && std::isnan(actual)))
                continue;
            if (!std::isfinite(expected) || !std::isfinite(actual) ||
                !(std::abs(expected - actual) <= std::abs(expected) * 1.e-6f + 1.e-7f)) {
                printf("format %u width %u [%u,%u] expected %g got %g\n", format, width, i, j, expected, actual);
                return false;
            }
        }
    return true;
}
static void formats() {
    unsigned count = 0;
    for (unsigned f = 1; f <= 55; f++)
        if (f != 43 && f != 44) {
            unsigned lanes = formatInfo(f).lanes;
            for (unsigned width : {lanes, lanes < 4 ? 4u : 1u}) {
                @autoreleasepool {
                    result(oneFormat(f, width), "format", f);
                    count++;
                }
            }
        }
    printf("Format and width combinations: %u\n", count);
}
// Alternate even and odd base addresses without changing the pipeline or
// replacing the buffers. Verify the inactive bytes as well as shader results.
static bool bytes() {
    auto lib =
        compile(@"#include <metal_stdlib>\nusing namespace metal;\n"
                 "kernel void copyBytes(device const uchar *src [[buffer(2)]], device uchar *dst [[buffer(3)]],"
                 "uint i [[thread_position_in_grid]]) {dst[i]=src[i]^uchar(0x5a);}");
    auto pipe = pipeline([lib newFunctionWithName:@"copyBytes"], nil);
    if (!pipe)
        return false;
    uint8_t expected[1024];
    memset(expected, 0xa6, sizeof(expected));
    auto src = buffer(256), dst = buffer(sizeof(expected));
    auto data = (uint8_t *)src.contents;
    for (unsigned i = 0; i < 256; ++i)
        data[i] = uint8_t(173 * i + 23);
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setBuffer:src offset:0 atIndex:2];
    [e setBuffer:dst offset:0 atIndex:3];
    constexpr uint32_t offsets[] = {0, 1, 2, 93, 37, 12, 13, 0};
    for (unsigned i = 0; i < 8; i++) {
        unsigned off = 128 * i + ((i >> 1) & 1);
        [e setBufferOffset:offsets[i] atIndex:2];
        [e setBufferOffset:off atIndex:3];
        [e dispatchThreads:MTLSizeMake(63, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        for (unsigned j = 0; j < 63; j++)
            expected[off + j] = data[offsets[i] + j] ^ 0x5a;
    }
    [e endEncoding];
    if (!finish(cb))
        return false;
    for (unsigned i = 0; i < sizeof(expected); i++)
        if (((uint8_t *)dst.contents)[i] != expected[i]) {
            printf("byte %u expected %u actual %u\n", i, expected[i], ((uint8_t *)dst.contents)[i]);
            return false;
        }
    return true;
}
int main() {
    @autoreleasepool {
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu)
            return 2;
        queue = [gpu newCommandQueue];
        printf("GPU %s\n", gpu.name.UTF8String);
        result(bytes(), "read/write", 0);
        grids();
        formats();
        printf("Passed %u failed %u\n", passed, failed);
        return failed ? 1 : 0;
    }
}
