// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal counters.mm -o counters
// ./counters tests the sampling points the device reports (reference Mac: stage; X1E: dispatch and blit).
// ./counters strict adds the X1E driver's parameter checks and whole-pass samples.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <unistd.h>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLCounterSet> timestamps;
static id<MTLComputePipelineState> spin;
static bool stage, draw, dispatch, blit, strict;
static int failures, checks;
static constexpr unsigned N = 65536, smallLoops = 64, largeLoops = 16384;

static void report(const char *name, bool pass) {
    printf("%s %s\n", pass ? "PASS" : "FAIL", name);
    ++checks;
    failures += !pass;
}
static bool done(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    NSLog(@"Command buffer failed %@", cb.error);
    return false;
}
static bool valid(uint64_t t) { return t != 0 && t != MTLCounterErrorValue; }
static bool ordered(const std::vector<uint64_t> &t) {
    for (size_t i = 0; i < t.size(); i++)
        if (!valid(t[i]) || (i && t[i] < t[i - 1]))
            return false;
    return !t.empty();
}
static id<MTLCounterSampleBuffer> sampleBuffer(NSUInteger count, MTLStorageMode mode, NSError **error) {
    auto d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = timestamps;
    d.sampleCount = count;
    d.storageMode = mode;
    d.label = @"probe";
    return [dev newCounterSampleBufferWithDescriptor:d error:error];
}
static id<MTLCounterSampleBuffer> sampleBuffer(NSUInteger count) {
    NSError *error = nil;
    auto s = sampleBuffer(count, MTLStorageModeShared, &error);
    if (!s)
        NSLog(@"sample buffer %@", error);
    return s;
}
static std::vector<uint64_t> resolve(id<MTLCounterSampleBuffer> s, NSUInteger first, NSUInteger count) {
    NSData *data = [s resolveCounterRange:NSMakeRange(first, count)];
    std::vector<uint64_t> t(count);
    if (data.length != count * sizeof(MTLCounterResultTimestamp))
        return {};
    memcpy(t.data(), data.bytes, data.length);
    return t;
}
static uint32_t expected(uint32_t x, unsigned loops) {
    for (unsigned k = 0; k < loops; k++) {
        x = x * 1664525u + 1013904223u;
        x ^= x >> 13;
    }
    return x;
}
static void work(id<MTLComputeCommandEncoder> e, id<MTLBuffer> out, unsigned loops) {
    [e setComputePipelineState:spin];
    [e setBuffer:out offset:loops == largeLoops ? N * 4 : 0 atIndex:0];
    [e setBytes:&loops length:4 atIndex:1];
    [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}
// A short and a 256 times longer dispatch. Returns the number of samples taken from `base` on.
static unsigned encodeCompute(id<MTLCommandBuffer> cb, id<MTLBuffer> out, id<MTLCounterSampleBuffer> s,
                              unsigned base, bool perDispatch) {
    if (perDispatch) {
        auto e = [cb computeCommandEncoder];
        [e sampleCountersInBuffer:s atSampleIndex:base withBarrier:YES];
        work(e, out, smallLoops);
        [e sampleCountersInBuffer:s atSampleIndex:base + 1 withBarrier:YES];
        work(e, out, largeLoops);
        [e sampleCountersInBuffer:s atSampleIndex:base + 2 withBarrier:YES];
        [e endEncoding];
        return 3;
    }
    for (unsigned i = 0; i < 2; i++) {
        auto d = [MTLComputePassDescriptor computePassDescriptor];
        d.sampleBufferAttachments[0].sampleBuffer = s;
        d.sampleBufferAttachments[0].startOfEncoderSampleIndex = base + 2 * i;
        d.sampleBufferAttachments[0].endOfEncoderSampleIndex = base + 2 * i + 1;
        auto e = [cb computeCommandEncoderWithDescriptor:d];
        work(e, out, i ? largeLoops : smallLoops);
        [e endEncoding];
    }
    return 4;
}
static void compute(bool perDispatch) {
    const char *name = perDispatch ? "compute dispatch boundary" : "compute encoder boundary";
    auto s = sampleBuffer(8);
    auto out = [dev newBufferWithLength:N * 8 options:MTLResourceStorageModeShared];
    MTLTimestamp c0, g0, c1, g1;
    const uint64_t h0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
    unsigned n = 0;
    bool ok = s != nil;
    for (unsigned run = 0; run < 2 && ok; run++) {
        if (run)
            usleep(200000);
        auto cb = [queue commandBuffer];
        n = encodeCompute(cb, out, s, run * 4, perDispatch);
        ok = done(cb);
    }
    [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    const uint64_t h1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (!ok)
        return report(name, false);
    auto got = (const uint32_t *)out.contents;
    for (unsigned i = 0; i < N; i += 4099)
        ok &= got[i] == expected(i, smallLoops) && got[N + i] == expected(i, largeLoops);

    // GPU units per host nanosecond, so the checks hold for any timestamp period.
    const double rate = double(g1 - g0) / double(h1 - h0), slack = 1e6 * rate;
    auto a = resolve(s, 0, n), b = resolve(s, 4, n);
    if (!ordered(a) || !ordered(b))
        return report(name, false);
    for (auto &t : {a, b}) {
        const double small = double(t[1] - t[0]), large = double(t[n - 1] - t[n - 2]);
        printf("  short=%.1fus long=%.1fus\n", small / rate / 1e3, large / rate / 1e3);
        ok &= small > 0 && large > 4 * small;
    }
    const double gap = double(b[0]) - double(a[n - 1]);
    printf("  rate=%.4f idle gap=%.3fms head=%.3fms tail=%.3fms\n", rate, gap / rate / 1e6,
           (double(a[0]) - double(g0)) / rate / 1e6, (double(g1) - double(b[n - 1])) / rate / 1e6);
    // The samples lie between the two sampleTimestamps calls and see the whole 200 ms sleep.
    ok &= double(a[0]) >= double(g0) - slack && double(b[n - 1]) <= double(g1) + slack && gap >= 199e6 * rate;
    report(name, ok);
}
static void blits(bool perBlit) {
    const char *name = perBlit ? "blit boundary" : "blit encoder boundary";
    constexpr unsigned size = 32u << 20, fill = 65536;
    auto s = sampleBuffer(4);
    auto src = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
    auto dst = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
    auto in = (uint32_t *)src.contents;
    for (unsigned i = 0; i < size / 4; i++)
        in[i] = i * 2654435761u;
    MTLTimestamp c0, g0, c1, g1;
    const uint64_t h0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
    auto cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> e = nil;
    for (unsigned i = 0; i < 2; i++) {
        if (!perBlit) {
            auto d = [MTLBlitPassDescriptor blitPassDescriptor];
            d.sampleBufferAttachments[0].sampleBuffer = s;
            d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * i;
            d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * i + 1;
            e = [cb blitCommandEncoderWithDescriptor:d];
        } else if (!i) {
            e = [cb blitCommandEncoder];
            [e sampleCountersInBuffer:s atSampleIndex:0 withBarrier:YES];
        }
        if (!i)
            [e copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:size];
        else
            [e fillBuffer:dst range:NSMakeRange(0, fill) value:0x5a];
        if (perBlit)
            [e sampleCountersInBuffer:s atSampleIndex:i + 1 withBarrier:YES];
        if (!perBlit || i)
            [e endEncoding];
    }
    bool ok = s && done(cb);
    [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    const double rate = double(g1 - g0) / double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - h0);
    ok &= memcmp((char *)dst.contents + fill, (char *)src.contents + fill, size - fill) == 0;
    for (unsigned i = 0; i < fill; i++)
        ok &= ((uint8_t *)dst.contents)[i] == 0x5a;
    auto t = resolve(s, 0, perBlit ? 3 : 4);
    if (!ok || !ordered(t))
        return report(name, false);
    const double us = double(t[1] - t[0]) / rate / 1e3;
    printf("  32 MiB copy=%.1fus (%.1f GB/s)\n", us, size / us / 1e3);
    report(name, us > 20); // faster than 1.6 TB/s would not be a measurement of the copy
}
static void gpuResolve() {
    auto s = sampleBuffer(4);
    auto out = [dev newBufferWithLength:N * 8 options:MTLResourceStorageModePrivate];
    auto mid = [dev newBufferWithLength:1024 options:MTLResourceStorageModePrivate];
    auto end = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    auto cb = [queue commandBuffer];
    encodeCompute(cb, out, s, 0, dispatch);
    auto e = [cb blitCommandEncoder];
    [e fillBuffer:mid range:NSMakeRange(0, 1024) value:0xab];
    [e resolveCounters:s inRange:NSMakeRange(1, 2) destinationBuffer:mid destinationOffset:256];
    [e copyFromBuffer:mid sourceOffset:0 toBuffer:end destinationOffset:0 size:1024];
    [e endEncoding];
    bool ok = s && done(cb);
    auto cpu = resolve(s, 1, 2);
    auto bytes = (const uint8_t *)end.contents;
    ok &= ordered(cpu) && !memcmp(bytes + 256, cpu.data(), 16);
    for (unsigned i = 0; i < 1024; i++)
        if (i < 256 || i >= 272)
            ok &= bytes[i] == 0xab;
    report("resolveCounters", ok);
}
static void render(const char *name, bool perDraw) {
    NSError *error = nil;
    auto lib =
        [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
                                   "vertex float4 vs(uint i [[vertex_id]]){return float4(i==1?3:-1,i==2?3:-1,0,1);}"
                                   "fragment float4 fs(float4 p [[position]]){uint x=uint(p.x)+uint(p.y)*256;"
                                   "for(uint k=0;k<256;k++){x=x*1664525u+1013904223u;x^=x>>13;}"
                                   "return float4(float(x&255u)/255.0f,0,0,1);}"
                          options:nil
                            error:&error];
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vs"];
    d.fragmentFunction = [lib newFunctionWithName:@"fs"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto pipe = lib ? [dev newRenderPipelineStateWithDescriptor:d error:&error] : nil;
    if (!pipe) {
        NSLog(@"render %@", error);
        return report(name, false);
    }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:256
                                                                height:256
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto texture = [dev newTextureWithDescriptor:td];
    auto s = sampleBuffer(5);
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (!perDraw) {
        auto a = pass.sampleBufferAttachments[0];
        a.sampleBuffer = s;
        a.startOfVertexSampleIndex = 0;
        a.endOfVertexSampleIndex = 1;
        a.startOfFragmentSampleIndex = 2;
        a.endOfFragmentSampleIndex = 3;
    }
    const bool wholePass = !perDraw && !stage;
    auto cb = [queue commandBuffer];
    if (wholePass) { // an unsupported draw sample must not leave this older value behind
        auto b = [cb blitCommandEncoder];
        [b sampleCountersInBuffer:s atSampleIndex:4 withBarrier:YES];
        [b endEncoding];
    }
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipe];
    if (perDraw)
        [e sampleCountersInBuffer:s atSampleIndex:0 withBarrier:YES];
    if (wholePass)
        [e sampleCountersInBuffer:s atSampleIndex:4 withBarrier:YES];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (perDraw)
        [e sampleCountersInBuffer:s atSampleIndex:3 withBarrier:YES];
    [e endEncoding];
    bool ok = s && done(cb);
    static uint8_t px[256][256][4];
    [texture getBytes:px bytesPerRow:1024 fromRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0];
    for (unsigned y = 0; y < 256; y += 17)
        for (unsigned x = 0; x < 256; x += 13)
            ok &= px[y][x][0] == (expected(x + y * 256, 256) & 255);
    auto t = resolve(s, 0, 5);
    if (!ok || t.empty() || !ordered({t[0], t[3]}))
        return report(name, false);
    printf("  pass=%llu units\n", (unsigned long long)(t[3] - t[0]));
    ok &= t[3] > t[0];
    if (wholePass)
        ok &= t[1] == MTLCounterErrorValue && t[2] == MTLCounterErrorValue && t[4] == MTLCounterErrorValue;
    else if (!perDraw)
        ok &= ordered({t[0], t[1]}) && ordered({t[2], t[3]});
    report(name, ok);
}
static void edges() {
    NSError *error = nil;
    bool ok = sampleBuffer(0, MTLStorageModeShared, &error) == nil &&
              [error.domain isEqual:MTLCounterErrorDomain] && error.code == MTLCounterSampleBufferErrorInvalid;
    ok &= sampleBuffer(NSUIntegerMax / 4, MTLStorageModeShared, nullptr) == nil;
    auto hidden = sampleBuffer(2, MTLStorageModePrivate, &error);
    ok &= hidden && [hidden resolveCounterRange:NSMakeRange(0, 2)] == nil;
    auto s = sampleBuffer(3);
    ok &= s.sampleCount == 3 && s.device == dev && [s.label isEqual:@"probe"];
    ok &= [s resolveCounterRange:NSMakeRange(2, 2)] == nil;
    ok &= [s resolveCounterRange:NSMakeRange(1, NSUIntegerMax)] == nil;
    ok &= resolve(s, 0, 3) == std::vector<uint64_t>(3, MTLCounterErrorValue);
    auto cb = [queue commandBuffer];
    auto e = [cb blitCommandEncoder];
    [e sampleCountersInBuffer:s atSampleIndex:3 withBarrier:NO];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    ok &= cb.status == MTLCommandBufferStatusCompleted; // the sample is left out
    report("parameter checks", ok);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        strict = argc == 2 && !strcmp(argv[1], "strict");
        if (argc > 1 && !strict) {
            fprintf(stderr, "usage: counters [strict]\n");
            return 2;
        }
        dev = MTLCreateSystemDefaultDevice();
        if (!dev)
            return 2;
        queue = [dev newCommandQueue];
        stage = [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
        draw = [dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary];
        dispatch = [dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
        blit = [dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary];
        printf("GPU %s stage=%d draw=%d dispatch=%d tile=%d blit=%d\n", dev.name.UTF8String, stage, draw, dispatch,
               [dev supportsCounterSampling:MTLCounterSamplingPointAtTileDispatchBoundary], blit);
        for (id<MTLCounterSet> set in dev.counterSets) {
            printf("counter set %s (%lu)\n", set.name.UTF8String, (unsigned long)set.counters.count);
            if ([set.name isEqual:MTLCommonCounterSetTimestamp])
                timestamps = set;
        }
        report("timestamp set",
               timestamps && [timestamps.counters.firstObject.name isEqual:MTLCommonCounterTimestamp]);
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:
                            @"#include <metal_stdlib>\nusing namespace metal;\n"
                             "kernel void spin(device uint *out [[buffer(0)]],constant uint &loops [[buffer(1)]],"
                             "uint i [[thread_position_in_grid]]){uint x=i;for(uint k=0;k<loops;k++){"
                             "x=x*1664525u+1013904223u;x^=x>>13;}out[i]=x;}"
                                     options:nil
                                       error:&error];
        auto fn = [lib newFunctionWithName:@"spin"];
        spin = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!timestamps || !spin) {
            NSLog(@"setup %@", error);
            return 1;
        }
        // Strict also runs the encoder samples that the X1E driver honours without reporting AtStageBoundary.
        if (dispatch)
            compute(true);
        if (stage || strict)
            compute(false);
        if (blit)
            blits(true);
        if (stage || strict)
            blits(false);
        if (dispatch || stage)
            gpuResolve();
        if (draw)
            render("render draw boundary", true);
        if (stage)
            render("render stage boundary", false);
        else if (strict)
            render("render whole pass", false);
        else if (!draw)
            puts("SKIP render: no reported sampling point");
        if (strict)
            edges();
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
