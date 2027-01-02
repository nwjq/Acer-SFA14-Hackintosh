// SPDX-License-Identifier: MIT
// Mixed Tier 1 argument buffers, via both reflection and explicit descriptors.
// clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation argument_buffers.mm -o argument_buffers
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <unordered_set>
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLFunction> fn;
static id<MTLComputePipelineState> pso;
static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
struct Args {
    array<texture2d<float>,2> images [[id(1)]];
    array<sampler,2> filters [[id(4)]];
    array<device const uint*,2> data [[id(8)]];
    uint4 constants [[id(12)]];
};
kernel void gather(constant Args &a [[buffer(2)]], device uint4 *out [[buffer(0)]],uint i [[thread_position_in_grid]]){
    uint t=i & 1, s=(i>>1)&1, b=(i>>2)&1;
    float f=a.images[t].sample(a.filters[s],float2(.375f,.5f),level(0)).r;
    out[i]=uint4(round(f*255.f),a.data[b][i],a.constants[i&3],a.images[t].get_width());
}
)";
static MTLArgumentDescriptor *binding(MTLDataType type, unsigned idn, unsigned len) {
    auto d = [MTLArgumentDescriptor argumentDescriptor];
    d.dataType = type;
    d.index = idn;
    d.arrayLength = len;
    if (type == MTLDataTypeTexture)
        d.textureType = MTLTextureType2D;
    return d;
}
static bool test(bool manual, bool bulk, bool flip, bool offset) {
    auto ae = manual ? [dev newArgumentEncoderWithArguments:@[
        binding(MTLDataTypeTexture, 1, 2), binding(MTLDataTypeSampler, 4, 2), binding(MTLDataTypePointer, 8, 2),
        binding(MTLDataTypeUInt4, 12, 0)
    ]]
                     : [fn newArgumentEncoderWithBufferIndex:2];
    if (!ae || !ae.encodedLength || !ae.alignment) {
        fprintf(stderr, "no encoder manual=%d\n", manual);
        return false;
    }
    NSUInteger base = offset ? 256 : 0, element = offset ? 1 : 0, at = base + element * ae.encodedLength;
    auto args = [dev newBufferWithLength:at + ae.encodedLength + 256 options:MTLResourceStorageModeShared];
    if (!args)
        return false;
    memset(args.contents, 0xA5, args.length);
    if (offset)
        [ae setArgumentBuffer:args startOffset:base arrayElement:element];
    else
        [ae setArgumentBuffer:args offset:0];
    uint32_t c[4] = {91u, 92u, 93u, 94u};
    auto ptr = [ae constantDataAtIndex:12];
    if (!ptr) {
        printf("no constant manual=%d\n", manual);
        return false;
    }
    memcpy(ptr, c, sizeof c);
    id<MTLTexture> ts[2];
    id<MTLSamplerState> ss[2];
    id<MTLBuffer> bs[2];
    NSUInteger offsets[] = {256, 512};
    for (unsigned j = 0; j < 2; j++) {
        unsigned k = j ^ flip;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:2
                                                                    height:1
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead;
        ts[j] = [dev newTextureWithDescriptor:td];
        uint8_t values[8] = {(uint8_t)(32 + 32 * k), 0, 0, 255, (uint8_t)(160 + 32 * k), 0, 0, 255};
        [ts[j] replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:values bytesPerRow:8];
        auto sd = [MTLSamplerDescriptor new];
        sd.supportArgumentBuffers = YES;
        sd.minFilter = sd.magFilter = k ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        ss[j] = [dev newSamplerStateWithDescriptor:sd];
        bs[j] = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        uint32_t *v = (uint32_t *)bs[j].contents;
        if (!v || !ss[j] || !ts[j])
            return false;
        for (unsigned i = 0; i < 64; i++)
            v[offsets[j] / 4 + i] = 200 * k + 10 + i;
        if (!bulk) {
            [ae setBuffer:bs[j] offset:offsets[j] atIndex:8 + j];
            [ae setTexture:ts[j] atIndex:1 + j];
            [ae setSamplerState:ss[j] atIndex:4 + j];
        }
    }
    if (bulk) {
        [ae setBuffers:bs offsets:offsets withRange:NSMakeRange(8, 2)];
        [ae setTextures:ts withRange:NSMakeRange(1, 2)];
        [ae setSamplerStates:ss withRange:NSMakeRange(4, 2)];
    }
    for (unsigned i = 0; i < args.length; i++)
        if ((i < at || i >= at + ae.encodedLength) && ((uint8_t *)args.contents)[i] != 0xA5)
            return false;
    auto out = [dev newBufferWithLength:64 * 16 options:MTLResourceStorageModeShared];
    if (!out)
        return false;
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:args offset:at atIndex:2];
    [e setBuffer:out offset:0 atIndex:0];
    for (unsigned j = 0; j < 2; j++) {
        [e useResource:ts[j] usage:MTLResourceUsageRead];
        [e useResource:bs[j] usage:MTLResourceUsageRead];
    }
    [e dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"cb %@", cb.error);
        return false;
    }
    auto r = (uint32_t *)out.contents;
    unsigned errors[4] = {};
    for (unsigned i = 0; i < 64; i++) {
        unsigned expected[] = {32 + 32 * ((i & 1) ^ flip) + 32 * (((i >> 1) & 1) ^ flip),
                               200 * (((i >> 2) & 1) ^ flip) + 10 + i, c[i % 4], 2};
        for (unsigned j = 0; j < 4; j++)
            errors[j] += r[4 * i + j] != expected[j];
    }
    if (errors[0] + errors[1] + errors[2] + errors[3]) {
        printf("FAIL manual=%d bulk=%d flip=%d offset=%d len=%lu align=%lu wrong=%u,%u,%u,%u first=%u,%u,%u,%u "
               "samples=%u,%u,%u\n",
               manual, bulk, flip, offset, (unsigned long)ae.encodedLength, (unsigned long)ae.alignment, errors[0],
               errors[1], errors[2], errors[3], r[0], r[1], r[2], r[3], r[4], r[8], r[12]);
        return false;
    }
    return true;
}
// This check covers the X1E descriptor pool itself, not portable Metal handle identity.
static bool samplerPool() {
    NSUInteger n = dev.maxArgumentBufferSamplerCount;
    if (n != 4095)
        return false;
    auto held = [NSMutableArray<id<MTLSamplerState>> arrayWithCapacity:n];
    auto makeSampler = [](unsigned i) {
        auto d = [MTLSamplerDescriptor new];
        d.supportArgumentBuffers = YES;
        d.minFilter = (i & 1) ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.magFilter = (i & 2) ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.mipFilter = (i & 4) ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
        d.sAddressMode = (i & 8) ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        d.tAddressMode = (i & 16) ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        d.lodMaxClamp = 1.f + (i >> 5) / 16.f;
        return [dev newSamplerStateWithDescriptor:d];
    };
    std::unordered_set<uint64_t> handles;
    for (unsigned i = 0; i < n; ++i)
        @autoreleasepool {
            auto s = makeSampler(i);
            auto idn = s.gpuResourceID._impl;
            if (!s || !idn || !handles.insert(idn).second) {
                printf("FAIL pool %u id=%llu\n", i, (unsigned long long)idn);
                return false;
            }
            [held addObject:s];
        }
    auto shared = makeSampler(1);
    if (!shared || shared.gpuResourceID._impl != held[1].gpuResourceID._impl)
        return false;
    [held removeObjectAtIndex:1];
    if (shared.gpuResourceID._impl != makeSampler(1).gpuResourceID._impl)
        return false;
    auto freeID = held.lastObject.gpuResourceID._impl;
    [held removeLastObject];
    auto replacement = makeSampler((unsigned)n);
    return replacement && replacement.gpuResourceID._impl == freeID;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:shader options:nil error:&err];
        if (!lib) {
            NSLog(@"shader %@", err);
            return 2;
        }
        fn = [lib newFunctionWithName:@"gather"];
        pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            NSLog(@"pso %@", err);
            return 2;
        }
        printf("tier=%lu maxSamplers=%lu\n", (unsigned long)dev.argumentBuffersSupport + 1,
               (unsigned long)dev.maxArgumentBufferSamplerCount);
        unsigned n = 0, fails = 0;
        for (bool manual : {false, true})
            for (bool bulk : {false, true})
                for (bool flip : {false, true})
                    for (bool offset : {false, true})
                        @autoreleasepool {
                            fails += !test(manual, bulk, flip, offset);
                            n++;
                        }
        if ([dev.name containsString:@"Snapdragon"])
            @autoreleasepool {
                if (!samplerPool()) {
                    printf("FAIL sampler pool\n");
                    fails++;
                }
                n++;
            }
        printf("%u cases %u failed\n", n, fails);
        return fails ? 1 : 0;
    }
}
