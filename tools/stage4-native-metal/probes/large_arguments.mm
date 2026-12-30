// SPDX-License-Identifier: MIT
// Probe both ends of a million-entry table with four live textures and
// null entries, using either an argument encoder or raw resource IDs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <array>
#include <cstring>
static NSString *const src = @R"(
#include <metal_stdlib>
using namespace metal;
struct Wide {
    array<texture2d<uint,access::read>,1000000> tex [[id(0)]];
};
kernel void gather(device const Wide &table [[buffer(0)]],device const uint *ids [[buffer(1)]],
        device uint4 *out [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    auto t=table.tex[ids[i]];
    if(is_null_texture(t)) {out[i]=uint4(73,81,43,19);return;}
    out[i]=uint4(t.read(uint2(i,0)).r,t.get_width(),t.get_height(),t.get_num_mip_levels());
}
)";
using U = uint32_t;
using V = std::array<U, 4>;
constexpr U N = 64;
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLFunction> fn;
static id<MTLComputePipelineState> state;
static id<MTLBuffer> make(NSUInteger n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; }
static bool test(U f) {
    const bool enc = f & 1, offset = f & 2, holes = f & 4;
    U off = offset ? 256 : 0;
    constexpr U count = 1000000;
    auto buf = make(count * 8 + off), idx = make(N * 4), out = make(N * 16);
    if (!buf || !idx || !out)
        return false;
    auto ae = enc ? [fn newArgumentEncoderWithBufferIndex:0] : nil;
    if (enc && ae.encodedLength != count * 8) {
        fprintf(stderr, "table length %lu\n", ae.encodedLength);
        return false;
    }
    if (enc)
        [ae setArgumentBuffer:buf offset:off];
    id<MTLTexture> tex[4];
    U vals[N];
    for (U i = 0; i < 4; i++) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                    width:N + i
                                                                   height:1
                                                                mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModeShared;
        tex[i] = [dev newTextureWithDescriptor:d];
        if (!tex[i])
            return false;
        for (U j = 0; j < N; j++)
            vals[j] = 17 + 128 * i + j;
        [tex[i] replaceRegion:MTLRegionMake2D(0, 0, N, 1) mipmapLevel:0 withBytes:vals bytesPerRow:4 * N];
    }
    constexpr U pos[] = {0, 31, 255, 8191, 8192, 65535, 65536, 999999};
    for (U i = 0; i < N; i++) {
        U j = pos[i & 7];
        ((U *)idx.contents)[i] = j;
        id<MTLTexture> t = holes && (i & 2) ? nil : tex[i & 3];
        if (enc)
            [ae setTexture:t atIndex:j];
        else
            ((MTLResourceID *)((char *)buf.contents + off))[j] = t ? t.gpuResourceID : MTLResourceID{};
    }
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:state];
    [e setBuffer:buf offset:off atIndex:0];
    [e setBuffer:idx offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    for (auto t : tex)
        [e useResource:t usage:MTLResourceUsageRead];
    [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"cb %@", cb.error);
        return false;
    }
    for (U i = 0; i < N; i++) {
        auto got = ((V *)out.contents)[i];
        U k = i & 3;
        if (got != (holes && (i & 2) ? V{73, 81, 43, 19} : V{17 + 128 * k + i, N + k, 1, 1})) {
            fprintf(stderr, "f=%u i=%u got=%u %u %u %u\n", f, i, got[0], got[1], got[2], got[3]);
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
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            NSLog(@"lib %@", err);
            return 2;
        }
        fn = [lib newFunctionWithName:@"gather"];
        state = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!state) {
            NSLog(@"state %@", err);
            return 2;
        }
        U errors = 0;
        for (U i = 0; i < 8; ++i)
            @autoreleasepool {
                if (!test(i))
                    errors++;
            }
        printf("Passed %u failed %u\n", 8 - errors, errors);
        return !!errors;
    }
}
