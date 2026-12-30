// SPDX-License-Identifier: MIT
// Check the original samples and resolved color of every slice independently.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <array>
#include <cstring>
@interface NSObject (MSArrayQuery)
- (BOOL)supportsTexture2DMultisampleArray;
@end
static NSString *const src = @R"(
#include <metal_stdlib>
using namespace metal;
struct Out {float4 pos [[position]]; uint layer [[render_target_array_index]];};
vertex Out vs(uint v [[vertex_id]], uint i [[instance_id]]) {
    return Out{float4(v%3==1 ? 3 : -1,v%3==2 ? 3 : -1,.5,1),i};
}
fragment float4 fs(Out in [[stage_in]],uint s [[sample_id]]) {
  return float4(16+s*24,48+in.layer*24,8+uint(in.pos.x),255)/255.f;
}
kernel void getms(texture2d_ms_array<float,access::read> t [[texture(0)]], device uint *out [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
   for(uint i=0;i<t.get_num_samples();i++)out[((p.z*t.get_height()+p.y)*t.get_width()+p.x)*4+i]=pack_float_to_unorm4x8(t.read(p.xy,p.z,i));
}
kernel void getone(texture2d_array<float,access::read> t [[texture(0)]], device uint *out [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
   out[(p.z*t.get_height()+p.y)*t.get_width()+p.x]=pack_float_to_unorm4x8(t.read(p.xy,p.z));
}
)";
constexpr unsigned W = 53, H = 29, L = 3;
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib;
static id<MTLComputePipelineState> getms, getone;
static id<MTLTexture> tex(unsigned samples, unsigned layers, bool mip, bool heap, bool memoryless) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                width:W << mip
                                                               height:H << mip
                                                            mipmapped:NO];
    d.textureType = samples > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray;
    d.mipmapLevelCount = 1 + mip;
    d.sampleCount = samples;
    d.arrayLength = layers;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    if (memoryless) {
        d.storageMode = MTLStorageModeMemoryless;
        d.usage = MTLTextureUsageRenderTarget;
    }
    if (heap) {
        auto h = [MTLHeapDescriptor new];
        h.storageMode = MTLStorageModePrivate;
        h.hazardTrackingMode = MTLHazardTrackingModeTracked;
        h.size = [dev heapTextureSizeAndAlignWithDescriptor:d].size;
        return [[dev newHeapWithDescriptor:h] newTextureWithDescriptor:d];
    }
    return [dev newTextureWithDescriptor:d];
}
struct Mode {
    bool single, offset, heap, memoryless, deferred;
};
static bool run(unsigned samples, bool clear, bool resolve, Mode mode) {
    auto [single, offset, heap, memoryless, deferred] = mode;
    if (memoryless && !resolve)
        return false;
    auto t = tex(samples, L + offset, false, heap, memoryless), r = tex(1, L + offset, offset, heap, false);
    if (!t || !r)
        return false;
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"vs"];
    desc.fragmentFunction = [lib newFunctionWithName:@"fs"];
    desc.colorAttachments[0].pixelFormat = t.pixelFormat;
    desc.rasterSampleCount = samples;
    desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    NSError *error = nil;
    auto p = [dev newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!p) {
        printf("pipeline: %s\n", error.localizedDescription.UTF8String);
        return false;
    }
    auto cb = [q commandBuffer];
    for (unsigned n = 0; n < (single ? L : 1); n++) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.renderTargetArrayLength = single ? 1 : L;
        auto a = pass.colorAttachments[0];
        a.texture = t;
        a.slice = n + offset;
        a.clearColor = MTLClearColorMake(.2, .4, .6, 1);
        a.loadAction = clear ? MTLLoadActionClear : MTLLoadActionDontCare;
        a.storeAction = MTLStoreActionStore;
        if (resolve) {
            a.resolveTexture = r;
            a.resolveLevel = offset;
            a.resolveSlice = n + offset;
            a.storeAction =
                memoryless ? MTLStoreActionMultisampleResolve : MTLStoreActionStoreAndMultisampleResolve;
        }
        auto action = a.storeAction;
        if (deferred)
            a.storeAction = MTLStoreActionUnknown;
        auto enc = [cb renderCommandEncoderWithDescriptor:pass];
        if (!enc) {
            printf("encoder %s ", cb.error.localizedDescription.UTF8String);
            return false;
        }
        [enc setRenderPipelineState:p];
        if (clear)
            [enc setScissorRect:MTLScissorRect{0, 0, W - 10, H}];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:single ? 1 : L];
        if (deferred)
            [enc setColorStoreAction:action atIndex:0];
        [enc endEncoding];
    }
    auto first = [dev newBufferWithLength:W * H * L * 16 options:0];
    auto second = [dev newBufferWithLength:W * H * L * 4 options:0];
    if (!first || !second)
        return false;
    memset(first.contents, 0xcd, first.length);
    memset(second.contents, 0xcd, second.length);
    if (offset) {
        if (!memoryless)
            t = [t newTextureViewWithPixelFormat:t.pixelFormat
                                     textureType:t.textureType
                                          levels:NSMakeRange(0, 1)
                                          slices:NSMakeRange(1, L)];
        r = [r newTextureViewWithPixelFormat:r.pixelFormat
                                 textureType:r.textureType
                                      levels:NSMakeRange(1, 1)
                                      slices:NSMakeRange(1, L)];
        if (!t || !r)
            return false;
    }
    auto cs = [cb computeCommandEncoder];
    if (!memoryless) {
        [cs setComputePipelineState:getms];
        [cs setTexture:t atIndex:0];
        [cs setBuffer:first offset:0 atIndex:0];
        [cs dispatchThreads:MTLSizeMake(W, H, L) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    if (resolve) {
        [cs setComputePipelineState:getone];
        [cs setTexture:r atIndex:0];
        [cs setBuffer:second offset:0 atIndex:0];
        [cs dispatchThreads:MTLSizeMake(W, H, L) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    [cs endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        printf("gpu error %s ", cb.error.localizedDescription.UTF8String);
        return false;
    }
    unsigned bad = 0, badres = 0;
    for (unsigned i = 0; i < W * H * L; i++) {
        unsigned layer = single ? 0 : i / (W * H), x = i % W;
        for (unsigned j = memoryless ? samples : 0; j < samples + resolve; j++) {
            bool res = j == samples;
            unsigned r = 16 + (res ? 12 * (samples - 1) : 24 * j);
            unsigned want =
                (clear && x >= W - 10) ? 0xff996633 : (0xff000000 | ((8 + x) << 16) | ((48 + layer * 24) << 8) | r);
            unsigned got = res ? ((uint32_t *)second.contents)[i] : ((uint32_t *)first.contents)[4 * i + j];
            if (got != want) {
                auto &count = res ? badres : bad;
                if (!count++)
                    printf("%s i=%u j=%u got %08x want %08x ", res ? "res" : "ms", i, j, got, want);
            }
        }
    }
    if (bad || badres)
        printf("wrong %u %u ", bad, badres);
    return !bad && !badres;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (lib)
            getms = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"getms"] error:&err];
        if (getms)
            getone = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"getone"] error:&err];
        if (!getone) {
            printf("setup %s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        if (![(id)dev supportsTexture2DMultisampleArray]) {
            puts("missing MSAA array support");
            return 2;
        }
        unsigned total = 0, failed = 0;
        for (unsigned n : {2u, 4u})
            for (Mode mode :
                 {Mode{}, Mode{.single = true}, Mode{.offset = true}, Mode{.single = true, .offset = true},
                  Mode{.heap = true}, Mode{.offset = true, .heap = true, .deferred = true},
                  Mode{.memoryless = true}, Mode{.offset = true, .memoryless = true, .deferred = true}})
                for (bool res : {false, true})
                    for (bool clear : {false, true})
                        @autoreleasepool {
                            if (mode.memoryless && !res)
                                continue;
                            bool ok = run(n, clear, res, mode);
                            total++;
                            failed += !ok;
                            if (!ok)
                                printf("FAIL %ux clear=%d resolve=%d single=%d offset=%d heap=%d memoryless=%d "
                                       "deferred=%d\n",
                                       n, clear, res, mode.single, mode.offset, mode.heap, mode.memoryless,
                                       mode.deferred);
                            fflush(stdout);
                        }
        printf("%u cases %u failed\n", total, failed);
        return failed ? 1 : 0;
    }
}
