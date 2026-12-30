// SPDX-License-Identifier: MIT
// Pixel and per-sample checks for depth and stencil MSAA resolve.
// clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation multisample.mm -o multisample
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static id<MTLComputePipelineState> readDepth, readStencil, readDepthMS, readStencilMS;
static unsigned layers = 1;
static bool split = false;
constexpr unsigned W = 31, H = 17, N = W * H;
static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
#if ARRAY
#define TEX(t) t ## _array
#define READ(t) t.read(p.xy,p.z)
#define READ_MS(t,i) t.read(p.xy,p.z,i)
#else
#define TEX(t) t
#define READ(t) t.read(p.xy)
#define READ_MS(t,i) t.read(p.xy,i)
#endif
struct Out {
    float4 position [[position]];
#if ARRAY
    uint layer [[render_target_array_index]];
#endif
};
vertex Out vs(uint i [[vertex_id]],uint layer [[instance_id]]) {
    float2 xy[]={float2(-1,-1),float2(3,-1),float2(-1,3)};
    Out o;
    o.position=float4(xy[i],.5f,1);
#if ARRAY
    o.layer=layer;
#endif
    return o;
}
uint layerOf(Out p) {
#if ARRAY
    return p.layer;
#else
    return 0;
#endif
}
float zvalue(float x,uint i) {
    float v[] = {.5f,.125f,.875f,.25f};
    return (uint(x) & 1) ? 1.f-v[i] : v[i];
}
uint svalue(float x,uint i) { return (uint(x) + i * 53 + 29) & 255; }
struct Depth { float z [[depth(any)]]; };
struct Stencil { uint s [[stencil]]; };
struct Both { float z [[depth(any)]]; uint s [[stencil]]; };
fragment Depth writeZ(Out p [[stage_in]], uint i [[sample_id]]) { return Depth{zvalue(p.position.x,i)+layerOf(p)/32.f}; }
fragment Stencil writeS(Out p [[stage_in]], uint i [[sample_id]]) { return Stencil{svalue(p.position.x,i)+layerOf(p)*5}; }
fragment Both writeZS(Out p [[stage_in]], uint i [[sample_id]]) { return Both{zvalue(p.position.x,i)+layerOf(p)/32.f,svalue(p.position.x,i)+layerOf(p)*5}; }
kernel void readDepth(TEX(depth2d)<float> tex [[texture(0)]],device float *out [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
    out[(p.z*tex.get_height()+p.y)*tex.get_width()+p.x]=READ(tex);
}
kernel void readStencil(TEX(texture2d)<uint,access::read> tex [[texture(0)]],device float *out [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
    out[(p.z*tex.get_height()+p.y)*tex.get_width()+p.x]=float(READ(tex).x);
}
kernel void readDepthMS(TEX(depth2d_ms)<float,access::read> tex [[texture(0)]],device float *out [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
    for(uint i=0;i<tex.get_num_samples();++i) out[((p.z*tex.get_height()+p.y)*tex.get_width()+p.x)*4+i]=READ_MS(tex,i);
}
kernel void readStencilMS(TEX(texture2d_ms)<uint,access::read> tex [[texture(0)]],device float *out [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
    for(uint i=0;i<tex.get_num_samples();++i) out[((p.z*tex.get_height()+p.y)*tex.get_width()+p.x)*4+i]=float(READ_MS(tex,i).x);
}
)";
static id<MTLTexture> tex(MTLPixelFormat f, unsigned s, bool store, bool mip, bool memoryless,
                          bool offset = false) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f
                                                                 width:(mip ? W * 2 : W)
                                                                height:(mip ? H * 2 : H)
                                                             mipmapped:NO];
    if (mip || layers > 1) {
        td.textureType = MTLTextureType2DArray;
        td.arrayLength = layers + mip + offset;
        td.mipmapLevelCount = 1 + mip;
    }
    td.storageMode = memoryless ? MTLStorageModeMemoryless : MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget;
    if (store || s == 1)
        td.usage |= MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    if (s != 1) {
        td.textureType = layers > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample;
        td.sampleCount = s;
    }
    return [dev newTextureWithDescriptor:td];
}
static id<MTLRenderPipelineState> pipe(MTLPixelFormat fmt, unsigned samples, bool z, bool s, bool separate) {
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vs"];
    d.fragmentFunction = [lib newFunctionWithName:z ? (s ? @"writeZS" : @"writeZ") : @"writeS"];
    d.rasterSampleCount = samples;
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    if (z)
        d.depthAttachmentPixelFormat = fmt;
    if (s)
        d.stencilAttachmentPixelFormat = separate ? MTLPixelFormatStencil8 : fmt;
    if (!d.vertexFunction || !d.fragmentFunction)
        return nil;
    NSError *error = nil;
    auto p = [dev newRenderPipelineStateWithDescriptor:d error:&error];
    if (!p)
        NSLog(@"pipe %@", error);
    return p;
}
static void readback(id<MTLComputeCommandEncoder> ce, id<MTLTexture> t, bool stencil, id<MTLBuffer> out,
                     unsigned offset) {
    bool ms = t.sampleCount > 1;
    if (stencil && t.pixelFormat == MTLPixelFormatDepth32Float_Stencil8)
        t = [t newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8
                                 textureType:t.textureType
                                      levels:NSMakeRange(0, 1)
                                      slices:NSMakeRange(0, layers)];
    if (!t)
        return;
    [ce setComputePipelineState:stencil ? (ms ? readStencilMS : readStencil) : (ms ? readDepthMS : readDepth)];
    [ce setTexture:t atIndex:0];
    [ce setBuffer:out offset:offset * sizeof(float) atIndex:0];
    [ce dispatchThreads:MTLSizeMake(W, H, layers) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
}
// stencilFilter == -1 omits the stencil attachment, even for combined textures.
// Every test writes different values per sample and leaves the last row clear.
struct Options {
    bool store = false, deferred = false, mip = false, memoryless = false, separate = false;
};
static bool test(MTLPixelFormat fmt, unsigned samples, unsigned filter, int sf, Options options) {
    auto [store, deferred, mip, memoryless, separate] = options;
    bool z = fmt != MTLPixelFormatStencil8, s = sf >= 0;
    const bool offset = mip && layers > 1;
    auto src = tex(fmt, samples, store, false, memoryless, offset), dst = tex(fmt, 1, true, mip, false);
    id<MTLTexture> sSrc = separate ? tex(MTLPixelFormatStencil8, samples, store, false, memoryless, offset) : src;
    id<MTLTexture> sDst = separate ? tex(MTLPixelFormatStencil8, 1, true, mip, false) : dst;
    auto write = pipe(fmt, samples, z, s, separate);
    if (!src || !dst || !sSrc || !sDst || !write) {
        fprintf(stderr, "FAIL fmt=%lu x%u, could not create textures or pipeline\n", (unsigned long)fmt, samples);
        return false;
    }
    auto cb = [queue commandBuffer];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.renderTargetArrayLength = layers;
    auto action = split && store ? MTLStoreActionStore
                  : store        ? MTLStoreActionStoreAndMultisampleResolve
                                 : MTLStoreActionMultisampleResolve;
    if (z) {
        auto d = pass.depthAttachment;
        d.texture = src;
        d.slice = offset;
        d.clearDepth = .9375;
        d.loadAction = MTLLoadActionClear;
        d.storeAction = deferred ? MTLStoreActionUnknown : action;
        if (action != MTLStoreActionStore)
            d.resolveTexture = dst;
        d.resolveLevel = d.resolveSlice = mip;
        d.depthResolveFilter = (MTLMultisampleDepthResolveFilter)filter;
    }
    if (s) {
        auto a = pass.stencilAttachment;
        a.texture = sSrc;
        a.slice = offset;
        a.clearStencil = 0x47;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = deferred ? MTLStoreActionUnknown : action;
        if (action != MTLStoreActionStore)
            a.resolveTexture = sDst;
        a.resolveLevel = a.resolveSlice = mip;
        a.stencilResolveFilter = (MTLMultisampleStencilResolveFilter)sf;
    }
    auto dd = [MTLDepthStencilDescriptor new];
    dd.depthWriteEnabled = z;
    dd.depthCompareFunction = MTLCompareFunctionAlways;
    if (s) {
        auto st = [MTLStencilDescriptor new];
        st.stencilCompareFunction = MTLCompareFunctionAlways;
        st.depthStencilPassOperation = MTLStencilOperationReplace;
        dd.frontFaceStencil = dd.backFaceStencil = st;
    }
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:write];
    [e setDepthStencilState:[dev newDepthStencilStateWithDescriptor:dd]];
    [e setScissorRect:MTLScissorRect{0, 0, W, H - 1}];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
    if (deferred) {
        if (z)
            [e setDepthStoreAction:action];
        if (s)
            [e setStencilStoreAction:action];
    }
    [e endEncoding];
    const unsigned stride = (N * layers + 63) & ~63u;
    auto output = [dev newBufferWithLength:stride * 10 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!output || !e) {
        NSLog(@"cannot encode resolve %@", cb.error);
        return false;
    }
    // Poison every result, including each stored MSAA sample, to catch missing writes.
    memset(output.contents, 0xff, output.length);
    auto ce = [cb computeCommandEncoder];
    if (store && z)
        readback(ce, src, false, output, 2 * stride);
    if (store && s)
        readback(ce, sSrc, true, output, 6 * stride);

    // Also verify store and resolve independently. On the reference M1 Pro
    // the combined array action left resolved slices 1 and 2 unwritten.
    if (split && store) {
        [ce endEncoding];
        if (z) {
            pass.depthAttachment.loadAction = MTLLoadActionLoad;
            pass.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
            pass.depthAttachment.resolveTexture = dst;
        }
        if (s) {
            pass.stencilAttachment.loadAction = MTLLoadActionLoad;
            pass.stencilAttachment.storeAction = MTLStoreActionMultisampleResolve;
            pass.stencilAttachment.resolveTexture = sDst;
        }
        auto resolve = [cb renderCommandEncoderWithDescriptor:pass];
        if (!resolve)
            return false;
        [resolve endEncoding];
        ce = [cb computeCommandEncoder];
    }
    id<MTLTexture> depthOut = dst, stencilOut = sDst;
    if (mip) {
        if (z)
            depthOut = [dst newTextureViewWithPixelFormat:fmt
                                              textureType:layers > 1 ? MTLTextureType2DArray : MTLTextureType2D
                                                   levels:NSMakeRange(1, 1)
                                                   slices:NSMakeRange(1, layers)];
        if (s)
            stencilOut = [sDst newTextureViewWithPixelFormat:sDst.pixelFormat == MTLPixelFormatDepth32Float_Stencil8
                                                                 ? MTLPixelFormatX32_Stencil8
                                                                 : sDst.pixelFormat
                                                 textureType:layers > 1 ? MTLTextureType2DArray : MTLTextureType2D
                                                      levels:NSMakeRange(1, 1)
                                                      slices:NSMakeRange(1, layers)];
    }
    if (z)
        readback(ce, depthOut, false, output, 0);
    if (s)
        readback(ce, stencilOut, true, output, stride);
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"failed %@", cb.error);
        return false;
    }
    unsigned bad = 0, badms = 0;
    auto f = (const float *)output.contents;
    for (unsigned layer = 0; layer < layers; ++layer)
        for (unsigned y = 0; y < H; y++)
            for (unsigned x = 0; x < W; x++) {
                unsigned p = layer * N + y * W + x;
                auto depth = [&](unsigned i) {
                    const float v[] = {.5f, .125f, .875f, .25f};
                    return y == H - 1 ? .9375f : ((x & 1) ? 1.f - v[i] : v[i]) + layer / 32.f;
                };
                auto stencil = [&](unsigned i) {
                    return y == H - 1 ? 0x47u : ((x + i * 53 + 29) & 255) + layer * 5;
                };
                unsigned pick = 0;
                for (unsigned i = 0; i < samples; i++) {
                    if ((filter == 1 && depth(i) < depth(pick)) || (filter == 2 && depth(i) > depth(pick)))
                        pick = i;
                    if (store && z)
                        badms += !(fabsf(f[2 * stride + 4 * p + i] - depth(i)) <= .00002f);
                    if (store && s)
                        badms += f[6 * stride + 4 * p + i] != stencil(i);
                }
                if (z)
                    bad += !(fabsf(f[p] - depth(pick)) <= .00002f);
                if (s)
                    bad += f[stride + p] != stencil(sf == 1 ? pick : 0);
            }
    if (bad || badms)
        fprintf(stderr,
                "FAIL fmt=%lu x%u depth=%u stencil=%d store=%d deferred=%d mip=%d temp=%d separate=%d "
                "resolved mismatches=%u stored sample mismatches=%u\n",
                (unsigned long)fmt, samples, filter, sf, store, deferred, mip, memoryless, separate, bad, badms);
    return !bad && !badms;
}
int main(int argc, char **argv) {
    if (argc == 2) {
        split = !strcmp(argv[1], "--array-split");
        if (!split && strcmp(argv[1], "--array-combined"))
            return 2;
        layers = 3;
    } else if (argc != 1)
        return 2;
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *error = nil;
        auto opts = [MTLCompileOptions new];
        opts.preprocessorMacros = @{@"ARRAY" : @(layers > 1)};
        lib = [dev newLibraryWithSource:shader options:opts error:&error];
        if (!lib) {
            NSLog(@"shader %@", error);
            return 2;
        }
        auto kernel = [&](NSString *name) {
            NSError *err = nil;
            auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!p)
                NSLog(@"%@ %@", name, err);
            return p;
        };
        readDepth = kernel(@"readDepth");
        readStencil = kernel(@"readStencil");
        readDepthMS = kernel(@"readDepthMS");
        readStencilMS = kernel(@"readStencilMS");
        if (!readDepth || !readStencil || !readDepthMS || !readStencilMS || !queue)
            return 2;
        if (![dev supportsTextureSampleCount:2] || ![dev supportsTextureSampleCount:4]) {
            fprintf(stderr, "2x and 4x samples required\n");
            return 2;
        }
        int fails = 0, n = 0;
        for (unsigned samples : {2u, 4u}) {
            auto check = [&](MTLPixelFormat fmt, unsigned depthFilter, int stencilFilter, Options options) {
                @autoreleasepool {
                    fails += !test(fmt, samples, depthFilter, stencilFilter, options);
                    n++;
                }
            };
            for (Options options :
                 {Options{}, Options{.store = true}, Options{.deferred = true},
                  Options{.store = true, .deferred = true}, Options{.mip = true}, Options{.memoryless = true}}) {
                if (layers > 1 && !split && !options.store)
                    continue;
                check(MTLPixelFormatStencil8, 0, 0, options);
                for (unsigned filter : {0u, 1u, 2u}) {
                    check(MTLPixelFormatDepth16Unorm, filter, -1, options);
                    check(MTLPixelFormatDepth32Float, filter, -1, options);
                    for (int sf : {-1, 0, 1})
                        check(MTLPixelFormatDepth32Float_Stencil8, filter, sf, options);
                }
            }
            for (unsigned filter : {0u, 1u, 2u})
                check(MTLPixelFormatDepth32Float, filter, 1, {.store = true, .deferred = true, .separate = true});
        }
        printf("%d cases %d failed\n", n, fails);
        return fails ? 1 : 0;
    }
}
