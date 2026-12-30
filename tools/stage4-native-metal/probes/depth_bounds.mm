// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -O2 -fobjc-arc depth_bounds.mm -framework Foundation -framework Metal -o depth_bounds
// Each 8x8 cell exercises bounds against a stored depth, a depth compare, and optional stencil.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <array>
#include <objc/message.h>
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
constexpr unsigned W = 64, H = 40;
static id<MTLTexture> target(MTLPixelFormat format, unsigned samples, bool readback = false) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:W height:H mipmapped:NO];
    td.storageMode = readback ? MTLStorageModeShared : MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget;
    if (samples > 1) {
        td.textureType = MTLTextureType2DMultisample;
        td.sampleCount = samples;
    }
    return [dev newTextureWithDescriptor:td];
}
static id<MTLDepthStencilState> state(MTLCompareFunction cmp, bool write, bool stencil) {
    auto dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = cmp;
    dd.depthWriteEnabled = write;
    if (stencil) {
        auto s = [MTLStencilDescriptor new];
        s.stencilCompareFunction = MTLCompareFunctionEqual;
        dd.frontFaceStencil = s;
        dd.backFaceStencil = s;
    }
    return [dev newDepthStencilStateWithDescriptor:dd];
}
static bool run(MTLPixelFormat format, unsigned samples, bool separate) {
    bool stencil = format == MTLPixelFormatDepth32Float_Stencil8;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"v"];
    d.fragmentFunction = [lib newFunctionWithName:@"f"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.depthAttachmentPixelFormat = format;
    d.rasterSampleCount = samples;
    if (stencil)
        d.stencilAttachmentPixelFormat = format;
    NSError *err = nil;
    auto pipe = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    auto z = target(format, samples), out = target(MTLPixelFormatRGBA8Unorm, 1, true);
    auto color = samples > 1 ? target(MTLPixelFormatRGBA8Unorm, samples) : out;
    if (!pipe || !z || !out || !color) {
        NSLog(@"setup failed %lu %u %@", format, samples, err);
        return false;
    }
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto a = pass.colorAttachments[0];
    a.texture = color;
    a.loadAction = MTLLoadActionClear;
    a.storeAction = samples > 1 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
    if (samples > 1)
        a.resolveTexture = out;
    auto b = pass.depthAttachment;
    b.texture = z;
    b.loadAction = MTLLoadActionClear;
    b.clearDepth = .25;
    b.storeAction = separate ? MTLStoreActionStore : MTLStoreActionDontCare;
    if (stencil) {
        pass.stencilAttachment.texture = z;
        pass.stencilAttachment.loadAction = MTLLoadActionClear;
        pass.stencilAttachment.clearStencil = 7;
        pass.stencilAttachment.storeAction = b.storeAction;
    }
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipe];
    auto write = state(MTLCompareFunctionAlways, true, stencil);
    [e setDepthStencilState:write];
    if (stencil)
        [e setStencilReferenceValue:7];
    float hi = .75f, mid = .5f;
    uint32_t black = 0, red = 1, green = 2;
    [e setVertexBytes:&hi length:4 atIndex:0];
    [e setFragmentBytes:&black length:4 atIndex:0];
    for (unsigned i = 0; i < 8; i += 2) {
        [e setScissorRect:MTLScissorRect{8 * i, 0, 8, H}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    if (separate) {
        [e endEncoding];
        b.loadAction = MTLLoadActionLoad;
        b.storeAction = MTLStoreActionDontCare;
        if (stencil) {
            pass.stencilAttachment.loadAction = MTLLoadActionLoad;
            pass.stencilAttachment.storeAction = MTLStoreActionDontCare;
        }
        e = [cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:pipe];
    }
    [e setVertexBytes:&mid length:4 atIndex:0];
    [e setFragmentBytes:&red length:4 atIndex:0];
    const MTLCompareFunction cmps[] = {MTLCompareFunctionAlways, MTLCompareFunctionLess, MTLCompareFunctionGreater,
                                       MTLCompareFunctionNever};
    const float bounds[][2] = {{.2f, .3f}, {.7f, .8f}, {.48f, .52f}, {0.f, 1.f}};
    unsigned expected[5][8] = {};
    for (unsigned row = 0; row < 5; row++) {
        [e setDepthStencilState:row == 4 ? write : state(cmps[row], false, stencil)];
        for (unsigned i = 0; i < 8; i++) {
            bool high = (i % 2) == 0;
            float stored = high ? .75f : .25f;
            const auto &range = bounds[i / 2];
            bool mask = !stencil || ((i + row) % 3) != 0;
            if (stencil)
                [e setStencilReferenceValue:mask ? 7 : 8];
            [e setDepthTestMinBound:range[0] maxBound:range[1]];
            [e setScissorRect:MTLScissorRect{8 * i, 8 * row, 8, 8}];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            bool passZ = row == 0 || row == 4 || (row == 1 && high) || (row == 2 && !high);
            if (passZ && mask && stored >= range[0] && stored <= range[1])
                expected[row][i] = row == 4 ? 2 : 1;
        }
    }
    // Read back the effect of the last row's conditional depth writes through another bounds test.
    [e setDepthStencilState:state(MTLCompareFunctionAlways, false, stencil)];
    if (stencil)
        [e setStencilReferenceValue:7];
    [e setFragmentBytes:&green length:4 atIndex:0];
    [e setDepthTestMinBound:.48f maxBound:.52f];
    [e setScissorRect:MTLScissorRect{0, 32, W, 8}];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"cb %@", cb.error);
        return false;
    }
    std::array<uint32_t, W * H> pixels;
    [out getBytes:pixels.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    unsigned bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            unsigned want = expected[y / 8][x / 8];
            uint32_t rgb = pixels[y * W + x] & 0xffffff;
            bad += rgb != (want == 1 ? 0xff : want == 2 ? 0xff00 : 0);
        }
    printf("%s format=%lu samples=%u reload=%d bad=%u\n", bad ? "FAIL" : "PASS", (unsigned long)format, samples,
           separate, bad);
    if (bad)
        for (unsigned r = 0; r < 5; r++) {
            for (unsigned i = 0; i < 8; i++) {
                unsigned v = pixels[(8 * r + 3) * W + 8 * i + 3] & 0xffffff;
                printf("%c", v == 0 ? '0' : v == 0xff ? '1' : v == 0xff00 ? '2' : '?');
            }
            printf(" expected ");
            for (unsigned i : expected[r])
                printf("%u", i);
            puts("");
        }
    fflush(stdout);
    return !bad;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        SEL cap = sel_registerName("supportsDepthBoundsTesting");
        if (![dev respondsToSelector:cap] || !((BOOL (*)(id, SEL))objc_msgSend)(dev, cap)) {
            puts("SKIP no depth bounds");
            return 77;
        }
        NSError *err = nil;
        lib = [dev
            newLibraryWithSource:
                @"#include <metal_stdlib>\nusing namespace metal;vertex float4 v(uint i [[vertex_id]],constant "
                @"float& z [[buffer(0)]]) {float2 p[]={{-1,-1},{3,-1},{-1,3}};return float4(p[i],z,1);}"
                 "fragment float4 f(constant uint& c [[buffer(0)]]) {return float4(c==1,c==2,0,1);}"
                         options:nil
                           error:&err];
        if (!lib) {
            NSLog(@"MSL %@", err);
            return 2;
        }
        int failures = 0, cases = 0;
        for (auto format :
             {MTLPixelFormatDepth32Float, MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float_Stencil8})
            for (unsigned samples : {1u, 2u, 4u})
                if ([dev supportsTextureSampleCount:samples])
                    for (bool load : {false, true})
                        @autoreleasepool {
                            bool ok = run(format, samples, load);
                            failures += !ok;
                            cases++;
                        }
        printf("%d cases, %d failures\n", cases, failures);
        return failures ? 1 : 0;
    }
}
