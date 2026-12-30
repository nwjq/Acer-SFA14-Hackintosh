// SPDX-License-Identifier: MIT
// Noncommutative read/modify/write across overlapping triangles.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct V {float4 p [[position]];uint id [[flat]];};
vertex V tri(uint i [[vertex_id]],uint instance [[instance_id]]){
    uint j=i%3;
    float2 xy=float2((j<<1)&2,j&2)*2.0f-1.0f;
    return {float4(xy,0.5,1),instance+i/3+1};
}
fragment uint ordered(V in [[stage_in]],device uint *out [[buffer(0),raster_order_group(0)]],
                       texture2d<uint,access::read_write> image [[texture(0),raster_order_group(1)]]) {
    uint2 xy=uint2(in.p.xy);
    uint idx=xy.y*inWidth+xy.x;
    uint a=out[idx]*31+in.id;
    uint b=image.read(xy).x*37+in.id;
    out[idx]=a;image.write(uint4(b),xy);
    return a+b;
}
fragment uint plain(V in [[stage_in]]) { return in.id; }
fragment void sampleOrder(V in [[stage_in]], uint s [[sample_id]],
                          device uint *dst [[buffer(3),raster_order_group(0)]]) {
    uint2 xy=uint2(in.p.xy);
    if(((xy.x + xy.y + s + in.id) & 3u)==0) return;
    uint i=(xy.y*inWidth+xy.x)*4+s;
    dst[i]=dst[i]*113+in.id;
}
fragment void sampleDiscard(V in [[stage_in]], uint s [[sample_id]],
                          device uint *dst [[buffer(3),raster_order_group(0)]]) {
    uint2 xy=uint2(in.p.xy);
    if(((xy.x + xy.y + s + in.id) & 3u)==0) discard_fragment();
    uint i=(xy.y*inWidth+xy.x)*4+s;
    dst[i]=dst[i]*113+in.id;
}
fragment uint textureOrder(V in [[stage_in]],
                         texture2d<uint,access::read_write> t [[texture(1),raster_order_group(3)]]) {
    uint2 xy=uint2(in.p.xy);
    uint v=t.read(xy).x*37+in.id;
    t.write(uint4(v),xy);
    return v;
}
)";
static unsigned passed, failed;
static void compare(const char *name, const std::vector<uint32_t> &values, unsigned mode,
                    const std::vector<uint32_t> &expected) {
    unsigned misses = 0;
    for (unsigned i = 0; i < values.size(); ++i) {
        if (values[i] != expected[i]) {
            if (!misses)
                printf("FAIL mode=%u %s n=%zu i=%u got=%u want=%u ", mode, name, values.size(), i, values[i],
                       expected[i]);
            ++misses;
        }
    }
    if (misses) {
        printf("misses=%u\n", misses);
        ++failed;
    } else
        ++passed;
}
static bool run(id<MTLDevice> dev, id<MTLCommandQueue> q, unsigned width, unsigned height, unsigned count,
                bool extra) {
    NSError *err = nil;
    auto opts = [MTLCompileOptions new];
    opts.preprocessorMacros = @{@"inWidth" : @(width)};
    auto l = [dev newLibraryWithSource:source options:opts error:&err];
    if (!l) {
        NSLog(@"compile %@", err);
        return false;
    }
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [l newFunctionWithName:@"tri"];
    pd.fragmentFunction = [l newFunctionWithName:@"ordered"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
    auto p = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!p) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:width
                                                                height:height
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto color = [dev newTextureWithDescriptor:td];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto image = [dev newTextureWithDescriptor:td];
    auto out = [dev newBufferWithLength:width * height * 4 options:MTLResourceStorageModeShared];
    if (!out.contents || !image || !color)
        return false;
    auto area = MTLRegionMake2D(0, 0, width, height);
    unsigned n = width * height;
    std::vector<uint32_t> seed(n), a(n), b(n), c(n), values(n);
    for (unsigned i = 0; i < n; ++i) {
        seed[i] = a[i] = b[i] = i + 9;
        for (unsigned j = 1; j <= count; ++j) {
            a[i] = a[i] * 31 + j;
            b[i] = b[i] * 37 + j;
        }
        c[i] = a[i] + b[i];
    }
    for (unsigned mode = 0; mode < 3; mode++) {
        memcpy(out.contents, seed.data(), n * 4);
        [image replaceRegion:area mipmapLevel:0 withBytes:seed.data() bytesPerRow:width * 4];
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = color;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto cb = [q commandBuffer];
        auto e = [cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:p];
        [e setFragmentBuffer:out offset:0 atIndex:0];
        [e setFragmentTexture:image atIndex:0];
        if (mode == 0)
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:count];
        if (mode == 1)
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 * count];
        if (mode == 2)
            for (unsigned i = 0; i < count; i++)
                [e drawPrimitives:MTLPrimitiveTypeTriangle
                      vertexStart:0
                      vertexCount:3
                    instanceCount:1
                     baseInstance:i];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"command %@", cb.error);
            return false;
        }
        memcpy(values.data(), out.contents, n * 4);
        compare("buffer", values, mode, a);
        [image getBytes:values.data() bytesPerRow:width * 4 fromRegion:area mipmapLevel:0];
        compare("image", values, mode, b);
        [color getBytes:values.data() bytesPerRow:width * 4 fromRegion:area mipmapLevel:0];
        compare("color", values, mode, c);
    }
    pd.fragmentFunction = [l newFunctionWithName:@"plain"];
    auto basic = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    pd.fragmentFunction = [l newFunctionWithName:@"textureOrder"];
    auto ordered = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!basic || !ordered) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    [image replaceRegion:area mipmapLevel:0 withBytes:seed.data() bytesPerRow:width * 4];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = color;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setFragmentTexture:image atIndex:1];
    unsigned step = 0;
    while (step < count) {
        unsigned span = MIN(5u, count - step);
        [e setRenderPipelineState:basic];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e setRenderPipelineState:ordered];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:step * 3 vertexCount:span * 3];
        step += span;
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    [image getBytes:values.data() bytesPerRow:width * 4 fromRegion:area mipmapLevel:0];
    compare("mixed image", values, 3, b);
    [color getBytes:values.data() bytesPerRow:width * 4 fromRegion:area mipmapLevel:0];
    compare("mixed color", values, 3, b);

    pd.colorAttachments[0].pixelFormat = MTLPixelFormatInvalid;
    // The M1 Pro does not consistently suppress device stores after
    // discard_fragment for MSAA. Keep the strict variant as a separate check.
    for (bool discard : {false, true}) {
        pd.fragmentFunction = [l newFunctionWithName:discard ? @"sampleDiscard" : @"sampleOrder"];
        for (unsigned samples : {1u, 2u, 4u}) {
            if (discard && samples > 1 && !extra)
                continue;
            pd.rasterSampleCount = samples;
            auto sp = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
            if (!sp) {
                NSLog(@"sample pipeline %@", err);
                return false;
            }
            std::vector<uint32_t> ref(4 * n, 0xabcdefu), actual(4 * n);
            auto dst = [dev newBufferWithBytes:ref.data() length:4 * n * 4 options:MTLResourceStorageModeShared];
            if (!dst.contents)
                return false;
            auto desc = [MTLRenderPassDescriptor renderPassDescriptor];
            desc.renderTargetWidth = width;
            desc.renderTargetHeight = height;
            desc.defaultRasterSampleCount = samples;
            auto cmd = [q commandBuffer];
            auto enc = [cmd renderCommandEncoderWithDescriptor:desc];
            [enc setRenderPipelineState:sp];
            [enc setFragmentBuffer:dst offset:0 atIndex:3];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:count * 3];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"msaa %@", cmd.error);
                return false;
            }
            for (unsigned i = 0; i < n; i++)
                for (unsigned s = 0; s < samples; ++s)
                    for (unsigned j = 1; j <= count; j++) {
                        if ((i % width + i / width + s + j) & 3u)
                            ref[4 * i + s] = ref[4 * i + s] * 113 + j;
                    }
            memcpy(actual.data(), dst.contents, 4 * n * 4);
            compare(discard ? "discard samples" : "conditional samples", actual, samples, ref);
        }
    }
    return true;
}
int main(int argc, char **argv) {
    bool extra = argc == 2 && !strcmp(argv[1], "--extra");
    if (argc != 1 && !extra)
        return 2;
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        if (!dev.areRasterOrderGroupsSupported || !q)
            return 2;
        if (!run(dev, q, 5, 3, 17, extra) || !run(dev, q, 67, 41, 23, extra) || !run(dev, q, 256, 129, 11, extra))
            return 2;
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
