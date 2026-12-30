// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal tessellation.mm -o tessellation
// ./tessellation write apple.bin on the reference Mac, ./tessellation check apple.bin on X1E.
// Without a reference, checks render completion and coverage only.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <array>
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static int failures;
static FILE *reference;
static bool writing;
static bool done(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    NSLog(@"Command buffer failed %@", cb.error);
    return false;
}
static void report(const char *name, bool pass) {
    printf("%s %s\n", pass ? "PASS" : "FAIL", name);
    failures += !pass;
}
static id<MTLLibrary> library(NSString *source) {
    NSError *error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&error];
    if (!lib)
        NSLog(@"MSL %@", error);
    return lib;
}

constexpr unsigned W = 64;
using Image = std::array<uint8_t, W * W * 4>;
struct Case {
    const char *name;
    bool quad;
    MTLTessellationPartitionMode mode;
    float factors[6];
    unsigned flags = 0;
    MTLTessellationFactorStepFunction step = MTLTessellationFactorStepFunctionPerPatch;
};
enum {
    Remap = 1,
    Strided = 2,
    Scale = 4,
    Top = 8,
    Multi = 16,
    CW = 32,
    Cull = 64,
    Blank = 128,
    Large = 256,
    Points = 512,
    Index16 = 1024,
    Index32 = 2048,
    Single = 4096,
    Dynamic = 8192,
    Indirect = 16384,
    Empty = 32768,
    Batch = 65536,
    Repeat = 131072,
    Compute = 262144,
    Recorded = 524288
};
static id<MTLLibrary> patchLib(bool quad, bool top) {
    auto code =
        [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n"
                                    "struct V{float4 pos [[position]]; float4 col;};"
                                    "[[patch(%@)]] vertex V patchVS(uint pid [[patch_id]],uint iid "
                                    "[[instance_id]],uint base [[base_instance]],"
                                    "%@ pos [[position_in_patch]] %@) {"
                                    "float2 uv=pos.xy;float2 xy=uv*1.8125-0.90625;"
                                    "if(base)xy=xy*0.5+float2((pid&1)?0.5:-0.5,(iid&1)?0.5:-0.5);"
                                    "return V{float4(xy,0.5,1),float4(uv.x*uv.x*0.55+uv.y*uv.x*0.45,uv.y*uv.y, "
                                    "float(1+pid+base%@)/16.0,float(1+iid)/5.0)};}"
                                    "fragment float4 shade(V v [[stage_in]]){return v.col;}",
                                   quad ? @"quad,4" : @"triangle,3", quad ? @"float2" : @"float3",
                                   top ? @",constant uint &a [[buffer(28)]],device const uint *b [[buffer(29)]], "
                                         @"constant uint& c [[buffer(30)]]"
                                       : @"",
                                   top ? @"+a+b[0]+c" : @""];
    return library(code);
}
static id<MTLLibrary> pointLib(bool quad, bool single, bool dynamic) {
    NSString *src = [NSString
        stringWithFormat:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "struct V{float4 pos [[position]]; float4 col;};"
             "struct A{ float2 x [[attribute(0)]]; %@ };"
             "struct B{ float z [[attribute(1)]]; patch_control_point<A> cp; };"
             "[[patch(%@)]] vertex V patchVS(B a [[stage_in]],uint pid [[patch_id]],uint iid [[instance_id]],"
             "uint base [[base_instance]], %@ pos [[position_in_patch]]){"
             "float2 uv=pos.xy;float2 xy=uv*1.8125-0.90625;"
             "if(base)xy=xy*0.5+float2((pid&1)?0.5:-0.5,(iid&1)?0.5:-0.5);"
             "float2 color=a.cp[0].x*uv.x+a.cp[1].x*uv.y+a.cp[2].x*(1-uv.x)*(1-uv.y);"
             "return V{float4(xy,0.5,1),float4(color*0.5,%@,a.z)};}"
             "fragment float4 shade(V v [[stage_in]]){return v.col;}",
            single ? @"" : @"float4 y [[attribute(3)]];",
            dynamic ? (quad ? @"quad" : @"triangle") : (quad ? @"quad,4" : @"triangle,3"),
            quad ? @"float2" : @"float3",
            single ? @"a.cp[pid%3].x.y"
            : quad ? @"a.cp[(pid+iid+3)%4].y.z"
                   : @"a.cp[(pid+iid)%3].y.x"];
    return library(src);
}
static void pointLayout(MTLRenderPipelineDescriptor *d, unsigned flags) {
    auto v = [MTLVertexDescriptor vertexDescriptor];
    v.attributes[0].format = MTLVertexFormatFloat2;
    v.attributes[0].bufferIndex = 5;
    v.attributes[0].offset = 4;
    if (!(flags & Single)) {
        v.attributes[3].format = MTLVertexFormatUChar4Normalized;
        v.attributes[3].bufferIndex = 5;
        v.attributes[3].offset = 12;
    }
    v.layouts[5].stride = 16;
    v.layouts[5].stepFunction = MTLVertexStepFunctionPerPatchControlPoint;
    v.attributes[1].format = MTLVertexFormatFloat;
    v.attributes[1].bufferIndex = 30;
    v.layouts[30].stride = 4;
    v.layouts[30].stepFunction = MTLVertexStepFunctionPerPatch;
    d.vertexDescriptor = v;
    if (flags & Index16)
        d.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeUInt16;
    if (flags & Index32)
        d.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeUInt32;
}
static id<MTLBuffer> bindPoints(id<MTLRenderCommandEncoder> e, unsigned flags) {
    struct Point {
        float padding, x, y;
        uint8_t color[4];
    };
    Point pts[32] = {};
    float perPatch[8];
    uint16_t small[36] = {};
    uint32_t large[34] = {};
    for (int i = 0; i < 32; i++) {
        pts[i] = {0, (i + 1) / 32.f, ((i * 7) % 32 + 1) / 32.f, {uint8_t(i * 11), 0, uint8_t(i * 17), 255}};
        small[i + 4] = large[i + 2] = (i * 5 + 7) % 32;
    }
    for (int i = 0; i < 8; i++)
        perPatch[i] = (i + 1) / 8.f;
    [e setVertexBytes:pts length:sizeof(pts) atIndex:5];
    [e setVertexBytes:perPatch length:sizeof(perPatch) atIndex:30];
    if (flags & Index16)
        return [dev newBufferWithBytes:small length:sizeof(small) options:MTLResourceStorageModeShared];
    if (flags & Index32)
        return [dev newBufferWithBytes:large length:sizeof(large) options:MTLResourceStorageModeShared];
    return nil;
}
static bool compare(const Case &t, const Image &im) {
    unsigned lit = 0, bad = 0, worst = 0, sum = 0;
    Image ref;
    if (reference) {
        if (writing) {
            if (fwrite(im.data(), 1, im.size(), reference) != im.size())
                return false;
        } else if (fread(ref.data(), 1, ref.size(), reference) != ref.size())
            return false;
    }
    for (unsigned i = 0; i < im.size(); i += 4) {
        if (im[i + 3])
            ++lit;
        if (reference && !writing)
            for (unsigned c = 0; c < 4; c++) {
                unsigned diff = std::abs(int(im[i + c]) - int(ref[i + c]));
                if (diff > 1)
                    ++bad;
                sum += diff;
                worst = std::max(worst, diff);
            }
    }
    printf("%-18s lit=%u id=%u,%u bad=%u worst=%u sum=%u\n", t.name, lit, im[(48 * W + 10) * 4 + 2],
           im[(48 * W + 10) * 4 + 3], bad, worst, sum);
    return !bad && ((t.flags & Blank) ? lit == 0 : lit > 1200);
}
static void render(const Case &t) {
    auto lib =
        t.flags & Points ? pointLib(t.quad, t.flags & Single, t.flags & Dynamic) : patchLib(t.quad, t.flags & Top);
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"patchVS"];
    if ((t.flags & Dynamic) && d.vertexFunction.patchControlPointCount != -1) {
        fprintf(stderr, "%s expected an unspecified control point count\n", t.name);
        failures++;
    }
    d.fragmentFunction = [lib newFunctionWithName:@"shade"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.supportIndirectCommandBuffers = !!(t.flags & Recorded);
    d.maxTessellationFactor = t.flags & Large ? 64 : 8;
    d.tessellationPartitionMode = t.mode;
    d.tessellationFactorStepFunction = t.step;
    d.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
    d.tessellationOutputWindingOrder = t.flags & CW ? MTLWindingClockwise : MTLWindingCounterClockwise;
    d.tessellationFactorScaleEnabled = !!(t.flags & Scale);
    if (t.flags & Points)
        pointLayout(d, t.flags);
    NSError *err = nil;
    auto p = d.vertexFunction ? [dev newRenderPipelineStateWithDescriptor:d error:&err] : nil;
    if (!p) {
        NSLog(@"%s PSO %@", t.name, err);
        if (reference && !writing)
            fseek(reference, sizeof(Image), SEEK_CUR);
        report(t.name, false);
        return;
    }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:W
                                                                height:W
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto target = [dev newTextureWithDescriptor:td];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto color = pass.colorAttachments[0];
    color.texture = target;
    color.loadAction = MTLLoadActionClear;
    color.storeAction = MTLStoreActionStore;
    color.clearColor = MTLClearColorMake(0, 0, 0, 0);
    constexpr unsigned stride = 256;
    unsigned n = t.quad ? 6 : 4;
    auto factor = [dev newBufferWithLength:5 * stride options:MTLResourceStorageModeShared];
    memset(factor.contents, 0, factor.length);
    for (unsigned inst = 0; inst < 4; inst++)
        for (unsigned i = 0; i < 7; i++) {
            auto v = (__fp16 *)((uint8_t *)factor.contents + stride + inst * stride) + i * n;
            for (unsigned j = 0; j < n; j++)
                v[j] = (t.flags & Multi) ? float(1 + (i + 2 * inst) % 7) : t.factors[j];
        }
    if (t.flags & Batch) {
        // The largest factor is in the last lane of the second iteration.
        auto v = (__fp16 *)((uint8_t *)factor.contents + stride);
        for (unsigned i = 0; i < 64; i++)
            for (unsigned j = 0; j < n; j++)
                v[i * n + j] = i == 63 ? 6 : 2;
    }
    uint32_t indices[] = {0, 0, 5, 4, 0};
    auto idx = [dev newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
    auto cb = [queue commandBuffer];
    id<MTLBuffer> indirect = nil;
    bool multi = t.flags & Multi, remap = t.flags & Remap;
    const unsigned patches = t.flags & Batch ? 64 : (multi ? 2 : 1);
    if (t.flags & Compute) {
        auto generator = library(@"#include <metal_stdlib>\nusing namespace metal;"
                                  "kernel void fill(device half *h [[buffer(0)]], device uint *args "
                                  "[[buffer(1)]],uint i [[thread_position_in_grid]]){"
                                  "h[i]=half(2+(i%5));if(i==0){args[0]=2;args[1]=2;args[2]=1;args[3]=2;}}");
        auto fn = [generator newFunctionWithName:@"fill"];
        auto pipe = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!pipe) {
            NSLog(@"factor generator %@", err);
            if (reference && !writing)
                fseek(reference, sizeof(Image), SEEK_CUR);
            report(t.name, false);
            return;
        }
        indirect = [dev newBufferWithLength:128 options:MTLResourceStorageModePrivate];
        factor = [dev newBufferWithLength:5 * stride options:MTLResourceStorageModePrivate];
        auto ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:pipe];
        [ce setBuffer:factor offset:stride atIndex:0];
        [ce setBuffer:indirect offset:32 atIndex:1];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [ce endEncoding];
    } else if ((t.flags & Indirect) && !(t.flags & Recorded)) {
        // GPU-written arguments at a nonzero offset in a private resource.
        MTLDrawPatchIndirectArguments args = {(t.flags & Empty) ? 0u : patches, multi ? 2u : 1u, multi ? 1u : 0u,
                                              multi ? 2u : 0u};
        auto src = [dev newBufferWithBytes:&args length:sizeof(args) options:MTLResourceStorageModeShared];
        indirect = [dev newBufferWithLength:128 options:MTLResourceStorageModePrivate];
        auto blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:0 toBuffer:indirect destinationOffset:32 size:sizeof(args)];
        [blit endEncoding];
    }
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [e setTessellationFactorBuffer:factor offset:stride instanceStride:(t.flags & Strided) ? stride : 0];
    if (t.flags & Cull) {
        [e setFrontFacingWinding:MTLWindingCounterClockwise];
        [e setCullMode:MTLCullModeBack];
    }
    if (t.flags & Scale)
        [e setTessellationFactorScale:0.5f];
    if (t.flags & Top)
        for (unsigned i = 28; i <= 30; i++) {
            unsigned a = i - 27;
            [e setVertexBytes:&a length:4 atIndex:i];
        }
    id<MTLBuffer> cpIndex = t.flags & Points ? bindPoints(e, t.flags) : nil;
    unsigned count = (t.flags & Dynamic) ? 5 : (t.quad ? 4 : 3);
    if (t.flags & Recorded) {
        auto desc = [MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes = cpIndex ? MTLIndirectCommandTypeDrawIndexedPatches : MTLIndirectCommandTypeDrawPatches;
        desc.inheritPipelineState = YES;
        desc.inheritBuffers = YES;
        auto list = [dev newIndirectCommandBufferWithDescriptor:desc
                                                maxCommandCount:4
                                                        options:MTLResourceStorageModeShared];
        auto cmd = [list indirectRenderCommandAtIndex:2];
        [e useResource:factor usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        if (remap)
            [e useResource:idx usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        if (cpIndex)
            [e useResource:cpIndex usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        if (cpIndex)
            [cmd drawIndexedPatches:count
                                            patchStart:multi ? 1 : 0
                                            patchCount:patches
                                      patchIndexBuffer:remap ? idx : nil
                                patchIndexBufferOffset:remap ? 4 : 0
                               controlPointIndexBuffer:cpIndex
                         controlPointIndexBufferOffset:8
                                         instanceCount:multi ? 2 : 1
                                          baseInstance:multi ? 2 : 0
                              tessellationFactorBuffer:factor
                        tessellationFactorBufferOffset:stride
                tessellationFactorBufferInstanceStride:0];
        else
            [cmd drawPatches:count
                                            patchStart:multi ? 1 : 0
                                            patchCount:patches
                                      patchIndexBuffer:remap ? idx : nil
                                patchIndexBufferOffset:remap ? 4 : 0
                                         instanceCount:multi ? 2 : 1
                                          baseInstance:multi ? 2 : 0
                              tessellationFactorBuffer:factor
                        tessellationFactorBufferOffset:stride
                tessellationFactorBufferInstanceStride:0];
        if (t.flags & Indirect) {
            MTLIndirectCommandBufferExecutionRange range = {2, 1};
            auto buf = [dev newBufferWithBytes:&range length:sizeof(range) options:MTLResourceStorageModeShared];
            [e executeCommandsInBuffer:list indirectBuffer:buf indirectBufferOffset:0];
        } else
            [e executeCommandsInBuffer:list withRange:NSMakeRange(1, 2)];
    } else if (t.flags & Repeat) {
        [e drawPatches:count
                        patchStart:0
                        patchCount:1
                  patchIndexBuffer:nil
            patchIndexBufferOffset:0
                     instanceCount:1
                      baseInstance:2];
        [e drawPatches:count
                  patchIndexBuffer:nil
            patchIndexBufferOffset:0
                    indirectBuffer:indirect
              indirectBufferOffset:32];
        [e drawPatches:count
                        patchStart:3
                        patchCount:1
                  patchIndexBuffer:nil
            patchIndexBufferOffset:0
                     instanceCount:1
                      baseInstance:2];
    }
    if (indirect && cpIndex)
        [e drawIndexedPatches:count
                         patchIndexBuffer:remap ? idx : nil
                   patchIndexBufferOffset:remap ? 4 : 0
                  controlPointIndexBuffer:cpIndex
            controlPointIndexBufferOffset:8
                           indirectBuffer:indirect
                     indirectBufferOffset:32];
    else if (indirect)
        [e drawPatches:count
                  patchIndexBuffer:remap ? idx : nil
            patchIndexBufferOffset:remap ? 4 : 0
                    indirectBuffer:indirect
              indirectBufferOffset:32];
    else if (cpIndex)
        [e drawIndexedPatches:count
                               patchStart:multi ? 1 : 0
                               patchCount:patches
                         patchIndexBuffer:remap ? idx : nil
                   patchIndexBufferOffset:remap ? 4 : 0
                  controlPointIndexBuffer:cpIndex
            controlPointIndexBufferOffset:8
                            instanceCount:multi ? 2 : 1
                             baseInstance:multi ? 2 : 0];
    else
        [e drawPatches:count
                        patchStart:multi ? 1 : 0
                        patchCount:patches
                  patchIndexBuffer:remap ? idx : nil
            patchIndexBufferOffset:remap ? 4 : 0
                     instanceCount:multi ? 2 : 1
                      baseInstance:multi ? 2 : 0];
    [e endEncoding];
    Image im = {};
    bool ok = done(cb);
    if (ok)
        [target getBytes:im.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, W) mipmapLevel:0];
    report(t.name, compare(t, im) && ok);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        if (!dev)
            return 2;
        if (argc != 1 && (argc != 3 || (strcmp(argv[1], "check") && strcmp(argv[1], "write")))) {
            fprintf(stderr, "usage: %s [write|check reference.rgba]\n", argv[0]);
            return 2;
        }
        if (argc == 3) {
            writing = !strcmp(argv[1], "write");
            reference = fopen(argv[2], writing ? "wb" : "rb");
            if (!reference)
                return 2;
        }
        constexpr auto I = MTLTessellationPartitionModeInteger, P = MTLTessellationPartitionModePow2,
                       O = MTLTessellationPartitionModeFractionalOdd,
                       E = MTLTessellationPartitionModeFractionalEven;
        const Case cases[] = {
            {"icb-quad", 1, I, {4, 4, 4, 4, 4, 4}, Recorded},
            {"icb-tri16", 0, I, {4, 4, 4, 4}, Recorded | Points | Index16},
            {"icb-quad-range", 1, P, {0}, Recorded | Indirect | Multi | Remap},
            {"icb-tri32-range", 0, I, {0}, Recorded | Indirect | Points | Multi | Remap | Index32},
            {"quad", 1, I, {4, 4, 4, 4, 4, 4}},
            {"tri", 0, I, {4, 4, 4, 4}},
            {"quad-8", 1, I, {8, 8, 8, 8, 8, 8}},
            {"tri-8", 0, I, {8, 8, 8, 8}},
            {"quad-slots", 1, I, {3, 3, 3, 3, 3, 3}, Top},
            {"quad-multi", 1, I, {0}, Multi},
            {"quad-index", 1, I, {0}, Multi | Remap},
            {"tri-instance", 0, I, {0}, Multi | Strided, MTLTessellationFactorStepFunctionPerInstance},
            {"quad-combined",
             1,
             I,
             {0},
             Multi | Strided | Remap,
             MTLTessellationFactorStepFunctionPerPatchAndPerInstance},
            {"tri-constant", 0, I, {0}, Multi | Remap, MTLTessellationFactorStepFunctionConstant},
            {"quad-scale", 1, I, {6, 6, 6, 6, 6, 6}, Scale},
            {"quad-mixed", 1, I, {1, 3, 2, 7, 6, 3}},
            {"tri-mixed", 0, I, {2, 3, 6, 5}},
            {"quad-thin", 1, I, {8, 1, 6, 2, 1, 3}},
            {"tri-thin", 0, I, {2, 6, 1, 1}},
            {"quad-interior", 1, I, {1, 1, 1, 1, 6, 8}},
            {"tri-interior", 0, I, {1, 1, 1, 8}},
            {"quad-pow2", 1, P, {2.5, 4.5, 1.5, 2.5, 3, 5}},
            {"quad-frac-odd", 1, O, {2.25, 1, 3, 6.5, 4, 3.75}},
            {"tri-frac-odd", 0, O, {1, 5, 2.5, 5.5}},
            {"quad-frac-even", 1, E, {3.5, 6.75, 1, 4, 7.5, 3.5}},
            {"tri-frac-even", 0, E, {7, 4, 5.5, 3.25}},
            {"quad-edge-zero", 1, I, {2, 4, 0, 8, 3, 2}, Blank},
            {"tri-edge-neg", 0, I, {3, -1, 4, 1}, Blank},
            {"tri-in-zero", 0, I, {3, 4, 1, 0}},
            {"quad-in-zero", 1, I, {3, 5, 1, 2, 0, 0}},
            {"quad-odd-one", 1, O, {1, 1, 1, 1, 1, 1}},
            {"tri-odd-one", 0, O, {1, 1, 1, 1}},
            {"quad-odd-low", 1, O, {1, 1.125, 1, 1, 1, 1}},
            {"tri-odd-low", 0, O, {1, 1, 1, 1.125}},
            {"tri-odd-cap", 0, O, {12, 8, 9, 8}},
            {"quad-odd-cap", 1, O, {7.5, 7, 10, 8, 8, 8}},
            {"tri-cull", 0, I, {1, 3, 2, 4}, Cull},
            {"quad-cull", 1, I, {1, 3, 2, 4, 6, 4}, Cull},
            {"tri-cw", 0, I, {1, 3, 2, 4}, Cull | CW | Blank},
            {"quad-cw", 1, I, {1, 3, 2, 4, 6, 4}, Cull | CW | Blank},
            {"tri-int64", 0, I, {64, 64, 64, 64}, Large},
            {"quad-int64", 1, I, {64, 64, 64, 64, 64, 64}, Large},
            {"tri-mix64", 0, P, {3, 48, 12, 32}, Large},
            {"quad-mix64", 1, P, {1, 4, 33, 64, 40, 3}, Large},
            {"tri-odd64", 0, O, {1, 15.625, 34.125, 29.5}, Large},
            {"quad-odd64", 1, O, {13.25, 64, 3.5, 31, 15.5, 43.5}, Large},
            {"tri-even64", 0, E, {4.75, 51, 1, 62.5}, Large},
            {"quad-even64", 1, E, {1, 64, 24.5, 2, 14.5, 63.5}, Large},
            {"quad-unit-cull", 1, I, {1, 1, 1, 1, 1, 1}, Cull},
            {"tri-unit-cull", 0, I, {1, 1, 1, 1}, Cull},
            {"quad-frac-cull", 1, O, {3.5, 4, 7, 6, 3.5, 4.5}, Cull},
            {"tri-frac-cull", 0, O, {1, 2, 5, 7}, Cull},
            {"tri-even-cull", 0, E, {7, 5.25, 6.5, 1.25}, Cull},
            {"quad-even-cull", 1, E, {6.25, 3.5, 0.5, 1, 5.5, 2}, Cull},
            {"tri-capped", 0, P, {32, 6, 5, 1}, Cull},
            {"quad-capped", 1, P, {32, 2.5, 8, 6, 3, 1}, Cull},
            {"tri-min", 0, I, {0.25, 1.5, 0.5, 2}, Scale},
            {"quad-min", 1, I, {0.5, 0.5, 5.5, 2.125, 3.25, 1}, Scale},
            {"tri-near", 0, O, {1.03125, 1.5, 3.0625, 1}, Cull},
            {"quad-near", 1, O, {1.03125, 1.5, 2, 2.0625, 3.0625, 1}, Cull},
            {"tri-cull64", 0, I, {3, 23.5, 17, 1}, Large | Cull},
            {"quad-cull64", 1, I, {1, 4, 16, 55, 24, 4}, Large | Cull},
            {"tri-point", 0, I, {2, 3, 2, 4}, Points},
            {"quad-point", 1, E, {2.5, 3, 7, 1, 4, 5}, Points},
            {"tri-point-one", 0, I, {4, 4, 4, 4}, Points | Single},
            {"tri-point16", 0, I, {4, 4, 4, 4}, Points | Index16},
            {"quad-point32", 1, I, {4, 4, 4, 4, 4, 4}, Points | Index32},
            {"tri-point-multi", 0, I, {0}, Points | Multi | Remap},
            {"quad-point-multi", 1, O, {0}, Points | Multi | Remap},
            {"tri-point-multi32", 0, P, {0}, Points | Multi | Remap | Index32},
            {"quad-point-multi16", 1, I, {0}, Points | Multi | Remap | Index16},
            {"tri-point-dynamic", 0, I, {0}, Points | Dynamic | Multi},
            {"quad-point-dynamic", 1, I, {0}, Points | Dynamic | Index16 | Multi | Remap},
            {"tri-indirect", 0, I, {3, 4, 1, 2}, Indirect},
            {"quad-indirect", 1, E, {3.5, 4.75, 2.5, 1, 8, 3.75}, Indirect},
            {"tri-indirect16", 0, O, {0}, Indirect | Index16 | Multi | Remap | Points},
            {"quad-indirect32", 1, I, {0}, Indirect | Index32 | Multi | Remap | Points | Dynamic},
            {"quad-ind-instance",
             1,
             I,
             {0},
             Indirect | Multi | Remap | Strided,
             MTLTessellationFactorStepFunctionPerPatchAndPerInstance},
            {"quad-ind-empty", 1, P, {5, 5, 5, 5, 5, 5}, Indirect | Empty | Blank},
            {"tri-ind-cull", 0, P, {4, 4, 0, 3}, Indirect | Blank},
            {"tri-low64", 0, I, {1, 1, 1, 1}, Large | Indirect},
            {"quad-low64", 1, P, {1, 2, 3.5, 1, 1, 1}, Large},
            {"tri-multi64", 0, O, {0}, Large | Multi | Strided, MTLTessellationFactorStepFunctionPerInstance},
            {"quad-multi64",
             1,
             E,
             {0},
             Large | Multi | Remap | Strided | Index16 | Points,
             MTLTessellationFactorStepFunctionPerPatchAndPerInstance},
            {"quad-repeat", 1, I, {0}, Indirect | Repeat | Multi | Remap},
            {"tri-repeat", 0, I, {0}, Indirect | Repeat | Multi | Remap | Large},
            {"quad-cs-ind", 1, P, {0}, Compute | Multi | Remap | Large},
            {"tri-cs-ind32", 0, I, {0}, Compute | Multi | Remap | Points | Index32},
            {"quad-64-patches", 1, P, {0}, Batch | Large},
            {"tri-64-patches", 0, E, {0}, Batch | Large | Indirect},
            {"tri-high-ind", 0, I, {64, 64, 64, 64}, Large | Indirect | Cull},
            {"quad-high-ind", 1, O, {7, 3.75, 59.5, 4, 39, 3}, Large | Indirect | Cull},
            {"quad-scale-ind", 1, O, {3.25, 2.25, 7.5, 4, 5.5, 6.5}, Scale | Indirect | Cull}};
        for (auto &t : cases)
            @autoreleasepool {
                render(t);
            }
        if (reference) {
            if (!writing && (fgetc(reference) != EOF || ferror(reference)))
                failures++;
            if (fclose(reference))
                failures++;
        }
        printf("%zu cases, %d failures\n", sizeof(cases) / sizeof(Case), failures);
        return failures ? 1 : 0;
    }
}
