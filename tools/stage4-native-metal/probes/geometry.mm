// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal geometry.mm -o geometry
// ./geometry write apple.bin on the reference Mac, ./geometry check apple.bin on X1E.
// No options runs the analytic tests and prints the current device capabilities.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <objc/message.h>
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
static void inputs() {
    auto lib = library(@"#include <metal_stdlib>\nusing namespace metal;\n"
                        "struct Vertex {float3 p [[attribute(0)]];};"
                        "kernel void collect(Vertex v [[stage_in]], device float4* out [[buffer(0)]], uint2 pos "
                        "[[thread_position_in_grid]]) {"
                        "  out[pos.x] = float4(v.p, 1.0f); }");
    auto fn = [lib newFunctionWithName:@"collect"];
    if (!fn) {
        report("stage-in function", false);
        return;
    }
    for (int mode = 0; mode < 4; mode++) {
        @autoreleasepool {
            bool half = (mode == 1);
            const char *name[] = {"float3", "packed-half3", "float3-padded", "float3-reuse"};
            unsigned bytes = half ? 2 : 4, slot = mode == 1 ? 1 : 10, stride = (mode == 2 ? 5 : 3) * bytes,
                     off = (mode == 2 ? 4 : 0);
            MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
            d.computeFunction = fn;
            auto desc = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
            desc.attributes[0].format = half ? MTLAttributeFormatHalf3 : MTLAttributeFormatFloat3;
            desc.attributes[0].bufferIndex = slot;
            desc.attributes[0].offset = off;
            desc.layouts[slot].stride = stride;
            desc.layouts[slot].stepFunction = MTLStepFunctionThreadPositionInGridX;
            desc.layouts[slot].stepRate = 1;
            d.stageInputDescriptor = desc;
            NSError *error = nil;
            auto pipe = [dev newComputePipelineStateWithDescriptor:d
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&error];
            if (!pipe) {
                NSLog(@"PSO %@", error);
                report(name[mode], false);
                continue;
            }
            constexpr unsigned N = 67;
            auto input = [dev newBufferWithLength:N * stride options:MTLResourceStorageModeShared];
            auto output = [dev newBufferWithLength:(N + 1) * 16 options:MTLResourceStorageModeShared];
            memset(output.contents, 0x77, output.length);
            float *got = (float *)output.contents;
            auto value = [](int i, int j) { return float(3 * i - j * 5 - 17) * 0.25f; };
            for (int i = 0; i < N; i++) {
                char *p = (char *)input.contents + i * stride + off;
                for (int j = 0; j < 3; j++) {
                    if (half)
                        ((__fp16 *)p)[j] = value(i, j);
                    else
                        ((float *)p)[j] = value(i, j);
                }
            }
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:input offset:0 atIndex:slot];
            [enc setBuffer:output offset:0 atIndex:0];
            [enc setStageInRegion:MTLRegionMake1D(0, N)];
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            bool ok = done(cb);
            for (int i = 0; i < N && ok; i++) {
                for (int j = 0; j < 4; j++) {
                    float expected = j == 3 ? 1 : value(i, j);
                    if (got[i * 4 + j] != expected) {
                        printf("row %d lane %d expected %f got %f\n", i, j, expected, got[i * 4 + j]);
                        ok = false;
                        break;
                    }
                }
            }
            for (unsigned i = N * 16; i < output.length; i++)
                if (((uint8_t *)output.contents)[i] != 0x77)
                    ok = false;
            report(name[mode], ok);
        }
    }
}
static void patches(bool quad, bool powersOfTwo) {
    const char *name = powersOfTwo ? "quad-pow2" : quad ? "quad-patch" : "triangle-patch";
    NSString *vs =
        quad ? @"[[patch(quad, 16)]] vertex V vmain(uint pid [[patch_id]], float2 uv [[position_in_patch]]){"
                "  return V{float4(uv*1.6-0.8, 0.5, 1),float3(uv.x*uv.x,uv.y, float(pid))}; }"
             : @"[[patch(triangle, 3)]] vertex V vmain(uint pid [[patch_id]], float3 bc [[position_in_patch]]){"
                "  return V{float4(bc.xy*1.6-0.8, 0.5, 1),float3(bc.x*bc.x,bc.y, float(pid))}; }";
    auto lib = library([NSString
        stringWithFormat:
            @"#include <metal_stdlib>\nusing namespace metal;struct V {float4 pos [[position]];float3 c;};\n %@\n"
             "fragment float4 fmain(V v [[stage_in]]){return float4(v.c,1.);}",
            vs]);
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vmain"];
    d.fragmentFunction = [lib newFunctionWithName:@"fmain"];
    if (!d.vertexFunction || !d.fragmentFunction) {
        report(name, false);
        return;
    }
    printf("%s type=%lu cp=%ld\n", name, (unsigned long)d.vertexFunction.patchType,
           (long)d.vertexFunction.patchControlPointCount);
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.maxTessellationFactor = 8;
    d.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
    d.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatch;
    d.tessellationPartitionMode =
        powersOfTwo ? MTLTessellationPartitionModePow2 : MTLTessellationPartitionModeInteger;
    d.tessellationOutputWindingOrder = MTLWindingCounterClockwise;
    NSError *error = nil;
    auto pipe = [dev newRenderPipelineStateWithDescriptor:d error:&error];
    if (!pipe) {
        NSLog(@"Patch PSO %@", error);
        report(name, false);
        return;
    }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:32
                                                                height:32
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto texture = [dev newTextureWithDescriptor:td];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto target = pass.colorAttachments[0];
    target.texture = texture;
    target.loadAction = MTLLoadActionClear;
    target.storeAction = MTLStoreActionStore;
    target.clearColor = MTLClearColorMake(0, 0, 0, 0);
    auto fLib =
        library(@"#include <metal_stdlib>\nusing namespace metal;"
                 "kernel void factors(device half *out [[buffer(0)]],uint i [[thread_position_in_grid]],constant "
                 "uint2 &p [[buffer(1)]]){out[i]=i>=p.x?half(p.y):0.h;}");
    auto fPipe = [dev newComputePipelineStateWithFunction:[fLib newFunctionWithName:@"factors"] error:&error];
    if (!fPipe) {
        NSLog(@"factors %@", error);
        report(name, false);
        return;
    }
    auto factors = [dev newBufferWithLength:24 options:MTLResourceStorageModePrivate];
    auto cb = [queue commandBuffer];
    auto ce = [cb computeCommandEncoder];
    unsigned args[] = {quad ? 6u : 4u, powersOfTwo ? 3u : 4u};
    [ce setComputePipelineState:fPipe];
    [ce setBuffer:factors offset:0 atIndex:0];
    [ce setBytes:args length:sizeof(args) atIndex:1];
    [ce dispatchThreads:MTLSizeMake(12, 1, 1) threadsPerThreadgroup:MTLSizeMake(12, 1, 1)];
    [ce endEncoding];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipe];
    [e setTessellationFactorBuffer:factors offset:0 instanceStride:0];
    [e drawPatches:quad ? 16 : 3
                    patchStart:0
                    patchCount:2
              patchIndexBuffer:nil
        patchIndexBufferOffset:0
                 instanceCount:1
                  baseInstance:0];
    [e endEncoding];
    if (!done(cb)) {
        report(name, false);
        return;
    }
    unsigned char pixels[32][32][4] = {};
    [texture getBytes:pixels bytesPerRow:32 * 4 fromRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0];
    int bad = 0, lit = 0, delta = 0;
    bool refOk = true;
    if (reference) {
        if (writing)
            refOk = fwrite(pixels, 1, sizeof(pixels), reference) == sizeof(pixels);
        else {
            unsigned char golden[sizeof(pixels)];
            refOk = fread(golden, 1, sizeof(golden), reference) == sizeof(golden);
            if (refOk)
                for (size_t i = 0; i < sizeof(golden); i++) {
                    int diff = std::abs(int(golden[i]) - int(reinterpret_cast<unsigned char *>(pixels)[i]));
                    delta = std::max(delta, diff);
                }
        }
    }
    for (int y = 0; y < 32; y++)
        for (int x = 0; x < 32; x++) {
            float u = (x + 0.5f - 3.2f) / 25.6f, v = (31.5f - y - 3.2f) / 25.6f;
            auto c = pixels[y][x];
            lit += c[3] > 0;

            bool in = u > 0 && u < 1 && v > 0 && v < 1 && (quad || x < y);
            float left = floorf(u * 4) / 4, right = left + .25f;
            float expected = left * left + (right + left) * (u - left);
            // Interpolation of u^2 is piecewise linear. Quad cells are regular,
            // triangle interiors form rings, with a maximum horizontal span 1/3.
            bool validRed = quad ? fabsf(c[0] - 255 * expected) <= 1.5f
                                 : c[0] >= 255 * u * u - 1.5f && c[0] <= 255 * (u * u + 1.f / 36) + 1.5f;
            bad += in ? (!validRed || fabsf(c[1] - 255 * v) > 1.5f || c[2] != 255 || c[3] != 255) : (c[3] != 0);
        }
    printf("lit=%d bad=%d maxChannelDelta=%d\n", lit, bad, delta);
    report(name, bad == 0 && refOk && delta <= 1 && lit == (quad ? 676 : 325) &&
                     d.vertexFunction.patchType == (quad ? MTLPatchTypeQuad : MTLPatchTypeTriangle) &&
                     d.vertexFunction.patchControlPointCount == (quad ? 16 : 3));
}
static void depthBounds() {
    auto lib = library(@"#include <metal_stdlib>\nusing namespace metal;\n"
                        "vertex float4 simple(uint i [[vertex_id]]){float2 p[]={{-1,-1},{3,-1},{-1,3}};return "
                        "float4(p[i],.75,1.);}"
                        "fragment float4 shade(){return float4(1.,0.,0.,1.);}");
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"simple"];
    desc.fragmentFunction = [lib newFunctionWithName:@"shade"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    NSError *error = nil;
    auto pipe = [dev newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipe) {
        NSLog(@"depth bounds PSO %@", error);
        report("depth-bounds", false);
        return;
    }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:32
                                                                height:8
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto texture = [dev newTextureWithDescriptor:td];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto target = pass.colorAttachments[0];
    target.texture = texture;
    target.loadAction = MTLLoadActionClear;
    target.storeAction = MTLStoreActionStore;
    target.clearColor = MTLClearColorMake(0, 0, 0, 0);
    td.pixelFormat = MTLPixelFormatDepth32Float;
    td.storageMode = MTLStorageModePrivate;
    pass.depthAttachment.texture = [dev newTextureWithDescriptor:td];
    pass.depthAttachment.clearDepth = .25;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionDontCare;
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionAlways;
    dd.depthWriteEnabled = NO;
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipe];
    [e setDepthStencilState:[dev newDepthStencilStateWithDescriptor:dd]];
    float bounds[4][2] = {{.5f, 1}, {.25f, .25f}, {0, 0}, {0, 1}};
    for (unsigned i = 0; i < 4; i++) {
        [e setDepthTestMinBound:bounds[i][0] maxBound:bounds[i][1]];
        [e setScissorRect:MTLScissorRect{8 * i, 0, 8, 8}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e endEncoding];
    if (!done(cb)) {
        report("depth-bounds", false);
        return;
    }
    uint32_t pixels[8][32] = {};
    int lit[4] = {};
    [texture getBytes:pixels bytesPerRow:32 * 4 fromRegion:MTLRegionMake2D(0, 0, 32, 8) mipmapLevel:0];
    for (auto &row : pixels)
        for (int x = 0; x < 32; x++)
            lit[x / 8] += row[x] != 0;
    printf("depth %d %d %d %d\n", lit[0], lit[1], lit[2], lit[3]);
    report("depth-bounds", lit[0] == 0 && lit[1] == 64 && lit[2] == 0 && lit[3] == 64);
}
static void byteStream() {
    auto lib = library(@"#include <metal_stdlib>\nusing namespace metal;\n"
                        "kernel void expand(device const uchar *src [[buffer(2)]], device uint *dst [[buffer(0)]], "
                        "uint i [[thread_position_in_grid]]){dst[i]=src[i];}");
    NSError *error = nil;
    auto pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"expand"] error:&error];
    if (!pipe) {
        NSLog(@"byte pipeline %@", error);
        report("byte offsets", false);
        return;
    }
    unsigned char data[256];
    for (unsigned i = 0; i < sizeof(data); i++)
        data[i] = (i * 73u + 9u) & 255u;
    auto src = [dev newBufferWithBytes:data length:sizeof(data) options:MTLResourceStorageModeShared];
    auto dst = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    int offsets[] = {0, 1, 93, 32};
    for (unsigned j = 0; j < 4; j++) {
        [enc setBuffer:src offset:offsets[j] atIndex:2];
        [enc setBuffer:dst offset:j * 256 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc endEncoding];
    bool ok = done(cb);
    auto got = (const uint32_t *)dst.contents;
    for (unsigned j = 0; j < 4 && ok; j++)
        for (unsigned i = 0; i < 64; i++)
            ok &= got[j * 64 + i] == data[offsets[j] + i];
    report("byte offsets", ok);
}
static void packed() {
    auto lib = library(@"#include <metal_stdlib>\nusing namespace metal;\n"
                        "struct V {ushort3 indices [[attribute(6)]]; float4 tint [[attribute(2)]];};"
                        "kernel void unpack(V v [[stage_in]], device float4 *dst [[buffer(0)]], uint i "
                        "[[thread_position_in_grid]]) {"
                        "dst[i*2]=float4(float3(v.indices),1.0f); dst[i*2+1]=v.tint;}");
    NSError *err = nil;
    auto d = [MTLComputePipelineDescriptor new];
    d.computeFunction = [lib newFunctionWithName:@"unpack"];
    auto desc = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
    desc.attributes[6].format = MTLAttributeFormatUShort3;
    desc.attributes[6].bufferIndex = 3;
    desc.attributes[2].format = MTLAttributeFormatUChar4Normalized;
    desc.attributes[2].bufferIndex = 4;
    for (unsigned i : {3, 4}) {
        desc.layouts[i].stride = i == 3 ? 6 : 4;
        desc.layouts[i].stepFunction = MTLStepFunctionThreadPositionInGridX;
        desc.layouts[i].stepRate = 1;
    }
    d.stageInputDescriptor = desc;
    auto pipe = [dev newComputePipelineStateWithDescriptor:d
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
    if (!pipe) {
        NSLog(@"Packed PSO %@", err);
        report("ushort3+unorm8", false);
        return;
    }
    uint16_t idx[32][3];
    uint8_t tint[32][4];
    for (unsigned i = 0; i < 32; i++) {
        for (unsigned j = 0; j < 3; j++)
            idx[i][j] = (i * 1039 + j * 3117 + 32768) & 65535;
        for (unsigned j = 0; j < 4; j++)
            tint[i][j] = (i * 17 + j * 33) & 255;
    }
    auto out = [dev newBufferWithLength:32 * 32 options:MTLResourceStorageModeShared];
    auto ib = [dev newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
    auto tb = [dev newBufferWithBytes:tint length:sizeof(tint) options:MTLResourceStorageModeShared];
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:ib offset:0 atIndex:3];
    [enc setBuffer:tb offset:0 atIndex:4];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc setStageInRegion:MTLRegionMake1D(0, 32)];
    [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    bool ok = done(cb);
    auto got = (const float *)out.contents;
    for (unsigned i = 0; i < 32 && ok; i++) {
        for (unsigned j = 0; j < 3; j++)
            ok &= got[i * 8 + j] == idx[i][j];
        for (unsigned j = 0; j < 4; j++)
            ok &= fabsf(got[i * 8 + 4 + j] - tint[i][j] / 255.0f) < 0.00001f;
    }
    report("ushort3+unorm8", ok);
}

static void features() {
    for (auto key : {"supportsTessellation",
                     "maxTessellationFactor",
                     "supportsIndirectTessellation",
                     "supportsIndirectStageInRegion",
                     "supportsDepthBoundsTesting",
                     "supportsMSAADepthResolve",
                     "supportsMSAADepthResolveFilter",
                     "supportsMSAAStencilResolve",
                     "supportsMSAAStencilResolveFilter",
                     "supportsASTCTextureCompression",
                     "supportsArgumentBuffers",
                     "supportsArgumentBuffersTier2",
                     "supportsIndirectTextures",
                     "supportsIndirectWritableTextures",
                     "supportsBfloat16Buffers",
                     "supportsSIMDGroupMatrix",
                     "supportsTextureCubeArray",
                     "supportsTextureMultifetch",
                     "supportsQueryTextureLOD",
                     "supportsTextureOutOfBoundsReads",
                     "supportsShaderMinLODClamp",
                     "supportsReadWriteTextureCubeArguments",
                     "supportsNonZeroTextureWriteLOD",
                     "supportsWritableArrayOfTextures",
                     "supportsRenderTextureWrites",
                     "supportsDynamicControlPointCount",
                     "supportsProgrammableSamplePositions",
                     "supportsASTCHDRTextureCompression",
                     "supportsFunctionPointers",
                     "supportsFunctionPointersFromRender",
                     "supportsMeshShaders",
                     "supportsTileShaders",
                     "supportsRasterOrderGroups",
                     "supportsShaderBarycentricCoordinates",
                     "supportsPullModelInterpolation",
                     "supportsRaytracing",
                     "supportsDynamicLibraries",
                     "supportsRenderDynamicLibraries",
                     "supportsVertexAmplification",
                     "supportsSparseTextures",
                     "supportsBinaryArchives",
                     "supportsGFXIndirectCommandBuffers",
                     "supportsCMPIndirectCommandBuffers",
                     "supportsVariableRateRasterization",
                     "supportsMTL4CommandQueue"}) {
        SEL s = sel_registerName(key);
        if (![dev respondsToSelector:s]) {
            printf("%s=n/a\n", key);
            continue;
        }
        NSUInteger v = strcmp(key, "maxTessellationFactor") == 0 ? ((NSUInteger (*)(id, SEL))objc_msgSend)(dev, s)
                                                                 : ((BOOL (*)(id, SEL))objc_msgSend)(dev, s);
        printf("%s=%lu\n", key, (unsigned long)v);
    }
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc == 3 && (!strcmp(argv[1], "write") || !strcmp(argv[1], "check"))) {
            writing = !strcmp(argv[1], "write");
            reference = fopen(argv[2], writing ? "wb" : "rb");
            if (!reference) {
                perror(argv[2]);
                return 2;
            }
        } else if (argc != 1) {
            fprintf(stderr, "usage: geometry [write|check reference.bin]\n");
            return 2;
        }
        dev = MTLCreateSystemDefaultDevice();
        if (!dev)
            return 2;
        printf("GPU %s\n", dev.name.UTF8String);
        queue = [dev newCommandQueue];
        features();
        inputs();
        byteStream();
        packed();
        patches(false, false);
        patches(true, false);
        patches(true, true);
        SEL sel = sel_registerName("supportsDepthBoundsTesting");
        if ([dev respondsToSelector:sel] && ((BOOL (*)(id, SEL))objc_msgSend)(dev, sel))
            depthBounds();
        else
            puts("SKIP depth-bounds");
        if (reference) {
            if (!writing && fgetc(reference) != EOF)
                report("reference length", false);
            if (fclose(reference))
                return 2;
        }
        return failures ? 1 : 0;
    }
}
