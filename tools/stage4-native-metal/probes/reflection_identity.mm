// SPDX-License-Identifier: MIT
// Functions that compile to the same code must keep their own reflection. Each case builds several
// pipelines in one process whose shaders differ only in argument names, argument indices or struct member
// names, checks what each pipeline reports and runs it with distinct data in every slot.
// Run: nm.py run reflection_identity
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static int failures;

static std::string describe(NSArray<id<MTLBinding>> *bindings) {
    std::vector<std::string> out;
    for (id<MTLBinding> b in bindings) {
        std::string s = std::string(b.name.UTF8String) + "@" + std::to_string(b.index);
        if (b.type == MTLBindingTypeBuffer && ((id<MTLBufferBinding>)b).bufferStructType)
            for (MTLStructMember *m in ((id<MTLBufferBinding>)b).bufferStructType.members)
                s += std::string(".") + m.name.UTF8String;
        out.push_back(s);
    }
    std::sort(out.begin(), out.end());
    std::string s;
    for (auto &o : out)
        s += (s.empty() ? "" : " ") + o;
    return s;
}

static void check(const char *name, const std::string &got, const std::string &want) {
    const bool ok = got == want;
    failures += !ok;
    printf("%s %s: %s", ok ? "ok  " : "FAIL", name, got.c_str());
    if (!ok)
        printf(" (want %s)", want.c_str());
    printf("\n");
}

static id<MTLLibrary> library(NSString *source) {
    NSError *error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[@"#include <metal_stdlib>\nusing namespace metal;\n"
                                                       stringByAppendingString:source]
                                           options:nil
                                             error:&error];
    if (!lib) {
        printf("FAIL library: %s\n", error.localizedDescription.UTF8String);
        exit(1);
    }
    return lib;
}

// Buffer N holds 100 * (N + 1), threadgroup slot N has 16 bytes, texture N holds N + 1.
// Every kernel writes one uint into the buffer at index 0.
static void compute(const char *name, NSString *kernelName, NSString *source, const std::string &want,
                    uint32_t expected) {
    NSError *error = nil;
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = [library(source) newFunctionWithName:kernelName];
    MTLComputePipelineReflection *r = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:d
                                                                       options:MTLPipelineOptionBindingInfo |
                                                                               MTLPipelineOptionBufferTypeInfo
                                                                    reflection:&r
                                                                         error:&error];
    if (!p) {
        check(name, error.localizedDescription.UTF8String, want);
        return;
    }
    check(name, describe(r.bindings), want);

    id<MTLBuffer> buffers[5];
    for (uint32_t i = 0; i < 5; ++i) {
        buffers[i] = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        uint32_t *words = (uint32_t *)buffers[i].contents;
        for (int w = 0; w < 64; ++w)
            words[w] = i ? 100 * (i + 1) : 0;
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    for (uint32_t i = 0; i < 5; ++i)
        [e setBuffer:buffers[i] offset:0 atIndex:i];
    for (uint32_t i = 0; i < 5; ++i) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                     width:1
                                                                                    height:1
                                                                                 mipmapped:NO];
        id<MTLTexture> t = [dev newTextureWithDescriptor:td];
        uint32_t value = i + 1;
        [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&value bytesPerRow:4];
        [e setTexture:t atIndex:i];
        [e setThreadgroupMemoryLength:16 atIndex:i];
    }
    [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(name, std::to_string(*(uint32_t *)buffers[0].contents), std::to_string(expected));
}

static void render(const char *name, NSString *source, const std::string &want, uint32_t expected) {
    NSError *error = nil;
    id<MTLLibrary> lib = library(source);
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"v"];
    d.fragmentFunction = [lib newFunctionWithName:@"f"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
    MTLRenderPipelineReflection *r = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d
                                                                     options:MTLPipelineOptionBindingInfo |
                                                                             MTLPipelineOptionBufferTypeInfo
                                                                  reflection:&r
                                                                       error:&error];
    if (!p) {
        check(name, error.localizedDescription.UTF8String, want);
        return;
    }
    check(name, describe(r.vertexBindings) + " | " + describe(r.fragmentBindings), want);

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                 width:4
                                                                                height:4
                                                                             mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> target = [dev newTextureWithDescriptor:td];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    for (uint32_t i = 0; i < 5; ++i) {
        const uint32_t value = 100 * (i + 1);
        [e setVertexBytes:&value length:4 atIndex:i];
        [e setFragmentBytes:&value length:4 atIndex:i];
    }
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    uint32_t pixel = 0;
    [target getBytes:&pixel bytesPerRow:4 fromRegion:MTLRegionMake2D(1, 1, 1, 1) mipmapLevel:0];
    check(name, std::to_string(pixel), std::to_string(expected));
}

int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];

        compute("names 1", @"k",
                @"kernel void k(device uint *first [[buffer(0)]], constant uint &one [[buffer(1)]]) "
                 "{ first[0] = one + 1; }",
                "first@0 one@1", 201);
        compute("names 2", @"k",
                @"kernel void k(device uint *second [[buffer(0)]], constant uint &two [[buffer(1)]]) "
                 "{ second[0] = two + 1; }",
                "second@0 two@1", 201);
        compute("function names", @"other",
                @"kernel void other(device uint *out [[buffer(0)]], constant uint &in [[buffer(1)]]) "
                 "{ out[0] = in + 1; }",
                "in@1 out@0", 201);

        // An argument the code does not read: only its index differs, the code is the same.
        compute("unused at 3", @"k",
                @"kernel void k(device uint *o [[buffer(0)]], const device uint *a [[buffer(3)]]) { o[0] = 7; }",
                "a@3 o@0", 7);
        compute("unused at 1", @"k",
                @"kernel void k(device uint *o [[buffer(0)]], const device uint *a [[buffer(1)]]) { o[0] = 7; }",
                "a@1 o@0", 7);

        // The same source shape with a read argument: a wrong binding would change the output.
        for (uint32_t i : {3u, 1u, 4u}) {
            compute("constant", @"k",
                    [NSString stringWithFormat:
                        @"kernel void k(device uint *o [[buffer(0)]], constant uint &a [[buffer(%u)]]) { o[0] = a; }", i],
                    "a@" + std::to_string(i) + " o@0", 100 * (i + 1));
            compute("device", @"k",
                    [NSString stringWithFormat:
                        @"kernel void k(device uint *o [[buffer(0)]], const device uint *a [[buffer(%u)]]) "
                         "{ o[0] = a[1]; }", i],
                    "a@" + std::to_string(i) + " o@0", 100 * (i + 1));
            compute("texture", @"k",
                    [NSString stringWithFormat:
                        @"kernel void k(device uint *o [[buffer(0)]], texture2d<uint> t [[texture(%u)]]) "
                         "{ o[0] = t.read(uint2(0)).x; }", i],
                    "o@0 t@" + std::to_string(i), i + 1);
            compute("threadgroup", @"k",
                    [NSString stringWithFormat:
                        @"kernel void k(device uint *o [[buffer(0)]], threadgroup uint *g [[threadgroup(%u)]]) "
                         "{ g[0] = 5; threadgroup_barrier(mem_flags::mem_threadgroup); o[0] = g[0]; }", i],
                    "g@" + std::to_string(i) + " o@0", 5);
        }

        for (NSString *member in @[ @"left", @"right" ])
            compute("struct member", @"k",
                    [NSString stringWithFormat:
                        @"struct S { uint %@; }; kernel void k(device uint *o [[buffer(0)]], "
                         "constant S &s [[buffer(2)]]) { o[0] = s.%@; }", member, member],
                    std::string("o@0 s@2.") + member.UTF8String, 300);

        NSString *vertex = @"vertex float4 v(uint i [[vertex_id]]%@) "
                            "{ float2 p[] = {float2(-1,-1), float2(3,-1), float2(-1,3)}; return float4(p[i], 0, 1); }\n";
        const struct { const char *first, *second; unsigned index; } draws[] = {
            {"colour", "unused", 3}, {"ink", "spare", 1},
        };
        for (auto &c : draws)
            render("render", [NSString stringWithFormat:@"%@fragment uint f(constant uint &%s [[buffer(0)]], "
                                                         "const device uint *%s [[buffer(%u)]]) { return %s; }",
                              [NSString stringWithFormat:vertex, @""], c.first, c.second, c.index, c.first],
                   std::string(" | ") + c.first + "@0 " + c.second + "@" + std::to_string(c.index), 100);

        printf("%s: reflection_identity, %d failures\n", failures ? "FAIL" : "PASS", failures);
    }
    return failures != 0;
}
