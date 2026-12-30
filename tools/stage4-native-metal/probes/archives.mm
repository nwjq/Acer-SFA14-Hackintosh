// SPDX-License-Identifier: MIT
// Call once with "store" and again with "load" in another process.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
[[stitchable]] uint times19(uint i){return 19*i;}
[[stitchable]] uint plus3(uint i){return i+3;}
constant uint multiplier [[function_constant(3)]];
[[visible]] uint rule(uint i){return multiplier*i+3;}
[[visible]] uint absent(uint i){return i;}
kernel void apply(visible_function_table<uint(uint)> t [[buffer(1)]],device uint *out [[buffer(0)]],
                  uint i [[thread_position_in_grid]]) {out[i]=t[0](i);}
kernel void writeA(device uint *out [[buffer(0)]],uint i [[thread_position_in_grid]]) {out[i]=19*i+3;}
kernel void writeB(device uint *out [[buffer(0)]],uint i [[thread_position_in_grid]]) {out[i]=5*i+21;}
vertex float4 tri(uint i [[vertex_id]]) {
    float2 xy=float2((i<<1)&2,i&2)*2.0f-1.0f;
    return float4(xy,0,1);
}
fragment uint value(float4 pos [[position]]) {return uint(pos.x)+uint(pos.y)*16+17;}
fragment uint other(float4 pos [[position]]) {return uint(pos.x)+uint(pos.y)*16+11;}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib;
static unsigned passed, failed;
static void check(bool ok, const char *test, NSError *err = nil) {
    if (ok)
        ++passed;
    else {
        ++failed;
        NSLog(@"FAIL %s %@", test, err);
    }
}
static bool submit(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}
static bool dispatch(id<MTLComputePipelineState> p, bool second, id<MTLFunction> rule = nil) {
    auto out = [dev newBufferWithLength:128 * 4 options:MTLResourceStorageModeShared];
    if (!p || !out.contents)
        return false;
    memset(out.contents, 0xcd, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    if (rule) {
        auto d = [MTLVisibleFunctionTableDescriptor new];
        d.functionCount = 1;
        auto v = [p newVisibleFunctionTableWithDescriptor:d];
        auto f = [p functionHandleWithFunction:rule];
        if (!v || !f)
            return false;
        [v setFunction:f atIndex:0];
        [e setVisibleFunctionTable:v atBufferIndex:1];
    }
    [e setBuffer:out offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    if (!submit(cb))
        return false;
    auto ptr = (uint32_t *)out.contents;
    for (unsigned i = 0; i < 128; i++)
        if (ptr[i] != (second ? 5 * i + 21 : 19 * i + 3))
            return false;
    return true;
}
static bool draw(id<MTLRenderPipelineState> p, bool second) {
    if (!p)
        return false;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:16
                                                                height:8
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto color = [dev newTextureWithDescriptor:td];
    if (!color)
        return false;
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = color;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    if (!submit(cb))
        return false;
    uint32_t pixels[128] = {};
    [color getBytes:pixels bytesPerRow:64 fromRegion:MTLRegionMake2D(0, 0, 16, 8) mipmapLevel:0];
    for (unsigned i = 0; i < 128; i++)
        if (pixels[i] != i + (second ? 11 : 17))
            return false;
    return true;
}

static MTLStitchedLibraryDescriptor *graph(NSString *name) {
    auto a = [lib newFunctionWithName:@"times19"], b = [lib newFunctionWithName:@"plus3"];
    if (!a || !b)
        return nil;
    auto input = [[MTLFunctionStitchingInputNode alloc] initWithArgumentIndex:0];
    auto multiply = [[MTLFunctionStitchingFunctionNode alloc] initWithName:a.name
                                                                 arguments:@[ input ]
                                                       controlDependencies:@[]];
    auto plus = [[MTLFunctionStitchingFunctionNode alloc] initWithName:b.name
                                                             arguments:@[ multiply ]
                                                   controlDependencies:@[]];
    auto g = [[MTLFunctionStitchingGraph alloc] initWithFunctionName:name
                                                               nodes:@[ multiply, plus ]
                                                          outputNode:plus
                                                          attributes:@[]];
    auto d = [MTLStitchedLibraryDescriptor new];
    d.functionGraphs = @[ g ];
    d.functions = @[ a, b ];
    return d;
}

static bool stitched(id<MTLBinaryArchive> archive, bool store) {
    NSError *error = nil;
    auto d = graph(@"joined");
    if (!d)
        return false;
    if (store)
        check([archive addLibraryWithDescriptor:d error:&error], "add stitched", error);
    else {
        d.binaryArchives = @[ archive ];
        d.options = MTLStitchedLibraryOptionFailOnBinaryArchiveMiss;
    }
    auto l = [dev newLibraryWithStitchedDescriptor:d error:&error];
    if (!l) {
        NSLog(@"stitch %@", error);
        return false;
    }
    auto f = [l newFunctionWithName:@"joined"];
    if (!f)
        return false;
    auto desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = [lib newFunctionWithName:@"apply"];
    auto links = [MTLLinkedFunctions new];
    links.functions = @[ f ];
    desc.linkedFunctions = links;
    if (store)
        check([archive addComputePipelineFunctionsWithDescriptor:desc error:&error], "add stitched pipeline",
              error);
    else {
        desc.binaryArchives = @[ archive ];
        auto p = [dev newComputePipelineStateWithDescriptor:desc
                                                    options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                 reflection:nil
                                                      error:&error];
        check(dispatch(p, false, f), "stitched dispatch", error);
        auto missing = graph(@"absentGraph");
        missing.binaryArchives = @[ archive ];
        missing.options = MTLStitchedLibraryOptionFailOnBinaryArchiveMiss;
        error = nil;
        auto miss = [dev newLibraryWithStitchedDescriptor:missing error:&error];
        check(!miss && error != nil, "stitched miss", error);
    }
    return true;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 || (strcmp(argv[1], "store") && strcmp(argv[1], "load") && strcmp(argv[1], "strict")))
            return 2;
        bool save = !strcmp(argv[1], "store");
        NSString *prefix = @(argv[2]);
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!lib || !q) {
            NSLog(@"setup %@", err);
            return 3;
        }
        auto cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = [lib newFunctionWithName:@"writeA"];
        auto rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = [lib newFunctionWithName:@"tri"];
        rd.fragmentFunction = [lib newFunctionWithName:@"value"];
        rd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
        auto cs = [NSURL fileURLWithPath:[prefix stringByAppendingString:@".cs"]];
        auto rs = [NSURL fileURLWithPath:[prefix stringByAppendingString:@".rs"]];
        auto spec = [MTLBinaryArchiveDescriptor new];
        if (!save)
            spec.url = cs;
        auto a = [dev newBinaryArchiveWithDescriptor:spec error:&err];
        if (!a) {
            NSLog(@"compute archive %@", err);
            return 4;
        }
        if (!save)
            spec.url = rs;
        auto b = [dev newBinaryArchiveWithDescriptor:spec error:&err];
        if (!b) {
            NSLog(@"render archive %@", err);
            return 5;
        }
        if (!stitched(b, save))
            return 9;
        auto strict = MTLPipelineOptionFailOnBinaryArchiveMiss;
        auto fd = [MTLFunctionDescriptor functionDescriptor];
        fd.name = @"rule";
        fd.options = MTLFunctionOptionCompileToBinary;
        uint32_t k = 19;
        auto values = [MTLFunctionConstantValues new];
        [values setConstantValue:&k type:MTLDataTypeUInt atIndex:3];
        fd.constantValues = values;
        auto ad = [MTLComputePipelineDescriptor new];
        ad.computeFunction = [lib newFunctionWithName:@"apply"];
        auto links = [MTLLinkedFunctions new];
        if (save) {
            auto fn = [lib newFunctionWithDescriptor:fd error:&err];
            if (!fn)
                return 6;
            links.binaryFunctions = @[ fn ];
            ad.linkedFunctions = links;
            check([a addFunctionWithDescriptor:fd library:lib error:&err], "add function", err);
            check([a addComputePipelineFunctionsWithDescriptor:ad error:&err], "add linked compute", err);
            check([a addComputePipelineFunctionsWithDescriptor:cd error:&err], "add compute", err);
            check([b addRenderPipelineFunctionsWithDescriptor:rd error:&err], "add render", err);
            check([a serializeToURL:cs error:&err], "save compute", err);
            check([b serializeToURL:rs error:&err], "save render", err);
        } else {
            cd.binaryArchives = @[ b, a ];
            rd.binaryArchives = @[ a, b ];
            auto p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(dispatch(p, false), "compute hit", err);
            auto r = [dev newRenderPipelineStateWithDescriptor:rd options:strict reflection:nil error:&err];
            check(draw(r, false), "render hit", err);
            fd.binaryArchives = @[ b, a ];
            fd.options = MTLFunctionOptionCompileToBinary | MTLFunctionOptionFailOnBinaryArchiveMiss;
            err = nil;
            auto fn = [lib newFunctionWithDescriptor:fd error:&err];
            check(fn != nil, "function hit", err);
            if (!fn)
                return 7;
            links.binaryFunctions = @[ fn ];
            ad.linkedFunctions = links;
            ad.binaryArchives = @[ a ];
            auto linked = [dev newComputePipelineStateWithDescriptor:ad options:strict reflection:nil error:&err];
            check(dispatch(linked, false, fn), "linked compute hit", err);
            k = 4;
            [values setConstantValue:&k type:MTLDataTypeUInt atIndex:3];
            fd.constantValues = values;
            err = nil;
            auto other = [lib newFunctionWithDescriptor:fd error:&err];
            check(!other && err != nil, "function constant miss", err);
            fd.name = @"absent";
            fd.constantValues = nil;
            err = nil;
            auto absent = [lib newFunctionWithDescriptor:fd error:&err];
            check(!absent && err != nil, "function miss", err);
            err = nil;
            auto alternate = [dev newLibraryWithSource:@"kernel void writeA(device uint* out [[buffer(0)]],uint i "
                                                       @"[[thread_position_in_grid]]){out[i]=5*i;}"
                                               options:nil
                                                 error:&err];
            cd.computeFunction = [alternate newFunctionWithName:@"writeA"];
            if (!cd.computeFunction)
                return 8;
            p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(!p && err != nil, "same name with different code", err);
            cd.computeFunction = [lib newFunctionWithName:@"writeB"];
            rd.fragmentFunction = [lib newFunctionWithName:@"other"];
            err = nil;
            p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(!p && err != nil, "compute miss", err);
            err = nil;
            r = [dev newRenderPipelineStateWithDescriptor:rd options:strict reflection:nil error:&err];
            check(!r && err != nil, "render miss", err);
            if (!strcmp(argv[1], "strict")) {
                printf("Passed %u failed %u\n", passed, failed);
                return failed != 0;
            }
            err = nil;
            p = [dev newComputePipelineStateWithDescriptor:cd
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
            check(dispatch(p, true), "compute fallback", err);
            r = [dev newRenderPipelineStateWithDescriptor:rd error:&err];
            check(draw(r, true), "render fallback", err);
            err = nil;
            auto wrong = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(!wrong && err != nil, "ordinary compile did not populate archive", err);
            err = nil;
            check([a addComputePipelineFunctionsWithDescriptor:cd error:&err], "append", err);
            p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(dispatch(p, true), "added compute", err);
            // Without a lookup archive the flag has no effect.
            cd.binaryArchives = @[];
            rd.binaryArchives = @[];
            err = nil;
            p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(dispatch(p, true), "compute no archive", err);
            r = [dev newRenderPipelineStateWithDescriptor:rd options:strict reflection:nil error:&err];
            check(draw(r, true), "render no archive", err);
        }
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
