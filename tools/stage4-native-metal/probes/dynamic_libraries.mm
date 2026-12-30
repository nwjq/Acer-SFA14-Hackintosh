// SPDX-License-Identifier: MIT
// Self-contained MSL fixtures. The test runs in a fresh directory and
// validates the two library levels and each pipeline stage independently.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
extern uint twice(uint);
kernel void computeMain(device uint *out [[buffer(0)]],uint i [[thread_position_in_grid]]){
    out[i] = twice(i);
}
struct V { float4 position [[position]]; uint value [[flat]]; };
vertex V vertexMain(uint i [[vertex_id]]) {
    float2 xy=float2((i<<1)&2,i&2)*2.0f-1.0f;
    return {float4(xy,0,1),twice(5)};
}
fragment uint fragmentMain(V in [[stage_in]]) {
    uint n=uint(in.position.y)*16+uint(in.position.x);
    return in.value+twice(n);
}
)";
static unsigned passed, failed;
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLDynamicLibrary> build(NSURL *file, NSString *body, id<MTLDynamicLibrary> dep, unsigned relative,
                                   bool reload) {
    auto opts = [MTLCompileOptions new];
    opts.libraryType = MTLLibraryTypeDynamic;
    if (relative == 3) {
        auto sub = file.URLByDeletingLastPathComponent.lastPathComponent;
        opts.installName = [NSString stringWithFormat:@"@executable_path/%@/%@", sub, file.lastPathComponent];
    } else
        opts.installName =
            relative == 2 ? [@"@loader_path/" stringByAppendingString:file.lastPathComponent] : file.path;
    if (dep)
        opts.libraries = @[ dep ];
    NSError *err = nil;
    auto lib = [dev newLibraryWithSource:body options:opts error:&err];
    if (!lib || lib.type != MTLLibraryTypeDynamic || ![lib.installName isEqualToString:opts.installName]) {
        NSLog(@"library %@ %@", file.lastPathComponent, err);
        return nil;
    }
    auto dl = [dev newDynamicLibrary:lib error:&err];
    if (!dl || ![dl serializeToURL:file error:&err]) {
        NSLog(@"save %@", err);
        return nil;
    }
    if (reload)
        dl = [dev newDynamicLibraryWithURL:file error:&err];
    if (!dl || ![dl.installName isEqualToString:opts.installName]) {
        NSLog(@"install name %@ expected %@ %@", dl.installName, opts.installName, err);
        return nil;
    }
    return dl;
}
static uint32_t expected(unsigned i, bool override) { return override ? 113 + 5 * i : (i + 3) * 14; }
static bool submit(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    NSLog(@"GPU %@", cb.error);
    return false;
}
static void check(unsigned mode, const uint32_t *buffer, bool compute, bool v, bool f) {
    for (unsigned i = 0; i < 128; i++) {
        auto want = expected(i, f) + (compute ? 0 : expected(5, v));
        if (buffer[i] != want) {
            printf("FAIL mode=%u compute=%d vs=%d fs=%d i=%u got=%u want=%u\n", mode, compute, v, f, i, buffer[i],
                   want);
            ++failed;
            return;
        }
    }
    ++passed;
}
static bool run(NSURL *dir, unsigned mode) {
    auto leaf = build([dir URLByAppendingPathComponent:@"leaf.metallib"], @"uint shift(uint x){return (x+3)*7;}",
                      nil, mode, mode != 0);
    if (!leaf)
        return false;
    auto mid = build([dir URLByAppendingPathComponent:@"middle.metallib"],
                     @"extern uint shift(uint); uint twice(uint x){return 2*shift(x);}", leaf, false, mode != 0);
    auto alt = build([dir URLByAppendingPathComponent:@"alternate.metallib"],
                     @"uint twice(uint x){return 113+x*5;}", nil, false, mode != 0);
    if (!mid || !alt)
        return false;
    NSError *err = nil;
    auto options = [MTLCompileOptions new];
    options.libraries = @[ mid ];
    auto lib = [dev newLibraryWithSource:source options:options error:&err];
    if (!lib) {
        NSLog(@"entry %@", err);
        return false;
    }
    auto cd = [MTLComputePipelineDescriptor new];
    cd.computeFunction = [lib newFunctionWithName:@"computeMain"];
    auto rd = [MTLRenderPipelineDescriptor new];
    rd.vertexFunction = [lib newFunctionWithName:@"vertexMain"];
    rd.fragmentFunction = [lib newFunctionWithName:@"fragmentMain"];
    rd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:16
                                                                height:8
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto color = [dev newTextureWithDescriptor:td];
    auto out = [dev newBufferWithLength:128 * 4 options:MTLResourceStorageModeShared];
    if (!out.contents || !color)
        return false;
    for (unsigned k = 0; k < 3; ++k) {
        cd.preloadedLibraries = k == 1 ? @[ alt ] : k == 2 ? @[ mid ] : @[];
        auto p = [dev newComputePipelineStateWithDescriptor:cd
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
        if (!p) {
            NSLog(@"compute %u %@", k, err);
            return false;
        }
        memset(out.contents, 0xcd, out.length);
        auto cb = [q commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:out offset:0 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        if (!submit(cb))
            return false;
        check(mode, (uint32_t *)out.contents, true, false, k == 1);
    }
    for (unsigned k = 0; k < 4; ++k) {
        rd.vertexPreloadedLibraries = (k & 1) ? @[ alt ] : @[];
        rd.fragmentPreloadedLibraries = (k & 2) ? @[ alt ] : @[];
        auto p = [dev newRenderPipelineStateWithDescriptor:rd error:&err];
        if (!p) {
            NSLog(@"render %u %@", k, err);
            return false;
        }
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
        check(mode, pixels, false, k & 1, k & 2);
    }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        if (!q)
            return 2;
        for (unsigned mode = 0; mode < 4; ++mode)
            @autoreleasepool {
                auto root = mode == 3 ? NSBundle.mainBundle.executablePath.stringByDeletingLastPathComponent
                                      : NSTemporaryDirectory();
                auto dir = [[NSURL fileURLWithPath:root
                                       isDirectory:YES] URLByAppendingPathComponent:NSUUID.UUID.UUIDString
                                                                        isDirectory:YES];
                auto fm = [NSFileManager defaultManager];
                if (![fm createDirectoryAtURL:dir withIntermediateDirectories:NO attributes:nil error:nil])
                    return 3;
                bool ok = run(dir, mode);
                if (![fm removeItemAtURL:dir error:nil] || !ok)
                    return 4;
            }
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
