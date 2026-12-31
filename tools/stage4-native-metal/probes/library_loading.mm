// SPDX-License-Identifier: MIT
// clang++ -O2 -std=c++17 -fobjc-arc library_loading.mm -framework Foundation -framework Metal -o library_loading
// ./library_loading
//
// Libraries the way the system and ANGLE bring them: a metallib behind a URL that is only a path (Espresso builds them
// with +[NSURL URLWithString:]), and shaders that carry debug locations.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        int bad = 0;
        NSString *path = @"/System/Library/Frameworks/MetalPerformanceShaders.framework/Versions/A/Frameworks/"
                          "MPSCore.framework/Versions/A/Resources/default.metallib";
        NSError *error = nil;
        const NSUInteger want = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error].functionNames.count;
        for (NSURL *url in @[[NSURL fileURLWithPath:path], [NSURL URLWithString:path]]) {
            error = nil;
            id<MTLLibrary> library = [dev newLibraryWithURL:url error:&error];
            const NSUInteger got = library.functionNames.count;
            const bool ok = want && got == want;
            printf("%s library, %s URL  %lu functions %s\n", ok ? "ok  " : "FAIL", url.scheme ? "file" : "path",
                   (unsigned long)got, ok ? "" : error.localizedDescription.UTF8String);
            bad += !ok;
        }

        MTLCompileOptions *options = [MTLCompileOptions new];
        const bool can = [options respondsToSelector:NSSelectorFromString(@"setAdditionalCompilerArguments:")];
        if (can) [options setValue:@"-debug-info-kind=line-tables-only" forKey:@"additionalCompilerArguments"];
        error = nil;
        id<MTLLibrary> library = [dev newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "static float twice(float x) {\n return x * 2;\n }\n"
             "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
             "  float s = 0;\n  for (uint j = 0; j <= i; ++j)\n    s += twice(j);\n  out[i] = s;\n }\n"
                                                   options:options error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"k"];
        id<MTLComputePipelineState> state = function ? [dev newComputePipelineStateWithFunction:function error:&error] : nil;
        int wrong = 64;
        if (state) {
            id<MTLBuffer> out = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:state];
            [encoder setBuffer:out offset:0 atIndex:0];
            [encoder dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [encoder endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            wrong = 0;
            for (int i = 0; i < 64; ++i) wrong += static_cast<const float *>(out.contents)[i] != float(i * (i + 1));
        }
        printf("%s debug locations (%s)  wrong=%d %s\n", wrong ? "FAIL" : "ok  ", can ? "requested" : "not available", wrong,
               state ? "" : error.localizedDescription.UTF8String);
        bad += wrong != 0;
        printf(bad ? "%d failed\n" : "all passed\n", bad);
        return bad != 0;
    }
}
