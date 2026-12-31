// SPDX-License-Identifier: MIT
// Programs that show a map get one sample per pixel on the X1E, all others what they ask for. Not for the reference Mac,
// where both get four. A slanted edge resolves to values between 0 and 255 only with several samples.
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <initializer_list>
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;

static int between(bool map)
{
    if (map && !dlopen("/System/Library/PrivateFrameworks/VectorKit.framework/Versions/A/VectorKit", RTLD_LAZY)) return 200;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    NSError *e = nil;
    id<MTLLibrary> l = [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "vertex float4 v(uint i [[vertex_id]]) { float2 p[3] = {{-1, -1}, {1, -.7}, {-.8, 1}}; return float4(p[i], 0, 1); }\n"
        "fragment float4 f() { return 1; }" options:nil error:&e];
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [l newFunctionWithName:@"v"];
    pd.fragmentFunction = [l newFunctionWithName:@"f"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    pd.rasterSampleCount = 4;
    id<MTLRenderPipelineState> p = [d newRenderPipelineStateWithDescriptor:pd error:&e];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> one = [d newTextureWithDescriptor:td];
    td.textureType = MTLTextureType2DMultisample;
    td.sampleCount = 4;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> many = [d newTextureWithDescriptor:td];
    if (!p || !one || !many) return 201;
    MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor renderPassDescriptor];
    r.colorAttachments[0].texture = many;
    r.colorAttachments[0].resolveTexture = one;
    r.colorAttachments[0].loadAction = MTLLoadActionClear;
    r.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    id<MTLCommandBuffer> c = [[d newCommandQueue] commandBuffer];
    id<MTLRenderCommandEncoder> w = [c renderCommandEncoderWithDescriptor:r];
    [w setRenderPipelineState:p];
    [w drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [w endEncoding];
    id<MTLBuffer> b = [d newBufferWithLength:64 * 64 * 4 options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> k = [c blitCommandEncoder];
    [k copyFromTexture:one sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 64, 1)
              toBuffer:b destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:0];
    [k endEncoding];
    [c commit];
    [c waitUntilCompleted];
    int partly = 0, full = 0;
    for (int i = 0; i < 64 * 64; ++i) {
        const uint8_t x = static_cast<const uint8_t *>(static_cast<const void *>(b.contents))[i * 4];
        partly += x && x != 255;
        full += x == 255;
    }
    return (c.error || full < 1000) ? 202 : (partly < 199 ? partly : 199);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1) return between(!strcmp(argv[1], "map"));
        int bad = 0;
        for (const char *kind : {"plain", "map"}) {
            char *args[] = {argv[0], const_cast<char *>(kind), nullptr};
            pid_t pid = 0;
            int status = -1;
            if (posix_spawn(&pid, argv[0], nullptr, nullptr, args, environ) || waitpid(pid, &status, 0) < 0) status = -1;
            const int n = WIFEXITED(status) ? WEXITSTATUS(status) : 255;
            const bool ok = !strcmp(kind, "map") ? n == 0 : n >= 20 && n < 200;
            printf("%s %s: %d pixels partly covered\n", ok ? "PASS" : "FAIL", kind, n);
            bad += !ok;
        }
        return bad != 0;
    }
}
