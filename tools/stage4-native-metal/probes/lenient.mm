// Odd but harmless calls. None may end the command buffer: the work around them has to arrive.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <functional>
#include <cstring>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static int cases, failed;

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; };
vertex V full(uint i [[vertex_id]]) { return V{float4(float2(i & 1, i >> 1) * 4 - 1, 0.5, 1)}; }
fragment float4 white() { return 1; }
kernel void mark(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = 7; }
)";

static id<MTLTexture> target(unsigned samples = 1, MTLTextureType type = MTLTextureType2D, unsigned depth = 1, unsigned mips = 1) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:32 height:32 mipmapped:NO];
    d.textureType = samples > 1 ? MTLTextureType2DMultisample : type;
    d.sampleCount = samples; d.depth = depth; d.mipmapLevelCount = mips;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:d];
}
static MTLRenderPassDescriptor *pass(id<MTLTexture> t, id<MTLTexture> resolve = nil) {
    auto rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = t;
    rp.colorAttachments[0].resolveTexture = resolve;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
    return rp;
}
static id<MTLRenderPipelineState> pipeline(unsigned samples = 1, bool layered = false) {
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"full"];
    d.fragmentFunction = [lib newFunctionWithName:@"white"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.rasterSampleCount = samples;
    if (layered) d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    return [dev newRenderPipelineStateWithDescriptor:d error:nil];
}
static void draw(id<MTLRenderCommandEncoder> enc, id<MTLRenderPipelineState> p) {
    [enc setRenderPipelineState:p];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

// The odd part, and then a picture that has to be white and a buffer that has to be 7.
static void run(const char *name, std::function<id<MTLTexture>(id<MTLCommandBuffer>)> body) {
    @autoreleasepool {
        ++cases;
        static auto mark = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mark"] error:nil];
        auto cb = [queue commandBuffer];
        id<MTLTexture> picture = body(cb);
        auto out = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        auto pixels = [dev newBufferWithLength:32 * 32 * 4 options:MTLResourceStorageModeShared];
        auto cs = [cb computeCommandEncoder];
        [cs setComputePipelineState:mark];
        [cs setBuffer:out offset:0 atIndex:0];
        [cs dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [cs endEncoding];
        if (picture) {
            auto blit = [cb blitCommandEncoder];
            [blit copyFromTexture:picture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(32, 32, 1)
                         toBuffer:pixels destinationOffset:0 destinationBytesPerRow:128 destinationBytesPerImage:4096];
            [blit endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        bool ok = cb.status == MTLCommandBufferStatusCompleted;
        for (unsigned i = 0; i < 64; ++i) ok &= ((uint32_t *)out.contents)[i] == 7;
        unsigned lit = 0;
        for (unsigned i = 0; i < 1024; ++i) lit += ((uint32_t *)pixels.contents)[i] == ~0u;
        ok &= !picture || lit == 1024;
        failed += !ok;
        printf("%-34s %s", name, ok ? "ok" : "WRONG");
        if (!ok) printf(" status %lu, %u white: %s", (unsigned long)cb.status, lit, cb.error.localizedDescription.UTF8String ?: "-");
        printf("\n"); fflush(stdout);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        lib = [dev newLibraryWithSource:source options:nil error:nil];
        auto plain = pipeline();
        run("nothing odd", [&](id<MTLCommandBuffer> cb) {
            auto t = target(); auto enc = [cb renderCommandEncoderWithDescriptor:pass(t)]; draw(enc, plain); [enc endEncoding]; return t; });
        run("no drawable", [&](id<MTLCommandBuffer> cb) -> id<MTLTexture> {
            auto enc = [cb renderCommandEncoderWithDescriptor:pass(nil)];
            if (enc) { draw(enc, plain); [enc endEncoding]; }
            return nil; });
        if (argc > 1) { printf("%d cases %d failed\n", cases, failed); return failed != 0; } // what any Mac may be asked
        run("depth bounds the wrong way round", [&](id<MTLCommandBuffer> cb) {
            auto t = target(); auto enc = [cb renderCommandEncoderWithDescriptor:pass(t)];
            if ([enc respondsToSelector:@selector(setDepthTestMinBound:maxBound:)]) {
                [(id)enc setDepthTestMinBound:0.9f maxBound:0.1f];
                [(id)enc setDepthTestMinBound:-1.0f maxBound:2.0f];
            }
            draw(enc, plain); [enc endEncoding]; return t; });
        run("two views, pipeline for one", [&](id<MTLCommandBuffer> cb) {
            auto t = target(); auto enc = [cb renderCommandEncoderWithDescriptor:pass(t)];
            [enc setVertexAmplificationCount:2 viewMappings:nil];
            draw(enc, plain); [enc endEncoding]; return t; });
        run("no view and a hundred views", [&](id<MTLCommandBuffer> cb) {
            auto t = target(); auto enc = [cb renderCommandEncoderWithDescriptor:pass(t)];
            [enc setVertexAmplificationCount:100 viewMappings:nil];
            [enc setVertexAmplificationCount:0 viewMappings:nil];
            draw(enc, plain); [enc endEncoding]; return t; });
        run("two sample positions for four", [&](id<MTLCommandBuffer> cb) {
            auto t = target(); auto rp = pass(target(4), t);
            const MTLSamplePosition at[2] = {{0.25f, 0.25f}, {0.75f, 0.75f}};
            [rp setSamplePositions:at count:2];
            auto enc = [cb renderCommandEncoderWithDescriptor:rp]; draw(enc, pipeline(4)); [enc endEncoding]; return t; });
        run("more layers than planes left", [&](id<MTLCommandBuffer> cb) {
            auto t = target(); auto volume = target(1, MTLTextureType3D, 8, 2);
            auto rp = pass(volume);
            rp.colorAttachments[0].level = 1; rp.colorAttachments[0].depthPlane = 2; rp.renderTargetArrayLength = 4;
            auto enc = [cb renderCommandEncoderWithDescriptor:rp]; draw(enc, pipeline(1, true)); [enc endEncoding];
            enc = [cb renderCommandEncoderWithDescriptor:pass(t)]; draw(enc, plain); [enc endEncoding]; return t; });
        run("counter sample past the end", [&](id<MTLCommandBuffer> cb) {
            auto d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = dev.counterSets.firstObject; d.sampleCount = 4; d.storageMode = MTLStorageModeShared;
            auto samples = d.counterSet ? [dev newCounterSampleBufferWithDescriptor:d error:nil] : nil;
            auto blit = [cb blitCommandEncoder];
            if (samples) {
                [blit sampleCountersInBuffer:samples atSampleIndex:9 withBarrier:YES];
                [blit resolveCounters:samples inRange:NSMakeRange(0, 4) destinationBuffer:[dev newBufferWithLength:8 options:0] destinationOffset:0];
            }
            [blit endEncoding];
            auto t = target(); auto enc = [cb renderCommandEncoderWithDescriptor:pass(t)]; draw(enc, plain); [enc endEncoding]; return t; });
        printf("%d cases %d failed\n", cases, failed);
        return failed != 0;
    }
}
