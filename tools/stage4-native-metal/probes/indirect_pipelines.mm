// SPDX-License-Identifier: MIT
// ./indirect_pipelines
//
// Pipelines for indirect commands and kernels with stage input are compiled for more than their functions: for the way
// commands are recorded and for the layout of the attributes. Creates them again and again in a shader cache of its own,
// next to ordinary pipelines of the same functions, prints the times, and checks that each one still runs its own code.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct Out { float4 p [[position]]; float4 c; };
vertex Out corner(uint v [[vertex_id]], constant float4 &c [[buffer(3)]]) { return {float4((v << 1 & 2) * 2.0 - 1, (v & 2) * 2.0 - 1, 0, 1), c}; }
fragment float4 color(Out in [[stage_in]], constant float4 &add [[buffer(2)]]) {
    float4 c = in.c + add;
    for (int i = 0; i < 3; i++) c = c * 0.5 + sin(c * M_PI_F) * 0.0 + 0.125 * float(i);
    return c;
}
struct In { float4 a [[attribute(0)]]; };
kernel void fetch(In in [[stage_in]], device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) { out[i] = in.a * 2; })";
static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }

int main() {
    @autoreleasepool {
        char dir[] = "/tmp/indirect_pipelines.XXXXXX";
        if (!mkdtemp(dir)) return 2;
        unsetenv("NATIVE_METAL_DISABLE_DISK_CACHE");
        setenv("NATIVE_METAL_CACHE_DIR", dir, 1);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        int failures = 0;
        NSError *err = nil;
        auto texture = [&] {
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:16 height:16 mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget;
            d.storageMode = MTLStorageModeShared;
            return [dev newTextureWithDescriptor:d];
        };
        for (int round = 0; round < 4; round++) @autoreleasepool {
            id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&err]; // new functions every time
            if (!lib) return printf("%s\n", err.localizedDescription.UTF8String), 2;
            id<MTLTexture> plain = nil;
            for (int indirect = 0; indirect < 2; indirect++) {
                auto d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = [lib newFunctionWithName:@"corner"];
                d.fragmentFunction = [lib newFunctionWithName:@"color"];
                d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
                d.supportIndirectCommandBuffers = indirect;
                const double t = now();
                id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
                const double ms = now() - t;
                if (!p) return printf("%s\n", err.localizedDescription.UTF8String), 2;
                const float c[4] = {.1f, .2f, .3f, 1}, add[4] = {.05f, 0, .01f * round, 0};
                id<MTLBuffer> cs = [dev newBufferWithBytes:c length:16 options:0], as = [dev newBufferWithBytes:add length:16 options:0];
                id<MTLTexture> target = texture();
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = target;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                if (indirect) {
                    auto id_ = [MTLIndirectCommandBufferDescriptor new];
                    id_.commandTypes = MTLIndirectCommandTypeDraw;
                    id_.inheritBuffers = NO;
                    id_.inheritPipelineState = NO;
                    id_.maxVertexBufferBindCount = 4;
                    id_.maxFragmentBufferBindCount = 3;
                    id<MTLIndirectCommandBuffer> icb = [dev newIndirectCommandBufferWithDescriptor:id_ maxCommandCount:1 options:0];
                    id<MTLIndirectRenderCommand> r = [icb indirectRenderCommandAtIndex:0];
                    [r setRenderPipelineState:p];
                    [r setVertexBuffer:cs offset:0 atIndex:3];
                    [r setFragmentBuffer:as offset:0 atIndex:2];
                    [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
                    [e useResource:cs usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                    [e useResource:as usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                    [e executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
                } else {
                    [e setRenderPipelineState:p];
                    [e setVertexBuffer:cs offset:0 atIndex:3];
                    [e setFragmentBuffer:as offset:0 atIndex:2];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                float px[2][16 * 16 * 4] = {};
                [target getBytes:px[0] bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0];
                if (!indirect) plain = target;
                else [plain getBytes:px[1] bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0];
                const float want = (((c[0] + add[0]) * .5f) * .5f + .125f) * .5f + .25f;
                const bool ok = !cb.error && std::abs(px[0][0] - want) < 1e-5f && px[0][3] > 0 && (!indirect || !memcmp(px[0], px[1], sizeof px[0]));
                failures += !ok;
                printf("round %d %-22s %7.3f ms %s\n", round, indirect ? "indirect commands" : "ordinary", ms, ok ? "ok" : "FAIL");
            }
            for (int bytes = 0; bytes < 2; bytes++) {
                auto d = [MTLComputePipelineDescriptor new];
                d.computeFunction = [lib newFunctionWithName:@"fetch"];
                auto s = [MTLStageInputOutputDescriptor new];
                s.attributes[0].format = bytes ? MTLAttributeFormatUChar4Normalized : MTLAttributeFormatFloat4;
                s.attributes[0].bufferIndex = 0;
                s.layouts[0].stride = bytes ? 4 : 16;
                s.layouts[0].stepFunction = MTLStepFunctionThreadPositionInGridX;
                d.stageInputDescriptor = s;
                const double t = now();
                id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&err];
                const double ms = now() - t;
                if (!p) return printf("%s\n", err.localizedDescription.UTF8String), 2;
                std::vector<uint8_t> raw(16 * 64);
                std::vector<float> want(64);
                for (int i = 0; i < 64; i++) {
                    if (bytes) raw[i] = i * 3, want[i] = i * 3 / 255.f * 2;
                    else ((float *)raw.data())[i] = i * .5f, want[i] = i;
                }
                id<MTLBuffer> in = [dev newBufferWithBytes:raw.data() length:raw.size() options:0], out = [dev newBufferWithLength:256 options:0];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p];
                [e setBuffer:in offset:0 atIndex:0];
                [e setBuffer:out offset:0 atIndex:1];
                [e setStageInRegion:MTLRegionMake1D(0, 16)];
                [e dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                bool ok = !cb.error;
                for (int i = 0; i < 64; i++) ok &= std::abs(((float *)out.contents)[i] - want[i]) < 1e-5f;
                failures += !ok;
                printf("round %d %-22s %7.3f ms %s\n", round, bytes ? "stage input, bytes" : "stage input, floats", ms, ok ? "ok" : "FAIL");
            }
        }
        [NSFileManager.defaultManager removeItemAtPath:@(dir) error:nil];
        printf("%s: %d failures\n", dev.name.UTF8String, failures);
        return failures != 0;
    }
}
