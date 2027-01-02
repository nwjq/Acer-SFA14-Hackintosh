// SPDX-License-Identifier: MIT
// When a program hears that a command buffer is scheduled it gives the IOSurfaces it drew to somebody else. Are they drawn?
// An Apple GPU orders the readers itself and may say no here.
// Also counts that every handler comes, once, with its command buffer, scheduled before completed, and in the order of the queue.
//   scheduled_surfaces [command buffers] [units of slow work in each]
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <unistd.h>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
kernel void draw(texture2d<float, access::write> t [[texture(0)]], constant uint2 &c [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float v = p.x;
    for (uint j = 0; j < c.y; j++) v = fma(v, 0.999f, 0.5f);
    t.write(float4(c.x / 255.0f, 0, v > 1e30f, 1), p);
})";

int main(int argc, char **argv) {
    @autoreleasepool {
        const int count = argc > 1 ? atoi(argv[1]) : 400, slow = argc > 2 ? atoi(argv[2]) : 2000;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueueWithMaxCommandBufferCount:16];
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:nil];
        id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"draw"] error:nil];
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:512 height:512 mipmapped:NO];
        td.usage = MTLTextureUsageShaderWrite;
        constexpr int kSurfaces = 32;
        static IOSurfaceRef surface[kSurfaces];
        static id<MTLTexture> texture[kSurfaces];
        for (int i = 0; i < kSurfaces; i++) {
            surface[i] = IOSurfaceCreate((__bridge CFDictionaryRef) @{(id)kIOSurfaceWidth : @512, (id)kIOSurfaceHeight : @512,
                (id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfacePixelFormat : @((unsigned)'BGRA')});
            texture[i] = [device newTextureWithDescriptor:td iosurface:surface[i] plane:0];
        }
        id<MTLTexture> plain = [device newTextureWithDescriptor:td];
        static std::atomic<int> scheduled{0}, completed{0}, unfinished{0}, order{0}, wrong{0}, last{-1};
        for (int n = 0; n < count; n++) @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            const bool shares = n % 3 != 2;     // every third one draws nothing that can be shared
            const uint32_t red = n / kSurfaces % 255 + 1, value[2] = {red, uint32_t(slow)};
            IOSurfaceRef target = surface[n % kSurfaces];
            __unsafe_unretained id me = cb;
            __block bool seen = false;
            [cb addScheduledHandler:^(id<MTLCommandBuffer> b) {
              scheduled++;
              seen = true;
              if (b != me) wrong++;
              if (last.exchange(n) > n) order++;
              // Read without a lock, which would wait.
              const uint8_t *px = (const uint8_t *)IOSurfaceGetBaseAddress(target) + 300 * IOSurfaceGetBytesPerRow(target) + 300 * 4;
              if (shares && *(volatile const uint8_t *)(px + 2) != red) unfinished++;
            }];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
              completed++;
              if (b != me || !seen) wrong++;
            }];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:state];
            [e setTexture:shares ? texture[n % kSurfaces] : plain atIndex:0];
            [e setBytes:value length:sizeof value atIndex:0];
            [e dispatchThreads:MTLSizeMake(512, 512, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            [e endEncoding];
            [cb commit];
            if (n % 7 == 0) [cb waitUntilScheduled];
            if (n % 32 == 31) [cb waitUntilCompleted];
        }
        for (int k = 0; k < 3000 && (scheduled < count || completed < count); k++) usleep(1000);
        printf("%s: %d scheduled and %d completed of %d, %d surfaces not drawn when scheduled, %d out of order, %d wrong\n",
               device.name.UTF8String, scheduled.load(), completed.load(), count, unfinished.load(), order.load(), wrong.load());
        return scheduled != count || completed != count || order || wrong || (unfinished && [device.name containsString:@"Snapdragon"]);
    }
}
