// SPDX-License-Identifier: MIT
// ./load_while_drawing [seconds per case]
//
// How long other threads that create and release resources hold up a thread that submits a small frame every 8.3 ms.
// Prints the time from the first call for a frame to the end of commit, and to its completion. Every new texture is
// filled, copied and read back now and then, so that memory given to two of them at once would show.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <memory>
#include <pthread.h>
#include <thread>
#include <unistd.h>
#include <vector>

static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }
static double at(std::vector<double> v, double q) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[std::min(v.size() - 1, size_t(q * v.size()))]; }

int main(int argc, char **argv) {
    @autoreleasepool {
        const double seconds = argc > 1 ? atof(argv[1]) : 1.5;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@R"(#include <metal_stdlib>
using namespace metal;
vertex float4 v(uint i [[vertex_id]]) { return float4((i << 1 & 2) * 2.0 - 1, (i & 2) * 2.0 - 1, 0, 1); }
fragment float4 f(constant float4 &c [[buffer(0)]]) { return c; })" options:nil error:&err];
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"v"];
        pd.fragmentFunction = [lib newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> pipe = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pipe) return printf("%s\n", err.localizedDescription.UTF8String), 2;
        auto descriptor = [](int w, int h, MTLStorageMode mode) {
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            d.storageMode = mode;
            return d;
        };
        id<MTLTexture> target = [dev newTextureWithDescriptor:descriptor(512, 512, MTLStorageModePrivate)];
        std::atomic<long> wrong{0};
        const char *names[] = {"nothing", "private targets 2560x1600", "shared textures 2048x2048", "buffers 32 MB", "surfaces 2560x1600", "all of them"};
        for (int load = 0; load < 6; load++) {
            std::atomic<bool> stop{false};
            std::atomic<long> made{0};
            std::vector<std::thread> threads;
            std::vector<double> creates[4];
            for (int k = 0; load && k < (load == 5 ? 4 : 3); k++)
                threads.emplace_back([&, k] {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
                    id<MTLCommandQueue> own = [dev newCommandQueue];
                    const int kind = load == 5 ? k + 1 : load;
                    for (uint32_t n = 0; !stop; n++) @autoreleasepool {
                        id<MTLTexture> t = nil;
                        id<MTLBuffer> b = nil;
                        const double t0 = now();
                        if (kind == 1) t = [dev newTextureWithDescriptor:descriptor(2560 - n % 7 * 16, 1600, MTLStorageModePrivate)];
                        else if (kind == 2) t = [dev newTextureWithDescriptor:descriptor(2048 - n % 7 * 16, 2048, MTLStorageModeShared)];
                        else if (kind == 3) b = [dev newBufferWithLength:(32 << 20) - n % 7 * 65536 options:MTLResourceStorageModeShared];
                        else {
                            IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef) @{
                                (id)kIOSurfaceWidth : @(2560 - n % 7 * 16), (id)kIOSurfaceHeight : @1600, (id)kIOSurfaceBytesPerElement : @4,
                                (id)kIOSurfacePixelFormat : @((unsigned)'BGRA')});
                            t = [dev newTextureWithDescriptor:descriptor(2560 - n % 7 * 16, 1600, MTLStorageModeShared) iosurface:s plane:0];
                            CFRelease(s);
                        }
                        creates[k].push_back(now() - t0);
                        if (!t && !b) { wrong++; continue; }
                        made++;
                        if (n % 4) continue; // most are released without having been used
                        const uint32_t value = (uint32_t)(n * 16 + k * 4 + 1) & 255;
                        id<MTLCommandBuffer> cb = [own commandBuffer];
                        id<MTLBuffer> out = [dev newBufferWithLength:256 * 64 options:MTLResourceStorageModeShared];
                        if (t) {
                            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                            rp.colorAttachments[0].texture = t;
                            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                            rp.colorAttachments[0].clearColor = MTLClearColorMake(value / 255., value / 255., value / 255., value / 255.);
                            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                            [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
                        }
                        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
                        if (b) {
                            [e fillBuffer:b range:NSMakeRange(0, b.length) value:value];
                            [e copyFromBuffer:b sourceOffset:b.length - 16384 toBuffer:out destinationOffset:0 size:16384];
                        } else {
                            [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(t.width - 64, t.height - 64, 0)
                                    sourceSize:MTLSizeMake(64, 64, 1) toBuffer:out destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:16384];
                        }
                        [e endEncoding];
                        [cb commit];
                        t = nil, b = nil; // the command buffer keeps them
                        if (n % 8) continue; // released while the GPU works
                        [cb waitUntilCompleted];
                        long bad = cb.error != nil;
                        for (int i = 0; i < 16384; i++) bad += ((uint8_t *)out.contents)[i] != value;
                        if (bad) printf("%s: %ld bytes wrong %s\n", names[kind], bad, cb.error.localizedDescription.UTF8String ?: ""), wrong++;
                    }
                });
            std::vector<double> commit;
            auto done = std::make_shared<std::vector<double>>();
            auto lock = [NSLock new];
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            const double begin = now();
            for (int n = 0; now() - begin < seconds * 1000; n++) @autoreleasepool {
                const double next = begin + n * 8.333, wait = next - now();
                if (wait > 0) usleep(useconds_t(wait * 1000));
                const float c[4] = {.5f, .25f, 0, 1};
                const double t = now();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = target;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
                [e setRenderPipelineState:pipe];
                for (int i = 0; i < 20; i++) {
                    [e setFragmentBytes:c length:16 atIndex:0];
                    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [e endEncoding];
                [cb addCompletedHandler:^(id<MTLCommandBuffer>) { const double d = now() - t; [lock lock]; done->push_back(d); [lock unlock]; }];
                [cb commit];
                if (n > 5) commit.push_back(now() - t);
            }
            if (load == 5 && getenv("EXIT_LOADING")) exit(0); // with the other threads in the kernel
            stop = true;
            for (auto &t : threads) t.join();
            id<MTLCommandBuffer> last = [queue commandBuffer];
            [last commit];
            [last waitUntilCompleted];
            usleep(20000);
            std::vector<double> all;
            for (auto &c : creates) all.insert(all.end(), c.begin(), c.end());
            [lock lock];
            printf("%-27s commit ms: median %.2f P99 %.2f max %.2f | completed: median %.2f P99 %.2f max %.2f | %ld created, median %.2f P99 %.2f\n",
                   names[load], at(commit, .5), at(commit, .99), at(commit, 1), at(*done, .5), at(*done, .99), at(*done, 1), made.load(), at(all, .5), at(all, .99));
            [lock unlock];
            fflush(stdout);
        }
        // What the kernel still holds for this process: everything above has been released.
        if (getenv("SHOW_KERNEL")) {
            usleep(1500000);
            char command[200];
            snprintf(command, sizeof command, "ioreg -l -w0 | grep -A1 'pid %d,' | grep -o 'X1EGpuClientVa.*'", getpid());
            system(command);
        }
        printf("%s: %ld failures\n", dev.name.UTF8String, wrong.load());
        return wrong != 0;
    }
}
