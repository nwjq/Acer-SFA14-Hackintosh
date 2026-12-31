// SPDX-License-Identifier: MIT
// An application that draws slowly, all the time: does it make the desktop slow?
//   slow_app contents|present|none MILLISECONDS SECONDS [submissions of each frame]
// Shows a small window whose surface takes that long on the GPU. contents hands it over as layer.contents after
// waitUntilScheduled, present through a CAMetalLayer. The next frame starts when the one before is finished.
// Prints how many frames it drew and what they took. WindowServer is measured from outside.
#import <AppKit/AppKit.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <algorithm>
#include <cstdio>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
kernel void slow(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float v = i;
    for (int j = 0; j < 1000; j++) v = fma(v, 0.999f, 0.5f);
    o[i & 65535] = v;
}
kernel void fill(texture2d<float, access::write> t [[texture(0)]], device const float *o [[buffer(0)]],
                 constant float4 &c [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    t.write(c + (o[p.x] > 1e30f ? 1.0f : 0.0f), p);
})";
static constexpr int kSize = 400, kSurfaces = 3, kUnit = 128 * 1024;

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 4) return 2;
        const bool present = !strcmp(argv[1], "present");
        const double wanted = atof(argv[2]), seconds = atof(argv[3]);
        const int parts = argc > 4 ? std::max(atoi(argv[4]), 1) : 1;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:nil];
        id<MTLComputePipelineState> slow = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"slow"] error:nil];
        id<MTLComputePipelineState> fill = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"fill"] error:nil];
        id<MTLBuffer> scratch = [device newBufferWithLength:1 << 18 options:MTLResourceStorageModePrivate];
        if (!slow || !fill) return 2;
        auto encode = [=](int units, id<MTLTexture> target, int n) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setBuffer:scratch offset:0 atIndex:0];
            [e setComputePipelineState:slow];
            for (int k = 0; k < units; k++)
                [e dispatchThreads:MTLSizeMake(kUnit, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (target) {
                const float c[4] = {n % 60 / 60.0f, 0.5, 1 - n % 60 / 60.0f, 1};
                [e setComputePipelineState:fill];
                [e setTexture:target atIndex:0];
                [e setBytes:c length:sizeof c atIndex:1];
                [e dispatchThreads:MTLSizeMake(kSize, kSize, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            }
            [e endEncoding];
            return cb;
        };

        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        const NSRect screen = NSScreen.mainScreen.frame;
        static NSWindow *window, *other;
        window = [[NSWindow alloc] initWithContentRect:NSMakeRect(NSMaxX(screen) - 220, 80, 200, 200)
                                                       styleMask:NSWindowStyleMaskBorderless
                                                         backing:NSBackingStoreBuffered defer:NO];
        window.level = NSFloatingWindowLevel;
        window.contentView.wantsLayer = YES;
        CAMetalLayer *metal = present ? [CAMetalLayer layer] : nil;
        CALayer *layer = metal ?: [CALayer layer];
        layer.frame = CGRectMake(0, 0, 200, 200);
        layer.opaque = YES;
        metal.device = device;
        metal.framebufferOnly = NO;
        metal.drawableSize = CGSizeMake(kSize, kSize);
        [window.contentView.layer addSublayer:layer];
        [window orderFrontRegardless];

        // A plain window that moves to and fro at 120 steps a second between one SIGUSR1 and the next.
        other = [[NSWindow alloc] initWithContentRect:NSMakeRect(NSMaxX(screen) - 780, NSMaxY(screen) - 540, 400, 312)
                                            styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
        other.level = NSFloatingWindowLevel;
        [other orderFrontRegardless];
        const NSPoint home = other.frame.origin;
        static bool moving = false;
        static int step = 0;
        signal(SIGUSR1, SIG_IGN);
        static dispatch_source_t usr = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGUSR1, 0, dispatch_get_main_queue());
        dispatch_source_set_event_handler(usr, ^{ moving = !moving; });
        dispatch_resume(usr);
        static dispatch_source_t beat = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, DISPATCH_TIMER_STRICT, dispatch_get_main_queue());
        dispatch_source_set_timer(beat, DISPATCH_TIME_NOW, NSEC_PER_SEC / 120, 0);
        dispatch_source_set_event_handler(beat, ^{
          if (moving) [other setFrameOrigin:NSMakePoint(home.x + 200 * sin(step++ * M_PI / 120), home.y)];
        });
        dispatch_resume(beat);

        static IOSurfaceRef surface[kSurfaces];
        static id<MTLTexture> texture[kSurfaces];
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:kSize height:kSize mipmapped:NO];
        td.usage = MTLTextureUsageShaderWrite;
        for (int i = 0; i < kSurfaces; i++) {
            surface[i] = IOSurfaceCreate((__bridge CFDictionaryRef) @{
                (id)kIOSurfaceWidth : @(kSize), (id)kIOSurfaceHeight : @(kSize), (id)kIOSurfaceBytesPerElement : @4,
                (id)kIOSurfacePixelFormat : @((unsigned)'BGRA')
            });
            texture[i] = [device newTextureWithDescriptor:td iosurface:surface[i] plane:0];
        }

        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
          // The clock of the GPU goes up under load, so look at what a unit costs once it has been busy.
          double unit = 0;
          for (const double end = CACurrentMediaTime() + 1; CACurrentMediaTime() < end;) @autoreleasepool {
              id<MTLCommandBuffer> cb = encode(16, nil, 0);
              const double t = CACurrentMediaTime();
              [cb commit];
              [cb waitUntilCompleted];
              const double took = (CACurrentMediaTime() - t) * 1e3 / 16;
              unit = unit ? std::min(unit, took) : took;
          }
          const int units = std::max(int(wanted / unit / parts + 0.5), 1);
          std::vector<double> took;
          int n = 0;
          for (const double end = CACurrentMediaTime() + seconds; CACurrentMediaTime() < end; n++) @autoreleasepool {
              if (!strcmp(argv[1], "none")) { usleep(100000); continue; }
              id<CAMetalDrawable> drawable = [metal nextDrawable];
              if (present && !drawable) continue;
              const double t = CACurrentMediaTime();
              for (int k = 1; k < parts; k++) [encode(units, nil, 0) commit];
              id<MTLCommandBuffer> cb = encode(units, present ? drawable.texture : texture[n % kSurfaces], n);
              if (present) [cb presentDrawable:drawable];
              [cb commit];
              if (!present) {
                  [cb waitUntilScheduled];
                  [CATransaction begin];
                  [CATransaction setDisableActions:YES];
                  layer.contents = (__bridge id)surface[n % kSurfaces];
                  [CATransaction commit];
                  [CATransaction flush];
              }
              [cb waitUntilCompleted];
              took.push_back((CACurrentMediaTime() - t) * 1e3);
          }
          std::sort(took.begin(), took.end());
          if (took.empty()) took.push_back(0);
          printf("%s %s ms: %d frames, %.1f a second, median %.1f ms, 95%% %.1f ms\n", argv[1], argv[2], n, n / seconds,
                 took[took.size() / 2], took[took.size() * 95 / 100]);
          exit(0);
        });
        [NSApp run];
    }
}
