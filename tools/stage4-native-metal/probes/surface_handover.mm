// SPDX-License-Identifier: MIT
// Which ways of handing a surface to WindowServer let it composite one that the GPU has not finished?
//   surface_handover MODE [rounds] [slow submissions]     opens a small borderless window for some seconds
//   contents   layer.contents = IOSurface, set after waitUntilScheduled
//   process    another process draws the surface and says "submitted", this one sets layer.contents (parent process of a browser)
//   context    another process draws and owns the layer, shown here through a CALayerHost (GPU process of a browser)
//   present    [commandBuffer presentDrawable:] of a CAMetalLayer
//   transact   CAMetalLayer with presentsWithTransaction
//   video      AVSampleBufferDisplayLayer with a pixel buffer drawn by the GPU
//   read       no window: this process copies the surface of the other one with its own GPU queue
//   urgent     like read, but the driver takes this process for WindowServer and asks for its priority. The kernel grants
//              its ring only with debug.x1e_gpu_preempt=2. Stands in for WindowServer to test a candidate driver
//   beside     like urgent, but reads the surface of the round before, which is finished: must not wait for the new one
//   own        like urgent, but this process has drawn the surface itself: must not wait either
//   lock       no window: asks IOSurface whether the drawing of the other process is done, and waits for it that way
//   hold       like contents, but changes every three seconds and captures only after 2.5 s, for a camera at the real screen
// Every surface is filled with white before its slow drawing starts. White in the window is a surface that was used
// too early; the previous colour is only a frame that is not there yet. Exit code 1: white was seen.
#import <AVFoundation/AVFoundation.h>
#import <AppKit/AppKit.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <spawn.h>

extern char **environ;
typedef CGImageRef (*Capture)(CGRect, uint32_t, uint32_t, uint32_t);
@interface CAContext : NSObject
+ (instancetype)contextWithCGSConnection:(uint32_t)connection options:(NSDictionary *)options;
@property(readonly) uint32_t contextId;
@property(strong) CALayer *layer;
@end
@interface CALayerHost : CALayer
@property uint32_t contextId;
@end

@protocol EventCalls
- (uint64_t)signaledValue;
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)timeout;
@end

static constexpr int kSize = 256, kSurfaces = 3, kWhite = 7;

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
kernel void slow(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float v = i;
    for (int j = 0; j < 1000; j++) v = fma(v, 0.999f, 0.5f);
    o[i & 262143] = v;
}
kernel void fill(texture2d<float, access::write> t [[texture(0)]], device const float *o [[buffer(0)]],
                 constant float4 &c [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    t.write(c + (o[p.x] > 1e30f ? 1.0f : 0.0f), p);
})";

struct Painter {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> scratch = [device newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate];
    id<MTLComputePipelineState> slowState, fillState;
    double busyMs = 0;
    int slow = 3;
    Painter() {
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        slowState = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"slow"] error:&error];
        fillState = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"fill"] error:&error];
        if (!slowState || !fillState) {
            fprintf(stderr, "setup: %s\n", error.localizedDescription.UTF8String);
            exit(2);
        }
    }
    id<MTLTexture> wrap(IOSurfaceRef s) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:kSize height:kSize mipmapped:NO];
        td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        return [device newTextureWithDescriptor:td iosurface:s plane:0];
    }
    id<MTLCommandBuffer> encode(id<MTLTexture> target, int colour) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        const float c[4] = {float(colour & 1), float(colour >> 1 & 1), float(colour >> 2 & 1), 1};
        [e setComputePipelineState:target ? fillState : slowState];
        [e setBuffer:scratch offset:0 atIndex:0];
        if (target) {
            [e setTexture:target atIndex:0];
            [e setBytes:c length:sizeof c atIndex:1];
            [e dispatchThreads:MTLSizeMake(target.width, target.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        } else {
            [e dispatchThreads:MTLSizeMake(1 << 20, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e endEncoding];
        return cb;
    }
    void finish(id<MTLTexture> target, int colour) {
        id<MTLCommandBuffer> cb = encode(target, colour);
        [cb commit];
        [cb waitUntilCompleted];
    }
    // White first, then the slow work and the colour, submitted but not finished.
    id<MTLCommandBuffer> draw(id<MTLTexture> target, int colour, id<CAMetalDrawable> drawable = nil) {
        finish(target, kWhite);
        for (int k = 0; k < slow; k++) [encode(nil, 0) commit];
        id<MTLCommandBuffer> last = encode(target, colour);
        if (drawable) [last presentDrawable:drawable];
        [last commit];
        [last waitUntilScheduled];
        return last;
    }
};

static int colourAt(CGImageRef image, int x, int y) {
    const size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
    uint8_t px[4] = {};
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c = CGBitmapContextCreate(px, 1, 1, 8, 4, space, kCGImageAlphaPremultipliedLast);
    CGContextDrawImage(c, CGRectMake(-double(w) * x / 100, -double(h) * y / 100, w, h), image);
    CGContextRelease(c);
    CGColorSpaceRelease(space);
    return (px[0] > 127) | (px[1] > 127) << 1 | (px[2] > 127) << 2;
}

static IOSurfaceRef newSurface() {
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth : @(kSize), (id)kIOSurfaceHeight : @(kSize), (id)kIOSurfaceBytesPerElement : @4,
        (id)kIOSurfacePixelFormat : @((unsigned)'BGRA'), @"IOSurfaceIsGlobal" : @YES
    });
}

static void setContents(CALayer *layer, IOSurfaceRef surface) {
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    layer.contents = (__bridge id)surface;
    [CATransaction commit];
    [CATransaction flush];
}

// The process that draws. Reads "slot colour" lines, answers "submitted" and later "done".
static int child(bool ownsLayer, int slow, char **ids) {
    Painter p;
    p.slow = slow;
    id<MTLTexture> texture[kSurfaces];
    IOSurfaceRef surface[kSurfaces];
    for (int i = 0; i < kSurfaces; i++) {
        surface[i] = IOSurfaceLookup((IOSurfaceID)atoi(ids[i]));
        if (!surface[i] || !(texture[i] = p.wrap(surface[i]))) {
            printf("no surface\n");
            fflush(stdout);
            return 2;
        }
    }
    CAContext *context = nil;
    if (ownsLayer) {
        auto connection = (uint32_t(*)(void))dlsym(RTLD_DEFAULT, "CGSMainConnectionID");
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyProhibited];
        context = [CAContext contextWithCGSConnection:connection() options:@{}];
        fprintf(stderr, "context %u connection %u\n", context.contextId, connection());
        CALayer *layer = [CALayer layer];
        layer.frame = CGRectMake(0, 0, kSize / 2, kSize / 2);
        layer.opaque = YES;
        context.layer = layer;
        [CATransaction flush];
    }
    printf("%u\n", context.contextId);
    fflush(stdout);
    int slot, colour;
    auto ask = (kern_return_t(*)(IOSurfaceRef, id, uint64_t, uint64_t))dlsym(RTLD_DEFAULT, "IOSurfaceSignalEvent");
    id drawn = [[NSClassFromString(@"IOSurfaceSharedEvent") alloc] init];
    uint64_t value = 0;
    while (scanf("%d %d", &slot, &colour) == 2) {
        @autoreleasepool {
            id<MTLCommandBuffer> last = p.draw(texture[slot], colour);
            if (context) setContents(context.layer, surface[slot]);
            if (ask) ask(surface[slot], drawn, ++value, 0);     // as a CAMetalLayer does when it presents
            printf("submitted\n");
            fflush(stdout);
            [last waitUntilCompleted];
            printf("done\n");
            fflush(stdout);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc > 6 && !strcmp(argv[1], "child")) return child(atoi(argv[2]), atoi(argv[3]), argv + 4);
        if (argc < 2) return 2;
        NSString *mode = @(argv[1]);
        const bool beside = [mode isEqual:@"beside"], own = [mode isEqual:@"own"];
        const bool urgent = beside || own || [mode isEqual:@"urgent"];
        const bool hold = [mode isEqual:@"hold"], read = urgent || [mode isEqual:@"read"], host = [mode isEqual:@"context"];
        const bool lock = [mode isEqual:@"lock"];
        const bool remote = read || lock || host || [mode isEqual:@"process"], video = [mode isEqual:@"video"];
        const bool transact = [mode isEqual:@"transact"], metal = transact || [mode isEqual:@"present"];
        const int rounds = argc > 2 ? atoi(argv[2]) : 40, slow = argc > 3 ? MAX(atoi(argv[3]), 1) : 3;
        auto capture = (Capture)dlsym(RTLD_DEFAULT, "CGWindowListCreateImage");
        if (urgent) setprogname("WindowServer");
        static Painter p;
        p.slow = slow;

        static IOSurfaceRef surface[2][kSurfaces];
        static id<MTLTexture> texture[2][kSurfaces];
        for (int side = 0; side < 2; side++)
            for (int i = 0; i < kSurfaces; i++) texture[side][i] = p.wrap(surface[side][i] = newSurface());

        FILE *to = nullptr, *answers = nullptr;
        uint32_t contextId = 0;
        if (remote) {
            int in[2], out[2];
            pipe(in);
            pipe(out);
            posix_spawn_file_actions_t fa;
            posix_spawn_file_actions_init(&fa);
            posix_spawn_file_actions_adddup2(&fa, in[0], 0);
            posix_spawn_file_actions_adddup2(&fa, out[1], 1);
            for (int fd : {in[0], in[1], out[0], out[1]}) posix_spawn_file_actions_addclose(&fa, fd);
            char self[1024], id[kSurfaces][16], heavy[16];
            uint32_t n = sizeof self;
            _NSGetExecutablePath(self, &n);
            snprintf(heavy, sizeof heavy, "%d", slow);
            for (int i = 0; i < kSurfaces; i++) snprintf(id[i], sizeof id[i], "%u", IOSurfaceGetID(surface[1][i]));
            char *args[] = {self, (char *)"child", (char *)(host ? "1" : "0"), heavy, id[0], id[1], id[2], nullptr};
            pid_t pid;
            if (posix_spawn(&pid, self, &fa, nullptr, args, environ)) return 2;
            close(in[0]);
            close(out[1]);
            to = fdopen(in[1], "w");
            answers = fdopen(out[0], "r");
            if (fscanf(answers, "%u", &contextId) != 1 || fgetc(answers) != '\n') {
                fprintf(stderr, "the other process cannot reach the surfaces\n");
                return 2;
            }
        }
        auto line = [=]() { char text[64] = {}; return fgets(text, sizeof text, answers) != nullptr; };

        if (lock) {
            int busy = 0, wrong = 0;
            double waited = 0, idle = 0;
            for (int n = 0; n < rounds; n++) {
                const int i = n % kSurfaces, colour = n % 6 + 1;
                fprintf(to, "%d %d\n", i, colour);
                fflush(to);
                line();
                const double t0 = CACurrentMediaTime();
                const kern_return_t asked = IOSurfaceLock(surface[1][i], kIOSurfaceLockReadOnly | kIOSurfaceLockAvoidSync, nullptr);
                const double t1 = CACurrentMediaTime();
                if (asked == KERN_SUCCESS) IOSurfaceUnlock(surface[1][i], kIOSurfaceLockReadOnly | kIOSurfaceLockAvoidSync, nullptr);
                const double t2 = CACurrentMediaTime();
                IOSurfaceLock(surface[1][i], kIOSurfaceLockReadOnly, nullptr);
                const double t3 = CACurrentMediaTime();
                const uint8_t *px = (const uint8_t *)IOSurfaceGetBaseAddress(surface[1][i]) +
                                    IOSurfaceGetBytesPerRow(surface[1][i]) * kSize / 2 + kSize * 2;
                const int got = (px[2] > 127) | (px[1] > 127) << 1 | (px[0] > 127) << 2;
                IOSurfaceUnlock(surface[1][i], kIOSurfaceLockReadOnly, nullptr);
                line();
                const double t4 = CACurrentMediaTime();
                for (int k = 0; k < 100; k++) {
                    IOSurfaceLock(surface[1][i], kIOSurfaceLockReadOnly, nullptr);
                    IOSurfaceUnlock(surface[1][i], kIOSurfaceLockReadOnly, nullptr);
                }
                idle += (CACurrentMediaTime() - t4) / 100;
                busy += asked != KERN_SUCCESS;
                wrong += got != colour;
                waited += t3 - t2;
                if (!n) {
                    // Three states that have to answer at once: drawn and finished, written by the CPU, never written.
                    auto signal = (kern_return_t(*)(IOSurfaceRef, id, uint64_t, uint64_t))dlsym(RTLD_DEFAULT, "IOSurfaceSignalEvent");
                    id<EventCalls> event = [[NSClassFromString(@"IOSurfaceSharedEvent") alloc] init];
                    IOSurfaceRef plain[3] = {surface[0][0], surface[0][1], newSurface()};
                    p.finish(texture[0][0], 1);
                    IOSurfaceLock(plain[1], 0, nullptr);
                    IOSurfaceUnlock(plain[1], 0, nullptr);
                    for (int k = 0; k < 3; k++) {
                        const double s0 = CACurrentMediaTime();
                        const kern_return_t rc = signal(plain[k], event, k + 1, 0);
                        const uint64_t at = [event signaledValue];
                        const double s1 = CACurrentMediaTime();
                        const BOOL came = [event waitUntilSignaledValue:k + 1 timeoutMS:100];
                        printf("event %d: rc %#x, value %llu after %.1f us, came %d\n", k, rc, at, (s1 - s0) * 1e6, came);
                    }
                }
                if (!n) printf("asking took %.3f ms and returned %#x\n", (t1 - t0) * 1e3, asked);
            }
            printf("%s lock: said busy %d of %d, waited %.1f ms, %d wrong, %.2f us for a lock without waiting\n",
                   p.device.name.UTF8String, busy, rounds, waited * 1e3 / rounds, wrong, idle * 1e6 / rounds);
            return wrong;
        }
        if (read) {
            id<MTLBuffer> copy = [p.device newBufferWithLength:kSize * kSize * 4 options:MTLResourceStorageModeShared];
            int early = 0, wrong = 0;
            double commit = 0;
            for (int n = 0; n < rounds; n++) @autoreleasepool {
                const int i = n % kSurfaces, colour = n % 6 + 1;
                if (own) {
                    p.draw(texture[1][i], colour);
                } else {
                    fprintf(to, "%d %d\n", i, colour);
                    fflush(to);
                    line();
                }
                const int from = beside && n ? (n - 1) % kSurfaces : i, expected = beside && n ? (n - 1) % 6 + 1 : colour;
                id<MTLCommandBuffer> cb = [p.queue commandBuffer];
                id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
                [e copyFromTexture:texture[1][from] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(kSize, kSize, 1) toBuffer:copy destinationOffset:0
                    destinationBytesPerRow:kSize * 4 destinationBytesPerImage:kSize * kSize * 4];
                [e endEncoding];
                const double start = CACurrentMediaTime();
                [cb commit];
                [cb waitUntilScheduled];
                commit += CACurrentMediaTime() - start;
                [cb waitUntilCompleted];
                const uint8_t *px = (const uint8_t *)copy.contents + (kSize * kSize / 2 + kSize / 2) * 4;
                const int got = (px[2] > 127) | (px[1] > 127) << 1 | (px[0] > 127) << 2;
                early += got == kWhite;
                wrong += got != kWhite && got != expected;
                if (!own) line();
            }
            printf("%s %s: %d of %d early, %d wrong, %.2f ms to submit\n", p.device.name.UTF8String, mode.UTF8String, early,
                   rounds, wrong, commit * 1e3 / rounds);
            return early || wrong;
        }

        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(400, 420, kSize, kSize / 2)
                                                       styleMask:NSWindowStyleMaskBorderless
                                                         backing:NSBackingStoreBuffered defer:NO];
        window.level = NSFloatingWindowLevel;
        window.contentView.wantsLayer = YES;
        window.contentView.layer.backgroundColor = CGColorGetConstantColor(kCGColorBlack);
        [window orderFrontRegardless];
        CALayer *left = [CALayer layer], *right = nil;
        CAMetalLayer *metalLayer = nil;
        AVSampleBufferDisplayLayer *videoLayer = nil;
        if (metal) {
            right = metalLayer = [CAMetalLayer layer];
            metalLayer.device = p.device;
            metalLayer.framebufferOnly = NO;
            metalLayer.drawableSize = CGSizeMake(kSize, kSize);
            metalLayer.presentsWithTransaction = transact;
        } else if (video) {
            right = videoLayer = [AVSampleBufferDisplayLayer layer];
            videoLayer.videoGravity = AVLayerVideoGravityResize;
        } else if (host) {
            CALayerHost *h = [NSClassFromString(@"CALayerHost") layer];
            h.contextId = contextId;
            if (!contextId) fprintf(stderr, "no context\n");
            right = h;
        } else {
            right = [CALayer layer];
        }
        left.frame = CGRectMake(0, 0, kSize / 2, kSize / 2);
        right.frame = CGRectMake(kSize / 2, 0, kSize / 2, kSize / 2);
        for (CALayer *l in @[ left, right ]) {
            l.opaque = YES;
            [window.contentView.layer addSublayer:l];
        }
        [CATransaction flush];
        const uint32_t windowId = (uint32_t)window.windowNumber;

        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
          auto look = [&](int *a, int *b) {
              CGImageRef image = capture(CGRectNull, kCGWindowListOptionIncludingWindow, windowId,
                                         kCGWindowImageBoundsIgnoreFraming | kCGWindowImageBestResolution);
              if (!image) return false;
              *a = colourAt(image, 25, 50);
              *b = colourAt(image, 75, 50);
              CGImageRelease(image);
              return true;
          };
          int early = 0, missing = 0, looks = 0, whites = 0;
          usleep(300000);
          for (int n = 0; n < rounds; n++) {
              @autoreleasepool {
                  const int i = n % kSurfaces, colour = n % 6 + 1;
                  p.finish(texture[0][i], colour);
                  id<MTLCommandBuffer> last = nil;
                  id<CAMetalDrawable> drawable = nil;
                  CMSampleBufferRef sample = nullptr;
                  if (remote) {
                      fprintf(to, "%d %d\n", i, colour);
                      fflush(to);
                      line();
                  } else if (metal) {
                      drawable = [metalLayer nextDrawable];
                      if (!drawable) { missing++; continue; }
                      last = p.draw(drawable.texture, colour, transact ? nil : drawable);
                  } else {
                      last = p.draw(texture[1][i], colour);
                  }
                  const double start = CACurrentMediaTime();
                  if (video) {
                      CVPixelBufferRef pixels = nullptr;
                      CVPixelBufferCreateWithIOSurface(nullptr, surface[1][i], nullptr, &pixels);
                      CMVideoFormatDescriptionRef format = nullptr;
                      CMVideoFormatDescriptionCreateForImageBuffer(nullptr, pixels, &format);
                      CMSampleTimingInfo timing = {kCMTimeInvalid, CMClockGetTime(CMClockGetHostTimeClock()), kCMTimeInvalid};
                      CMSampleBufferCreateReadyWithImageBuffer(nullptr, pixels, format, &timing, &sample);
                      auto attachments = (CFMutableDictionaryRef)CFArrayGetValueAtIndex(
                          CMSampleBufferGetSampleAttachmentsArray(sample, true), 0);
                      CFDictionarySetValue(attachments, kCMSampleAttachmentKey_DisplayImmediately, kCFBooleanTrue);
                      [videoLayer enqueueSampleBuffer:sample];
                      CFRelease(sample);
                      CFRelease(format);
                      CVPixelBufferRelease(pixels);
                  }
                  [CATransaction begin];
                  [CATransaction setDisableActions:YES];
                  left.contents = (__bridge id)surface[0][i];
                  if (transact) [drawable present];
                  else if (!metal && !video && !host) right.contents = (__bridge id)surface[1][i];
                  [CATransaction commit];
                  [CATransaction flush];
                  int a = 0, b = 0;
                  bool white = false, shown = false;
                  if (hold) {
                      usleep(2500000);
                      if (look(&a, &b)) printf("%d: colour %d, capture says %d %d\n", n, colour, a, b);
                      fflush(stdout);
                      usleep(500000);
                      continue;
                  }
                  while (!shown && CACurrentMediaTime() - start < 0.2) {
                      if (!look(&a, &b)) continue;
                      looks++;
                      whites += b == kWhite;
                      white |= b == kWhite;
                      shown = a == colour && b == colour;
                  }
                  if (last) [last waitUntilCompleted];
                  if (remote) line();
                  early += white;
                  missing += !shown;
                  usleep(8000);
              }
          }
          printf("%s %s: %d of %d updates showed an unfinished surface (%d of %d captures), %d not on screen within 200 ms\n",
                 p.device.name.UTF8String, mode.UTF8String, early, rounds, whites, looks, missing);
          exit(early != 0);
        });
        [NSApp run];
    }
    return 0;
}
