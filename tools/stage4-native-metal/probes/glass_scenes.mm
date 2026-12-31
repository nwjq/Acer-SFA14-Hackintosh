// SPDX-License-Identifier: MIT
// WS=1 ./glass_scenes [frames] [scene]     WS=1 takes the code paths that the bundle uses only for WindowServer
//
// Speed of CoreAnimation scenes with glass whose background changes on every frame, so that no blur can be reused:
//   window    a window that is translucent as a whole
//   controls  twelve rounded glass tiles with vibrant symbols, like Control Center
//   mission   eight windows with a glass sidebar, drawn at another scale on every frame, like Mission Control
//   scroll    an opaque window whose content moves, without any glass
// Prints the time between frames with three of them in flight and a digest of the last frame.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <QuartzCore/QuartzCore.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>
#include <vector>

@interface NSObject (CoreAnimationSPI)
+ (id)filterWithType:(NSString *)type;
@end
@interface CABackdropLayer : CALayer
@property(copy) NSString *groupName;
@property double scale;
@end

static constexpr int kWidth = 2944, kHeight = 1840, kWarmUp = 60;

static id filter(NSString *type, NSDictionary *values) {
    id f = [NSClassFromString(@"CAFilter") filterWithType:type];
    for (NSString *key in values) [f setValue:values[key] forKey:key];
    return f;
}

static id vibrancy() {
    const float m[20] = {1, 0, 0, 0, -1, 0, 1, 0, 0, -1, 0, 0, 1, 0, -1, 0, 0, 0, 1, 0};
    return filter(@"vibrantColorMatrixSourceOver", @{
        @"inputColorMatrix" : [NSValue valueWithBytes:m objCType:"{CAColorMatrix=ffffffffffffffffffff}"],
        @"inputBackdropAware" : @YES
    });
}

static id picture(int w, int h, unsigned seed) {
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c = CGBitmapContextCreate(nullptr, w, h, 8, 0, space,
                                           uint32_t(kCGImageAlphaPremultipliedFirst) | kCGBitmapByteOrder32Little);
    srand(seed);
    for (int i = 0; i < 60; i++) {
        CGContextSetRGBFillColor(c, (rand() % 100) / 100., (rand() % 100) / 100., (rand() % 100) / 100., 1);
        CGContextFillRect(c, i ? CGRectMake(rand() % w, rand() % h, w / 6, h / 6) : CGRectMake(0, 0, w, h));
    }
    CGImageRef image = CGBitmapContextCreateImage(c);
    CGContextRelease(c);
    CGColorSpaceRelease(space);
    return CFBridgingRelease(image);
}

static double nowMs() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }


static CALayer *box(CGRect frame, double gray, double alpha, double radius) {
    CALayer *layer = [CALayer layer];
    layer.frame = frame;
    CGColorRef color = CGColorCreateSRGB(gray, gray, gray, alpha);
    layer.backgroundColor = color;
    CGColorRelease(color);
    layer.cornerRadius = radius;
    return layer;
}

static CALayer *glass(CGRect frame, NSString *group, double blurRadius, double radius) {
    CALayer *holder = [CALayer layer];
    holder.frame = frame;
    holder.cornerRadius = radius;
    holder.masksToBounds = YES;
    CABackdropLayer *blur = [NSClassFromString(@"CABackdropLayer") layer];
    blur.frame = holder.bounds;
    blur.scale = 0.25;
    blur.groupName = group;
    blur.filters = @[
        filter(@"gaussianBlur", @{@"inputRadius" : @(blurRadius), @"inputNormalizeEdges" : @YES}),
        filter(@"colorSaturate", @{@"inputAmount" : @1.6})
    ];
    [holder addSublayer:blur];
    CALayer *tint = box(holder.bounds, 0.9, 1, 0);
    tint.opacity = 0.6;
    tint.compositingFilter = vibrancy();
    [holder addSublayer:tint];
    return holder;
}

static void text(CALayer *parent, CGRect frame) {
    CALayer *layer = box(frame, 0, 1, 4);
    layer.opacity = 0.5;
    layer.compositingFilter = vibrancy();
    [parent addSublayer:layer];
}

static bool run(id<MTLDevice> device, const char *scene, int frames) {
    id<MTLCommandQueue> queue = [device newCommandQueue];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:kWidth
                                                                                 height:kHeight
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth : @(kWidth),
        (id)kIOSurfaceHeight : @(kHeight),
        (id)kIOSurfaceBytesPerElement : @4,
        (id)kIOSurfacePixelFormat : @((unsigned)'BGRA')
    });
    id<MTLTexture> target = [device newTextureWithDescriptor:td iosurface:surface plane:0];
    NSArray *pages = @[ picture(1234, 807, 5), picture(1234, 807, 6) ];
    NSArray *walls = @[ picture(kWidth / 2, kHeight / 2, 1), picture(kWidth / 2, kHeight / 2, 2) ];
    CALayer *root = [CALayer layer];
    root.frame = CGRectMake(0, 0, kWidth, kHeight);
    CALayer *page = [CALayer layer];
    NSMutableArray<CALayer *> *windows = [NSMutableArray array];
    const bool isWindow = !strcmp(scene, "window"), isScroll = !strcmp(scene, "scroll");
    if (isWindow) {
        CALayer *window = glass(CGRectMake(0, 100, kWidth, 1646), @"window", 60, 32);
        page.frame = CGRectMake(460, 16, 2468, 1614);
        page.cornerRadius = 14;
        page.masksToBounds = YES;
        page.contents = pages[0];
        [window addSublayer:page];
        for (int i = 0; i < 12; i++) text(window, CGRectMake(40, 100 + i * 60, 300, 26));
        [root addSublayer:window];
    } else if (!strcmp(scene, "controls")) {
        for (int i = 0; i < 12; i++) {
            const bool wide = i % 5 == 0;
            CALayer *tile = glass(CGRectMake(1900 + (i % 3) * 330, 120 + (i / 3) * 330, wide ? 320 : 300, 300), @"controls", 30, 60);
            for (int k = 0; k < 4; k++) text(tile, CGRectMake(40, 40 + k * 56, 200, 28));
            [root addSublayer:tile];
        }
    } else if (!strcmp(scene, "mission")) {
        for (int i = 0; i < 8; i++) {
            CALayer *window = [CALayer layer];
            window.frame = CGRectMake(60 + (i % 4) * 710, 120 + (i / 4) * 860, 680, 780);
            window.shadowOpacity = 0.4;
            window.shadowRadius = 40;
            CGPathRef path = CGPathCreateWithRoundedRect(window.bounds, 20, 20, nullptr);
            window.shadowPath = path;
            CGPathRelease(path);
            CALayer *body = [CALayer layer];
            body.frame = window.bounds;
            body.cornerRadius = 20;
            body.masksToBounds = YES;
            [window addSublayer:body];
            CALayer *side = glass(CGRectMake(0, 0, 200, 780), [NSString stringWithFormat:@"w%d", i], 40, 0);
            for (int k = 0; k < 10; k++) text(side, CGRectMake(20, 40 + k * 50, 150, 22));
            [body addSublayer:side];
            CALayer *content = [CALayer layer];
            content.frame = CGRectMake(200, 0, 480, 780);
            content.contents = pages[i & 1];
            [body addSublayer:content];
            [root addSublayer:window];
            [windows addObject:window];
        }
    } else if (isScroll) {
        root.contents = walls[0];
        CALayer *window = box(CGRectMake(200, 100, 2500, 1600), 1, 1, 20);
        window.masksToBounds = YES;
        page.frame = CGRectMake(0, 0, 2500, 3200);
        page.contents = pages[0];
        [window addSublayer:page];
        [root addSublayer:window];
    } else {
        return printf("no scene %s\n", scene), false;
    }

    CARenderer *renderer = [CARenderer rendererWithMTLTexture:target options:@{kCARendererMetalCommandQueue : queue}];
    renderer.layer = root;
    renderer.bounds = root.frame;
    std::vector<double> ms;
    double before = 0;
    NSMutableArray<id<MTLCommandBuffer>> *flying = [NSMutableArray array];
    for (int f = 0; f < frames + kWarmUp; f++) {
        @autoreleasepool {
            [CATransaction begin];
            [CATransaction setDisableActions:YES];
            if (isScroll) page.position = CGPointMake(1250, 1600 - (f * 13) % 1500);
            else root.contents = walls[f & 1];
            for (CALayer *w in windows) {
                const double s = 0.5 + 0.5 * ((f * 7) % 61) / 61.0;
                w.transform = CATransform3DMakeScale(s, s, 1);
            }
            [CATransaction commit];
            [CATransaction flush];
            [renderer beginFrameAtTime:1000 + f / 90.0 timeStamp:nullptr];
            [renderer addUpdateRect:root.frame];
            [renderer render];
            [renderer endFrame];
            id<MTLCommandBuffer> last = [queue commandBuffer];
            [last commit];
            // Three frames in flight keep the GPU busy, so that its clock stays up and the time between two
            // completions is the time that one frame takes.
            [flying addObject:last];
            if (flying.count == 3) {
                [flying[0] waitUntilCompleted];
                [flying removeObjectAtIndex:0];
                const double now = nowMs();
                if (f > kWarmUp) ms.push_back(now - before);
                before = now;
            }
        }
    }
    [flying.lastObject waitUntilCompleted];
    std::sort(ms.begin(), ms.end());
    IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr);
    const auto *base = static_cast<const unsigned char *>(IOSurfaceGetBaseAddress(surface));
    const size_t stride = IOSurfaceGetBytesPerRow(surface);
    unsigned long long digest = 1469598103934665603ull;
    for (int y = 0; y < kHeight; y++) {
        const auto *row = reinterpret_cast<const unsigned long long *>(base + y * stride);
        for (int x = 0; x < kWidth / 2; x++) digest = (digest ^ row[x]) * 1099511628211ull;
    }
    if (const char *file = getenv("SAVE")) {
        if (FILE *f = fopen([NSString stringWithFormat:@"%s.%s", file, scene].UTF8String, "wb")) {
            for (int y = 0; y < kHeight; y++) fwrite(base + y * stride, 4, kWidth, f);
            fclose(f);
        }
    }
    IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
    CFRelease(surface);
    printf("%-9s wall median %.2f ms  90%% %.2f ms  digest %016llx\n", scene, ms[ms.size() / 2], ms[ms.size() * 9 / 10],
           digest);
    return true;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (getenv("WS")) setprogname("WindowServer");
        const int frames = argc > 1 ? std::max(20, atoi(argv[1])) : 60;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 2;
        printf("%s, %dx%d, %d frames\n", device.name.UTF8String, kWidth, kHeight, frames);
        bool good = true;
        for (const char *scene : {"window", "controls", "mission", "scroll"})
            if (argc < 3 || !strcmp(argv[2], scene)) good &= run(device, scene, frames);
        return !good;
    }
}
