// SPDX-License-Identifier: MIT
// Blurs of many sizes as CoreAnimation renders them off screen. It has several implementations and picks one by the
// size of the blur and by what the Metal device reports, supportsTileShaders among others.
//   blur_paths save FILE       writes the images
//   blur_paths compare FILE    prints the largest and the mean difference to them, and the time of a frame
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <time.h>
#include <vector>

@interface NSObject (CoreAnimationSPI)
+ (id)filterWithType:(NSString *)type;
@end
@interface CABackdropLayer : CALayer
@property(copy) NSString *groupName;
@property double scale;
@end

static constexpr int kWidth = 2944, kHeight = 1840, kWarmUp = 20;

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


// Count the tile functions that CoreAnimation dispatches.
static int tileDispatches;
static void (*originalDispatch)(id, SEL, MTLSize);
static void countDispatch(id self, SEL sel, MTLSize size) {
    ++tileDispatches;
    originalDispatch(self, sel, size);
}
static void countTiles(id<MTLDevice> device) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.colorAttachments[0].texture = [device newTextureWithDescriptor:td];
    id<MTLCommandBuffer> cb = [[device newCommandQueue] commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
    Method m = class_getInstanceMethod(object_getClass(e), @selector(dispatchThreadsPerTile:));
    originalDispatch = (void (*)(id, SEL, MTLSize))method_setImplementation(m, (IMP)countDispatch);
    [e endEncoding];
    [cb commit];
}

struct Variant { double scale, radius; const char *quality; bool backdrop, luma; };

static bool run(id<MTLDevice> device, const Variant &v, int frames, FILE *file, bool save) {
    const int w = 1472, h = 920;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> target = [device newTextureWithDescriptor:td];
    CALayer *root = [CALayer layer];
    root.frame = CGRectMake(0, 0, w, h);
    root.contents = picture(w / 2, h / 2, 1);
    NSDictionary *inputs = @{@"inputRadius" : @(v.radius), @"inputNormalizeEdges" : @YES, @"inputQuality" : @(v.quality)};
    CALayer *layer = v.backdrop ? (CALayer *)[NSClassFromString(@"CABackdropLayer") layer] : [CALayer layer];
    layer.frame = CGRectMake(100, 60, w - 200, h - 120);
    if (v.backdrop) ((CABackdropLayer *)layer).scale = v.scale;
    else layer.contents = picture(w / 2, h / 2, 5);
    if (v.luma) [layer setValue:@YES forKey:@"tracksLuma"];
    layer.filters = @[ filter(@"gaussianBlur", inputs) ];
    [root addSublayer:layer];
    CARenderer *renderer = [CARenderer rendererWithMTLTexture:target options:@{kCARendererMetalCommandQueue : queue}];
    renderer.layer = root;
    renderer.bounds = root.frame;
    tileDispatches = 0;
    std::vector<double> ms;
    NSArray *pages = @[ picture(w / 2, h / 2, 1), picture(w / 2, h / 2, 2) ];
    for (int f = 0; f < frames + 10; f++) {
        @autoreleasepool {
            [CATransaction begin];
            [CATransaction setDisableActions:YES];
            root.contents = pages[f & 1];
            [CATransaction commit];
            [CATransaction flush];
            [renderer beginFrameAtTime:1000 + f / 90.0 timeStamp:nullptr];
            [renderer addUpdateRect:root.frame];
            [renderer render];
            const double start = nowMs();
            [renderer endFrame];
            id<MTLCommandBuffer> last = [queue commandBuffer];
            [last commit];
            [last waitUntilCompleted];
            if (f >= 10) ms.push_back(nowMs() - start);
        }
    }
    std::sort(ms.begin(), ms.end());
    std::vector<unsigned char> image(w * h * 4), old(image.size());
    [target getBytes:image.data() bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    int most = 0;
    double sum = 0;
    if (save) {
        fwrite(image.data(), 1, image.size(), file);
    } else if (fread(old.data(), 1, old.size(), file) != old.size()) {
        return printf("reference too short\n"), false;
    } else {
        for (size_t i = 0; i < image.size(); ++i) {
            const int d = abs(image[i] - old[i]);
            most = std::max(most, d);
            sum += d;
        }
    }
    printf("%-8s scale %.2f radius %3.0f %-7s luma %d: median %.2f ms, %d tile dispatches, difference max %d mean %.4f\n", v.backdrop ? "backdrop" : "layer",
           v.scale, v.radius, v.quality, v.luma, ms[ms.size() / 2], tileDispatches, most, sum / image.size());
    return most <= 3;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) return printf("usage: %s save|compare FILE\n", argv[0]), 2;
        setvbuf(stdout, nullptr, _IOLBF, 0);
        const bool save = !strcmp(argv[1], "save");
        if (getenv("WS")) setprogname("WindowServer");
        FILE *file = fopen(argv[2], save ? "wb" : "rb");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !file) return 2;
        countTiles(device);
        int cases = 0, failures = 0;
        for (bool backdrop : {true, false})
            for (double scale : {1., .5, .25})
                for (double radius : {4., 20., 60., 150.})
                    for (const char *quality : {"default", "low", "high"}) {
                        if (!backdrop && scale < 1) continue;
                        ++cases;
                        failures += !run(device, {scale, radius, quality, backdrop, backdrop && radius == 20}, 20, file, save);
                    }
        fclose(file);
        printf("%d cases, %d failures\n", cases, failures);
        return failures != 0;
    }
}
