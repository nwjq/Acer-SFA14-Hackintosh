// SPDX-License-Identifier: MIT
// WS=1 ./glass_scenes [frames] [scene]     WS=1 takes the code paths that the bundle uses only for WindowServer
//
// Speed of CoreAnimation scenes with glass whose background changes on every frame, so that no blur can be reused:
//   window    a window that is translucent as a whole
//   controls  twelve rounded glass tiles with vibrant symbols, like Control Center
//   mission   eight windows with a glass sidebar, drawn at another scale on every frame, like Mission Control
//   scroll    an opaque window whose content moves, without any glass
// Prints the GPU time of a frame, the CPU time to build and submit it, the time between frames with three of them in flight, and
// a digest of the last frame. A fixed kernel in every frame shows the clock of the GPU (ruler). GPU times are multiplied by
// kRuler / ruler, which takes most of the effect of the clock away. Lock the clock anyway to compare drivers.
// TRACE=1 lists the passes of a frame with their targets, draws and GPU time. The samples end the merging of passes, so the sum is
// slightly larger than the time of a frame. TRACE=2 also lists the draws. PACE=120 draws so many frames a second,
// which shows the CPU time of a GPU that sleeps between frames. SAVE=name writes name.scene, the raw BGRA pixels of the last frame.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <QuartzCore/QuartzCore.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <objc/runtime.h>
#include <string>
#include <time.h>
#include <unistd.h>
#include <vector>

@interface NSObject (CoreAnimationSPI)
+ (id)filterWithType:(NSString *)type;
@end
@interface CABackdropLayer : CALayer
@property(copy) NSString *groupName;
@property double scale;
@end

static constexpr int kWidth = 2944, kHeight = 1840, kWarmUp = 60;

// ---- TRACE ----
static constexpr double kRuler = 159.6; // us, at the highest clock of the X1E
struct Pass { std::string text, details; int draws = 0, barriers = 0, pipelines = 0; std::vector<double> us; };
static struct {
    int level = 0;
    bool on = false, list = false;
    id<MTLCounterSampleBuffer> samples;
    size_t next = 0;
    std::vector<Pass> passes;
    std::vector<std::pair<size_t, id<MTLCounterSampleBuffer>>> frames;
    id<MTLComputePipelineState> ruler;
    id<MTLBuffer> scratch;
    std::vector<double> rulers;
} trace;
static std::string describe(id<MTLTexture> t) {
    if (!t) return "-";
    static const std::map<NSUInteger, const char *> names = {{10, "r8"}, {70, "rgba8"}, {71, "rgba8s"}, {80, "bgra8"}, {81, "bgra8s"}, {90, "rgb10a2"}, {94, "bgr10a2"}, {92, "rg11b10f"}, {115, "rgba16f"}, {25, "r16f"}, {552, "xr10"}, {554, "xr10s"}};
    const auto name = names.find(t.pixelFormat);
    std::string layout = "?";
    if (Ivar v = class_getInstanceVariable(object_getClass(t), "_layout")) {
        const uint16_t l = *reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>((__bridge const void *)t) + ivar_getOffset(v));
        layout = l == 0 ? "linear" : l == 1 ? "ubwc" : l == 2 ? "gmem" : l == 3 ? "tiled" : "scanout";
    }
    char line[160];
    snprintf(line, sizeof line, "%lux%lu %s %s%s%s", (unsigned long)t.width, (unsigned long)t.height,
             name == names.end() ? std::to_string(t.pixelFormat).c_str() : name->second, layout.c_str(), t.iosurface ? " surface" : t.heap ? " heap" : "",
             t.storageMode == MTLStorageModeMemoryless ? " memoryless" : "");
    return line;
}
template <typename Block> static void wrap(Class c, SEL sel, Block (^make)(IMP)) {
    Method m = class_getInstanceMethod(c, sel);
    if (!m) return;
    IMP old = method_getImplementation(m);
    id block = make(old);
    class_replaceMethod(c, sel, imp_implementationWithBlock(block), method_getTypeEncoding(m));
}
static void note(const char *format, ...) {
    if (!trace.on || !trace.list || trace.passes.empty() || trace.level < 2) return;
    char line[300];
    va_list a;
    va_start(a, format);
    vsnprintf(line, sizeof line, format, a);
    va_end(a);
    trace.passes[trace.next - 1].details += std::string("        ") + line + "\n";
}
static void drew(unsigned long vertices, unsigned long instances) {
    if (!trace.on || !trace.list || !trace.next) return;
    trace.passes[trace.next - 1].draws++;
    note("draw %lu x%lu", vertices, instances);
}
static size_t beginPass(const std::string &text) {
    const size_t i = trace.next++;
    if (trace.passes.size() <= i) trace.passes.resize(i + 1);
    if (trace.list) trace.passes[i].text = text;
    return i;
}
static void traceEncoder(id encoder) {
    static Class seen;
    Class c = object_getClass(encoder);
    if (seen == c) return;
    seen = c;
    using S = SEL;
    wrap(c, @selector(drawPrimitives:vertexStart:vertexCount:), ^(IMP old) { return ^(id me, NSUInteger p, NSUInteger s, NSUInteger n) {
        drew(n, 1); ((void (*)(id, S, NSUInteger, NSUInteger, NSUInteger))old)(me, @selector(drawPrimitives:vertexStart:vertexCount:), p, s, n); }; });
    wrap(c, @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:), ^(IMP old) { return ^(id me, NSUInteger p, NSUInteger s, NSUInteger n, NSUInteger i) {
        drew(n, i); ((void (*)(id, S, NSUInteger, NSUInteger, NSUInteger, NSUInteger))old)(me, @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:), p, s, n, i); }; });
    wrap(c, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:), ^(IMP old) { return ^(id me, NSUInteger p, NSUInteger n, NSUInteger t, id b, NSUInteger o) {
        drew(n, 1); ((void (*)(id, S, NSUInteger, NSUInteger, NSUInteger, id, NSUInteger))old)(me, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:), p, n, t, b, o); }; });
    wrap(c, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:), ^(IMP old) { return ^(id me, NSUInteger p, NSUInteger n, NSUInteger t, id b, NSUInteger o, NSUInteger i) {
        drew(n, i); ((void (*)(id, S, NSUInteger, NSUInteger, NSUInteger, id, NSUInteger, NSUInteger))old)(me, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:), p, n, t, b, o, i); }; });
    wrap(c, @selector(setRenderPipelineState:), ^(IMP old) { return ^(id me, id<MTLRenderPipelineState> p) {
        if (trace.on && trace.list && trace.next) trace.passes[trace.next - 1].pipelines++, note("pipeline %s", p.label.UTF8String ?: "");
        ((void (*)(id, S, id))old)(me, @selector(setRenderPipelineState:), p); }; });
    wrap(c, @selector(setFragmentTexture:atIndex:), ^(IMP old) { return ^(id me, id<MTLTexture> t, NSUInteger i) {
        if (t) note("texture %lu: %s", i, describe(t).c_str());
        ((void (*)(id, S, id, NSUInteger))old)(me, @selector(setFragmentTexture:atIndex:), t, i); }; });
    wrap(c, @selector(setFragmentTextures:withRange:), ^(IMP old) { return ^(id me, const __unsafe_unretained id *t, NSRange r) {
        for (NSUInteger i = 0; i < r.length; ++i) if (t[i]) note("texture %lu: %s", r.location + i, describe(t[i]).c_str());
        ((void (*)(id, S, const __unsafe_unretained id *, NSRange))old)(me, @selector(setFragmentTextures:withRange:), t, r); }; });
    wrap(c, @selector(setScissorRect:), ^(IMP old) { return ^(id me, MTLScissorRect r) {
        note("scissor %lu %lu %lux%lu", r.x, r.y, r.width, r.height); ((void (*)(id, S, MTLScissorRect))old)(me, @selector(setScissorRect:), r); }; });
    wrap(c, @selector(setViewport:), ^(IMP old) { return ^(id me, MTLViewport r) {
        note("viewport %.0f %.0f %.0fx%.0f", r.originX, r.originY, r.width, r.height); ((void (*)(id, S, MTLViewport))old)(me, @selector(setViewport:), r); }; });
    for (NSString *name in @[ @"textureBarrier" ]) {
        SEL sel = NSSelectorFromString(name);
        wrap(c, sel, ^(IMP old) { return ^(id me) {
            if (trace.on && trace.list && trace.next) trace.passes[trace.next - 1].barriers++, note("barrier");
            ((void (*)(id, S))old)(me, sel); }; });
    }
}
static void startTrace(id<MTLDevice> device, id<MTLCommandBuffer> cb) {
    static bool once;
    if (once) return;
    once = true;
    Class c = object_getClass(cb);
    wrap(c, @selector(renderCommandEncoderWithDescriptor:), ^(IMP old) { return ^id(id me, MTLRenderPassDescriptor *d) {
        if (trace.on) {
            static const char *const loads[] = {"any", "load", "clear"}, *const stores[] = {"drop", "store", "resolve", "both", "?", "?"};
            std::string text;
            for (int i = 0; i < 4; ++i) {
                MTLRenderPassColorAttachmentDescriptor *a = d.colorAttachments[i];
                if (!a.texture) continue;
                char value[80] = "";
                if (a.loadAction == MTLLoadActionClear) snprintf(value, sizeof value, "(%g %g %g %g)", a.clearColor.red, a.clearColor.green, a.clearColor.blue, a.clearColor.alpha);
                text += (text.empty() ? "" : " + ") + describe(a.texture) + " " + loads[a.loadAction] + value + "/" + stores[a.storeAction];
            }
            if (d.renderTargetWidth) text += " area " + std::to_string(d.renderTargetWidth) + "x" + std::to_string(d.renderTargetHeight);
            const size_t i = beginPass(text);
            if (trace.samples && i < 255) {
                d.sampleBufferAttachments[0].sampleBuffer = trace.samples;
                d.sampleBufferAttachments[0].startOfVertexSampleIndex = i * 2;
                d.sampleBufferAttachments[0].endOfVertexSampleIndex = MTLCounterDontSample;
                d.sampleBufferAttachments[0].startOfFragmentSampleIndex = MTLCounterDontSample;
                d.sampleBufferAttachments[0].endOfFragmentSampleIndex = i * 2 + 1;
            }
        }
        id e = ((id(*)(id, SEL, id))old)(me, @selector(renderCommandEncoderWithDescriptor:), d);
        if (trace.on) d.sampleBufferAttachments[0].sampleBuffer = nil;
        if (e) traceEncoder(e);
        return e; }; });
    for (NSString *name in @[ @"computeCommandEncoder", @"blitCommandEncoder" ]) {
        SEL sel = NSSelectorFromString(name);
        wrap(c, sel, ^(IMP old) { return ^id(id me) { if (trace.on) beginPass(name.UTF8String); return ((id(*)(id, SEL))old)(me, sel); }; });
    }
}
static void newTraceSamples(id<MTLDevice> device) {
    id<MTLCounterSet> set = nil;
    for (id<MTLCounterSet> s in device.counterSets) if ([s.name isEqual:MTLCommonCounterSetTimestamp]) set = s;
    auto d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = set;
    d.sampleCount = 512;
    d.storageMode = MTLStorageModeShared;
    NSError *error = nil;
    trace.samples = [device newCounterSampleBufferWithDescriptor:d error:&error];
    if (!trace.samples) printf("no samples: %s\n", error.localizedDescription.UTF8String);
}
static void measureClock(id<MTLDevice> device, id<MTLCommandBuffer> cb) {
    if (!trace.ruler) {
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void ruler(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
            "uint h = i; for (uint k = 0; k < 600; ++k) h = h * 1664525u + (h >> 7) + 1013904223u; out[i & 255] = h; }" options:nil error:&error];
        trace.ruler = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"ruler"] error:&error];
        trace.scratch = [device newBufferWithLength:1024 options:MTLResourceStorageModePrivate];
    }
    auto d = [MTLComputePassDescriptor computePassDescriptor];
    d.sampleBufferAttachments[0].sampleBuffer = trace.samples;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 510;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 511;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDescriptor:d];
    [e setComputePipelineState:trace.ruler];
    [e setBuffer:trace.scratch offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(16384, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
}
static double printTrace() {
    double span = 0;
    for (auto &[count, buffer] : trace.frames) {
        NSData *data = [buffer resolveCounterRange:NSMakeRange(0, 512)];
        const auto *t = static_cast<const MTLCounterResultTimestamp *>(data.bytes);
        if (!t) continue;
        const double ruler = (t[511].timestamp - t[510].timestamp) / 1000.;
        trace.rulers.push_back(ruler);
        for (size_t i = 0; i < std::min<size_t>(count, 255); ++i)
            if (t[i * 2].timestamp && t[i * 2 + 1].timestamp > t[i * 2].timestamp) trace.passes[i].us.push_back((t[i * 2 + 1].timestamp - t[i * 2].timestamp) / 1000. * kRuler / ruler);
    }
    for (size_t i = 0; i < trace.passes.size(); ++i) {
        Pass &p = trace.passes[i];
        std::sort(p.us.begin(), p.us.end());
        // without the slowest tenth, which waited for other programs
        const size_t n = p.us.size() - p.us.size() / 10;
        double us = 0;
        for (size_t k = 0; k < n; ++k) us += p.us[k] / n;
        span += us;
        if (trace.level) printf("  %2zu %6.1f us  draws %2d pipelines %2d barriers %2d  %s\n%s", i, us, p.draws, p.pipelines, p.barriers, p.text.c_str(), p.details.c_str());
    }
    trace.passes.clear();
    trace.frames.clear();
    return span / 1000;
}
// ---- end of TRACE ----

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
    std::vector<double> ms, cpu;
    double before = 0;
    NSMutableArray<id<MTLCommandBuffer>> *flying = [NSMutableArray array];
    for (int f = 0; f < frames + kWarmUp; f++) {
        @autoreleasepool {
            {
                if (!f) startTrace(device, [queue commandBuffer]);
                trace.on = f >= frames + kWarmUp - 32;
                trace.list = f == frames + kWarmUp - 1;
                trace.next = 0;
                if (trace.on) newTraceSamples(device);
            }
            static const double pace = getenv("PACE") ? 1000 / atof(getenv("PACE")) : 0; // ms
            static double due;
            if (pace) {
                if (const double wait = due - nowMs(); wait > 0) usleep(useconds_t(wait * 1000));
                due = std::max(due, nowMs() - pace) + pace;
            }
            const uint64_t cpuBegin = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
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
            if (trace.on) trace.frames.push_back({trace.next, trace.samples});
            trace.on = false;
            if (f > kWarmUp) cpu.push_back((clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpuBegin) / 1e6);
            id<MTLCommandBuffer> last = [queue commandBuffer];
            if (f >= frames + kWarmUp - 32) measureClock(device, last);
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
    const double gpu = printTrace(); // the sum over the passes
    for (auto *v : {&ms, &cpu}) std::sort(v->begin(), v->end());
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
    std::sort(trace.rulers.begin(), trace.rulers.end());
    const double ruler = trace.rulers.empty() ? 0 : trace.rulers[trace.rulers.size() / 2];
    trace.rulers.clear();
    printf("%-9s GPU %.3f ms (ruler %.1f us)  CPU %.2f ms  wall median %.2f ms  90%% %.2f ms  digest %016llx\n", scene, gpu, ruler,
           cpu[cpu.size() / 5], ms[ms.size() / 2], ms[ms.size() * 9 / 10], digest);
    return true;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (getenv("WS")) setprogname("WindowServer");
        if (const char *t = getenv("TRACE")) trace.level = atoi(t);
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
