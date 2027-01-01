// SPDX-License-Identifier: MIT
// Desktop scenes as CoreAnimation composites them for the window server: windows whose contents are linear IOSurfaces, over a
// wallpaper, drawn into a compressed target. Each scene runs as it is and with compressed copies in place of the surfaces that do
// not change (made beforehand, so their cost is not in it): the most that such copies could save. Arguments: [frames] [scene].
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
#include <set>
#include <vector>
@interface NSObject (CoreAnimationSPI)
+ (id)filterWithType:(NSString *)type;
@end
@interface CABackdropLayer : CALayer
@property(copy) NSString *groupName;
@property double scale;
@end
static const int W = 2944, H = 1840;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static bool packing;
static std::set<uint32_t> moving;                    // surfaces that change: never replaced
static std::map<uint32_t, id<MTLTexture>> copies;
static uint64_t binds, replaced;
static id<MTLTexture> replace(id<MTLTexture> t) {
    IOSurfaceRef s = t ? t.iosurface : nullptr;
    if (!s) return t;
    ++binds;
    const uint32_t name = IOSurfaceGetID(s);
    if (!packing || moving.count(name)) return t;
    ++replaced;
    __strong id<MTLTexture> &c = copies[name];
    if (!c) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixelFormat width:t.width height:t.height mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; d.storageMode = MTLStorageModePrivate; d.swizzle = t.swizzle;
        c = [dev newTextureWithDescriptor:d];
        static id<MTLCommandQueue> other = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [other commandBuffer];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromTexture:t toTexture:c]; [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    return c;
}
static void (*bindOne)(id, SEL, id, NSUInteger);
static void (*bindMany)(id, SEL, const id *, NSRange);
static void one(id self, SEL name, id<MTLTexture> t, NSUInteger i) { bindOne(self, name, replace(t), i); }
static void many(id self, SEL name, const id *t, NSRange r) {
    id list[128];
    for (NSUInteger i = 0; i < r.length && i < 128; ++i) list[i] = t ? replace(t[i]) : nil;
    bindMany(self, name, list, r);
}
static bool listing;                                  // LIST=frame: what is drawn in that frame
static id (*pass)(id, SEL, MTLRenderPassDescriptor *);
static void (*pipeline)(id, SEL, id<MTLRenderPipelineState>);
static void (*scissor)(id, SEL, MTLScissorRect);
static void (*drawIndexed)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id, NSUInteger);
static void (*drawInstanced)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id, NSUInteger, NSUInteger);
static void (*drawPlain)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger);
static id passes(id self, SEL name, MTLRenderPassDescriptor *d) {
    if (listing) {
        printf("   pass");
        for (int i = 0; i < 4; ++i) if (auto a = d.colorAttachments[i]; a.texture)
            printf("  [%d] %lux%lu fmt %lu mode %lu load %lu store %lu", i, a.texture.width, a.texture.height, a.texture.pixelFormat, a.texture.storageMode, a.loadAction, a.storeAction);
        printf("\n");
    }
    return pass(self, name, d);
}
static int frame, generic, firstGeneric = -1, lastGeneric = -1;  // CoreAnimation's shaders for everything are slow
static void pipelines(id self, SEL name, id<MTLRenderPipelineState> p) {
    if ([p.label containsString:@"Xghfc"]) { ++generic; if (firstGeneric < 0) firstGeneric = frame; lastGeneric = frame; }
    if (listing) printf("     pipeline %s\n", p.label.UTF8String ?: "-"); pipeline(self, name, p); }
static void scissors(id self, SEL name, MTLScissorRect r) { if (listing) printf("     scissor %lu,%lu %lux%lu\n", r.x, r.y, r.width, r.height); scissor(self, name, r); }
static void indexed(id self, SEL name, MTLPrimitiveType t, NSUInteger n, MTLIndexType i, id b, NSUInteger o) { if (listing) printf("     draw %lu\n", n); drawIndexed(self, name, t, n, i, b, o); }
static void instanced(id self, SEL name, MTLPrimitiveType t, NSUInteger n, MTLIndexType i, id b, NSUInteger o, NSUInteger c) { if (listing) printf("     draw %lu x %lu\n", n, c); drawInstanced(self, name, t, n, i, b, o, c); }
static void plain(id self, SEL name, MTLPrimitiveType t, NSUInteger a, NSUInteger n) { if (listing) printf("     draw plain %lu\n", n); drawPlain(self, name, t, a, n); }
static NSMutableArray<id<MTLCommandBuffer>> *sent;    // everything that the queue has handed out
static id (*make[3])(id, SEL, id);
template <int K> static id made(id self, SEL name, id arg) {
    id cb = make[K](self, name, arg);
    if (cb && self == queue && sent && [sent indexOfObjectIdenticalTo:cb inRange:NSMakeRange(sent.count - std::min<NSUInteger>(sent.count, 2), std::min<NSUInteger>(sent.count, 2))] == NSNotFound) [sent addObject:cb];
    return cb;
}
static id filter(NSString *type, NSDictionary *values) {
    id f = [NSClassFromString(@"CAFilter") filterWithType:type];
    for (NSString *key in values) [f setValue:values[key] forKey:key];
    return f;
}
static IOSurfaceRef page(int w, int h, uint32_t tint, bool photo) {
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @(h),
        (id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfacePixelFormat : @((unsigned)'BGRA')});
    IOSurfaceLock(s, 0, nullptr);
    uint32_t seed = tint | 1;
    for (int y = 0; y < h; ++y) {
        uint32_t *line = (uint32_t *)((char *)IOSurfaceGetBaseAddress(s) + y * IOSurfaceGetBytesPerRow(s));
        for (int x = 0; x < w; ++x) {
            uint32_t v = y < 80 ? 0xffd8d8dc : x < 400 ? 0xffe8e8ee ^ (tint & 0x0f0f0f) : 0xfffafafa;
            if (y > 100 && y % 36 < 18 && x % 700 > 40 && x % 700 < 560 && ((x * 7 + y * 13 + tint) % 11) < 4) v = 0xff303034;
            if (photo) { seed = seed * 1664525u + 1013904223u; v = 0xff000000u | ((x / 9 + (seed >> 28)) & 255) << 16 | ((y / 7 + (seed >> 24 & 15)) & 255) << 8 | ((x + y) / 13 + (seed >> 20 & 15) & 255); }
            line[x] = v;
        }
    }
    IOSurfaceUnlock(s, 0, nullptr);
    return s;
}
static CALayer *window(CGRect frame, id contents) {
    CALayer *w = [CALayer layer];
    w.frame = frame; w.shadowOpacity = 0.4; w.shadowRadius = 40;
    CGPathRef path = CGPathCreateWithRoundedRect(w.bounds, 20, 20, nullptr); w.shadowPath = path; CGPathRelease(path);
    CALayer *body = [CALayer layer];
    body.frame = w.bounds; body.cornerRadius = 20; body.masksToBounds = YES; body.contents = contents;
    [w addSublayer:body];
    return w;
}
static CALayer *glass(CGRect frame) {
    CALayer *holder = [CALayer layer];
    holder.frame = frame; holder.cornerRadius = 40; holder.masksToBounds = YES;
    CABackdropLayer *blur = [NSClassFromString(@"CABackdropLayer") layer];
    blur.frame = holder.bounds; blur.scale = 0.25; blur.groupName = @"glass";
    blur.filters = @[ filter(@"gaussianBlur", @{@"inputRadius" : @30, @"inputNormalizeEdges" : @YES}), filter(@"colorSaturate", @{@"inputAmount" : @1.6}) ];
    [holder addSublayer:blur];
    CALayer *tint = [CALayer layer];
    tint.frame = holder.bounds; tint.opacity = 0.4;
    CGColorRef c = CGColorCreateSRGB(0.9, 0.9, 0.9, 1); tint.backgroundColor = c; CGColorRelease(c);
    [holder addSublayer:tint];
    return holder;
}
struct Result { double ms, tick; uint64_t digest; double bound, swapped, mib, area; };
static Result run(const char *scene, bool packed, int frames, id<MTLComputePipelineState> ruler) {
    auto is = [&](const char *n) { return !strcmp(scene, n); };
    packing = packed; moving.clear(); copies.clear();
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> target = [dev newTextureWithDescriptor:td];
    CALayer *root = [CALayer layer]; root.frame = CGRectMake(0, 0, W, H);
    CALayer *wall = [CALayer layer]; wall.frame = root.frame; wall.contents = CFBridgingRelease(page(W, H, 77, true)); [root addSublayer:wall];
    NSMutableArray<CALayer *> *windows = [NSMutableArray array];
    const int count = is("mission") ? 8 : is("translucent") ? 4 : 5;
    for (int i = 0; i < count; ++i) {
        const CGRect f = is("mission") ? CGRectMake(40 + i % 4 * 720, 100 + i / 4 * 860, 700, 800) : CGRectMake(60 + i * 260, 60 + i * 70, 1500, 1300);
        CALayer *w = window(f, CFBridgingRelease(page(is("mission") ? 1400 : 1500, is("mission") ? 1600 : 1300, 1000 + i * 37, i % 4 == 3)));
        if (is("translucent")) w.opacity = 0.85;
        [root addSublayer:w]; [windows addObject:w];
    }
    NSMutableArray *film = [NSMutableArray array]; // three buffers in turn, as a layer that is drawn all the time has
    if (is("video") || is("scroll")) for (int i = 0; i < 3; ++i) {
        IOSurfaceRef s = page(is("video") ? 960 : 1500, is("video") ? 540 : 1300, 5000 + i, is("video"));
        moving.insert(IOSurfaceGetID(s)); [film addObject:CFBridgingRelease(s)];
    }
    CALayer *player = nil;
    if (is("video")) { player = window(CGRectMake(1900, 1200, 960, 540), film[0]); [root addSublayer:player]; }
    if (is("scroll")) player = windows.lastObject;
    CALayer *second = nil;
    if (is("spaces")) { second = [CALayer layer]; second.frame = CGRectMake(W, 0, W, H); second.contents = CFBridgingRelease(page(W, H, 9, false)); [root addSublayer:second]; }
    if (is("panel")) { CALayer *g = glass(CGRectMake(1200, 200, 900, 1200)); [root addSublayer:g]; [windows addObject:g]; }
    CARenderer *renderer = [CARenderer rendererWithMTLTexture:target options:@{kCARendererMetalCommandQueue : queue}];
    renderer.layer = root; renderer.bounds = root.frame;
    id<MTLBuffer> scratch = [dev newBufferWithLength:1024 options:MTLResourceStorageModePrivate];
    sent = [NSMutableArray array];
    std::vector<NSUInteger> marks; // the kernel of each frame
    const int warm = 130; // until CoreAnimation has compiled the shaders of the scene
    generic = 0; firstGeneric = lastGeneric = -1;
    uint64_t b0 = 0, r0 = 0;
    double area = 0; // drawn of the screen
    for (int f = 0; f < frames + warm; ++f) @autoreleasepool {
        if (f == warm) { b0 = binds; r0 = replaced; }
        frame = f;
        listing = getenv("LIST") && f == warm + 2;
        if (listing) printf("  %s %s\n", scene, packed ? "copies" : "linear");
        [CATransaction begin]; [CATransaction setDisableActions:YES];
        const double t = (f * 7 % 61) / 61.0;
        if (is("drag") || is("panel") || is("translucent")) windows.lastObject.position = CGPointMake(1700 + 300 * t, 900 + 120 * t);
        if (is("mission")) for (CALayer *w in windows) w.transform = CATransform3DMakeScale(0.6 + 0.4 * t, 0.6 + 0.4 * t, 1);
        if (is("spaces")) root.sublayerTransform = CATransform3DMakeTranslation(-W * t, 0, 0);
        if (player) player.sublayers[0].contents = film[f % 3];
        [CATransaction commit]; [CATransaction flush];
        marks.push_back(sent.count);
        id<MTLCommandBuffer> tick = [queue commandBuffer];
        id<MTLComputeCommandEncoder> c = [tick computeCommandEncoder];
        [c setComputePipelineState:ruler]; [c setBuffer:scratch offset:0 atIndex:0];
        [c dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [c endEncoding]; [tick commit];
        [renderer beginFrameAtTime:1000 + f / 120.0 timeStamp:nullptr];
        if (f >= warm) { const CGRect u = CGRectIntersection([renderer updateBounds], root.frame); area += u.size.width * u.size.height / (double(W) * H) / frames; }
        [renderer render]; [renderer endFrame]; // only what has changed, like the window server
        id<MTLCommandBuffer> last = [queue commandBuffer]; [last commit];
        if (marks.size() > 3) [sent[marks[marks.size() - 3]] waitUntilCompleted];
    }
    std::vector<double> ms, ticks;
    [sent.lastObject waitUntilCompleted];
    NSArray<id<MTLCommandBuffer>> *all = sent; sent = nil;
    marks.push_back(all.count);
    double before = 0;
    for (size_t f = 0; f + 1 < marks.size(); ++f) {
        double busy = 0;
        for (NSUInteger i = marks[f]; i < marks[f + 1]; ++i) {
            if (all[i].status != MTLCommandBufferStatusCompleted) continue;
            const double t = std::max(0.0, all[i].GPUEndTime - std::max(before, all[i].GPUStartTime)) * 1e3;
            before = std::max(before, all[i].GPUEndTime);
            if (getenv("EACH") && f + 3 == marks.size()) printf("    %s %s cb %d: %.3f ms, starts %.3f after the last\n", scene, packed ? "copies" : "linear", int(i - marks[f]), (all[i].GPUEndTime - all[i].GPUStartTime) * 1e3, (all[i].GPUStartTime - (i ? all[i - 1].GPUEndTime : 0)) * 1e3);
            if (i > marks[f]) busy += t; else if (int(f) >= warm) ticks.push_back(t);
        }
        if (int(f) >= warm) ms.push_back(busy);
    }
    std::vector<double> ratio;
    for (size_t i = 0; i < ms.size(); ++i) ratio.push_back(ms[i] / ticks[i]);
    std::sort(ratio.begin(), ratio.end()); std::sort(ticks.begin(), ticks.end());
    if (getenv("EACH")) printf("    kernel %.3f %.3f %.3f ms\n", ticks[0], ticks[ticks.size() / 2], ticks.back());
    id<MTLBuffer> out = [dev newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:out destinationOffset:0
        destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
    [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
    static std::vector<uint8_t> first; static const char *of;
    const uint8_t *now = (const uint8_t *)out.contents;
    if (of != scene) { of = scene; first.assign(now, now + W * H * 4); }
    int wrong = 0, worst = 0;
    for (int i = 0; i < W * H * 4; ++i) if (int d = abs(now[i] - first[i])) { ++wrong; worst = std::max(worst, d); }
    if (wrong) printf("  %s %s: %d bytes differ from the first run, by %d at most\n", scene, packed ? "copies" : "linear", wrong, worst);
    uint64_t sum = 1469598103934665603ull;
    for (int i = 0; i < W * H; ++i) sum = (sum ^ ((const uint32_t *)out.contents)[i]) * 1099511628211ull;
    printf("  %s %s: generic shader bound %d times, frames %d to %d of %d\n", scene, packed ? "copies" : "linear", generic, firstGeneric, lastGeneric, frames + warm);
    double mib = 0;
    for (auto &c : copies) mib += c.second.width * c.second.height * 4 / 1048576.;
    return {ratio[ratio.size() / 2], ticks[0], sum, double(binds - b0) / frames, double(replaced - r0) / frames, mib, area};
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IONBF, 0);
        setprogname("WindowServer");
        const int frames = argc > 1 ? atoi(argv[1]) : 60;
        dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue];
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void ruler(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
            "uint h = i; for (uint k = 0; k < 600; ++k) h = h * 1664525u + (h >> 7) + 1013904223u; out[i & 255] = h; }" options:nil error:&e];
        id<MTLComputePipelineState> ruler = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ruler"] error:&e];
        { // the encoder class of this driver
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget; d.storageMode = MTLStorageModePrivate;
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor]; rp.colorAttachments[0].texture = [dev newTextureWithDescriptor:d];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
            Class k = object_getClass(r); [r endEncoding]; [cb commit];
            auto hook = [](Class c, SEL n, IMP f) { return method_setImplementation(class_getInstanceMethod(c, n), f); };
            pass = (decltype(pass))hook(object_getClass(cb), @selector(renderCommandEncoderWithDescriptor:), (IMP)passes);
            pipeline = (decltype(pipeline))hook(k, @selector(setRenderPipelineState:), (IMP)pipelines);
            scissor = (decltype(scissor))hook(k, @selector(setScissorRect:), (IMP)scissors);
            drawPlain = (decltype(drawPlain))hook(k, @selector(drawPrimitives:vertexStart:vertexCount:), (IMP)plain);
            drawIndexed = (decltype(drawIndexed))hook(k, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:), (IMP)indexed);
            drawInstanced = (decltype(drawInstanced))hook(k, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:), (IMP)instanced);
            Method a = class_getInstanceMethod(k, @selector(setFragmentTexture:atIndex:)), b = class_getInstanceMethod(k, @selector(setFragmentTextures:withRange:));
            bindOne = (decltype(bindOne))method_setImplementation(a, (IMP)one);
            bindMany = (decltype(bindMany))method_setImplementation(b, (IMP)many);
        }
        {
            Class k = object_getClass(queue);
            SEL names[] = {@selector(commandBuffer), @selector(commandBufferWithUnretainedReferences), @selector(commandBufferWithDescriptor:)};
            IMP own[] = {(IMP)made<0>, (IMP)made<1>, (IMP)made<2>};
            for (int i = 0; i < 3; ++i) make[i] = (id (*)(id, SEL, id))method_setImplementation(class_getInstanceMethod(k, names[i]), own[i]);
        }
        // When does the seed of a surface change: when the drawing is submitted, or when it is done?
        {
            IOSurfaceRef s = page(256, 256, 1, false);
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:256 mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
            id<MTLTexture> t = [dev newTextureWithDescriptor:d iosurface:s plane:0];
            id<MTLBuffer> scratch = [dev newBufferWithLength:1024 options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
            [c setComputePipelineState:ruler]; [c setBuffer:scratch offset:0 atIndex:0];
            [c dispatchThreads:MTLSizeMake(4 << 20, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [c endEncoding];
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = t; rp.colorAttachments[0].loadAction = MTLLoadActionClear; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
            uint32_t was = IOSurfaceGetSeed(s);
            const double begin = CACurrentMediaTime();
            [cb commit];
            double changed[4] = {}; int n = 0; double done = 0;
            while (CACurrentMediaTime() - begin < 0.5 && (!done || CACurrentMediaTime() - done - begin < 0.02)) {
                const uint32_t now = IOSurfaceGetSeed(s);
                if (now != was) { if (n < 4) changed[n++] = CACurrentMediaTime() - begin; was = now; }
                if (!done && cb.status >= MTLCommandBufferStatusCompleted) done = CACurrentMediaTime() - begin;
            }
            printf("seed changes %d times: %.2f %.2f ms after the commit; GPU ran until %.2f ms\n", n, changed[0] * 1e3, changed[1] * 1e3, done * 1e3);
        }
        struct Line { const char *name; Result a, b; };
        std::vector<Line> lines;
        const double fastest = 0.517; // of the kernel, at 1250 MHz
        for (const char *scene : {"drag", "translucent", "mission", "spaces", "video", "scroll", "panel"}) {
            if (argc > 2 && strcmp(argv[2], scene)) continue;
            for (int again = 0; again < 2; ++again) {
            Line l{scene, run(scene, false, frames, ruler), run(scene, true, frames, ruler)};
            printf("%s\n", scene);
 lines.push_back(l); }
        }
        for (const Line &l : lines)
            printf("%-12s linear %6.3f ms  copies %6.3f ms  saves %6.3f ms (%4.1f%%)  surfaces bound %.1f, replaced %.1f a frame, %5.1f MiB  draws %.2f %.2f of the screen  %016llx %016llx\n", l.name, l.a.ms * fastest,
                   l.b.ms * fastest, (l.a.ms - l.b.ms) * fastest, 100 * (1 - l.b.ms / l.a.ms), l.a.bound, l.b.swapped, l.b.mib, l.a.area, l.b.area, l.a.digest, l.b.digest);
    }
}
