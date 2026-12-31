// SPDX-License-Identifier: MIT
// How often the driver makes again what it had a moment ago, by its own counters. Every result is checked.
//   window   the driver takes this process for WindowServer. Another process owns three pictures and redraws them in turn,
//            this one looks each up, reads it with the GPU and lets go of it, as the compositor does with a window
//   recycle  as above, but the owner replaces its pictures all the time: a mapping must never show the picture before it
//   canvas   the owner is this process, as for the canvases of a web page: several sizes and numbers in turn
//   compute  hundreds of dispatches a frame, each with other buffers. The kernel writes single bytes, which the driver does
//            through the address of the buffer, so each dispatch needs a table of the addresses
//   gl       an OpenGL queue commits small command buffers: how many are submitted by the thread that commits
//   heap     textures in a heap that already holds many
// Without an argument: all. Exit code 1: a wrong result, or memory that did not go back.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <set>
#include <spawn.h>
#include <string>
#include <unistd.h>
#include <vector>

extern char **environ;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static int wrong, failures;

static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }
static double footprint() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count);
    return info.phys_footprint / 1048576.0;
}

// The counters are in the driver's device state, which is caught when it releases its first surface.
static __unsafe_unretained id state;
static IMP release;
static void catchRelease(__unsafe_unretained id self, SEL name, __unsafe_unretained id root) {
    state = self;
    ((void (*)(__unsafe_unretained id, SEL, __unsafe_unretained id))release)(self, name, root);
}
static uint64_t counter(const char *name) {
    Ivar ivar = state ? class_getInstanceVariable(object_getClass(state), name) : nullptr;
    return ivar ? *(uint64_t *)((char *)(__bridge void *)state + ivar_getOffset(ivar)) : 0;
}
static NSUInteger idle() {
    Ivar ivar = class_getInstanceVariable(object_getClass(state), "_idleIoSurfaceLru");
    return [(NSArray *)object_getIvar(state, ivar) count];
}
struct Count {
    uint64_t imports = counter("_diagIoSurfaceMisses"), hits = counter("_diagIoSurfaceIdleHits"),
             evicted = counter("_diagIoSurfaceEvictions"), unowned = counter("_diagIoSurfaceRejNoExt"),
             made = counter("_diagStagingBoAllocs"), taken = counter("_diagOwnedPoolHits"),
             missed = counter("_diagOwnedPoolMisses"), inlined = counter("_diagInlineSubmitCount");
};

static IOSurfaceRef picture(int width, int height, bool global) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth: @(width), (id)kIOSurfaceHeight: @(height),
        (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA'), @"IOSurfaceIsGlobal": @(global)});
}
static void paint(IOSurfaceRef s, int value) {
    IOSurfaceLock(s, 0, nullptr);
    memset(IOSurfaceGetBaseAddress(s), value, IOSurfaceGetAllocSize(s));
    IOSurfaceUnlock(s, 0, nullptr);
}
// A new texture, three pixels copied out of it, and the texture gone again. The time is that of making and freeing it.
// With letGo the texture is the last that holds the surface in this process.
static double use(IOSurfaceRef s, int expect, bool letGo = false) {
    double spent = 0, start = 0;
    @autoreleasepool {
        const NSUInteger w = IOSurfaceGetWidth(s), h = IOSurfaceGetHeight(s);
        id<MTLBuffer> out = [device newBufferWithLength:768 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        start = now();
        @autoreleasepool {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:w height:h mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead;
            id<MTLTexture> texture = [device newTextureWithDescriptor:d iosurface:s plane:0];
            spent += now() - start;
            if (letGo) CFRelease(s);
            if (!texture) ++wrong;
            id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
            const MTLOrigin at[3] = {{0, 0, 0}, {w / 2, h / 2, 0}, {w - 1, h - 1, 0}};
            for (int i = 0; i < 3; ++i)
                [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:at[i] sourceSize:MTLSizeMake(1, 1, 1)
                             toBuffer:out destinationOffset:256 * i destinationBytesPerRow:256 destinationBytesPerImage:256];
            [blit endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
        }
        const uint8_t *p = (const uint8_t *)out.contents;
        if (commands.status != MTLCommandBufferStatusCompleted || p[0] != expect || p[256] != expect || p[512] != expect) {
            if (++wrong < 5) printf("wrong: %d %d %d instead of %d\n", p[0], p[256], p[512], expect);
        }
        out = nil;
        commands = nil;
        start = now();
    }
    return spent + now() - start;
}

static pid_t start(std::vector<const char *> args, const posix_spawn_file_actions_t *files) {
    char path[4096];
    uint32_t size = sizeof(path);
    _NSGetExecutablePath(path, &size);
    args.insert(args.begin(), path);
    args.push_back(nullptr);
    pid_t pid = 0;
    posix_spawn(&pid, path, files, nullptr, (char **)args.data(), environ);
    return pid;
}

// Fills it with the GPU and returns when that is submitted, not when it is done.
static void draw(IOSurfaceRef s, int value) {
    @autoreleasepool {
        if (!device) device = MTLCreateSystemDefaultDevice(), queue = [device newCommandQueue];
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                       width:IOSurfaceGetWidth(s) height:IOSurfaceGetHeight(s) mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = [device newTextureWithDescriptor:d iosurface:s plane:0];
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        const double v = value / 255.0;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(v, v, v, v);
        id<MTLCommandBuffer> c = [queue commandBuffer];
        [[c renderCommandEncoderWithDescriptor:pass] endEncoding];
        [c commit];
        [c waitUntilScheduled];
    }
}

// The process that owns the pictures. "paint N V" fills picture N with the CPU, "draw N V" with the GPU, "new N V" replaces
// it first; answers with its number.
static int owner(int width, int height) {
    IOSurfaceRef s[3] = {};
    char verb[16];
    int n, value;
    while (scanf("%15s %d %d", verb, &n, &value) == 3) {
        if (!strcmp(verb, "new")) {
            if (s[n]) CFRelease(s[n]);
            s[n] = picture(width, height, true);
        }
        if (!strcmp(verb, "draw")) draw(s[n], value); else paint(s[n], value);
        printf("%u\n", IOSurfaceGetID(s[n]));
        fflush(stdout);
    }
    return 0;
}
struct Owner {
    FILE *to, *from;
    pid_t pid;
    Owner(int width, int height) {
        int in[2], out[2];
        pipe(in);
        pipe(out);
        posix_spawn_file_actions_t files;
        posix_spawn_file_actions_init(&files);
        posix_spawn_file_actions_adddup2(&files, in[0], 0);
        posix_spawn_file_actions_adddup2(&files, out[1], 1);
        for (int f : {in[0], in[1], out[0], out[1]}) posix_spawn_file_actions_addclose(&files, f);
        const std::string w = std::to_string(width), h = std::to_string(height);
        pid = start({"owner", w.c_str(), h.c_str()}, &files);
        close(in[0]);
        close(out[1]);
        to = fdopen(in[1], "w");
        from = fdopen(out[0], "r");
    }
    IOSurfaceID ask(const char *verb, int n, int value) {
        fprintf(to, "%s %d %d\n", verb, n, value);
        fflush(to);
        unsigned id = 0;
        if (fscanf(from, "%u", &id) != 1) ++wrong;
        return id;
    }
    void quit() {
        fclose(to);
        int status;
        waitpid(pid, &status, 0);
        fclose(from);
    }
};

static void window(int perSecond, int frames, const char *verb) {
    Owner app(2944, 1840);
    IOSurfaceID ids[3];
    for (int i = 0; i < 3; ++i) ids[i] = app.ask("new", i, i + 1);
    const Count before;
    double spent = 0;
    for (int f = 0; f < frames; ++f) {
        const double start = now();
        const int value = 1 + f % 250;
        app.ask(verb, f % 3, value);
        IOSurfaceRef s = IOSurfaceLookup(ids[f % 3]);
        spent += s ? use(s, value, true) : 0;
        wrong += !s;
        const double rest = 1000.0 / perSecond - (now() - start);
        if (rest > 0) usleep((useconds_t)(rest * 1000));
    }
    const Count after;
    printf("window, %s, %3d a second: %llu imports and %llu hits in %d frames, %.3f ms a frame to make and free the texture\n",
           verb, perSecond, after.imports - before.imports, after.hits - before.hits, frames, spent / frames);
    // The window closes. Its pictures must go as soon as nobody can want them again.
    const NSUInteger kept = idle();
    app.quit();
    const double closed = now();
    int left = 3;
    while (left && now() - closed < 3000) {
        usleep(10000);
        left = 0;
        for (IOSurfaceID id : ids)
            if (IOSurfaceRef s = IOSurfaceLookup(id)) CFRelease(s), ++left;
    }
    // A lookup is an owner as well, but only for a moment.
    printf("  closed with %lu mappings: %d of 3 pictures still there after %.0f ms\n", kept, left, now() - closed);
    failures += left != 0 || now() - closed > 600;
}

static void recycle() {
    Owner app(512, 512);
    std::set<IOSurfaceID> seen;
    IOSurfaceID ids[3] = {};
    int again = 0, looked = 0;
    const Count before;
    for (int f = 0; f < 400; ++f) {
        const int n = f % 3, value = 1 + (f * 37) % 250;
        ids[n] = app.ask(f < 3 || f % 2 ? "new" : "paint", n, value);
        again += f > 2 && f % 2 && !seen.insert(ids[n]).second;
        if (IOSurfaceRef s = IOSurfaceLookup(ids[n])) {
            use(s, value, true);
            ++looked;
        }
    }
    const Count after;
    printf("recycle: %d pictures looked up, a number came back %d times, %llu imports, %llu hits\n", looked, again,
           after.imports - before.imports, after.hits - before.hits);
    app.quit();
    usleep(700000);
    failures += idle() != 0;
}

static void canvas(int count, int width, int height, int pause) {
    std::vector<IOSurfaceRef> s;
    for (int i = 0; i < count; ++i) s.push_back(picture(width, height, false)), paint(s.back(), i + 1);
    for (int i = 0; i < count; ++i) use(s[i], i + 1);
    const Count before;
    double spent = 0;
    const int laps = std::max(2, 60 / count);
    for (int l = 0; l < laps; ++l)
        for (int i = 0; i < count; ++i) spent += use(s[i], i + 1), usleep(pause);
    const Count after;
    const int uses = laps * count;
    printf("canvas, %2d of %4.1f MB = %4.0f MB: %3llu imports in %d uses, %.3f ms a use\n", count, width * height / 262144.0,
           count * (width * height / 262144.0), after.imports - before.imports, uses, spent / uses);
    for (IOSurfaceRef x : s) CFRelease(x);
    s.clear();
    usleep(900000);
    failures += idle() != 0;
}

static void compute(bool region, int frames) {
    NSError *error = nil;
    NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void pick(device const uint *a [[buffer(0)]], device const uint *b [[buffer(1)]], device uchar *o [[buffer(2)]],"
        " constant uint &which [[buffer(3)]],\n#ifdef REGION\n uint grid [[grid_size]],\n#endif\n"
        " uint i [[thread_position_in_grid]]) {\n device const uint *p = which & 1 ? a : b;\n"
        " uint v = p[i] + which\n#ifdef REGION\n + grid\n#endif\n ;\n"
        " for (uint k = 0; k < 4; ++k) o[i * 4 + k] = uchar(v >> (8 * k)); }";
    MTLCompileOptions *options = [MTLCompileOptions new];
    if (region) options.preprocessorMacros = @{@"REGION": @1};
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    id<MTLComputePipelineState> pipeline =
        library ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"pick"] error:&error] : nil;
    if (!pipeline) {
        printf("no pipeline: %s\n", error.description.UTF8String);
        ++failures;
        return;
    }
    const int dispatches = 400, threads = 16;
    id<MTLBuffer> in = [device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    for (int i = 0; i < 16384; ++i) ((uint32_t *)in.contents)[i] = i * 7;
    id<MTLBuffer> out[3];
    for (auto &o : out) o = [device newBufferWithLength:dispatches * 256 options:MTLResourceStorageModeShared];
    dispatch_semaphore_t room = dispatch_semaphore_create(3);
    const Count before;
    double encode = 0;
    const double start = now();
    for (int f = 0; f < frames; ++f) @autoreleasepool {
        dispatch_semaphore_wait(room, DISPATCH_TIME_FOREVER);
        const double begin = now();
        id<MTLBuffer> target = out[f % 3];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> c = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [c setComputePipelineState:pipeline];
        [c setStageInRegion:MTLRegionMake1D(0, threads)];
        for (int d = 0; d < dispatches; ++d) {
            const uint32_t which = f * 1000 + d;
            [c setBuffer:in offset:(d % 64) * 256 atIndex:0];
            [c setBuffer:in offset:(64 + d % 64) * 256 atIndex:1];
            [c setBuffer:target offset:d * 256 atIndex:2];
            [c setBytes:&which length:4 atIndex:3];
            [c dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        [c endEncoding];
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.error) ++wrong;
            const uint32_t *o = (const uint32_t *)target.contents;
            int bad = 0;
            for (int d = 0; d < dispatches; ++d)
                for (int i = 0; i < threads; ++i) {
                    const uint32_t which = f * 1000 + d, at = ((which & 1 ? 0 : 64) + d % 64) * 64 + i;
                    bad += o[d * 64 + i] != at * 7 + which + (region ? threads : 0);
                }
            wrong += bad != 0;
            dispatch_semaphore_signal(room);
        }];
        [commands commit];
        encode += now() - begin;
    }
    for (int i = 0; i < 3; ++i) dispatch_semaphore_wait(room, DISPATCH_TIME_FOREVER);
    const double all = now() - start;
    for (int i = 0; i < 3; ++i) dispatch_semaphore_signal(room);
    const Count after;
    printf("compute%s: %llu blocks made, %llu taken from the pool in %d dispatches; %.2f us a dispatch to encode, %.1f ms in all\n",
           region ? " with grid size" : "", after.made - before.made, after.taken - before.taken, frames * dispatches,
           encode * 1000 / frames / dispatches, all);
}

static void gl(bool isGl) {
    id<MTLCommandQueue> q = [device newCommandQueue];
    SEL set = sel_registerName("setIsOpenGLQueue:"), wait = sel_registerName("commitAndWaitUntilSubmitted");
    if (![q respondsToSelector:set] || !class_getInstanceMethod(object_getClass([q commandBuffer]), wait)) return;
    if (isGl) ((void (*)(id, SEL, BOOL))objc_msgSend)(q, set, YES);
    id<MTLBuffer> b = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    const Count before;
    const int rounds = 2000;
    const double start = now();
    double most = 0;
    id<MTLCommandBuffer> last = nil;
    for (int i = 0; i < rounds; ++i) @autoreleasepool {
        const double begin = now();
        // What flushing an OpenGL context does: the preparation first, then the drawing, which waits until it is submitted.
        for (int k = 0; k < 2; ++k) {
            id<MTLCommandBuffer> c = [q commandBuffer];
            id<MTLBlitCommandEncoder> blit = [c blitCommandEncoder];
            [blit fillBuffer:b range:NSMakeRange(64 * k, 64) value:(uint8_t)(i + k)];
            [blit endEncoding];
            if (k) ((BOOL (*)(id, SEL))objc_msgSend)(c, wait); else [c commit];
            last = c;
        }
        most = std::max(most, now() - begin);
    }
    const double spent = now() - start;
    [last waitUntilCompleted];
    const uint8_t *p = (const uint8_t *)b.contents;
    wrong += p[0] != (uint8_t)(rounds - 1) || p[64] != (uint8_t)rounds;
    const Count after;
    printf("%s: %llu of %d submitted by the thread that commits, %.1f us a flush, longest %.2f ms\n", isGl ? "gl queue" : "queue",
           after.inlined - before.inlined, 2 * rounds, spent * 1000 / rounds, most);
}

static void heap(int held) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModePrivate;
    MTLHeapDescriptor *h = [MTLHeapDescriptor new];
    h.storageMode = MTLStorageModePrivate;
    const MTLSizeAndAlign size = [device heapTextureSizeAndAlignWithDescriptor:d];
    h.size = (size.size + size.align) * (held + 4);
    id<MTLHeap> heap = [device newHeapWithDescriptor:h];
    NSMutableArray *keep = [NSMutableArray array];
    for (int i = 0; i < held; ++i) if (id t = [heap newTextureWithDescriptor:d]) [keep addObject:t];
    const int rounds = 3000;
    const double start = now();
    for (int i = 0; i < rounds; ++i) @autoreleasepool {
        if (![heap newTextureWithDescriptor:d]) ++wrong;
    }
    printf("heap that holds %4lu textures: %.2f us to make and free another\n", keep.count, (now() - start) * 1000 / rounds);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setlinebuf(stdout);
        const std::string mode = argc > 1 ? argv[1] : "all";
        if (mode == "owner") return owner(atoi(argv[2]), atoi(argv[3]));
        if (mode == "all") {
            for (const char *m : {"window", "recycle", "canvas", "compute", "gl", "heap"}) {
                int status = 1;
                waitpid(start({m}, nullptr), &status, 0);
                failures += status != 0;
            }
            return failures != 0;
        }
        const bool compositor = mode == "window" || mode == "recycle";
        if (compositor) setprogname("WindowServer");
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        Method method = class_getInstanceMethod(NSClassFromString(@"NMV2DeviceState"), NSSelectorFromString(@"_releaseIoSurfaceRoot:"));
        if (method) release = method_setImplementation(method, (IMP)catchRelease);
        IOSurfaceRef first = picture(64, 64, false);
        paint(first, 9);
        use(first, 9);
        CFRelease(first);
        if (method && !state) {
            printf("no surface was released\n");
            return 2;
        }
        usleep(300000);
        const double start = footprint();
        if (mode == "window") window(120, 240, "paint"), window(120, 360, "draw"), window(60, 120, "draw"), window(30, 60, "paint");
        if (mode == "recycle") recycle();
        if (mode == "canvas") {
            canvas(3, 2944, 1600, 4000);
            canvas(4, 2944, 1840, 4000);
            canvas(3, 3840, 2160, 4000);
            canvas(5, 3840, 2160, 4000);
            canvas(3, 6016, 3384, 4000);
            // What the driver does when the system runs out of memory: nothing may stay.
            std::vector<IOSurfaceRef> held;
            for (int i = 0; i < 4; ++i) held.push_back(picture(2944, 1600, false)), paint(held[i], i + 1), use(held[i], i + 1);
            const NSUInteger before = state ? idle() : 0;
            SEL purge = sel_registerName("_purgeIdleIoSurfaceRootsForFault:bumpEpoch:");
            if (state) ((BOOL (*)(id, SEL, BOOL, BOOL))objc_msgSend)(state, purge, NO, NO);
            printf("memory pressure: %lu mappings before, %lu after\n", before, state ? idle() : 0);
            failures += state && idle();
            for (int i = 0; i < 4; ++i) use(held[i], i + 1), CFRelease(held[i]);
            usleep(900000);
            canvas(48, 512, 512, 1000);
            canvas(100, 512, 512, 1000);
        }
        if (mode == "compute") compute(false, 60), compute(true, 60);
        if (mode == "gl") gl(false), gl(true);
        if (mode == "heap") for (int held : {0, 100, 1000, 3000}) heap(held);
        usleep(1200000);
        const double left = footprint() - start;
        if (compositor || mode == "canvas") {
            printf("%.0f MB more than at the start, %lu mappings kept\n", left, state ? idle() : 0);
            failures += left > 16 || (state && idle());
        }
        printf("%s: wrong=%d failures=%d %s\n", mode.c_str(), wrong, failures, wrong || failures ? "FAIL" : "PASS");
        return wrong || failures;
    }
}
