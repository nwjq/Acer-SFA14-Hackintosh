// SPDX-License-Identifier: MIT
// clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation -framework IOSurface surface_cache.mm -o surface_cache
// The driver keeps the mapping of a surface for a moment after its last texture. This measures, with the driver's
// own counters, whether a large canvas survives small surfaces going through the same cache, and whether the mapping
// of a surface with two planes goes once its owner lets go.
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <mach/mach.h>
#include <objc/runtime.h>
#include <unistd.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static int wrong;

// The counters are in the driver's device state, which is caught when it releases its first surface.
static __unsafe_unretained id state;
static IMP release;
static void catchRelease(__unsafe_unretained id self, SEL name, __unsafe_unretained id root) {
    state = self;
    ((void (*)(__unsafe_unretained id, SEL, __unsafe_unretained id))release)(self, name, root);
}
static uint64_t counter(const char *name) {
    Ivar ivar = class_getInstanceVariable(object_getClass(state), name);
    return ivar ? *(uint64_t *)((char *)(__bridge void *)state + ivar_getOffset(ivar)) : 0;
}
struct Counters { uint64_t hits, misses, idle; };
static Counters counters() {
    Ivar ivar = class_getInstanceVariable(object_getClass(state), "_idleIoSurfaceLru");
    NSArray *idle = object_getIvar(state, ivar);
    return {counter("_diagIoSurfaceIdleHits") + counter("_diagIoSurfaceActiveHits"), counter("_diagIoSurfaceMisses"),
            idle.count};
}
static double footprint() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count);
    return info.phys_footprint / 1048576.0;
}
static IOSurfaceRef surface(unsigned width, unsigned height) {
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth: @(width),
        (id)kIOSurfaceHeight: @(height), (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA')});
    IOSurfaceLock(s, 0, nullptr);
    memset(IOSurfaceGetBaseAddress(s), width & 255, IOSurfaceGetAllocSize(s));
    IOSurfaceUnlock(s, 0, nullptr);
    return s;
}
// A new texture on the surface, one pixel copied out of it, and the texture gone again.
static void use(IOSurfaceRef s, MTLPixelFormat format, NSUInteger plane, int expect) {
    @autoreleasepool {
        const bool planar = IOSurfaceGetPlaneCount(s) > 1;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
            width:planar ? IOSurfaceGetWidthOfPlane(s, plane) : IOSurfaceGetWidth(s)
            height:planar ? IOSurfaceGetHeightOfPlane(s, plane) : IOSurfaceGetHeight(s) mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> texture = [device newTextureWithDescriptor:d iosurface:s plane:plane];
        id<MTLBuffer> out = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(1, 1, 1) toBuffer:out destinationOffset:0 destinationBytesPerRow:256
          destinationBytesPerImage:256];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (!texture || commands.status != MTLCommandBufferStatusCompleted || ((uint8_t *)out.contents)[0] != expect) ++wrong;
    }
}
static void useBgra(IOSurfaceRef s) { use(s, MTLPixelFormatBGRA8Unorm, 0, IOSurfaceGetWidth(s) & 255); }

static IOSurfaceRef video(unsigned width, unsigned height) {
    CVPixelBufferRef pixels = nullptr;
    CVPixelBufferCreate(nullptr, width, height, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                        (__bridge CFDictionaryRef)@{(id)kCVPixelBufferIOSurfacePropertiesKey: @{}}, &pixels);
    CVPixelBufferLockBaseAddress(pixels, 0);
    for (int p = 0; p < 2; ++p)
        memset(CVPixelBufferGetBaseAddressOfPlane(pixels, p), 60 + p,
               CVPixelBufferGetBytesPerRowOfPlane(pixels, p) * CVPixelBufferGetHeightOfPlane(pixels, p));
    CVPixelBufferUnlockBaseAddress(pixels, 0);
    IOSurfaceRef s = (IOSurfaceRef)CFRetain(CVPixelBufferGetIOSurface(pixels));
    CVPixelBufferRelease(pixels);
    return s;
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        Method method = class_getInstanceMethod(NSClassFromString(@"NMV2DeviceState"), NSSelectorFromString(@"_releaseIoSurfaceRoot:"));
        if (!method) {
            printf("not this driver\n");
            return 2;
        }
        release = method_setImplementation(method, (IMP)catchRelease);
        IOSurfaceRef first = surface(64, 64);
        useBgra(first);
        CFRelease(first);
        if (!state) {
            printf("no surface was released\n");
            return 2;
        }
        int failures = 0;

        // A canvas larger than the budget of a client (16 MB) has a slot of its own. Three small surfaces of 6 MB
        // overflow the budget of the others.
        IOSurfaceRef canvas = surface(4096, 2048), small[3];
        for (int i = 0; i < 3; ++i) small[i] = surface(1024 + 4 * i, 1536);
        useBgra(canvas);
        for (auto s : small) useBgra(s);
        uint64_t canvasMisses = 0, smallMisses = 0;
        const int rounds = 100;
        double canvasMs = 0;
        for (int round = 0; round < rounds; ++round) {
            Counters before = counters();
            const CFAbsoluteTime start = CFAbsoluteTimeGetCurrent();
            useBgra(canvas);
            canvasMs += (CFAbsoluteTimeGetCurrent() - start) * 1e3;
            canvasMisses += counters().misses - before.misses;
            before = counters();
            // Two small ones fit the budget and the third puts out the oldest, so in turn none of them is ever kept.
            for (auto s : small) useBgra(s);
            smallMisses += counters().misses - before.misses;
        }
        printf("canvas among small surfaces: canvas imported again %llu of %d times (%.2f ms a use), small ones %llu of %d\n",
               canvasMisses, rounds, canvasMs / rounds, smallMisses, 3 * rounds);
        failures += canvasMisses > rounds / 10;
        for (auto s : small) CFRelease(s);
        CFRelease(canvas);
        usleep(1200000);

        // Both planes of a video frame, alternately, while its owner keeps it.
        IOSurfaceRef frame = video(3840, 2160);
        Counters before = counters();
        for (int i = 0; i < 50; ++i) use(frame, MTLPixelFormatR8Unorm, 0, 60), use(frame, MTLPixelFormatRG8Unorm, 1, 61);
        Counters after = counters();
        printf("two planes in turn: %llu imports and %llu cache hits in 100 uses\n", after.misses - before.misses,
               after.hits - before.hits);
        failures += after.misses - before.misses > 10;
        CFRelease(frame);
        usleep(1200000);

        // The owner lets a frame go while its textures are still there, as a video player does with a queue of frames.
        const double start = footprint();
        uint64_t stuck = 0;
        double most = 0;
        for (int i = 0; i < 20; ++i) @autoreleasepool {
            IOSurfaceRef one = video(3840, 2160);
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                        width:3840 height:2160 mipmapped:NO];
            id<MTLTexture> y, c;
            @autoreleasepool {
                y = [device newTextureWithDescriptor:d iosurface:one plane:0];
                d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm width:1920 height:1080 mipmapped:NO];
                // Every other frame the chroma is written as well, which needs a mapping of another kind.
                if (i & 1) d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                c = [device newTextureWithDescriptor:d iosurface:one plane:1];
                CFRelease(one);
                y = nil;
                c = nil;
            }
            stuck = counters().idle > stuck ? counters().idle : stuck;
            most = footprint() - start > most ? footprint() - start : most;
        }
        usleep(1200000);
        printf("20 frames released by their owner: at most %llu mappings kept, %.0f MB; %llu kept and %.0f MB after 1.2 s\n",
               stuck, most, counters().idle, footprint() - start);
        failures += counters().idle != 0;
        printf("wrong=%d failures=%d\n%s\n", wrong, failures, wrong || failures ? "FAIL" : "PASS");
        return wrong || failures;
    }
}
