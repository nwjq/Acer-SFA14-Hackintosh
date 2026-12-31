// SPDX-License-Identifier: MIT
// Shader cache writes in a sandbox that denies fsync and F_FULLFSYNC, as the one of WebKit's GPU process does
// (UniXNU/NativeMetal PR 117). Needs the disk cache (nm.py run --keep-cache). Both the MSL library and the
// IR3 function must be published with no temporary file left, and a damaged MSL entry must not be used.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sandbox.h>
#include <unistd.h>

static int failures, checks;
static void report(const char *name, bool pass) {
    printf("%s %s\n", pass ? "PASS" : "FAIL", name);
    checks++;
    failures += !pass;
}

static NSArray<NSString *> *files(NSString *dir) {
    NSMutableArray *found = [NSMutableArray array];
    for (NSString *name in [[NSFileManager defaultManager] enumeratorAtPath:dir]) {
        NSString *path = [dir stringByAppendingPathComponent:name];
        BOOL isDir = NO;
        if ([[NSFileManager defaultManager] fileExistsAtPath:path isDirectory:&isDir] && !isDir)
            [found addObject:path];
    }
    return found;
}

static uint32_t run(id<MTLDevice> dev, NSString *source) {
    NSError *error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&error];
    id<MTLFunction> fn = [lib newFunctionWithName:@"salted"];
    id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!pso) {
        printf("  %s\n", error.localizedDescription.UTF8String ?: "no pipeline");
        return 0;
    }
    id<MTLBuffer> out = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:out offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return *(uint32_t *)out.contents;
}

int main() {
    @autoreleasepool {
        NSString *root = [NSTemporaryDirectory() stringByAppendingPathComponent:
            [NSString stringWithFormat:@"nm-cache-sandbox-%d", getpid()]];
        NSString *air = [root stringByAppendingPathComponent:@"air"];
        [[NSFileManager defaultManager] createDirectoryAtPath:air withIntermediateDirectories:YES attributes:nil error:nil];
        setenv("NATIVE_METAL_CACHE_DIR", air.UTF8String, 1);
        NSString *msl = [NSTemporaryDirectory() stringByAppendingPathComponent:@"nm-v2-msl-cache"];

        char *why = nullptr;
        if (sandbox_init("(version 1)(allow default)(deny syscall-unix (syscall-number SYS_fsync))"
                         "(deny system-fcntl (fcntl-command F_FULLFSYNC))", 0, &why)) {
            printf("sandbox: %s\n", why);
            return 2;
        }
        const int fd = open([root stringByAppendingPathComponent:@"f"].UTF8String, O_CREAT | O_WRONLY, 0600);
        report("sandbox denies fsync with EPERM", fd >= 0 && fsync(fd) < 0 && errno == EPERM);
        close(fd);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        const uint32_t salt = arc4random() | 1;
        NSString *source = [NSString stringWithFormat:
            @"kernel void salted(device uint *out [[buffer(0)]]) { out[0] = %uu; }", salt];
        NSSet *before = [NSSet setWithArray:files(msl)];
        report("cold compile runs", run(dev, source) == salt);

        NSMutableArray *added = [files(msl) mutableCopy];
        [added removeObjectsInArray:before.allObjects];
        NSString *entry = nil;
        NSUInteger temporary = 0;
        for (NSString *path in added) {
            if ([path hasSuffix:@".mtlb"])
                entry = path;
            else
                temporary++;
        }
        NSUInteger shaders = 0;
        for (NSString *path in files(air)) {
            if ([path hasSuffix:@".nmir3"])
                shaders++;
            else
                temporary++;
        }
        report("MSL library published", entry != nil);
        report("IR3 shader published", shaders >= 1);
        report("no temporary file left", temporary == 0);
        printf("  msl entry %d, IR3 entries %lu, temporary files %lu\n", entry != nil, (unsigned long)shaders,
               (unsigned long)temporary);
        if (entry) {
            report("warm compile runs", run(dev, source) == salt);
            // Damage bytes inside the bitcode module; the stored SHA-256 no longer matches.
            NSMutableData *data = [NSMutableData dataWithContentsOfFile:entry];
            const NSData *good = [data copy];
            uint8_t *p = (uint8_t *)data.mutableBytes;
            const uint8_t wrapper[] = {0xde, 0xc0, 0x17, 0x0b};
            uint8_t *bc = (uint8_t *)memmem(p, data.length, wrapper, sizeof(wrapper));
            report("found the bitcode module", bc && bc + 600 <= p + data.length);
            for (size_t i = 512; bc && i < 576; i++)
                bc[i] ^= 0x5a;
            const NSData *damaged = [data copy];
            [data writeToFile:entry options:0 error:nil];
            report("damaged MSL entry is recompiled", run(dev, source) == salt);
            NSData *now = [NSData dataWithContentsOfFile:entry];
            printf("  entry %lu bytes, was %lu\n", (unsigned long)now.length, (unsigned long)good.length);
            report("damaged MSL entry is replaced", now.length == good.length && ![now isEqual:damaged]);
        }
        for (NSString *path in added)
            unlink(path.UTF8String);
        [[NSFileManager defaultManager] removeItemAtPath:root error:nil];
        printf("Passed %d failed %d\n", checks - failures, failures);
        return failures ? 1 : 0;
    }
}
