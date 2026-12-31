// SPDX-License-Identifier: MIT
// The compiler must give the same bytes in every process. Child processes with their own shader caches
// compile the same shaders, each in another order after allocating other amounts of memory, so that the
// compiler's objects sit at other addresses. The parent compares the cached machine code byte for byte.
// The shaders multiply many pairs of values in several places, which makes ir3 combine and hoist the
// products; every child also runs them and checks the results against the CPU.
// Run: nm.py run compile_determinism [processes]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <random>
#include <spawn.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
extern char **environ;

static constexpr int kShaders = 12;
static constexpr uint32_t kThreads = 64;

// Shader n uses 2 * pairs values. Each pair is multiplied as it is and with one factor offset, in branches.
static int pairs(int n) { return 16 + 8 * n; }
static uint32_t input(uint32_t j) { return j * 2654435761u + 12345u; }

static NSString *source(int n) {
    const int count = pairs(n);
    NSMutableString *s = [NSMutableString stringWithString:
        @"#include <metal_stdlib>\nusing namespace metal;\n#pragma clang diagnostic ignored \"-Wunused-variable\"\n"
         "kernel void k(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],\n"
         "              uint i [[thread_position_in_grid]]) {\n uint acc = 0;\n"];
    for (int j = 0; j < 2 * count; j++)
        [s appendFormat:@" uint v%d = in[%d] + i * %du;\n", j, j, j + 1];
    for (int j = 0; j < count; j++) {
        const int a = j, b = 2 * count - 1 - (j * 7 + n) % count;
        [s appendFormat:@" acc = acc * 3u + v%d * v%d;\n", a, b];
        [s appendFormat:@" if (in[%d] & %du) acc ^= (v%d + 1u) * v%d; else acc += (v%d + 2u) * v%d;\n",
                        (j * 5) % count, 1 << (j % 7), a, b, b, a];
        [s appendFormat:@" acc += v%d * v%d;\n", b, a];
    }
    [s appendString:@" out[i] = acc;\n}\n"];
    return s;
}

static uint32_t expected(int n, uint32_t i) {
    const int count = pairs(n);
    uint32_t acc = 0;
    auto v = [&](int j) { return input(j) + i * (uint32_t)(j + 1); };
    for (int j = 0; j < count; j++) {
        const int a = j, b = 2 * count - 1 - (j * 7 + n) % count;
        acc = acc * 3u + v(a) * v(b);
        if (input((j * 5) % count) & (1u << (j % 7)))
            acc ^= (v(a) + 1u) * v(b);
        else
            acc += (v(b) + 2u) * v(a);
        acc += v(b) * v(a);
    }
    return acc;
}

static int child(unsigned seed) {
    @autoreleasepool {
        std::mt19937 rng(seed);
        std::vector<void *> noise;
        auto disturb = [&] {
            for (int i = 0; i < 200; i++)
                noise.push_back(malloc(16 + rng() % (rng() % 8 ? 2000 : 70000)));
            std::shuffle(noise.begin(), noise.end(), rng);
            for (size_t i = noise.size() / 2; i < noise.size(); i++)
                free(noise[i]);
            noise.resize(noise.size() / 2);
        };
        disturb();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        std::vector<int> order(kShaders);
        for (int n = 0; n < kShaders; n++)
            order[n] = n;
        std::shuffle(order.begin(), order.end(), rng);
        int failed = 0;
        for (int n : order) {
            disturb();
            NSError *error = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:source(n) options:nil error:&error];
            id<MTLComputePipelineState> p =
                lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&error] : nil;
            if (!p) {
                printf("  shader %d: %s\n", n, error.localizedDescription.UTF8String);
                failed++;
                continue;
            }
            id<MTLBuffer> in = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            id<MTLBuffer> out = [dev newBufferWithLength:kThreads * 4 options:MTLResourceStorageModeShared];
            for (uint32_t j = 0; j < 1024; j++)
                ((uint32_t *)in.contents)[j] = input(j);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p];
            [e setBuffer:in offset:0 atIndex:0];
            [e setBuffer:out offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            for (uint32_t i = 0; i < kThreads; i++)
                if (((uint32_t *)out.contents)[i] != expected(n, i)) {
                    printf("  shader %d thread %u: %u, want %u\n", n, i, ((uint32_t *)out.contents)[i], expected(n, i));
                    failed++;
                    break;
                }
        }
        fflush(stdout);
        return failed != 0;
    }
}

static void readTree(const std::string &root, const std::string &sub, std::map<std::string, std::string> &files) {
    DIR *d = opendir((root + sub).c_str());
    if (!d)
        return;
    while (dirent *e = readdir(d)) {
        if (e->d_name[0] == '.')
            continue;
        const std::string name = sub + "/" + e->d_name;
        if (e->d_type == DT_DIR) {
            readTree(root, name, files);
        } else if (FILE *f = fopen((root + name).c_str(), "rb")) {
            std::string data;
            char buffer[65536];
            for (size_t n; (n = fread(buffer, 1, sizeof(buffer), f)) > 0;)
                data.append(buffer, n);
            fclose(f);
            files[name] = data;
        }
    }
    closedir(d);
}

int main(int argc, char **argv) {
    if (argc > 2 && !strcmp(argv[1], "child"))
        return child((unsigned)strtoul(argv[2], nullptr, 10));
    @autoreleasepool {
        const int processes = argc > 1 ? atoi(argv[1]) : 6;
        unsetenv("NATIVE_METAL_DISABLE_DISK_CACHE"); // the cache files are what is compared
        const std::string root = "/tmp/nm-determinism." + std::to_string(getpid());
        mkdir(root.c_str(), 0700);
        std::map<std::string, std::string> reference;
        std::map<std::string, int> differing;
        int failed = 0;
        for (int round = 0; round < processes; round++) {
            const std::string dir = root + "/" + std::to_string(round);
            mkdir(dir.c_str(), 0700);
            setenv("NATIVE_METAL_CACHE_DIR", dir.c_str(), 1);
            const std::string seed = std::to_string(1000 + round * 77);
            const char *args[] = {argv[0], "child", seed.c_str(), nullptr};
            pid_t pid = 0;
            int status = -1;
            fflush(stdout);
            if (posix_spawn(&pid, argv[0], nullptr, nullptr, (char *const *)args, environ) != 0 ||
                waitpid(pid, &status, 0) != pid || status != 0) {
                printf("  FAIL child %d status %d\n", round, status);
                failed++;
            }
            std::map<std::string, std::string> files;
            readTree(dir, "", files);
            if (!round) {
                reference = files;
                printf("  %zu shader cache files\n", files.size());
                failed += files.size() < kShaders;
                continue;
            }
            if (files.size() != reference.size())
                failed++;
            for (auto &[name, data] : files)
                if (reference[name] != data)
                    differing[name]++;
        }
        system(("rm -rf '" + root + "'").c_str());
        printf("%s: compile_determinism, %zu of %zu files differed between %d processes\n",
               failed || !differing.empty() ? "FAIL" : "PASS", differing.size(), reference.size(), processes);
        return failed || !differing.empty();
    }
}
