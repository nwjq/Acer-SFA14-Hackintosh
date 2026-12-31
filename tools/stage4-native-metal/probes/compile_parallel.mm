// SPDX-License-Identifier: MIT
// Compiling on many threads must give the same bytes as compiling one shader at a time. The parent runs child
// processes with their own shader caches: one compiles a corpus serially (NATIVE_METAL_COMPILE_THREADS=1),
// the others compile it on 16 threads through the sync and async creation methods, in random order and with
// every item requested several times at once. It then compares every cache file (MSL -> metallib and
// AIR -> IR3 + reflection) byte for byte, and the results seen by the callers.
// NM_IR3_OPT_IMUL_HOIST=0 is set in the children: that Mesa pass orders operands by pointer value.
// Run: nm.py run compile_parallel [rounds]
// Add --file corpus.txt (MSL sources separated by lines "//==") to compile more sources, and
// --file cand.base to use a second driver build as the serial reference.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <libproc.h>
#include <map>
#include <pthread.h>
#include <random>
#include <set>
#include <spawn.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
extern char **environ;

static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }

static unsigned long long fnv(const void *p, size_t n) {
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++)
        h = (h ^ ((const unsigned char *)p)[i]) * 1099511628211ULL;
    return h;
}

static std::string describe(NSError *e) {
    return e ? std::string("error ") + std::to_string((long)e.code) + " " + e.localizedDescription.UTF8String : "nil";
}

static std::string describe(NSArray<id<MTLBinding>> *bindings) {
    std::vector<std::string> out;
    for (id<MTLBinding> b in bindings)
        out.push_back(std::string(b.name.UTF8String ?: "?") + ":" + std::to_string((int)b.type) + ":" +
                      std::to_string((int)b.index) + ":" + std::to_string((int)b.access) + ":" +
                      std::to_string((int)b.used));
    std::sort(out.begin(), out.end());
    std::string s;
    for (auto &o : out)
        s += o + ",";
    return s;
}

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

// `names`: compare the reflection bindings. The driver shares a cached pipeline, and with it its reflection,
// between functions whose code is identical, so only shaders that differ from all others are asked for them.
static std::string computeResult(id<MTLFunction> fn, bool run, bool async, bool names) {
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = fn;
    __block id<MTLComputePipelineState> pso = nil;
    __block MTLComputePipelineReflection *refl = nil;
    __block NSError *error = nil;
    if (async) {
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [dev newComputePipelineStateWithDescriptor:d
                                           options:MTLPipelineOptionBindingInfo
                                 completionHandler:^(id<MTLComputePipelineState> p, MTLComputePipelineReflection *r,
                                                     NSError *e) {
                                     pso = p;
                                     refl = r;
                                     error = e;
                                     dispatch_semaphore_signal(done);
                                 }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    } else {
        NSError *e = nil;
        MTLComputePipelineReflection *r = nil;
        pso = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionBindingInfo reflection:&r error:&e];
        refl = r;
        error = e;
    }
    if (!pso)
        return describe(error);
    std::string s = "pso " + std::to_string(pso.maxTotalThreadsPerThreadgroup) + " " +
                    std::to_string(pso.staticThreadgroupMemoryLength) + " " + (names ? describe(refl.bindings) : "");
    if (run) {
        id<MTLBuffer> out = [dev newBufferWithLength:256 * 16 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:out offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        s += cb.status == MTLCommandBufferStatusCompleted ? " out " + std::to_string(fnv(out.contents, out.length))
                                                          : " gpu " + describe(cb.error);
    }
    return s;
}

static std::string renderResult(id<MTLFunction> vs, id<MTLFunction> fs, bool async, bool names) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    if (fs)
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    else
        d.rasterizationEnabled = NO;
    __block id<MTLRenderPipelineState> pso = nil;
    __block MTLRenderPipelineReflection *refl = nil;
    __block NSError *error = nil;
    if (async) {
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [dev newRenderPipelineStateWithDescriptor:d
                                          options:MTLPipelineOptionBindingInfo
                                completionHandler:^(id<MTLRenderPipelineState> p, MTLRenderPipelineReflection *r,
                                                    NSError *e) {
                                    pso = p;
                                    refl = r;
                                    error = e;
                                    dispatch_semaphore_signal(done);
                                }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    } else {
        NSError *e = nil;
        MTLRenderPipelineReflection *r = nil;
        pso = [dev newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionBindingInfo reflection:&r error:&e];
        refl = r;
        error = e;
    }
    if (!pso)
        return describe(error);
    return names ? "pso " + describe(refl.vertexBindings) + " | " + describe(refl.fragmentBindings) : "pso";
}

static id<MTLLibrary> library(NSString *source, bool async, std::string &out) {
    __block id<MTLLibrary> lib = nil;
    __block NSError *error = nil;
    if (async) {
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [dev newLibraryWithSource:source
                          options:nil
                completionHandler:^(id<MTLLibrary> l, NSError *e) {
                    lib = l;
                    error = e;
                    dispatch_semaphore_signal(done);
                }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    } else {
        NSError *e = nil;
        lib = [dev newLibraryWithSource:source options:nil error:&e];
        error = e;
    }
    if (!lib)
        out = describe(error);
    return lib;
}

static std::string functionResult(id<MTLLibrary> lib, NSString *name, bool async) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn)
        return "no function";
    if (fn.functionType == MTLFunctionTypeKernel)
        return computeResult(fn, false, async, false);
    if (fn.functionType == MTLFunctionTypeVertex)
        return renderResult(fn, nil, async, false);
    return "function " + std::to_string((int)fn.functionType);
}

struct Item {
    std::string id;
    std::function<std::string(bool)> run; // argument: use the async methods
};

static NSString *kernelSource(int n) {
    NSMutableString *s = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"];
    [s appendFormat:@"kernel void k(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
                     " float4 a = float4(i & 15, %d, 3, 1) * 0.01, b = a.wzyx;\n",
                     n];
    for (int j = 0; j < 8 + n % 30; j++) {
        [s appendFormat:@" a = fma(a, b, float4(%d.25)); b = sin(b.yzwx + a) * sqrt(abs(a) + %d.0);\n", j, n + j];
        if (j % 5 == 0)
            [s appendString:@" for (uint q = 0; q < (i & 3); q++) a = select(a, b, a > b) * 0.5 + float(q);\n"];
        [s appendString:@" a = fract(a) + float4(as_type<uint4>(b) * uint4(i + 3, 5, 7, i) >> 28) * 0.125;\n"];
    }
    [s appendString:@" out[i] = a + b;\n}\n"];
    return s;
}

static NSString *renderSource(int n) {
    // Four vertex shaders shared by the pipelines, so that one VS is wanted by several compiles at once.
    return [NSString stringWithFormat:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct V { float4 p [[position]]; float2 uv; float4 c; };\n"
         "vertex V v(uint i [[vertex_id]], constant float4 *k [[buffer(0)]]) {\n"
         "  V o; o.p = float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1); o.uv = o.p.xy * %d.5;\n"
         "  o.c = sin(k[%d] * o.p.x); return o; }\n"
         "fragment float4 f(V in [[stage_in]], texture2d<float> t [[texture(0)]], constant float4 *k [[buffer(0)]]) {\n"
         "  constexpr sampler s(filter::linear);\n"
         "  float4 c = in.c; for (int j = 0; j < %d; j++) c = fma(c, t.sample(s, in.uv + j), k[j & 3]);\n"
         "  return saturate(c + %d.0 / 64.0); }\n",
        n % 4, n % 4, 2 + n % 7, n];
}

static NSString *constantSource() {
    return @"#include <metal_stdlib>\nusing namespace metal;\n"
            "constant uint scale [[function_constant(0)]];\n"
            "kernel void k(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
            "  uint x = i; for (uint j = 0; j < 8 + scale; j++) x = x * 2654435761u + scale;\n"
            "  out[i] = x; }\n";
}

static std::vector<Item> corpus() {
    std::vector<Item> items;
    for (int n = 0; n < 48; n++)
        items.push_back({"kernel" + std::to_string(n), [n](bool async) {
                             std::string out;
                             id<MTLLibrary> lib = library(kernelSource(n), async, out);
                             return lib ? computeResult([lib newFunctionWithName:@"k"], true, async, true) : out;
                         }});
    for (int n = 0; n < 24; n++)
        items.push_back({"render" + std::to_string(n), [n](bool async) {
                             std::string out;
                             id<MTLLibrary> lib = library(renderSource(n), async, out);
                             return lib ? renderResult([lib newFunctionWithName:@"v"], [lib newFunctionWithName:@"f"], async, true)
                                        : out;
                         }});
    for (int n = 0; n < 12; n++)
        items.push_back({"constant" + std::to_string(n), [n](bool async) {
                             std::string out;
                             id<MTLLibrary> lib = library(constantSource(), async, out);
                             if (!lib)
                                 return out;
                             MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
                             const uint32_t scale = n;
                             [values setConstantValue:&scale type:MTLDataTypeUInt atIndex:0];
                             NSError *e = nil;
                             id<MTLFunction> fn = [lib newFunctionWithName:@"k" constantValues:values error:&e];
                             return fn ? computeResult(fn, true, async, true) : describe(e);
                         }});
    if (NSString *text = [NSString stringWithContentsOfFile:@"corpus.txt" encoding:NSUTF8StringEncoding error:nil]) {
        int n = 0;
        for (NSString *source in [text componentsSeparatedByString:@"\n//==\n"]) {
            items.push_back({"corpus" + std::to_string(n++), [source](bool async) {
                                 std::string out;
                                 id<MTLLibrary> lib = library(source, async, out);
                                 if (!lib)
                                     return out;
                                 for (NSString *name in [lib.functionNames sortedArrayUsingSelector:@selector(compare:)])
                                     out += std::string(name.UTF8String) + " = " + functionResult(lib, name, async) + "; ";
                                 return out;
                             }});
        }
    }
    int system = 0;
    for (NSString *path in @[
             @"/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib",
             @"/System/Library/Frameworks/CoreImage.framework/Resources/ci_stdlib.metallib",
             @"/System/Library/Frameworks/CoreImage.framework/Resources/ci_filters.metallib",
             @"/System/Library/Frameworks/SpriteKit.framework/Resources/default.metallib",
             @"/System/Library/Frameworks/SceneKit.framework/Resources/default.metallib"
         ]) {
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:nil];
        NSArray *names = [lib.functionNames sortedArrayUsingSelector:@selector(compare:)];
        const NSUInteger step = std::max<NSUInteger>(1, names.count / 40);
        for (NSUInteger i = 0; i < names.count && system < 160; i += step, system++) {
            NSString *name = names[i];
            items.push_back({std::string(path.lastPathComponent.UTF8String) + "/" + name.UTF8String,
                             [lib, name](bool async) { return functionResult(lib, name, async); }});
        }
    }
    return items;
}

struct Job {
    std::vector<Item> *items;
    std::vector<size_t> order;
    std::atomic<size_t> next{0};
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    std::map<std::string, std::set<std::string>> results;
};

static void *worker(void *p) {
    Job &job = *(Job *)p;
    for (size_t at; (at = job.next++) < job.order.size();) {
        @autoreleasepool {
            Item &item = (*job.items)[job.order[at]];
            const std::string result = item.run(at % 3 == 0);
            pthread_mutex_lock(&job.lock);
            job.results[item.id].insert(result);
            pthread_mutex_unlock(&job.lock);
        }
    }
    return nullptr;
}

static int child(unsigned seed, int threads, const char *resultPath) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        std::vector<Item> items = corpus();
        Job job;
        job.items = &items;
        const int copies = threads > 1 ? 3 : 1;
        for (size_t i = 0; i < items.size(); i++)
            for (int c = 0; c < copies; c++)
                job.order.push_back(i);
        if (threads > 1) {
            std::mt19937 rng(seed);
            std::shuffle(job.order.begin(), job.order.end(), rng);
            // Keep some duplicates next to each other, so that they are compiled at the same moment.
            std::vector<size_t> burst;
            for (size_t i = 0; i < items.size() && burst.size() < 24; i += 7)
                burst.insert(burst.end(), 8, i);
            job.order.insert(job.order.begin(), burst.begin(), burst.end());
        }
        const double start = now();
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 8 << 20);
        std::vector<pthread_t> pool(threads);
        for (auto &t : pool)
            pthread_create(&t, &attr, worker, &job);
        for (auto &t : pool)
            pthread_join(t, nullptr);
        rusage_info_v4 usage{};
        proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage);
        FILE *f = fopen(resultPath, "w");
        size_t errors = 0, unstable = 0;
        for (auto &[id, seen] : job.results) {
            if (seen.size() > 1) {
                unstable++;
                const std::string &first = *seen.begin();
                printf("  differs between requests: %s\n", id.c_str());
                for (auto &s : seen) {
                    size_t at = 0;
                    while (at < s.size() && at < first.size() && s[at] == first[at])
                        at++;
                    if (&s == &first)
                        continue;
                    at = at < 80 ? 0 : at - 80;
                    printf("    one request     %.240s\n    another request %.240s\n", first.c_str() + at, s.c_str() + at);
                }
            }
            for (auto &s : seen) {
                errors += s.rfind("error", 0) == 0;
                fprintf(f, "%s\t%s\n", id.c_str(), s.c_str());
            }
        }
        fclose(f);
        printf("  %2d threads: %zu items, %zu requests, %zu rejected, %zu differed between requests, %.0f ms, peak "
               "footprint %.0f MB\n",
               threads, items.size(), job.order.size(), errors, unstable, now() - start,
               usage.ri_lifetime_max_phys_footprint / 1048576.0);
        fflush(stdout);
        return unstable ? 1 : 0;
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

// Completion handlers that wait for another async creation: a handler must not keep the others from running.
static int nested() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        dispatch_group_t group = dispatch_group_create();
        static std::atomic<int> done{0};
        for (int n = 0; n < 32; n++) {
            dispatch_group_enter(group);
            [dev newLibraryWithSource:kernelSource(1000 + n)
                              options:nil
                    completionHandler:^(id<MTLLibrary> lib, NSError *) {
                        dispatch_semaphore_t inner = dispatch_semaphore_create(0);
                        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"]
                                               completionHandler:^(id<MTLComputePipelineState> p, NSError *) {
                                                   if (p)
                                                       done++;
                                                   dispatch_semaphore_signal(inner);
                                               }];
                        dispatch_semaphore_wait(inner, DISPATCH_TIME_FOREVER);
                        dispatch_group_leave(group);
                    }];
        }
        const bool finished = !dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC));
        printf("  nested waits in completion handlers: %d of 32 pipelines%s\n", done.load(),
               finished ? "" : ", DEADLOCK");
        fflush(stdout);
        _exit(finished && done == 32 ? 0 : 1);
    }
}

// Exits while compiles run on every core.
static int leave(int milliseconds) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        const int salt = 100 * (1 + arc4random_uniform(10000000)); // sources that no cache has
        for (int n = 0; n < 48; n++)
            [dev newLibraryWithSource:kernelSource(n + salt)
                              options:nil
                    completionHandler:^(id<MTLLibrary> lib, NSError *) {
                        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"]
                                               completionHandler:^(id<MTLComputePipelineState>, NSError *){
                                               }];
                    }];
        usleep(milliseconds * 1000);
        exit(0);
    }
}

static int spawn(const char *program, const std::vector<std::string> &words) {
    std::vector<const char *> args = {program};
    for (auto &w : words)
        args.push_back(w.c_str());
    args.push_back(nullptr);
    pid_t pid = 0;
    int status = -1;
    if (posix_spawn(&pid, program, nullptr, nullptr, (char *const *)args.data(), environ) != 0 ||
        waitpid(pid, &status, 0) != pid)
        return -1;
    return status;
}

static int sh(const std::string &command) { return system(command.c_str()); }

int main(int argc, char **argv) {
    if (argc > 4 && !strcmp(argv[1], "child"))
        return child(atoi(argv[2]), atoi(argv[3]), argv[4]);
    if (argc > 1 && !strcmp(argv[1], "nested"))
        return nested();
    if (argc > 2 && !strcmp(argv[1], "leave"))
        return leave(atoi(argv[2]));
    if (argc > 2 && !strcmp(argv[1], "leaves")) {
        if (argc > 3)
            setenv("NM_CANDIDATE", argv[3], 1);
        int failed = 0;
        for (int i = 0; i < atoi(argv[2]); i++) {
            const std::string delay = std::to_string(5 + arc4random() % 600);
            if (const int status = spawn(argv[0], {"leave", delay}))
                failed++, printf("  exit after %s ms: status %d\n", delay.c_str(), status);
        }
        printf("exit during compiles: %d of %s processes failed\n", failed, argv[2]);
        return failed ? 1 : 0;
    }
    @autoreleasepool {
        const int rounds = argc > 1 ? atoi(argv[1]) : 1;
        const std::string root = "/tmp/nm-parallel." + std::to_string(getpid());
        const std::string temp = NSTemporaryDirectory().fileSystemRepresentation;
        mkdir(root.c_str(), 0700);
        setenv("NM_IR3_OPT_IMUL_HOIST", "0", 1);
        unsetenv("NATIVE_METAL_DISABLE_DISK_CACHE"); // each child gets its own cache directory below
        const std::string candidate = getenv("NM_CANDIDATE") ?: "";
        std::map<std::string, std::string> reference;
        int failed = spawn(argv[0], {"nested"}) != 0;
        int crashed = 0;
        for (int i = 0; i < 30; i++)
            crashed += spawn(argv[0], {"leave", std::to_string(5 + arc4random() % 600)}) != 0;
        printf("  exit during compiles: %d of 30 processes failed\n", crashed);
        failed += crashed != 0;
        for (int round = 0; round <= rounds; round++) {
            const bool serial = round == 0;
            const std::string dir = root + "/" + std::to_string(round);
            mkdir(dir.c_str(), 0700);
            // The MSL and clang module caches are in the temporary directory: start each child without them.
            sh("rm -rf '" + temp + "nm-v2-msl-cache' '" + temp + "'nm-v2-msl-modules-*");
            setenv("NATIVE_METAL_CACHE_DIR", (dir + "/air").c_str(), 1);
            if (serial)
                setenv("NATIVE_METAL_COMPILE_THREADS", "1", 1);
            else
                unsetenv("NATIVE_METAL_COMPILE_THREADS");
            if (!candidate.empty())
                setenv("NM_CANDIDATE", serial && access("cand.base", R_OK) == 0 ? "./cand.base" : candidate.c_str(), 1);
            const std::string seed = std::to_string(arc4random()), threads = serial ? "1" : "16",
                              result = dir + "/results";
            printf("%s, NM_CANDIDATE=%s\n", serial ? "serial reference" : "parallel", getenv("NM_CANDIDATE") ?: "");
            fflush(stdout);
            const int status = spawn(argv[0], {"child", seed, threads, result});
            if (status != 0) {
                printf("  FAIL child status %d\n", status);
                failed++;
            }
            sh("cp -R '" + temp + "nm-v2-msl-cache' '" + dir + "/msl'");
            std::map<std::string, std::string> files;
            readTree(dir, "", files);
            if (serial) {
                reference = files;
                size_t air = 0, msl = 0;
                for (auto &[name, data] : files)
                    name.rfind("/air", 0) == 0 ? air++ : name.rfind("/msl", 0) == 0 ? msl++ : 0;
                printf("  %zu shader cache files, %zu library cache files\n", air, msl);
                if (!air || !msl)
                    failed++;
                continue;
            }
            size_t differ = 0, missing = 0, extra = 0;
            for (auto &[name, data] : reference) {
                auto it = files.find(name);
                if (it == files.end())
                    missing++;
                else if (it->second != data) {
                    differ++, printf("  differs: %s\n", name.c_str());
                    if (name == "/results") {
                        size_t at = 0;
                        while (at < data.size() && at < it->second.size() && data[at] == it->second[at])
                            at++;
                        at = data.rfind('\n', at) + 1;
                        printf("    reference %.200s\n    this run  %.200s\n", data.c_str() + at, it->second.c_str() + at);
                    }
                }
            }
            for (auto &[name, data] : files)
                if (!reference.count(name))
                    extra++;
            printf("  %zu files compared with the reference: %zu differ, %zu missing, %zu extra\n", reference.size(),
                   differ, missing, extra);
            if (differ || missing || extra)
                failed++;
        }
        if (!failed)
            sh("rm -rf '" + root + "'");
        printf("compile_parallel %s%s\n", failed ? "FAIL, kept " : "PASS", failed ? root.c_str() : "");
        return failed ? 1 : 0;
    }
}
