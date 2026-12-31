// SPDX-License-Identifier: MIT
// Creating pipelines from large shaders on threads with small stacks: GCD workers and secondary threads have
// 512 KB, the main thread 8 MB. Every case runs in its own child process, so that a stack overflow is one
// failed case. The shaders do integer arithmetic which the CPU repeats, and every pipeline is run once.
// Run: nm.py run compile_stack                    all cases
//      nm.py run compile_stack list               name the cases
//      nm.py run compile_stack match SUBSTRING... only cases whose name contains one of them
//      nm.py run compile_stack need SHAPE SIZE KIND lib|pso   smallest stack (KB) that does not crash
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
extern char **environ;

static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }

struct Program {
    std::string body; // statements that leave the result in r
    uint32_t expected = 0;
};

static std::string num(uint32_t v) { return std::to_string(v) + "u"; }

// The values of in[].
static uint32_t input(uint32_t i) { return (i * 2654435761u) ^ 0x5a5a5a5au; }

// n is about the number of arithmetic instructions.
static Program generate(const std::string &shape, uint32_t n, uint32_t salt) {
    Program p;
    std::string &s = p.body;
    uint32_t in[64];
    for (uint32_t i = 0; i < 64; i++) in[i] = input(i);
    auto load = [](uint32_t i) { return "in[" + std::to_string(i % 64) + "]"; };
    uint32_t r = in[0] + salt;
    s += "uint r = in[0] + " + num(salt) + ";\n";
    if (shape == "chain") { // one basic block, one long dependency chain
        for (uint32_t i = 0; i < n / 3; i++) {
            const uint32_t k = i * 7 + 1;
            s += "r = (r * " + num(2 * i + 3) + ") ^ " + load(k) + ";\n";
            r = (r * (2 * i + 3)) ^ in[k % 64];
        }
    } else if (shape == "wide") { // one basic block, many values alive at the same time
        uint32_t made = 0;
        for (uint32_t g = 0; made < n; g++) {
            s += "{\n";
            uint32_t v[48];
            for (uint32_t i = 0; i < 48; i++) {
                v[i] = in[(g + i) % 64] * (g * 48 + i + 3) + r;
                s += "uint v" + std::to_string(i) + " = " + load(g + i) + " * " + num(g * 48 + i + 3) + " + r;\n";
            }
            for (uint32_t i = 0; i < 48; i++) {
                r = (r ^ v[i]) + v[47 - i];
                s += "r = (r ^ v" + std::to_string(i) + ") + v" + std::to_string(47 - i) + ";\n";
            }
            s += "}\n";
            made += 240;
        }
    } else if (shape == "expr") { // one expression: a deep syntax tree in the MSL compiler
        s += "r = r";
        for (uint32_t i = 0; i < n; i++) {
            s += (i % 16 ? " + " : "\n + ") + load(i);
            r += in[i % 64];
        }
        s += ";\n";
    } else if (shape == "nest") { // nested branches. clang allows 256 nested braces
        const uint32_t depth = 200, work = std::max(1u, n / depth / 2);
        std::string close;
        for (uint32_t d = 0; d < depth; d++) {
            s += "if (in[" + std::to_string(d % 64) + "] != " + num(d) + ") {\n";
            for (uint32_t w = 0; w < work; w++) {
                s += "r = r * 33u + " + load(d + w) + ";\n";
                r = r * 33u + in[(d + w) % 64]; // every condition holds
            }
            close += "r += " + num(d) + ";\n}\n";
        }
        for (uint32_t d = depth; d-- > 0;) r += d;
        s += close;
    } else if (shape == "elseif") { // a long else-if chain: branches nested without braces
        const uint32_t count = n / 4;
        s += "const uint key = in[1] % 2u + " + num(count - 3) + ";\n"; // takes a branch near the end
        const uint32_t key = in[1] % 2u + count - 3;
        for (uint32_t i = 0; i < count; i++) {
            s += std::string(i ? "else " : "") + "if (key == " + num(i) + ") { r = r * " + num(2 * i + 5) + " + " + load(i) + "; }\n";
            if (key == i) r = r * (2 * i + 5) + in[i % 64];
        }
        s += "else { r = 0u; }\n";
    } else if (shape == "switch") {
        const uint32_t count = n / 4;
        const uint32_t key = in[2] % 4u + count / 2;
        s += "switch (in[2] % 4u + " + num(count / 2) + ") {\n";
        for (uint32_t i = 0; i < count; i++) {
            s += "case " + num(i) + ": r = r * " + num(2 * i + 7) + " + " + load(i) + "; break;\n";
            if (key == i) r = r * (2 * i + 7) + in[i % 64];
        }
        s += "default: r = 0u;\n}\n";
    } else if (shape == "phis") { // many merges of many variables
        const uint32_t vars = 24;
        uint32_t v[vars];
        for (uint32_t i = 0; i < vars; i++) {
            v[i] = r + in[i];
            s += "uint v" + std::to_string(i) + " = r + " + load(i) + ";\n";
        }
        for (uint32_t b = 0; b < n / 8; b++) {
            const uint32_t a = b % vars, c = (b * 5 + 1) % vars, e = (b * 11 + 3) % vars, bit = b % 31;
            const std::string A = "v" + std::to_string(a), C = "v" + std::to_string(c), E = "v" + std::to_string(e);
            s += "if ((" + load(b) + " >> " + num(bit) + ") & 1u) { " + A + " += " + C + "; " + E + " ^= " + A +
                 "; } else { " + C + " += " + num(b) + "; }\n";
            if ((in[b % 64] >> bit) & 1u) {
                v[a] += v[c];
                v[e] ^= v[a];
            } else {
                v[c] += b;
            }
        }
        for (uint32_t i = 0; i < vars; i++) {
            s += "r = r * 31u + v" + std::to_string(i) + ";\n";
            r = r * 31u + v[i];
        }
    } else if (shape == "loops") { // many loops in a row, each with its own phis
        for (uint32_t l = 0; l < n / 8; l++) {
            const std::string i = "i" + std::to_string(l);
            const uint32_t trips = 1 + (in[l % 64] & 3u);
            s += "for (uint " + i + " = 0; " + i + " < 1u + (" + load(l) + " & 3u); ++" + i + ") r = r * 5u + " + i + " + " + num(l) + ";\n";
            for (uint32_t k = 0; k < trips; k++) r = r * 5u + k + l;
        }
    } else if (shape == "breaks") { // many exits from one loop: the structurizer nests what follows each
        const uint32_t count = n / 6;
        s += "for (uint i = 0; i < 2u; ++i) {\n";
        for (uint32_t c = 0; c < count; c++)
            s += "r = r * 3u + " + load(c) + "; if (r == " + num(0x1234567u + c) + ") break;\n";
        s += "}\n";
        bool out = false;
        for (uint32_t i = 0; i < 2 && !out; i++)
            for (uint32_t c = 0; c < count; c++) {
                r = r * 3u + in[c % 64];
                if (r == 0x1234567u + c) { out = true; break; }
            }
    } else {
        fprintf(stderr, "unknown shape %s\n", shape.c_str());
        exit(2);
    }
    p.expected = r;
    return p;
}

static NSString *source(const Program &p, const std::string &kind) {
    std::string s = "#include <metal_stdlib>\nusing namespace metal;\n";
    s += "static uint work(const device uint *in) {\n" + p.body + "return r;\n}\n";
    if (kind == "compute") {
        s += "kernel void k(const device uint *in [[buffer(0)]], device uint *out [[buffer(1)]]) { out[0] = work(in); }\n";
    } else {
        s += "struct V { float4 position [[position]]; uint value [[flat]]; };\n"
             "vertex V vs(uint i [[vertex_id]], const device uint *in [[buffer(0)]]) {\n"
             "  V v; v.position = float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0, 1);\n";
        s += kind == "vertex" ? "  v.value = work(in); return v; }\n" : "  v.value = in[0]; return v; }\n";
        s += "fragment float4 fs(V v [[stage_in]], const device uint *in [[buffer(0)]], device uint *out [[buffer(1)]]) {\n";
        s += kind == "vertex" ? "  out[0] = v.value; return float4(1); }\n" : "  out[0] = work(in); return float4(1); }\n";
    }
    return @(s.c_str());
}

struct Case {
    std::string shape, kind, context;
    uint32_t size;
    std::string name() const { return shape + "-" + std::to_string(size) + "-" + kind + "-" + context; }
};

struct Built {
    id<MTLLibrary> library;
    id<MTLComputePipelineState> compute;
    id<MTLRenderPipelineState> render;
    std::string error;
};

static id<MTLLibrary> makeLibrary(id<MTLDevice> device, NSString *text, bool async, std::string &error) {
    __block id<MTLLibrary> library = nil;
    __block NSError *failure = nil;
    if (async) {
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [device newLibraryWithSource:text options:nil completionHandler:^(id<MTLLibrary> l, NSError *e) {
            library = l;
            failure = e;
            dispatch_semaphore_signal(done);
        }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    } else {
        NSError *e = nil;
        library = [device newLibraryWithSource:text options:nil error:&e];
        failure = e;
    }
    if (!library) error = std::string("library: ") + (failure.localizedDescription.UTF8String ?: "no error object");
    return library;
}

static void makePipeline(id<MTLDevice> device, const std::string &kind, bool async, Built &built) {
    __block id<MTLComputePipelineState> compute = nil;
    __block id<MTLRenderPipelineState> render = nil;
    __block NSError *failure = nil;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    if (kind == "compute") {
        id<MTLFunction> function = [built.library newFunctionWithName:@"k"];
        if (async) {
            [device newComputePipelineStateWithFunction:function completionHandler:^(id<MTLComputePipelineState> s, NSError *e) {
                compute = s;
                failure = e;
                dispatch_semaphore_signal(done);
            }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        } else {
            NSError *e = nil;
            compute = [device newComputePipelineStateWithFunction:function error:&e];
            failure = e;
        }
    } else {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [built.library newFunctionWithName:@"vs"];
        d.fragmentFunction = [built.library newFunctionWithName:@"fs"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        if (async) {
            [device newRenderPipelineStateWithDescriptor:d completionHandler:^(id<MTLRenderPipelineState> s, NSError *e) {
                render = s;
                failure = e;
                dispatch_semaphore_signal(done);
            }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        } else {
            NSError *e = nil;
            render = [device newRenderPipelineStateWithDescriptor:d error:&e];
            failure = e;
        }
    }
    built.compute = compute;
    built.render = render;
    if (!compute && !render) built.error = std::string("pipeline: ") + (failure.localizedDescription.UTF8String ?: "no error object");
}

static uint32_t execute(id<MTLDevice> device, const Built &built, std::string &error) {
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> in = [device newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    for (uint32_t i = 0; i < 64; i++) ((uint32_t *)in.contents)[i] = input(i);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (built.compute) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:built.compute];
        [e setBuffer:in offset:0 atIndex:0];
        [e setBuffer:out offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
    } else {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                     width:1 height:1 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = [device newTextureWithDescriptor:td];
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:built.render];
        [e setVertexBuffer:in offset:0 atIndex:0];
        [e setFragmentBuffer:in offset:0 atIndex:0];
        [e setFragmentBuffer:out offset:0 atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) error = std::string("GPU: ") + cb.error.localizedDescription.UTF8String;
    return *(uint32_t *)out.contents;
}

static void onThread(size_t stack, dispatch_block_t block) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, stack);
    pthread_t thread;
    if (pthread_create(&thread, &attr, [](void *c) -> void * {
            @autoreleasepool { ((__bridge dispatch_block_t)c)(); }
            return nullptr;
        }, (__bridge void *)block)) {
        fprintf(stderr, "cannot create a thread with %zu bytes of stack\n", stack);
        exit(2);
    }
    pthread_join(thread, nullptr);
    pthread_attr_destroy(&attr);
}

static void onQueue(dispatch_block_t block) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        block();
        dispatch_semaphore_signal(done);
    });
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
}

// Threads that the X1E's driver has made for compiles with too little stack.
static unsigned compilerThreads() {
    thread_act_array_t threads;
    mach_msg_type_number_t count = 0;
    unsigned found = 0;
    if (task_threads(mach_task_self(), &threads, &count)) return 0;
    for (mach_msg_type_number_t i = 0; i < count; i++) {
        char name[64] = "";
        if (pthread_t t = pthread_from_mach_thread_np(threads[i])) pthread_getname_np(t, name, sizeof name);
        found += !strcmp(name, "NativeMetal compiler");
        mach_port_deallocate(mach_task_self(), threads[i]);
    }
    vm_deallocate(mach_task_self(), (vm_address_t)threads, count * sizeof *threads);
    return found;
}

// context: main, gcd, thread (512 KB pthread), apply (dispatch_apply, four different shaders at once),
// async (completion handlers), asyncgcd (completion handler methods called on a GCD queue).
static int child(const Case &c, uint32_t salt) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    const bool async = c.context.rfind("async", 0) == 0;
    const uint32_t count = c.context == "apply" ? 4 : 1;
    std::vector<Program> programs;
    for (uint32_t i = 0; i < count; i++) programs.push_back(generate(c.shape, c.size, salt + i));
    __block std::vector<Built> built(count);
    auto *list = &programs;
    const Case *which = &c;
    void (^build)(size_t) = ^(size_t i) {
        @autoreleasepool {
            Built &b = built[i];
            b.library = makeLibrary(device, source((*list)[i], which->kind), async, b.error);
            if (!b.library) return;
            printf("stage library ok\n");
            fflush(stdout);
            makePipeline(device, which->kind, async, b);
        }
    };
    if (c.context == "main" || c.context == "async")
        build(0);
    else if (c.context == "gcd" || c.context == "asyncgcd")
        onQueue(^{ build(0); });
    else if (c.context == "thread")
        onThread(512 << 10, ^{ build(0); });
    else
        onThread(512 << 10, ^{ dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), build); });
    // The main thread has stack enough for these, so the compile must stay on it.
    if (c.context == "main" && c.size <= 10000 && compilerThreads()) {
        printf("result the compile left a thread with enough stack\n");
        return 4;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (!built[i].error.empty()) {
            printf("result error %.200s\n", built[i].error.c_str());
            return 3;
        }
        std::string error;
        const uint32_t value = execute(device, built[i], error);
        if (!error.empty() || value != programs[i].expected) {
            printf("result wrong got=%08x expected=%08x %s\n", value, programs[i].expected, error.c_str());
            return 4;
        }
    }
    printf("result ok\n");
    return 0;
}

// Library on the main thread or on a thread with `stack` bytes, then the pipeline likewise.
static int need(const std::string &shape, uint32_t n, const std::string &kind, const std::string &stage, size_t stack,
                uint32_t salt) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    const Program p = generate(shape, n, salt);
    __block Built b;
    const Program *program = &p;
    const std::string *k = &kind;
    dispatch_block_t library = ^{ b.library = makeLibrary(device, source(*program, *k), false, b.error); };
    if (stage == "lib") onThread(stack, library);
    else library();
    if (b.library && stage == "pso") onThread(stack, ^{ makePipeline(device, *k, false, b); });
    if (!b.error.empty()) printf("error %.200s\n", b.error.c_str());
    return b.error.empty() ? 0 : 3;
}

// Returns the exit status, or minus the signal.
static int run(const std::vector<std::string> &args, std::string &out, double &ms) {
    int fd[2];
    pipe(fd);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fd[1], 1);
    posix_spawn_file_actions_addclose(&actions, fd[0]);
    std::vector<char *> argv;
    for (auto &a : args) argv.push_back((char *)a.c_str());
    argv.push_back(nullptr);
    const double start = now();
    pid_t pid = 0;
    if (posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), environ)) return 2;
    close(fd[1]);
    posix_spawn_file_actions_destroy(&actions);
    out.clear();
    char buffer[512];
    for (ssize_t got; (got = read(fd[0], buffer, sizeof buffer)) > 0;) out.append(buffer, got);
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    ms = now() - start;
    return WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc == 7 && !strcmp(argv[1], "--child"))
            return child({argv[2], argv[4], argv[5], (uint32_t)atoi(argv[3])}, (uint32_t)strtoul(argv[6], nullptr, 10));
        if (argc == 8 && !strcmp(argv[1], "--need"))
            return need(argv[2], atoi(argv[3]), argv[4], argv[5], (size_t)atoi(argv[6]) << 10, (uint32_t)strtoul(argv[7], nullptr, 10));
        // Shaders that no run has compiled before, so no cache answers. The dynamic loader variables of the
        // candidate driver are inherited.
        setenv("NATIVE_METAL_DISABLE_DISK_CACHE", "1", 1);
        uint32_t salt = (uint32_t)(clock_gettime_nsec_np(CLOCK_REALTIME) / 1000000u);
        if (argc == 6 && !strcmp(argv[1], "need")) {
            uint32_t low = 16, high = 65536; // KB
            {
                std::string out;
                double ms;
                const int status = run({argv[0], "--need", argv[2], argv[3], argv[4], argv[5], std::to_string(high), std::to_string(salt)}, out, ms);
                if (status) {
                    printf("need %s %s %s %s: fails with %u KB too, status %d %s", argv[2], argv[3], argv[4], argv[5], high, status, out.c_str());
                    return 1;
                }
            }
            while (high - low > 16) {
                const uint32_t mid = ((low + high) / 2) & ~15u;
                std::string out;
                double ms;
                salt += 17;
                const int status = run({argv[0], "--need", argv[2], argv[3], argv[4], argv[5], std::to_string(mid), std::to_string(salt)}, out, ms);
                if (status == 0) high = mid;
                else if (status < 0) low = mid;
                else { printf("%s", out.c_str()); return status; }
            }
            printf("need %s %s %s %s: %u KB\n", argv[2], argv[3], argv[4], argv[5], high);
            return 0;
        }
        std::vector<Case> cases;
        const char *shapes[] = {"chain", "wide", "expr", "nest", "elseif", "switch", "phis", "loops", "breaks"};
        for (const char *shape : shapes)
            for (uint32_t size : {500u, 2000u, 10000u})
                cases.push_back({shape, "compute", "thread", size});
        for (const char *context : {"main", "gcd", "apply", "async", "asyncgcd"})
            for (const char *shape : {"chain", "elseif", "phis"})
                cases.push_back({shape, "compute", context, 4000u});
        for (const char *kind : {"fragment", "vertex"})
            for (const char *context : {"gcd", "thread", "apply", "async"})
                for (const char *shape : {"chain", "elseif"})
                    cases.push_back({shape, kind, context, 4000u});
        // Far beyond what applications ship. A compile error is as good as a pipeline, a crash is not.
        const size_t ordinary = cases.size();
        // More than the main thread's 8 MB holds. Longer chains take the X1E's scheduler minutes.
        cases.push_back({"chain", "compute", "main", 20000u});
        cases.push_back({"nest", "compute", "main", 30000u});
        cases.push_back({"chain", "compute", "gcd", 600000u}); // deeper than the driver's compiler thread
        // Apple's MSL compiler runs on 8 MB of its own, whatever the caller has, and these overflow it: on the M1
        // its service dies and the caller gets an error, on the X1E it runs in the process.
        const size_t msl = cases.size();
        cases.push_back({"elseif", "compute", "thread", 60000u});
        cases.push_back({"expr", "compute", "thread", 60000u});
        if (argc > 1 && !strcmp(argv[1], "list")) {
            for (auto &c : cases) printf("%s\n", c.name().c_str());
            return 0;
        }
        int passed = 0, failed = 0, limits = 0;
        for (size_t i = 0; i < cases.size(); i++) {
            const Case &c = cases[i];
            if (argc > 2 && !strcmp(argv[1], "match")) {
                bool wanted = false;
                for (int a = 2; a < argc; a++) wanted = wanted || c.name().find(argv[a]) != std::string::npos;
                if (!wanted) continue;
            }
            const bool extreme = i >= ordinary;
            std::string out;
            double ms = 0;
            salt += 17;
            const int status = run({argv[0], "--child", c.shape, std::to_string(c.size), c.kind, c.context, std::to_string(salt)}, out, ms);
            // The X1E's register allocator bounds blocks * values and says so.
            const bool refused = status == 3 && (extreme || out.find("complexity budget") != std::string::npos);
            const bool limit = i >= msl && status < 0 && out.find("stage library ok") == std::string::npos;
            const bool ok = status == 0 || refused;
            limit ? ++limits : ok ? ++passed : ++failed;
            std::string detail;
            const size_t at = out.find("result ");
            if (at != std::string::npos) detail = out.substr(at + 7, out.find('\n', at) - at - 7);
            if (status < 0)
                detail = std::string("signal ") + std::to_string(-status) +
                         (out.find("stage library ok") != std::string::npos ? " in pipeline creation" : " in library creation");
            printf("%-5s %-32s %7.0f ms  %.150s\n", limit ? "LIMIT" : !ok ? "FAIL" : refused ? "ERROR" : "PASS", c.name().c_str(), ms,
                   detail.c_str());
            fflush(stdout);
        }
        if (limits) printf("%d over the stack of Apple's MSL compiler\n", limits);
        printf("Passed %d failed %d\n", passed, failed);
        return failed ? 1 : 0;
    }
}
