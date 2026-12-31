// SPDX-License-Identifier: MIT
// clang++ -O2 -std=c++20 -fobjc-arc simd_groups.mm -framework Foundation -framework Metal -o simd_groups
// ./simd_groups [type|all] [operation]
//
// Every simd_ and quad_ function in groups of 32 lanes, as on Apple GPUs: threadgroups that are not a multiple of 32,
// partial threadgroups, lanes switched off by control flow, and 8 to 32 bit types (Metal has
// no 64-bit ones). The wanted values are computed here
// from the lanes that the kernel says it has. Results that Metal leaves undefined are not compared.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

// The lanes of one group: value, second value, index, whether the lane runs. `size` is 32 or 4.
struct Lanes {
    int64_t v[32], w[32];
    int idx[32];
    bool on[32];
    int group, size;
};
using Want = std::function<bool(const Lanes &, int lane, int64_t &out)>; // false: undefined
struct Op {
    std::string name, code; // x, y: values; r: a random index; lane, sg: lane and group; k: constant buffer with 5
    int kind;               // 0 all types, 1 integers only, 2 result is not of the type T
    bool quad;
    Want want;
};

static std::vector<Op> operations() {
    std::vector<Op> ops;
    auto from = [](std::function<int(const Lanes &, int)> source) -> Want {
        return [source](const Lanes &g, int l, int64_t &out) {
            const int s = source(g, l);
            if (s < 0 || s >= g.size || !g.on[s]) return false;
            out = g.v[s];
            return true;
        };
    };
    auto fold = [](std::function<int64_t(int64_t, int64_t)> f, int64_t start, int until /* 0 all, 1 through the lane, 2 before it */,
                   std::function<int64_t(int64_t)> map = nullptr) -> Want {
        return [=](const Lanes &g, int l, int64_t &out) {
            bool any = false;
            out = start;
            for (int i = 0; i < g.size; ++i) {
                if (!g.on[i] || (until == 1 && i > l) || (until == 2 && i >= l)) continue;
                const int64_t v = map ? map(g.v[i]) : g.v[i];
                out = any || until ? f(out, v) : v;
                any = true;
            }
            return true;
        };
    };
    auto add = [](int64_t a, int64_t b) { return int64_t(uint64_t(a) + uint64_t(b)); };
    auto mul = [](int64_t a, int64_t b) { return int64_t(uint64_t(a) * uint64_t(b)); };
    auto low = [](int64_t a, int64_t b) { return std::min(a, b); };
    auto high = [](int64_t a, int64_t b) { return std::max(a, b); };
    for (bool quad : {false, true}) {
        const std::string p = quad ? "quad_" : "simd_";
        const int n = quad ? 4 : 32;
        const std::string ln = quad ? "(lane & 3)" : "lane", last = std::to_string(n - 1), rr = "(r & " + last + ")";
        auto one = [&](const char *name, std::string code, int kind, Want want) {
            ops.push_back({p + name, code, kind, quad, want});
        };
        one("sum", p + "sum(x)", 0, fold(add, 0, 0));
        one("min", p + "min(x)", 0, fold(low, 0, 0));
        one("max", p + "max(x)", 0, fold(high, 0, 0));
        auto two = [](int64_t v) { return int64_t(v % 5 == 0 ? 2 : 1); };
        one("product", p + "product(two)", 0, fold(mul, 1, 0, two));
        one("and", p + "and(x)", 1, fold([](int64_t a, int64_t b) { return a & b; }, -1, 0));
        one("or", p + "or(x)", 1, fold([](int64_t a, int64_t b) { return a | b; }, 0, 0));
        one("xor", p + "xor(x)", 1, fold([](int64_t a, int64_t b) { return a ^ b; }, 0, 0));
        one("prefix_inclusive_sum", p + "prefix_inclusive_sum(x)", 0, fold(add, 0, 1));
        one("prefix_exclusive_sum", p + "prefix_exclusive_sum(x)", 0, fold(add, 0, 2));
        one("prefix_inclusive_product", p + "prefix_inclusive_product(two)", 0, fold(mul, 1, 1, two));
        one("prefix_exclusive_product", p + "prefix_exclusive_product(two)", 0, fold(mul, 1, 2, two));
        // The same with a source that is one value for the group.
        Want first = [](const Lanes &g, int, int64_t &out) {
            for (int i = 0; i < g.size; ++i) if (g.on[i]) { out = g.v[i]; return true; }
            return false;
        };
        auto same = [=](std::function<int64_t(int64_t, int)> f, bool before) -> Want {
            return [=](const Lanes &g, int l, int64_t &out) {
                int count = 0;
                for (int i = 0; i < g.size; ++i) count += g.on[i] && (!before || i < l);
                first(g, l, out);
                out = f(out, count);
                return true;
            };
        };
        const std::string firsts = p + "broadcast_first(x)";
        one("sum of one value", p + "sum(" + firsts + ")", 0, same([](int64_t v, int n) { return v * n; }, false));
        one("prefix of one value", p + "prefix_exclusive_sum(" + firsts + ")", 0, same([](int64_t v, int n) { return v * n; }, true));
        one("max of one value", p + "max(" + firsts + ")", 0, first);
        one("broadcast_first", firsts, 0, first);
        one("broadcast", p + "broadcast(x, ushort(2))", 0, from([](const Lanes &, int) { return 2; }));
        one("broadcast, buffer", p + "broadcast(x, ushort(k & " + last + "))", 0, from([=](const Lanes &, int) { return 5 & (n - 1); }));
        one("broadcast, per group", p + "broadcast(x, ushort(sg & 3))", 0, from([](const Lanes &g, int) { return g.group & 3; }));
        one("shuffle, constant", p + "shuffle(x, ushort(3))", 0, from([](const Lanes &, int) { return 3; }));
        one("shuffle, buffer", p + "shuffle(x, ushort(k & " + last + "))", 0, from([=](const Lanes &, int) { return 5 & (n - 1); }));
        one("shuffle, reversed", p + "shuffle(x, ushort(" + last + " - " + ln + "))", 0, from([=](const Lanes &, int l) { return n - 1 - l; }));
        one("shuffle, next", p + "shuffle(x, ushort((" + ln + " + 1) & " + last + "))", 0, from([=](const Lanes &, int l) { return (l + 1) & (n - 1); }));
        one("shuffle, any", p + "shuffle(x, ushort" + rr + ")", 0, from([=](const Lanes &g, int l) { return g.idx[l] & (n - 1); }));
        for (int m : {1, 2, 3, 5}) if (m < n)
            one(("shuffle_xor " + std::to_string(m)).c_str(), p + "shuffle_xor(x, ushort(" + std::to_string(m) + "))", 0,
                from([=](const Lanes &, int l) { return l ^ m; }));
        one("shuffle_xor, buffer", p + "shuffle_xor(x, ushort(k & " + last + "))", 0, from([=](const Lanes &, int l) { return l ^ (5 & (n - 1)); }));
        for (int d : {1, 3}) {
            const std::string ds = ", ushort(" + std::to_string(d) + "))";
            one(("shuffle_down " + std::to_string(d)).c_str(), p + "shuffle_down(x" + ds, 0, from([=](const Lanes &, int l) { return l + d; }));
            one(("shuffle_up " + std::to_string(d)).c_str(), p + "shuffle_up(x" + ds, 0, from([=](const Lanes &, int l) { return l - d; }));
            one(("shuffle_rotate_down " + std::to_string(d)).c_str(), p + "shuffle_rotate_down(x" + ds, 0, from([=](const Lanes &, int l) { return (l + d) & (n - 1); }));
            one(("shuffle_rotate_up " + std::to_string(d)).c_str(), p + "shuffle_rotate_up(x" + ds, 0, from([=](const Lanes &, int l) { return (l - d) & (n - 1); }));
            auto fill = [=](bool down) -> Want {
                return [=](const Lanes &g, int l, int64_t &out) {
                    const int s = down ? l + d : l - d, t = s & (n - 1);
                    if (!g.on[t]) return false;
                    out = s == t ? g.v[t] : g.w[t];
                    return true;
                };
            };
            one(("shuffle_and_fill_down " + std::to_string(d)).c_str(), p + "shuffle_and_fill_down(x, y" + ds, 0, fill(true));
            one(("shuffle_and_fill_up " + std::to_string(d)).c_str(), p + "shuffle_and_fill_up(x, y" + ds, 0, fill(false));
        }
        one("shuffle_down, buffer", p + "shuffle_down(x, ushort(k & 3))", 0, from([=](const Lanes &, int l) { return l + 1; }));
        one("shuffle_rotate_up, buffer", p + "shuffle_rotate_up(x, ushort(k & 3))", 0, from([=](const Lanes &, int l) { return (l - 1) & (n - 1); }));
        auto votes = [](std::function<bool(int64_t)> f) {
            return [f](const Lanes &g) { uint32_t m = 0; for (int i = 0; i < g.size; ++i) m |= uint32_t(g.on[i] && f(g.v[i])) << i; return m; };
        };
        auto high_values = votes([](int64_t v) { return (v & 15) > 6; }), running = votes([](int64_t) { return true; });
        const std::string test = "((n & 15) > 6)", vote = p + "vote::vote_t(" + p;
        auto plain = [&](const char *name, std::string code, std::function<int64_t(const Lanes &, int)> f) {
            one(name, code, 2, [f](const Lanes &g, int l, int64_t &out) { out = f(g, l); return true; });
        };
        plain("all", p + "all" + test, [=](const Lanes &g, int) { return high_values(g) == running(g); });
        plain("any", p + "any(n == 3)", [=](const Lanes &g, int) { return votes([](int64_t v) { return v == 3; })(g) != 0; });
        plain("all, per group", p + "all((sg & 1) == 0)", [](const Lanes &g, int) { return (g.group & 1) == 0; });
        plain("ballot", "ulong(" + vote + "ballot" + test + "))", [=](const Lanes &g, int) { return high_values(g); });
        plain("active_threads_mask", "ulong(" + vote + "active_threads_mask()))", [=](const Lanes &g, int) { return running(g); });
        plain("is_first", p + "is_first()", [=](const Lanes &g, int l) { return l == __builtin_ctz(running(g)); });
    }
    return ops;
}

struct Type { const char *name; int bits; bool real, sign; };
static const Type types[] = {{"int", 32, false, true}, {"uint", 32, false, false}, {"float", 32, true, true}, {"half", 16, true, true},
    {"short", 16, false, true}, {"ushort", 16, false, false}, {"char", 8, false, true}, {"uchar", 8, false, false},
    {"float3", 32, true, true}, {"half2", 16, true, true}, {"int4", 32, false, true}};
static int64_t cast(const Type &t, int64_t v) {
    if (t.real) return v;
    const int s = 64 - t.bits;
    return t.sign ? int64_t(uint64_t(v) << s) >> s : int64_t(uint64_t(v) << s >> s);
}
static uint32_t mix(uint32_t x) { x = (x ^ x >> 15) * 0x2c1b3c6du; x = (x ^ x >> 12) * 0x297a2d39u; return x ^ x >> 15; }

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *type_name = argc > 1 && strcmp(argv[1], "all") ? argv[1] : nullptr, *only = argc > 2 ? argv[2] : nullptr;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        printf("%s\n", dev.name.UTF8String);
        constexpr int max_threads = 1024, batch = 12;
        const struct { MTLSize threads, group; } grids[] = {
            {{64 * 3 + 37, 1, 1}, {64, 1, 1}}, {{350, 1, 1}, {100, 1, 1}}, {{75, 1, 1}, {20, 1, 1}},
            {{21, 14, 1}, {8, 8, 1}}, {{600, 1, 1}, {256, 1, 1}}};
        id<MTLBuffer> in = [dev newBufferWithLength:max_threads * 16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> outs[5];
        for (auto &o : outs) o = [dev newBufferWithLength:max_threads * (batch + 1) * 8 options:MTLResourceStorageModeShared];
        auto *input = static_cast<uint32_t *>(in.contents);
        for (int i = 0; i < max_threads; ++i) {
            input[i * 4] = mix(i) % 13 + 1;
            input[i * 4 + 1] = mix(i + 5000) % 13 + 20;
            input[i * 4 + 2] = mix(i + 9000) & 31;
            input[i * 4 + 3] = mix(i + 12000) % 3 != 0;
        }
        const auto all = operations();
        int bad = 0, compared = 0, tested = 0;
        for (const Type &t : types) {
            if (type_name && strcmp(type_name, t.name)) continue;
            const bool vector = isdigit(t.name[strlen(t.name) - 1]);
            const int parts = vector ? t.name[strlen(t.name) - 1] - '0' : 1;
            std::vector<const Op *> use;
            for (const Op &op : all) {
                if ((only && op.name.find(only) == std::string::npos) || (op.kind == 1 && t.real)) continue;
                if (op.kind == 2 && strcmp(t.name, "int")) continue;
                use.push_back(&op);
            }
            for (size_t at = 0; at < use.size(); at += batch) for (int flow : {0, 1, 2, 3}) @autoreleasepool {
                const bool masked = flow != 0; // by an if, by leaving a loop early, or by taking the other branch
                const std::vector<const Op *> now(use.begin() + at, use.begin() + std::min(at + batch, use.size()));
                std::string body, other, declared, stores;
                for (size_t i = 0; i < now.size(); ++i) {
                    std::string r = now[i]->code;
                    if (now[i]->kind == 2) r = "long(" + r + ")";
                    else if (vector) r = "part(" + r + ")";
                    else r = "long(" + r + ")";
                    if (flow == 3) { // both branches give the result, which takes a copy in one of them
                        body += "    got" + std::to_string(i) + " = " + r + ";\n";
                        other += "    got" + std::to_string(i) + " = long(r + " + std::to_string(i) + ");\n";
                        declared += "  long got" + std::to_string(i) + ";\n";
                        stores += "  out[at + " + std::to_string(i + 1) + "] = got" + std::to_string(i) + ";\n";
                        continue;
                    }
                    body += "    out[at + " + std::to_string(i + 1) + "] = " + r + ";\n";
                }
                const std::string T = t.name;
                // A vector carries n, n+1, n+2 ...; part() takes them apart again and gives -1 if they do not fit.
                std::string make = vector ? "" : T + " x = " + T + "(n)" + ", y = " + T +
                    "(b.y)" + ";";
                if (vector) {
                    std::string a = T + "(", b = T + "(";
                    for (int c = 0; c < parts; ++c) { a += (c ? ", n" : "n"); b += (c ? ", b.y" : "b.y"); }
                    make = T + " x = " + a + "), y = " + b + ");";
                }
                const std::string source = "#include <metal_stdlib>\nusing namespace metal;\n"
                    "long part(" + (vector ? T : std::string("int2")) + " v) { return all(v == v.x) ? long(v.x) : -1000000; }\n"
                    "kernel void k(device const uint4 *in [[buffer(0)]], device long *out [[buffer(1)]], constant uint &k [[buffer(2)]],\n"
                    " constant uint &width [[buffer(3)]], uint2 at2 [[thread_position_in_grid]], uint2 tg [[threadgroup_position_in_grid]],\n"
                    " uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
                    "  uint tid = at2.y * width + at2.x, at = tid * " + std::to_string(batch + 1) + ";\n"
                    "  uint4 b = in[tid]; int n = int(b.x); uint r = b.z;\n  " + make + "\n  " + T + " two = " + T + "(n % 5 == 0 ? 2 : 1); (void)y; (void)two;\n"
                    "  out[at] = long(lane | sg << 8 | tg.x << 16 | tg.y << 24);\n" +
                    declared + "  " + (flow == 2 ? "for (uint turn = 0; turn < k; ++turn) {\n    if (turn == 2 && b.w == 0) break;\n" : flow ? "if (b.w != 0) {\n" : "{\n") + body + (flow == 3 ? "  } else {\n" + other + "  }\n" + stores : "  }\n") + "}\n";
                NSError *error = nil;
                id<MTLLibrary> library = [dev newLibraryWithSource:@(source.c_str()) options:nil error:&error];
                id<MTLComputePipelineState> state = library ? [dev newComputePipelineStateWithFunction:[library newFunctionWithName:@"k"] error:&error] : nil;
                if (!state) {
                    printf("FAIL %s, %s ...: %s\n", t.name, now[0]->name.c_str(), error.localizedDescription.UTF8String);
                    ++bad;
                    continue;
                }
                id<MTLCommandBuffer> commands = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                [encoder setComputePipelineState:state];
                [encoder setBuffer:in offset:0 atIndex:0];
                const uint32_t five = 5;
                [encoder setBytes:&five length:4 atIndex:2];
                for (int g = 0; g < 5; ++g) {
                    memset(outs[g].contents, 0x55, outs[g].length);
                    const uint32_t width = uint32_t(grids[g].threads.width);
                    [encoder setBuffer:outs[g] offset:0 atIndex:1];
                    [encoder setBytes:&width length:4 atIndex:3];
                    [encoder dispatchThreads:grids[g].threads threadsPerThreadgroup:grids[g].group];
                }
                [encoder endEncoding];
                [commands commit];
                [commands waitUntilCompleted];
                if (commands.error) { printf("FAIL %s: %s\n", t.name, commands.error.localizedDescription.UTF8String); ++bad; continue; }
                std::vector<int> wrong(now.size()), first(now.size(), -1), where(now.size());
                std::vector<int64_t> got(now.size()), wanted(now.size());
                for (int g = 0; g < 5; ++g) {
                    const auto *out = static_cast<const int64_t *>(outs[g].contents);
                    const int count = int(grids[g].threads.width * grids[g].threads.height), w = int(grids[g].threads.width);
                    std::vector<std::vector<int>> simds;
                    std::vector<int64_t> keys;
                    for (int i = 0; i < count; ++i) {
                        const int64_t tag = out[i * (batch + 1)];
                        const int lane = tag & 255;
                        const int x = i % w, y = i / w;
                        const int gx = int(x / grids[g].group.width), gy = int(y / grids[g].group.height);
                        bool good = lane < 32 && (tag >> 16 & 255) == gx && tag >> 24 == gy;
                        if (grids[g].group.height == 1) good &= (tag & 0xffff) == ((x - gx * int(grids[g].group.width)) % 32 | (x - gx * int(grids[g].group.width)) / 32 << 8);
                        size_t s = 0;
                        while (s < keys.size() && keys[s] != tag >> 8) ++s;
                        if (s == keys.size()) { keys.push_back(tag >> 8); simds.push_back(std::vector<int>(32, -1)); }
                        if (good && simds[s][lane] < 0) simds[s][lane] = i;
                        else { printf("FAIL %s: thread %d of grid %d has lane %d of group %llx\n", t.name, i, g, lane, (long long)(tag >> 8)); ++bad; }
                    }
                    for (size_t s = 0; s < simds.size(); ++s) for (int lane = 0; lane < 32; ++lane) {
                        const int me = simds[s][lane];
                        if (me < 0 || (masked && !input[me * 4 + 3])) continue;
                        for (size_t o = 0; o < now.size(); ++o) {
                            Lanes l{};
                            l.size = now[o]->quad ? 4 : 32;
                            l.group = int(keys[s] & 255);
                            const int base = now[o]->quad ? lane & ~3 : 0;
                            for (int i = 0; i < l.size; ++i) {
                                const int who = simds[s][base + i];
                                l.on[i] = who >= 0 && (!masked || input[who * 4 + 3]);
                                if (who < 0) continue;
                                l.v[i] = input[who * 4];
                                l.w[i] = input[who * 4 + 1];
                                l.idx[i] = input[who * 4 + 2];
                            }
                            int64_t want = 0;
                            if (!now[o]->want(l, lane - base, want)) continue;
                            want = now[o]->kind == 2 ? want : cast(t, want);
                            ++compared;
                            const int64_t have = out[me * (batch + 1) + o + 1];
                            if (have == want) continue;
                            if (!wrong[o]++) { first[o] = me; where[o] = g; got[o] = have; wanted[o] = want; }
                        }
                    }
                }
                for (size_t o = 0; o < now.size(); ++o) {
                    ++tested;
                    if (!wrong[o]) continue;
                    ++bad;
                    printf("FAIL %s %s%s: %d wrong, first thread %d of grid %d: %lld, not %lld\n", t.name, now[o]->name.c_str(),
                           flow == 3 ? ", some lanes in the other branch" : flow == 2 ? ", some lanes left the loop" : flow ? ", some lanes off" : "", wrong[o], first[o], where[o], (long long)got[o], (long long)wanted[o]);
                }
            }
        }
        printf("%d operations, %d values, %d failed\n", tested, compared, bad);
        return bad ? 1 : 0;
    }
}
