// SPDX-License-Identifier: MIT
// Motion of primitives and instances, nested instances, extended limits and curves, compared with
// intersection on the CPU in double precision and with results measured on an M1.
//   raytracing_shapes [name]   run the cases whose name contains the argument
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static NSString *const source = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
struct Ray { packed_float3 o; float tmin; packed_float3 d; float tmax; float time; uint mask; };
struct Hit { uint type; float t; uint prim, count, ids[4], users[4]; float u, v; uint front; packed_float3 object, world; float curve; uint calls; };
#define BUFFERS device const Ray *rays [[buffer(1)]], device Hit *out [[buffer(2)]], uint i [[thread_position_in_grid]]
#define RAY ray r(rays[i].o, rays[i].d, rays[i].tmin, rays[i].tmax)
template <typename H> void put(device Hit &o, thread const H &h) {
    o.type = uint(h.type); o.t = h.distance; o.prim = h.primitive_id;
    o.u = h.triangle_barycentric_coord.x; o.v = h.triangle_barycentric_coord.y; o.front = h.triangle_front_facing;
}
// The hit point in the space of the innermost instance, and back.
template <typename H> void matrices(device Hit &o, thread const H &h, ray r) {
    if (h.type == intersection_type::none) return;
    float3 object = h.world_to_object_transform * float4(r.origin + r.direction * h.distance, 1);
    o.object = object;
    o.world = h.object_to_world_transform * float4(object, 1);
}
kernel void moving(acceleration_structure<primitive_motion> as [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data, primitive_motion> it;
    put(out[i], it.intersect(r, as, rays[i].time));
}
struct Box { bool accept [[accept_intersection]]; float t [[distance]]; };
[[intersection(bounding_box, primitive_motion)]] Box pass(float time [[time]], float a [[motion_start_time]], float b [[motion_end_time]], uint keys [[key_frame_count]],
                                                          uint prim [[primitive_id]], ray_data uint &seen [[payload]]) {
    seen |= a == 1 && b == 3 && keys == 3 && time >= 0 ? 1u << prim : 1u << 31;
    return {false, 0};
}
kernel void moving_boxes(acceleration_structure<primitive_motion> as [[buffer(0)]], BUFFERS, intersection_function_table<primitive_motion> table [[buffer(3)]]) {
    RAY; intersector<primitive_motion> it;
    uint seen = 0;
    it.intersect(r, as, rays[i].time, table, seen);
    out[i].calls = seen;
}
kernel void moving_instances(acceleration_structure<instancing, instance_motion, primitive_motion> as [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data, instancing, instance_motion, primitive_motion, world_space_data> it;
    auto h = it.intersect(r, as, rays[i].mask, rays[i].time);
    put(out[i], h);
    out[i].ids[0] = h.instance_id; out[i].users[0] = h.user_instance_id;
    matrices(out[i], h, r);
}
kernel void nested(instance_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data, instancing, max_levels<5>, world_space_data> it;
    auto h = it.intersect(r, as, rays[i].mask);
    put(out[i], h);
    out[i].count = h.instance_count;
    for (uint k = 0; k < h.instance_count; ++k) { out[i].ids[k] = h.instance_id[k]; out[i].users[k] = h.user_instance_id[k]; }
    matrices(out[i], h, r);
}
kernel void nested_moving(acceleration_structure<instancing, instance_motion> as [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data, instancing, instance_motion, max_levels<4>, world_space_data> it;
    auto h = it.intersect(r, as, rays[i].mask, rays[i].time);
    put(out[i], h);
    out[i].count = h.instance_count;
    for (uint k = 0; k < h.instance_count; ++k) { out[i].ids[k] = h.instance_id[k]; out[i].users[k] = h.user_instance_id[k]; }
    matrices(out[i], h, r);
}
kernel void nested_query(instance_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersection_params p;
    p.force_opacity(forced_opacity::non_opaque);
    intersection_query<triangle_data, instancing, max_levels<5>> q(r, as, rays[i].mask, p);
    uint calls = 0;
    while (q.next()) {
        // The candidate has to know its instances as well.
        if (q.get_candidate_instance_count() && q.get_candidate_user_instance_id(0) == q.get_candidate_instance_id(0) * 3 + 100) ++calls;
        q.commit_triangle_intersection();
    }
    device Hit &o = out[i];
    o.type = uint(q.get_committed_intersection_type()); o.t = q.get_committed_distance(); o.prim = q.get_committed_primitive_id();
    o.u = q.get_committed_triangle_barycentric_coord().x; o.v = q.get_committed_triangle_barycentric_coord().y;
    o.front = q.is_committed_triangle_front_facing();
    o.count = q.get_committed_instance_count(); o.calls = calls + (q.get_intersection_params().get_forced_opacity() == forced_opacity::non_opaque ? 0 : 1000);
    for (uint k = 0; k < o.count; ++k) { o.ids[k] = q.get_committed_instance_id(k); o.users[k] = q.get_committed_user_instance_id(k); }
    if (o.type) {
        float3 object = q.get_committed_world_to_object_transform() * float4(r.origin + r.direction * o.t, 1);
        o.object = object;
        o.world = q.get_committed_object_to_world_transform() * float4(object, 1);
    }
}
[[intersection(triangle, triangle_data, instancing, max_levels<5>, world_space_data)]] bool level_witness(
    const array_ref<uint> ids [[instance_id]], const array_ref<uint> users [[user_instance_id]], uint io [[instance_intersection_function_table_offset]], ray_data uint &sum [[payload]]) {
    uint n = ids.size();
    // The table offset is that of the innermost instance.
    if (users.size() == n && users[0] == ids[0] * 3 + 100 && users[n - 1] == ids[n - 1] * 3 + 100 && io == 1) sum += 1; else sum += 1000;
    return true;
}
kernel void nested_functions(instance_acceleration_structure as [[buffer(0)]], BUFFERS,
                             intersection_function_table<triangle_data, instancing, max_levels<5>, world_space_data> table [[buffer(3)]]) {
    RAY; intersector<triangle_data, instancing, max_levels<5>, world_space_data> it;
    it.force_opacity(forced_opacity::non_opaque);
    uint sum = 0;
    auto h = it.intersect(r, as, rays[i].mask, table, sum);
    put(out[i], h);
    out[i].count = h.instance_count;
    for (uint k = 0; k < h.instance_count; ++k) { out[i].ids[k] = h.instance_id[k]; out[i].users[k] = h.user_instance_id[k]; }
    matrices(out[i], h, r);
    out[i].calls = sum;
}
kernel void extended(instance_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data, instancing, extended_limits> it;
    auto h = it.intersect(r, as, rays[i].mask);
    put(out[i], h);
    out[i].ids[0] = h.instance_id;
}
kernel void instances_of(instance_acceleration_structure as [[buffer(0)]], BUFFERS) {
    // Structures found through the handle of the one that holds them.
    RAY; intersector<triangle_data> it;
    auto inner = as.get_acceleration_structure<>(1);
    put(out[i], it.intersect(r, inner));
    out[i].count = as.get_instance_count();
}
kernel void curves(primitive_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersector<curve_data, triangle_data> it;
    it.assume_geometry_type(geometry_type::curve | geometry_type::triangle);
    auto h = it.intersect(r, as);
    put(out[i], h);
    out[i].curve = h.curve_parameter;
}
kernel void moving_curves(acceleration_structure<primitive_motion> as [[buffer(0)]], BUFFERS) {
    RAY; intersector<curve_data, triangle_data, primitive_motion> it;
    it.assume_geometry_type(geometry_type::curve);
    auto h = it.intersect(r, as, rays[i].time);
    put(out[i], h);
    out[i].curve = h.curve_parameter;
}
[[intersection(curve, curve_data)]] bool half_curve(float u [[curve_parameter]], float t [[distance]], ray_data uint &n [[payload]]) { ++n; return u > .5f && t > 0; }
kernel void curve_functions(primitive_acceleration_structure as [[buffer(0)]], BUFFERS, intersection_function_table<curve_data> table [[buffer(3)]]) {
    RAY; intersector<curve_data> it;
    it.assume_geometry_type(geometry_type::curve);
    uint n = 0;
    auto h = it.intersect(r, as, table, n);
    out[i].type = uint(h.type); out[i].t = h.distance; out[i].prim = h.primitive_id; out[i].curve = h.curve_parameter; out[i].calls = n;
}
)MSL";

struct Ray { float o[3], tmin, d[3], tmax, time; uint32_t mask; };
struct Hit { uint32_t type; float t; uint32_t prim, count, ids[4], users[4]; float u, v; uint32_t front; float object[3], world[3]; float curve; uint32_t calls; };

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static std::mt19937 rng(11);
static float uniform(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static void die(const std::string &why) { printf("FAIL %s\n", why.c_str()); exit(1); }
static id<MTLBuffer> buffer(const void *data, size_t bytes) {
    id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    data ? memcpy(b.contents, data, bytes) : memset(b.contents, 0, bytes);
    return b;
}
template <class T> static id<MTLBuffer> buffer(const std::vector<T> &v) { return buffer(v.data(), v.size() * sizeof(T)); }
static void finish(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) die(std::string(what) + ": " + (cb.error.description.UTF8String ?: "failed"));
}
static NSMutableArray *resident; // everything below the structure that is traced
static id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor *d, bool refit = false) {
    d.usage |= refit ? MTLAccelerationStructureUsageRefit : 0;
    const MTLAccelerationStructureSizes s = [device accelerationStructureSizesWithDescriptor:d];
    if (!s.accelerationStructureSize) die("no size for a descriptor");
    id<MTLAccelerationStructure> as = [device newAccelerationStructureWithSize:s.accelerationStructureSize];
    id<MTLBuffer> scratch = [device newBufferWithLength:std::max(s.buildScratchBufferSize, s.refitScratchBufferSize) + 16 options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
    if (refit) [e refitAccelerationStructure:as descriptor:d destination:nil scratchBuffer:scratch scratchBufferOffset:0];
    [e endEncoding];
    finish(cb, "build");
    [resident addObject:as];
    return as;
}
static std::vector<Hit> trace(NSString *name, id<MTLAccelerationStructure> as, const std::vector<Ray> &rays, NSString *function = nil, NSUInteger entry = 0) {
    static NSMutableDictionary *cache = [NSMutableDictionary dictionary];
    id<MTLComputePipelineState> p = cache[name];
    id<MTLFunction> f = function ? [library newFunctionWithName:function] : nil;
    if (!p) {
        MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
        d.computeFunction = [library newFunctionWithName:name];
        if (f) {
            d.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
            d.linkedFunctions.functions = @[f];
        }
        NSError *error = nil;
        p = cache[name] = [device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
        if (!p) die(std::string(name.UTF8String) + ": " + error.description.UTF8String);
    }
    id<MTLBuffer> out = buffer(nullptr, rays.size() * sizeof(Hit));
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setAccelerationStructure:as atBufferIndex:0];
    [e setBuffer:buffer(rays) offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    if (f) {
        auto *d = [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
        d.functionCount = entry + 1;
        id<MTLIntersectionFunctionTable> t = [p newIntersectionFunctionTableWithDescriptor:d];
        [t setFunction:[p functionHandleWithFunction:f] atIndex:entry];
        [e setIntersectionFunctionTable:t atBufferIndex:3];
    }
    for (id<MTLAccelerationStructure> r in resident) [e useResource:r usage:MTLResourceUsageRead];
    [e dispatchThreads:MTLSizeMake(rays.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(64, rays.size()), 1, 1)];
    [e endEncoding];
    finish(cb, name.UTF8String);
    const Hit *h = (const Hit *)out.contents;
    return {h, h + rays.size()};
}

// ---------------------------------------------------------------- reference

struct V { double x, y, z; };
static V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V operator*(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static double length(V a) { return sqrt(dot(a, a)); }
static V vec(const float *p) { return {p[0], p[1], p[2]}; }
struct M { V c[4]; }; // columns
static M matrix(const float *p) { return {{vec(p), vec(p + 3), vec(p + 6), vec(p + 9)}}; }
static V apply(const M &m, V p, bool point = true) { return m.c[0] * p.x + m.c[1] * p.y + m.c[2] * p.z + m.c[3] * (point ? 1 : 0); }
static M operator*(const M &a, const M &b) { return {{apply(a, b.c[0], false), apply(a, b.c[1], false), apply(a, b.c[2], false), apply(a, b.c[3])}}; }
static M identity() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}}; }

struct Flat { V v[3]; uint32_t prim; std::vector<uint32_t> ids; uint32_t mask; }; // a triangle in world space
struct Best { bool hit = false, unclear = false; double t = 0, u = 0, v = 0; bool front = false; const Flat *f = nullptr; };
static Best closest(const std::vector<Flat> &all, const Ray &r) {
    Best best;
    double second = INFINITY, doubt = INFINITY;
    const V o = vec(r.o), d = vec(r.d);
    for (const Flat &f : all) {
        if (!(f.mask & r.mask)) continue;
        const V e1 = f.v[1] - f.v[0], e2 = f.v[2] - f.v[0], q = cross(d, e2), s = o - f.v[0], c = cross(s, e1);
        const double det = dot(e1, q), u = dot(s, q) / det, v = dot(d, c) / det, t = dot(e2, c) / det, margin = std::min({u, v, 1 - u - v});
        if (fabs(det) < 1e-4 * length(e1) * length(e2) * length(d)) {
            if (fabs(u - .5) < 1 && fabs(v - .5) < 1) doubt = std::min(doubt, t);
            continue;
        }
        const double slack = 1e-3 * (1 + fabs(t));
        if (margin < -2e-3 || t < r.tmin - slack || t > r.tmax + slack) continue;
        if (margin < 2e-3 || t < r.tmin + slack || t > r.tmax - slack) { doubt = std::min(doubt, t); continue; }
        if (best.hit && t >= best.t) { second = std::min(second, t); continue; }
        if (best.hit) second = best.t;
        best = {true, false, t, u, v, false, &f};
        best.front = det > 0;
    }
    const double reach = best.hit ? best.t + 2e-3 * (1 + best.t) : INFINITY;
    best.unclear = second < reach || doubt < reach;
    return best;
}
static bool near(const float *a, V b, double e) { return length(vec(a) - b) < e; }
static std::vector<float> soup(int n, float extent, float size) {
    std::vector<float> v;
    for (int t = 0; t < n; ++t) {
        float c[3];
        for (auto &x : c) x = uniform(-extent, extent);
        for (int k = 0; k < 9; ++k) v.push_back(c[k % 3] + uniform(-size, size));
    }
    return v;
}
static std::vector<Ray> random_rays(int n, float from, float to) {
    std::vector<Ray> rays;
    for (int i = 0; i < n; ++i) {
        Ray r{};
        for (auto &x : r.o) x = uniform(-from, from);
        for (int k = 0; k < 3; ++k) r.d[k] = (uniform(-to, to) - r.o[k]) / from;
        r.tmax = 1000;
        r.mask = 0xff;
        rays.push_back(r);
    }
    return rays;
}
static MTLAccelerationStructureTriangleGeometryDescriptor *triangles(const std::vector<float> &v) {
    auto *t = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    t.vertexBuffer = buffer(v);
    t.vertexStride = 12;
    t.triangleCount = v.size() / 9;
    return t;
}
static NSArray *keys(const std::vector<std::vector<float>> &data) {
    NSMutableArray *all = [NSMutableArray array];
    for (const auto &v : data) {
        MTLMotionKeyframeData *k = [MTLMotionKeyframeData data];
        k.buffer = buffer(v);
        [all addObject:k];
    }
    return all;
}
static MTLPrimitiveAccelerationStructureDescriptor *primitives(NSArray *geometries, int keyframes = 0, bool vanish = false) {
    auto *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = geometries;
    if (keyframes) {
        d.motionKeyframeCount = keyframes;
        d.motionStartTime = 1;
        d.motionEndTime = 3;
        d.motionStartBorderMode = d.motionEndBorderMode = vanish ? MTLMotionBorderModeVanish : MTLMotionBorderModeClamp;
    }
    return d;
}
// Position of a time between keys for motion from 1 to 3.
static void at(double time, int keyframes, int &i, double &w) {
    const double f = std::min(1., std::max(0., (time - 1) / 2)) * (keyframes - 1);
    i = std::min(int(f), keyframes - 2);
    w = f - i;
}
static std::vector<double> mix(const std::vector<std::vector<float>> &k, double time) {
    int i;
    double w;
    at(time, int(k.size()), i, w);
    std::vector<double> v(k[0].size());
    for (size_t j = 0; j < v.size(); ++j) v[j] = k[i][j] + w * (double(k[i + 1][j]) - k[i][j]);
    return v;
}
static void flatten(std::vector<Flat> &out, const std::vector<double> &v, const M &m, std::vector<uint32_t> ids, uint32_t mask) {
    for (size_t t = 0; t < v.size() / 9; ++t) {
        Flat f{{}, uint32_t(t), ids, mask};
        for (int c = 0; c < 3; ++c) f.v[c] = apply(m, {v[9 * t + 3 * c], v[9 * t + 3 * c + 1], v[9 * t + 3 * c + 2]});
        out.push_back(f);
    }
}
template <class World> static void compare(const char *name, const std::vector<Ray> &rays, const std::vector<Hit> &hits, World world, bool spaces, int levels) {
    size_t checked = 0, found = 0, bad = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        const std::vector<Flat> &all = world(rays[i]);
        const Best b = closest(all, rays[i]);
        if (b.unclear) continue;
        ++checked;
        found += b.hit;
        const Hit &h = hits[i];
        bool ok = (h.type != 0) == b.hit;
        if (ok && b.hit) {
            ok = h.type == 1 && h.prim == b.f->prim && fabs(h.t - b.t) < 2e-3 * (1 + b.t) && fabs(h.u - b.u) < 5e-3 && fabs(h.v - b.v) < 5e-3;
            for (size_t k = 0; levels && k < b.f->ids.size(); ++k) ok = ok && h.ids[k] == b.f->ids[k] && h.users[k] == b.f->ids[k] * 3 + 100;
            if (levels > 1) ok = ok && h.count == b.f->ids.size();
            const V p = vec(rays[i].o) + vec(rays[i].d) * b.t;
            if (spaces) ok = ok && near(h.world, p, 1e-2) && !near(h.object, p, 1e-3);
        }
        if (!ok && bad++ < 4)
            printf("  %s ray %zu: time %g type %u t %g prim %u count %u ids %u %u %u uv %g %g, expected hit %d t %g prim %u ids %u %u uv %g %g\n", name, i, rays[i].time, h.type, h.t, h.prim, h.count, h.ids[0],
                   h.ids[1], h.ids[2], h.u, h.v, b.hit, b.t, b.f ? b.f->prim : 0, b.f && b.f->ids.size() ? b.f->ids[0] : 0, b.f && b.f->ids.size() > 1 ? b.f->ids[1] : 0, b.u, b.v);
    }
    if (bad) die(std::string(name) + ": " + std::to_string(bad) + " of " + std::to_string(checked) + " rays differ");
    if (checked < rays.size() / 2 || found < rays.size() / 20) die(std::string(name) + ": too few clear rays, " + std::to_string(checked) + " " + std::to_string(found));
    printf("PASS %-34s %zu rays checked, %zu hit\n", name, checked, found);
}

// ---------------------------------------------------------------- cases

static std::vector<std::vector<float>> moving_soup(int n, int keyframes, float extent = 6) {
    std::vector<std::vector<float>> k{soup(n, extent, 1.5f)};
    while (int(k.size()) < keyframes) {
        k.push_back(k.back());
        for (float &x : k.back()) x += uniform(-1.5f, 1.5f);
    }
    return k;
}
static id motion_triangles(const std::vector<std::vector<float>> &k) {
    auto *t = [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
    t.vertexBuffers = keys(k);
    t.vertexStride = 12;
    t.triangleCount = k[0].size() / 9;
    return t;
}
static void primitive_motion(bool refit) {
    for (int n : {2, 4}) {
        const auto k = moving_soup(150, n);
        auto rays = random_rays(3000, 14, 5);
        for (Ray &r : rays) r.time = uniform(.5f, 3.5f);
        const auto hits = trace(@"moving", build(primitives(@[motion_triangles(k)], n), refit), rays);
        std::vector<Flat> all;
        compare(refit ? "moving triangles, refit" : "moving triangles", rays, hits, [&](const Ray &r) -> const std::vector<Flat> & {
            all.clear();
            flatten(all, mix(k, r.time), identity(), {}, 0xff);
            return all;
        }, false, 0);
    }
}
static void borders() {
    const std::vector<std::vector<float>> k{{0, 0, 1, 1, 0, 1, 0, 1, 1}, {0, 0, 3, 1, 0, 3, 0, 1, 3}, {.1f, 0, 9, 1.1f, 0, 9, .1f, 1, 9}};
    std::vector<Ray> rays;
    for (float t : {.5f, 1.f, 1.25f, 2.f, 2.5f, 3.f, 3.5f}) rays.push_back({{.2f, .2f, -10}, 0, {0, 0, 1}, 100, t, 0xff});
    const float want[] = {11, 11, 11.5f, 13, 16, 19, 19};
    for (bool vanish : {false, true}) {
        const auto h = trace(@"moving", build(primitives(@[motion_triangles(k)], 3, vanish)), rays);
        for (int i = 0; i < 7; ++i) {
            const bool gone = vanish && (i == 0 || i == 6);
            if (h[i].type != !gone || (!gone && fabs(h[i].t - want[i]) > 1e-4)) die("border of motion at step " + std::to_string(i));
        }
    }
    printf("PASS time before, at and after the keys\n");
}
static void motion_boxes() {
    std::vector<std::vector<float>> k(3);
    for (int b = 0; b < 30; ++b) {
        float c[3];
        for (auto &x : c) x = uniform(-6, 6);
        for (auto &key : k) {
            const float s = uniform(.4f, 1.5f);
            for (int j = 0; j < 6; ++j) key.push_back(c[j % 3] + (j < 3 ? -s : s));
            for (auto &x : c) x += uniform(-2, 2);
        }
    }
    auto *g = [MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor descriptor];
    g.boundingBoxBuffers = keys(k);
    g.boundingBoxCount = 30;
    g.opaque = NO;
    auto rays = random_rays(3000, 14, 5);
    for (Ray &r : rays) r.time = uniform(.5f, 3.5f);
    const auto hits = trace(@"moving_boxes", build(primitives(@[g], 3)), rays, @"pass");
    size_t sure = 0, bad = 0, extra = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        const auto v = mix(k, rays[i].time);
        for (int b = 0; b < 30; ++b) {
            double in = 0, out = 1000;
            for (int a = 0; a < 3; ++a) {
                const double x = (v[6 * b + a] - rays[i].o[a]) / rays[i].d[a], y = (v[6 * b + 3 + a] - rays[i].o[a]) / rays[i].d[a];
                in = std::max(in, std::min(x, y));
                out = std::min(out, std::max(x, y));
            }
            const bool seen = hits[i].calls >> b & 1;
            if (out > in + 1e-3) { ++sure; bad += !seen; }
            else if (out < in - 1e-3) extra += seen; // allowed, functions only see more work
        }
        bad += hits[i].calls >> 31;
    }
    if (bad || sure < 1000) die("moving boxes: " + std::to_string(bad) + " of " + std::to_string(sure) + " missing or with wrong times");
    printf("PASS moving boxes                       %zu entered, %zu more reported\n", sure, extra);
}

static void random_matrix(float *m, float lo, float hi, float shift) {
    const float a = uniform(0, 6.28f), b = uniform(0, 6.28f);
    const float r[3][3] = {{cosf(a), sinf(a), 0}, {-sinf(a) * cosf(b), cosf(a) * cosf(b), sinf(b)}, {sinf(a) * sinf(b), -cosf(a) * sinf(b), cosf(b)}};
    for (int c = 0; c < 3; ++c) {
        const float s = uniform(lo, hi);
        for (int k = 0; k < 3; ++k) m[3 * c + k] = r[c][k] * s;
    }
    for (int k = 9; k < 12; ++k) m[k] = uniform(-shift, shift);
}
struct Node { std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> list; std::vector<int> child; NSMutableArray *children = [NSMutableArray array]; };
static id<MTLAccelerationStructure> build(Node &n, NSUInteger usage = 0) {
    auto *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
    d.usage = usage;
    d.instanceCount = n.list.size();
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    d.instanceDescriptorStride = sizeof n.list[0];
    d.instanceDescriptorBuffer = buffer(n.list);
    d.instancedAccelerationStructures = n.children;
    return build(d);
}
static MTLAccelerationStructureUserIDInstanceDescriptor instance(const float *m, uint32_t index, uint32_t child, uint32_t mask) {
    MTLAccelerationStructureUserIDInstanceDescriptor x{};
    memcpy(&x.transformationMatrix, m, 48);
    x.mask = mask;
    x.accelerationStructureIndex = child;
    x.userID = index * 3 + 100;
    x.intersectionFunctionTableOffset = 1;
    return x;
}
static void instance_motion() {
    // Moving instances of moving triangles.
    const auto k = moving_soup(40, 3, 3);
    id<MTLAccelerationStructure> mesh = build(primitives(@[motion_triangles(k)], 3));
    std::vector<MTLAccelerationStructureMotionInstanceDescriptor> list;
    std::vector<std::vector<std::vector<float>>> steps;
    std::vector<float> transforms(12); // the first one is not used
    for (uint32_t i = 0; i < 20; ++i) {
        MTLAccelerationStructureMotionInstanceDescriptor x{};
        x.mask = i % 5 ? 1 : 2;
        x.userID = i * 3 + 100;
        x.motionTransformsStartIndex = uint32_t(transforms.size() / 12);
        x.motionTransformsCount = 1 + i % 4;
        x.motionStartTime = 1;
        x.motionEndTime = 3;
        std::vector<std::vector<float>> own;
        float m[12];
        random_matrix(m, .4f, .9f, 7);
        for (uint32_t s = 0; s < x.motionTransformsCount; ++s) {
            own.emplace_back(m, m + 12);
            transforms.insert(transforms.end(), m, m + 12);
            for (int e = 0; e < 12; ++e) m[e] += uniform(-.2f, .2f) * (e < 9 ? 1 : 6);
        }
        if (own.size() == 1) own.push_back(own[0]);
        steps.push_back(own);
        list.push_back(x);
    }
    auto *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
    d.instanceCount = list.size();
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
    d.instanceDescriptorStride = sizeof list[0];
    d.instanceDescriptorBuffer = buffer(list);
    d.instancedAccelerationStructures = @[mesh];
    d.motionTransformBuffer = buffer(transforms);
    d.motionTransformCount = transforms.size() / 12;
    id<MTLAccelerationStructure> as = build(d);
    auto rays = random_rays(3000, 16, 8);
    for (size_t i = 0; i < rays.size(); ++i) { rays[i].time = uniform(.5f, 3.5f); rays[i].mask = i % 3 + 1; }
    const auto hits = trace(@"moving_instances", as, rays);
    std::vector<Flat> all;
    auto world = [&](const Ray &r) -> const std::vector<Flat> & {
        all.clear();
        const auto v = mix(k, r.time);
        for (uint32_t i = 0; i < list.size(); ++i) {
            const auto m = mix(steps[i], r.time);
            const float f[12] = {float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6]), float(m[7]), float(m[8]), float(m[9]), float(m[10]), float(m[11])};
            flatten(all, v, matrix(f), {i}, list[i].mask);
        }
        return all;
    };
    compare("moving instances", rays, hits, world, true, 1);

    // The same through an indirect build, then below another level.
    std::vector<MTLIndirectAccelerationStructureMotionInstanceDescriptor> raw;
    for (const auto &x : list) {
        MTLIndirectAccelerationStructureMotionInstanceDescriptor y{};
        y.mask = x.mask; y.userID = x.userID; y.accelerationStructureID = mesh.gpuResourceID;
        y.motionTransformsStartIndex = x.motionTransformsStartIndex; y.motionTransformsCount = x.motionTransformsCount;
        y.motionStartTime = 1; y.motionEndTime = 3;
        raw.push_back(y);
    }
    const uint32_t count = uint32_t(list.size()), total = uint32_t(transforms.size() / 12);
    auto *indirect = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
    indirect.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirectMotion;
    indirect.instanceDescriptorBuffer = buffer(raw);
    indirect.instanceDescriptorStride = sizeof raw[0];
    indirect.maxInstanceCount = 64;
    indirect.instanceCountBuffer = buffer(&count, 4);
    indirect.motionTransformBuffer = d.motionTransformBuffer;
    indirect.maxMotionTransformCount = 100;
    indirect.motionTransformCountBuffer = buffer(&total, 4);
    compare("moving instances, indirect build", rays, trace(@"moving_instances", build(indirect), rays), world, true, 1);
}
static void nested() {
    const auto v = soup(12, 2, 1);
    const std::vector<double> dv(v.begin(), v.end());
    std::vector<Node> level(4);
    std::vector<id<MTLAccelerationStructure>> built{build(primitives(@[triangles(v)]))};
    // Every level instances the one below, and the upper ones the mesh as well.
    std::vector<std::vector<Flat>> worlds;
    {
        std::vector<Flat> mesh;
        flatten(mesh, dv, identity(), {}, 0xff);
        worlds.push_back(mesh);
    }
    for (int l = 1; l <= 4; ++l) {
        Node n;
        std::vector<Flat> flat;
        for (uint32_t i = 0; i < 4; ++i) {
            float m[12];
            random_matrix(m, .75f, 1.1f, 3.5f);
            const uint32_t child = i == 3 && l > 1 ? 0 : l - 1, mask = i == 1 ? 1 : i == 2 ? 3 : 0xff;
            [n.children addObject:built[child]];
            n.list.push_back(instance(m, i, i, mask));
            for (Flat f : worlds[child]) {
                for (V &x : f.v) x = apply(matrix(m), x);
                f.ids.insert(f.ids.begin(), i);
                f.mask &= mask; // a ray needs a common bit with every level, with one bit that is the same
                flat.push_back(f);
            }
        }
        built.push_back(build(n));
        worlds.push_back(flat);
        if (l == 1) continue;
        auto rays = random_rays(3000, 16, 5);
        for (size_t i = 0; i < rays.size(); ++i) rays[i].mask = 1u << i % 3;
        const auto world = [&](const Ray &) -> const std::vector<Flat> & { return worlds[l]; };
        const std::string name = std::to_string(l) + " levels of instances";
        compare(name.c_str(), rays, trace(@"nested", built[l], rays), world, true, 2);
        auto q = trace(@"nested_query", built[l], rays);
        compare((name + ", query").c_str(), rays, q, world, true, 2);
        auto f = trace(@"nested_functions", built[l], rays, @"level_witness", 1);
        compare((name + ", function").c_str(), rays, f, world, true, 2);
        for (size_t i = 0; i < rays.size(); ++i)
            if ((q[i].type && !q[i].calls) || (f[i].type && !f[i].calls) || f[i].calls >= 1000 || q[i].calls >= 1000) die("candidates do not know their instances");
    }
    // Handles taken out of an instance structure.
    auto rays = random_rays(2000, 8, 2);
    const auto h = trace(@"instances_of", built[1], rays);
    compare("structure out of an instance", rays, h, [&](const Ray &) -> const std::vector<Flat> & { return worlds[0]; }, false, 0);
    if (h[0].count != 4) die("instance count");
}
static void nested_motion() {
    const auto v = soup(30, 3, 1);
    const std::vector<double> dv(v.begin(), v.end());
    id<MTLAccelerationStructure> mesh = build(primitives(@[triangles(v)]));
    std::vector<MTLAccelerationStructureMotionInstanceDescriptor> lists[2];
    std::vector<float> transforms[2];
    id<MTLAccelerationStructure> below = mesh;
    for (int l = 0; l < 2; ++l) {
        for (uint32_t i = 0; i < 4; ++i) {
            MTLAccelerationStructureMotionInstanceDescriptor x{};
            x.mask = 0xff; x.userID = i * 3 + 100;
            x.motionTransformsStartIndex = 2 * i; x.motionTransformsCount = 2;
            x.motionStartTime = 1; x.motionEndTime = 3;
            float m[12];
            random_matrix(m, .7f, 1.1f, 5);
            for (int s = 0; s < 2; ++s) {
                transforms[l].insert(transforms[l].end(), m, m + 12);
                // With several levels an M1 interpolates the inverse matrices instead, which is
                // the same only as long as the instances just shift.
                for (int e = 9; e < 12; ++e) m[e] += uniform(-1.2f, 1.2f);
            }
            lists[l].push_back(x);
        }
        auto *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
        d.instanceCount = 4;
        d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        d.instanceDescriptorStride = sizeof lists[l][0];
        d.instanceDescriptorBuffer = buffer(lists[l]);
        d.instancedAccelerationStructures = @[below];
        d.motionTransformBuffer = buffer(transforms[l]);
        d.motionTransformCount = 8;
        below = build(d);
    }
    auto rays = random_rays(3000, 16, 7);
    for (Ray &r : rays) r.time = uniform(.5f, 3.5f);
    std::vector<Flat> all;
    compare("moving instances of moving ones", rays, trace(@"nested_moving", below, rays), [&](const Ray &r) -> const std::vector<Flat> & {
        all.clear();
        auto place = [&](int l, uint32_t i) {
            const float *p = &transforms[l][24 * i];
            const auto m = mix({{p, p + 12}, {p + 12, p + 24}}, r.time);
            std::vector<float> f(m.begin(), m.end());
            return matrix(f.data());
        };
        for (uint32_t a = 0; a < 4; ++a)
            for (uint32_t b = 0; b < 4; ++b) flatten(all, dv, place(1, a) * place(0, b), {a, b}, 0xff);
        return all;
    }, true, 2);
}
static void extended() {
    id<MTLAccelerationStructure> mesh = build(primitives(@[triangles({0, 0, 0, 1, 0, 0, 0, 1, 0})]));
    Node n;
    [n.children addObject:mesh];
    const uint32_t masks[] = {0x100, 0x80000001, 0x20000};
    for (uint32_t i = 0; i < 3; ++i) {
        const float m[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, float(i + 1)};
        n.list.push_back(instance(m, i, 0, masks[i]));
    }
    std::vector<Ray> rays;
    const uint32_t asked[] = {0x100, 1, 0x80000000, 0x20000, 0x101, ~0u, 2};
    const int want[] = {0, 1, 1, 2, 0, 0, -1};
    for (uint32_t m : asked) rays.push_back({{.2f, .2f, -1}, 0, {0, 0, 1}, 100, 0, m});
    const auto h = trace(@"extended", build(n, MTLAccelerationStructureUsageExtendedLimits), rays);
    for (int i = 0; i < 7; ++i)
        if (int(h[i].type) - 1 + (h[i].type ? int(h[i].ids[0]) : 0) != want[i]) die("mask " + std::to_string(asked[i]));
    printf("PASS masks of 32 bits\n");
}

// ---------------------------------------------------------------- curves

struct Curve { std::vector<float> p, r; std::vector<uint32_t> index; int points, basis; bool flat; int caps; };
static MTLAccelerationStructureCurveGeometryDescriptor *geometry(const Curve &c) {
    auto *g = [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
    g.controlPointBuffer = buffer(c.p);
    g.controlPointCount = c.p.size() / 3;
    g.radiusBuffer = buffer(c.r);
    g.indexBuffer = buffer(c.index);
    g.indexType = MTLIndexTypeUInt32;
    g.segmentCount = c.index.size();
    g.segmentControlPointCount = c.points;
    g.curveBasis = (MTLCurveBasis)c.basis;
    g.curveType = c.flat ? MTLCurveTypeFlat : MTLCurveTypeRound;
    g.curveEndCaps = (MTLCurveEndCaps)c.caps;
    return g;
}
static void weights(int points, int basis, double u, double *w) {
    const double s = 1 - u;
    if (points == 2) { w[0] = s; w[1] = u; }
    else if (points == 3 && basis == 0) { w[0] = s * s / 2; w[1] = .5 + u * s; w[2] = u * u / 2; }
    else if (points == 3) { w[0] = s * s; w[1] = 2 * u * s; w[2] = u * u; }
    else if (basis == 0) { w[0] = s * s * s / 6; w[1] = (3 * u * u * u - 6 * u * u + 4) / 6; w[2] = (3 * s * s * s - 6 * s * s + 4) / 6; w[3] = u * u * u / 6; }
    else if (basis == 1) { w[0] = (-u * u * u + 2 * u * u - u) / 2; w[1] = (3 * u * u * u - 5 * u * u + 2) / 2; w[2] = (-3 * u * u * u + 4 * u * u + u) / 2; w[3] = (u * u * u - u * u) / 2; }
    else { w[0] = s * s * s; w[1] = 3 * u * s * s; w[2] = 3 * u * u * s; w[3] = u * u * u; }
}
static V point(const Curve &c, uint32_t segment, double u, double &r, const std::vector<double> *moved = nullptr) {
    double w[4];
    weights(c.points, c.basis, u, w);
    V p{0, 0, 0};
    r = 0;
    for (int k = 0; k < c.points; ++k) {
        const uint32_t i = c.index[segment] + k;
        p = p + (moved ? V{(*moved)[3 * i], (*moved)[3 * i + 1], (*moved)[3 * i + 2]} : vec(&c.p[3 * i])) * w[k];
        r += c.r[i] * w[k];
    }
    return p;
}
// A hit has to lie on the surface at its parameter, a ray near the axis has to hit and one far
// away to miss, and nothing solid may be in front of the hit.
static void check_curves(const char *name, const Curve &c, const std::vector<Ray> &rays, const std::vector<Hit> &hits,
                         const std::vector<std::vector<float>> *moving = nullptr) {
    size_t found = 0, sure = 0, bad = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        std::vector<double> moved;
        if (moving) moved = mix(*moving, rays[i].time);
        const std::vector<double> *m = moving ? &moved : nullptr;
        const V o = vec(rays[i].o), d = vec(rays[i].d);
        const Hit &h = hits[i];
        const char *why = nullptr;
        if (h.type) {
            ++found;
            double r, r0, r1;
            const V p = point(c, h.prim, h.curve, r, m), hit = o + d * h.t;
            const V a = point(c, h.prim, h.curve - 1e-4, r0, m), b = point(c, h.prim, h.curve + 1e-4, r1, m), n = b - a;
            const bool end = h.curve < 1e-3 || h.curve > .999;
            if (h.type != 3) why = "type";
            else if (c.flat ? length(hit - p) > 1.02 * r + 1e-3 : fabs(length(hit - p) - r) > .03 * r + 1e-3) { if (!end || c.caps != 1) why = "off the surface"; }
            else if (!end && fabs(dot(hit - p, n)) > .06 * r * length(n) + 1e-3 * length(n)) why = "wrong parameter";
        }
        const double limit = h.type ? h.t : 1e9;
        bool must = false, may = false;
        for (uint32_t s = 0; s < c.index.size(); ++s)
            for (int k = 0; k <= 60; ++k) {
                double r;
                const V p = point(c, s, k / 60., r, m);
                const double t = dot(p - o, d) / dot(d, d), gap = length(o + d * t - p);
                if (gap < 1.3 * r + .05) may = true;
                if (c.flat && gap < r) { // seen along its length a ribbon has no clear middle
                    double x;
                    const V along = point(c, s, k / 60. + 1e-3, x, m) - p;
                    if (length(cross(along, d)) < .4 * length(along) * length(d)) continue;
                }
                if (gap < (c.flat ? .5 : .8) * r && t > 2 * r / length(d) && k > (c.flat ? 20 : 2) && k < (c.flat ? 40 : 58) && t + 2 * r / length(d) < limit) must = true;
            }
        sure += must || !may;
        if (must) why = h.type ? "something in front" : "missed";
        if (h.type && !may) why = "hit nothing";
        if (why && bad++ < 4) printf("  %s ray %zu: %s, type %u t %g prim %u u %g\n", name, i, why, h.type, h.t, h.prim, h.curve);
    }
    // The limits above are not exact where a curve bends towards the ray. An M1 has up to four such rays too.
    if (bad > rays.size() / 400) die(std::string(name) + ": " + std::to_string(bad) + " rays");
    if (found < rays.size() / 20) die(std::string(name) + ": too few hits, " + std::to_string(found));
    printf("PASS %-34s %zu hits on the surface\n", name, found);
}
static Curve random_curve(int points, int basis, bool flat, int caps) {
    Curve c{{}, {}, {}, points, basis, flat, caps};
    for (int strand = 0; strand < 12; ++strand) {
        float p[3], d[3];
        for (auto &x : p) x = uniform(-6, 6);
        for (auto &x : d) x = uniform(-1.2f, 1.2f);
        const int n = points + 3 * 3, first = int(c.p.size() / 3), step = basis == 3 ? points - 1 : 1;
        for (int i = 0; i < n; ++i) {
            for (int a = 0; a < 3; ++a) { c.p.push_back(p[a]); p[a] += d[a]; d[a] += uniform(-.35f, .35f); }
            c.r.push_back(uniform(.15f, .35f));
            if (i % step == 0 && i + points <= n) c.index.push_back(first + i);
        }
    }
    return c;
}
static void curves() {
    const struct { const char *name; int points, basis; } kinds[] = {{"linear", 2, 2}, {"quadratic B-spline", 3, 0}, {"cubic B-spline", 4, 0}, {"Catmull-Rom", 4, 1}, {"quadratic Bezier", 3, 3}, {"cubic Bezier", 4, 3}};
    for (const auto &k : kinds)
        for (bool flat : {false, true}) {
            const Curve c = random_curve(k.points, k.basis, flat, flat ? 0 : 2);
            const auto rays = random_rays(2500, 14, 6);
            check_curves((std::string(k.name) + (flat ? ", flat" : ", round")).c_str(), c, rays, trace(@"curves", build(primitives(@[geometry(c)])), rays));
        }
    // Motion of the control points.
    const Curve c = random_curve(4, 0, false, 2);
    std::vector<std::vector<float>> k{c.p, c.p, c.p};
    for (size_t i = 3; i < c.p.size(); ++i) { k[1][i] += uniform(-.4f, .4f); k[2][i] = k[1][i] + uniform(-.4f, .4f); }
    auto *g = [MTLAccelerationStructureMotionCurveGeometryDescriptor descriptor];
    g.controlPointBuffers = keys(k);
    g.controlPointCount = c.p.size() / 3;
    g.radiusBuffers = keys({c.r, c.r, c.r});
    g.indexBuffer = buffer(c.index);
    g.indexType = MTLIndexTypeUInt32;
    g.segmentCount = c.index.size();
    g.segmentControlPointCount = 4;
    g.curveEndCaps = MTLCurveEndCapsSphere;
    auto rays = random_rays(2500, 14, 6);
    for (Ray &r : rays) r.time = uniform(.5f, 3.5f);
    check_curves("moving curves", c, rays, trace(@"moving_curves", build(primitives(@[g], 3)), rays), &k);
}
static void curve_ends() {
    struct Probe { const char *name; Curve c; float o[3], d[3], tmin; bool hit; float t, u; };
    const std::vector<float> line{0, 0, 0, 4, 0, 0}, wide{1, 1}, cone{1, 2};
    const auto one = [&](std::vector<float> r, int caps, bool flat = false) { return Curve{line, r, {0}, 2, 2, flat, caps}; };
    const Curve bend{{0, 0, 0, 4, 0, 0, 4, 0, 4}, {1, 1, 1}, {0, 1}, 2, 2, false, 0}, straight{{0, 0, 0, 4, 0, 0, 8, 0, 0}, {1, 1, 1}, {0, 1}, 2, 2, false, 0};
    const Probe probes[] = {
        {"across", one(wide, 0), {1, 0, -10}, {0, 0, 1}, 0, true, 9, .25f},
        {"across, off the axis", one(wide, 0), {1, .6f, -10}, {0, 0, 1}, 0, true, 9.2f, .25f},
        {"beside an open end", one(wide, 0), {-.5f, 0, -10}, {0, 0, 1}, 0, false, 0, 0},
        {"into an open end", one(wide, 0), {-10, .1f, 0}, {1, 0, 0}, 0, false, 0, 0},
        {"oblique into an open end", one(wide, 0), {-2, 0, -2}, {1, 0, .8f}, 0, false, 0, 0},
        {"from inside", one(wide, 0), {1, 0, 0}, {0, 0, 1}, 0, true, 1, .25f},
        {"range starts inside", one(wide, 0), {1, 0, -10}, {0, 0, 1}, 9.5f, true, 11, .25f},
        {"disk", one(wide, 1), {-10, .1f, 0}, {1, 0, 0}, 0, true, 10, 0},
        {"disk at the end", one(wide, 1), {10, .5f, 0}, {-1, 0, 0}, 0, true, 6, 1},
        {"oblique onto a disk", one(wide, 1), {-2, 0, -2}, {1, 0, .8f}, 0, true, 2, 0},
        {"sphere", one(wide, 2), {-10, .1f, 0}, {1, 0, 0}, 0, true, 9.00501f, 0},
        {"beside a sphere", one(wide, 2), {-.5f, 0, -10}, {0, 0, 1}, 0, true, 9.13398f, 0},
        {"cone", one(cone, 0), {.25f, 0, -10}, {0, 0, 1}, 0, true, 8.9375f, .0625f},
        {"cone under its cap", one(cone, 2), {3.75f, 0, -10}, {0, 0, 1}, 0, true, 8.01569f, 1},
        {"corner without caps", bend, {4.5f, 0, -10}, {0, 0, 1}, 0, true, 9.13398f, -1},
        {"no wall between segments", straight, {-10, .1f, 0}, {1, 0, 0}, 0, false, 0, 0},
        {"second segment", straight, {4.1f, 0, -10}, {0, 0, 1}, 0, true, 9, .025f},
        {"ribbon", one(cone, 0, true), {1, .9f, -10}, {0, 0, 1}, 0, true, 10, .25f},
        {"beside a ribbon", one(cone, 0, true), {1, 1.4f, -10}, {0, 0, 1}, 0, false, 0, 0},
        {"ribbon with a round end", one(cone, 2, true), {4.2f, 1.9f, -10}, {0, 0, 1}, 0, true, 10, 1},
        {"ribbon without one", one(cone, 1, true), {4.2f, 0, -10}, {0, 0, 1}, 0, false, 0, 0},
    };
    for (const Probe &p : probes) @autoreleasepool {
        resident = [NSMutableArray array];
        Ray r{{p.o[0], p.o[1], p.o[2]}, p.tmin, {p.d[0], p.d[1], p.d[2]}, 100, 0, 0};
        const Hit h = trace(@"curves", build(primitives(@[geometry(p.c)])), {r})[0];
        if ((h.type == 3) != p.hit || (p.hit && (fabs(h.t - p.t) > 1e-3 || (p.u >= 0 && fabs(h.curve - p.u) > 1e-3))))
            die(std::string(p.name) + ": type " + std::to_string(h.type) + " t " + std::to_string(h.t) + " u " + std::to_string(h.curve));
    }
    // Functions for curves, one call per segment.
    auto *g = geometry(one(wide, 0));
    g.opaque = NO;
    const std::vector<Ray> rays{{{1, 0, -10}, 0, {0, 0, 1}, 100, 0, 0}, {{3, 0, -10}, 0, {0, 0, 1}, 100, 0, 0}};
    const auto h = trace(@"curve_functions", build(primitives(@[g])), rays, @"half_curve");
    if (h[0].type || h[0].calls != 1 || h[1].type != 3 || h[1].calls != 1 || fabs(h[1].curve - .75f) > 1e-4) die("functions for curves");
    printf("PASS %zu ends of curves and a function\n", std::size(probes));
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        device = MTLCreateSystemDefaultDevice();
        if (!device.supportsRaytracing) die("no ray tracing");
        queue = [device newCommandQueue];
        NSError *error = nil;
        library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library) die(error.description.UTF8String);
        const struct { const char *name; void (^run)(void); } cases[] = {
            {"moving triangles", ^{ primitive_motion(false); }},
            {"refit of moving triangles", ^{ primitive_motion(true); }},
            {"borders of motion", ^{ borders(); }},
            {"moving boxes", ^{ motion_boxes(); }},
            {"moving instances", ^{ instance_motion(); }},
            {"nested instances", ^{ nested(); }},
            {"nested moving instances", ^{ nested_motion(); }},
            {"extended limits", ^{ extended(); }},
            {"curve ends", ^{ curve_ends(); }},
            {"curves", ^{ curves(); }},
        };
        for (const auto &c : cases)
            if (argc < 2 || strstr(c.name, argv[1])) @autoreleasepool {
                resident = [NSMutableArray array];
                c.run();
            }
        printf("OK\n");
    }
}
