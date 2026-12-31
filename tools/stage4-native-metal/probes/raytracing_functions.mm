// SPDX-License-Identifier: MIT
// Intersection functions and their tables, compared with intersection on the CPU in double precision
// and with fixed results measured on an M1. Runs unchanged on Apple GPUs.
//   raytracing_functions [name]   run the cases whose name contains the argument
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static NSString *const source = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
#define TAGS triangle_data, instancing, world_space_data
struct Ray { packed_float3 o; float tmin; packed_float3 d; float tmax; };
struct Hit { uint type; float t; uint prim, geom, inst, user; float best; uint calls; };
struct Payload { float best; uint calls; device atomic_uint *total; };
struct Sphere { packed_float3 c; float r; };
struct Tables { device const uint *accept; device const Sphere *spheres; };
struct Tri { bool accept [[accept_intersection]]; bool go [[continue_search]]; };
struct Box { bool accept [[accept_intersection]]; float t [[distance]]; };

[[intersection(triangle, TAGS)]] bool above(float2 bc [[barycentric_coord]], float t [[distance]], const device float *limit [[primitive_data]],
                                            ray_data Payload &p [[payload]]) {
    ++p.calls;
    atomic_fetch_add_explicit(p.total, 1, memory_order_relaxed);
    if (bc.x <= *limit) return false;
    p.best = min(p.best, t);
    return true;
}
constant uint wanted [[function_constant(0)]];
[[intersection(triangle, TAGS)]] Tri listed(uint prim [[primitive_id]], uint user [[user_instance_id]], float t [[distance]],
                                            constant Tables &tables [[buffer(3)]], visible_function_table<uint(uint)> twist [[buffer(7)]],
                                            ray_data Payload &p [[payload]]) {
    ++p.calls;
    atomic_fetch_add_explicit(p.total, 1, memory_order_relaxed);
    Tri r = {(twist[0](tables.accept[prim]) & 3) == wanted + (user & 1), true};
    if (r.accept) p.best = min(p.best, t);
    return r;
}
[[visible]] uint plus(uint x) { return x + 1; }
static bool solve(float3 o, float3 d, float lo, float hi, Sphere s, thread float &t) {
    float3 m = o - float3(s.c);
    float a = dot(d, d), middle = -dot(m, d) / a;
    float3 nearest = m + d * middle;
    float q = s.r * s.r - dot(nearest, nearest);
    if (q < 0) return false;
    float chord = sqrt(q / a);
    t = middle - chord;
    if (t < lo) t = middle + chord;
    return t >= lo && t <= hi;
}
[[intersection(bounding_box, TAGS)]] Box ball(float3 o [[origin]], float3 d [[direction]], float lo [[min_distance]], float hi [[max_distance]],
                                              uint prim [[primitive_id]], uint geom [[geometry_id]], constant Tables &tables [[buffer(3)]],
                                              ray_data Payload &p [[payload]]) {
    ++p.calls;
    atomic_fetch_add_explicit(p.total, 1, memory_order_relaxed);
    Box r = {false, 0};
    float t;
    if (!solve(o, d, lo, hi, tables.spheres[prim + geom * 1000], t)) return r;
    p.best = min(p.best, t);
    return {true, t};
}
// The same sphere found in world space through the matrix of the instance.
[[intersection(bounding_box, TAGS)]] Box world_ball(float3 o [[world_space_origin]], float3 d [[world_space_direction]], float4x3 m [[world_to_object_transform]],
                                                    float lo [[min_distance]], float hi [[max_distance]], uint prim [[primitive_id]], uint geom [[geometry_id]],
                                                    constant Tables &tables [[buffer(3)]], ray_data Payload &p [[payload]]) {
    ++p.calls;
    atomic_fetch_add_explicit(p.total, 1, memory_order_relaxed);
    Box r = {false, 0};
    float t;
    if (!solve(m * float4(o, 1), m * float4(d, 0), lo, hi, tables.spheres[prim + geom * 1000], t)) return r;
    p.best = min(p.best, t);
    return {true, t};
}
static Hit trace(Ray in, instance_acceleration_structure as, intersection_function_table<TAGS> table, device atomic_uint *total) {
    ray r(in.o, in.d, in.tmin, in.tmax);
    intersector<TAGS> it;
    Payload p = {INFINITY, 0, total};
    auto h = it.intersect(r, as, 0xff, table, p);
    return {uint(h.type), h.distance, h.primitive_id, h.geometry_id, h.instance_id, h.user_instance_id, p.best, p.calls};
}
kernel void scene(instance_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]], device Hit *out [[buffer(2)]],
                  intersection_function_table<TAGS> table [[buffer(5)]], device atomic_uint *total [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    out[i] = trace(rays[i], as, table, total);
}
struct Arguments { instance_acceleration_structure as; intersection_function_table<TAGS> tables[2]; };
kernel void arguments(constant Arguments &a [[buffer(0)]], device const Ray *rays [[buffer(1)]], device Hit *out [[buffer(2)]],
                      device atomic_uint *total [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    out[i] = trace(rays[i], a.as, a.tables[i & 1], total);
}
struct List { command_buffer commands; compute_pipeline_state pipeline; };
kernel void fill(constant List &list [[buffer(0)]], device Arguments *a [[buffer(1)]], device Ray *rays [[buffer(2)]], device Hit *out [[buffer(3)]],
                 device uint *total [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    compute_command c(list.commands, i);
    c.set_compute_pipeline_state(list.pipeline);
    c.set_kernel_buffer(a, 0);
    c.set_kernel_buffer(rays + i * 1024, 1);
    c.set_kernel_buffer(out + i * 1024, 2);
    c.set_kernel_buffer(total, 30);
    c.concurrent_dispatch_threads(uint3(1024, 1, 1), uint3(64, 1, 1));
}
struct Vertex { float4 position [[position]]; float size [[point_size]]; Hit h [[flat]]; };
struct Flat { float4 position [[position]]; };
vertex Flat screen(uint i [[vertex_id]]) { return {float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1)}; }
fragment float4 pixels(Flat in [[stage_in]], instance_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                       intersection_function_table<TAGS> table [[buffer(5)]], device atomic_uint *total [[buffer(9)]]) {
    Hit h = trace(rays[uint(in.position.x) + 64 * uint(in.position.y)], as, table, total);
    return float4(h.type, h.t, h.prim + 1000 * h.geom, h.inst);
}
struct Point { float4 position [[position]]; float size [[point_size]]; float4 value [[flat]]; };
vertex Point points(uint i [[vertex_id]], instance_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                    intersection_function_table<TAGS> table [[buffer(5)]], device atomic_uint *total [[buffer(9)]]) {
    Hit h = trace(rays[i], as, table, total);
    return {float4((float2(i % 64, 63 - i / 64) + .5f) / 32 - 1, 0, 1), 1, float4(h.type, h.t, h.prim + 1000 * h.geom, h.inst)};
}
fragment float4 show(Point in [[stage_in]]) { return in.value; }
struct Pixel { float4 color [[color(0)]]; };
kernel void tiles(imageblock<Pixel, imageblock_layout_implicit> block, ushort2 at [[thread_position_in_threadgroup]], uint2 grid [[thread_position_in_grid]],
                  instance_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                  intersection_function_table<TAGS> table [[buffer(5)]], device atomic_uint *total [[buffer(9)]]) {
    Hit h = trace(rays[grid.x + 64 * grid.y], as, table, total);
    block.write({float4(h.type, h.t, h.prim + 1000 * h.geom, h.inst)}, at);
}

// Every parameter a triangle function can have, written to a buffer.
struct Seen { packed_float3 o, d; float lo, hi, t; packed_float2 bc; uint front, prim, geom, inst, user; packed_float3 wo, wd; float data; uint go, io; packed_float3 o2w[4], w2o[4]; };
[[intersection(triangle, TAGS)]] bool witness(
    float3 o [[origin]], float3 d [[direction]], float lo [[min_distance]], float hi [[max_distance]], float t [[distance]], float2 bc [[barycentric_coord]],
    bool front [[front_facing]], uint prim [[primitive_id]], uint geom [[geometry_id]], uint inst [[instance_id]], uint user [[user_instance_id]],
    float3 wo [[world_space_origin]], float3 wd [[world_space_direction]], const device float *data [[primitive_data]],
    uint go [[geometry_intersection_function_table_offset]], uint io [[instance_intersection_function_table_offset]],
    float4x3 o2w [[object_to_world_transform]], float4x3 w2o [[world_to_object_transform]], device Seen *seen [[buffer(0)]]) {
    device Seen &s = seen[prim];
    s.o = o; s.d = d; s.lo = lo; s.hi = hi; s.t = t; s.bc = bc; s.front = front; s.prim = prim; s.geom = geom; s.inst = inst; s.user = user;
    s.wo = wo; s.wd = wd; s.data = *data; s.go = go; s.io = io;
    for (uint i = 0; i < 4; ++i) { s.o2w[i] = o2w[i]; s.w2o[i] = w2o[i]; }
    return false;
}
kernel void look(instance_acceleration_structure as [[buffer(0)]], device const Ray &in [[buffer(1)]], device Hit *out [[buffer(2)]],
                 intersection_function_table<TAGS> table [[buffer(5)]]) {
    intersector<TAGS> it;
    auto h = it.intersect(ray(in.o, in.d, in.tmin, in.tmax), as, 0xff, table);
    out->type = uint(h.type);
}
// Tables read and written by a shader.
kernel void inspect(intersection_function_table<TAGS> table [[buffer(5)]], visible_function_table<uint(uint)> twist [[buffer(6)]],
                    device uint *a [[buffer(7)]], device uint *out [[buffer(2)]], constant uint &slot [[buffer(8)]]) {
    out[0] = table.size();
    out[1] = table.get_buffer<device uint *>(slot)[1];
    out[2] = table.get_visible_function_table<uint(uint)>(9)[0](41);
    table.set_buffer(a, 10);
    table.set_visible_function_table(twist, 11);
    out[3] = is_null_intersection_function_table(table);
}
kernel void inspect_again(intersection_function_table<TAGS> table [[buffer(5)]], device uint *out [[buffer(2)]]) {
    out[4] = table.get_buffer<device uint *>(10)[0];
    out[5] = table.get_visible_function_table<uint(uint)>(11)[0](1);
}

// Fixed cases with one ray.
struct Params { uint types, opacity, any, opacityCull; float lo, hi; uint geometryCull; };
#define PLAIN float lo [[min_distance]], float hi [[max_distance]], uint g [[geometry_id]], device atomic_uint &calls [[buffer(0)]], constant float *d [[buffer(1)]]
#define CALL atomic_fetch_add_explicit(&calls, 1, memory_order_relaxed)
[[intersection(triangle, triangle_data)]] bool yes(PLAIN) { CALL; return true; }
[[intersection(triangle, triangle_data)]] bool no(PLAIN) { CALL; return false; }
[[intersection(triangle, triangle_data)]] Tri no_stop(PLAIN) { CALL; return {false, false}; }
struct BoxStop { bool accept [[accept_intersection]]; float t [[distance]]; bool go [[continue_search]]; };
[[intersection(bounding_box, triangle_data)]] Box box_yes(PLAIN) { CALL; return {true, d[g]}; }
[[intersection(bounding_box, triangle_data)]] Box box_no(PLAIN) { CALL; return {false, d[g]}; }
[[intersection(bounding_box, triangle_data)]] BoxStop box_yes_stop(PLAIN) { CALL; return {true, d[g], false}; }
[[intersection(bounding_box, triangle_data)]] Box box_opaque(PLAIN, bool opaque [[opaque]]) { CALL; return {true, opaque ? 21.f : 20.f}; }
kernel void single(primitive_acceleration_structure as [[buffer(0)]], intersection_function_table<triangle_data> table [[buffer(5)]],
                   constant Params &p [[buffer(1)]], device float *out [[buffer(2)]]) {
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type(p.types));
    it.force_opacity(forced_opacity(p.opacity));
    it.accept_any_intersection(p.any);
    it.set_opacity_cull_mode(opacity_cull_mode(p.opacityCull));
    it.set_geometry_cull_mode(geometry_cull_mode(p.geometryCull));
    auto h = it.intersect(ray(float3(.2, .2, 0), float3(0, 0, 1), p.lo, p.hi), as, table);
    out[0] = uint(h.type); out[1] = h.distance; out[2] = h.geometry_id;
}
)MSL";

struct Ray { float o[3], tmin, d[3], tmax; };
struct Hit { uint32_t type; float t; uint32_t prim, geom, inst, user; float best; uint32_t calls; };
struct Sphere { float c[3], r; };
struct Seen { float o[3], d[3], lo, hi, t, bc[2]; uint32_t front, prim, geom, inst, user; float wo[3], wd[3], data; uint32_t go, io; float o2w[4][3], w2o[4][3]; };

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static std::mt19937 rng(7);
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
static id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor *d) {
    const MTLAccelerationStructureSizes s = [device accelerationStructureSizesWithDescriptor:d];
    id<MTLAccelerationStructure> as = [device newAccelerationStructureWithSize:s.accelerationStructureSize];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:as descriptor:d
                    scratchBuffer:[device newBufferWithLength:s.buildScratchBufferSize options:MTLResourceStorageModePrivate] scratchBufferOffset:0];
    [e endEncoding];
    finish(cb, "build");
    return as;
}
static id<MTLFunction> function(NSString *name) {
    static NSMutableDictionary *cache = [NSMutableDictionary dictionary];
    if (cache[name]) return cache[name];
    NSError *error = nil;
    if ([name hasPrefix:@"listed"]) { // two specializations told apart by name
        MTLIntersectionFunctionDescriptor *d = (id)[MTLIntersectionFunctionDescriptor functionDescriptor];
        const uint32_t wanted = [name isEqual:@"listed1"];
        d.name = @"listed";
        d.specializedName = name;
        d.constantValues = [MTLFunctionConstantValues new];
        [d.constantValues setConstantValue:&wanted type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> f = [library newIntersectionFunctionWithDescriptor:d error:&error];
        if (!f) die(error.description.UTF8String);
        return cache[name] = f;
    }
    id<MTLFunction> f = [library newFunctionWithName:name];
    if (!f) die(std::string("no function ") + name.UTF8String);
    return cache[name] = f;
}
static NSArray *const names = @[@"above", @"listed0", @"listed1", @"ball", @"world_ball", @"witness", @"plus"];
static NSArray *const plain = @[@"yes", @"no", @"no_stop", @"box_yes", @"box_no", @"box_yes_stop", @"box_opaque"];
static MTLLinkedFunctions *linked(NSArray *list) {
    NSMutableArray *all = [NSMutableArray array];
    for (NSString *n in list) [all addObject:function(n)];
    MTLLinkedFunctions *l = [MTLLinkedFunctions linkedFunctions];
    l.functions = all;
    return l;
}
static id<MTLComputePipelineState> pipeline(NSString *name, NSArray *list) {
    static NSMutableDictionary *cache = [NSMutableDictionary dictionary];
    if (cache[name]) return cache[name];
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = function(name);
    d.linkedFunctions = linked(list);
    NSError *error = nil;
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
    if (!p) die(std::string(name.UTF8String) + ": " + error.description.UTF8String);
    return cache[name] = p;
}

// ---------------------------------------------------------------- random scene

struct Mesh { bool boxes; std::vector<std::vector<float>> geometries; std::vector<float> limits; };
struct Instance { float m[4][3]; uint32_t mesh, user, offset; double inv[3][4]; };
static const char *const table[] = {"above", "listed0", "opaque", nullptr, "ball", "world_ball", "listed1", "above", "listed0", "listed1", "ball", nullptr};
struct Scene {
    std::vector<Mesh> meshes;
    std::vector<Instance> instances;
    std::vector<uint32_t> accept;
    std::vector<Sphere> spheres;
    std::vector<Ray> rays;
    NSMutableArray *built = [NSMutableArray array];
    id<MTLAccelerationStructure> as;
    id<MTLBuffer> tables, acceptBuffer, sphereBuffer;
};
static void invert(Instance &x) {
    double a[3][3], c[3][3];
    for (int r = 0; r < 3; ++r) for (int k = 0; k < 3; ++k) a[r][k] = x.m[k][r];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
        c[i][j] = a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3] - a[(i + 1) % 3][(j + 2) % 3] * a[(i + 2) % 3][(j + 1) % 3];
    const double det = a[0][0] * c[0][0] + a[0][1] * c[0][1] + a[0][2] * c[0][2];
    for (int i = 0; i < 3; ++i) {
        x.inv[i][3] = 0;
        for (int j = 0; j < 3; ++j) { x.inv[i][j] = c[j][i] / det; x.inv[i][3] -= x.inv[i][j] * x.m[3][j]; }
    }
}
static Scene &scene() {
    static Scene s;
    if (s.as) return s;
    for (int i = 0; i < 1000; ++i) s.accept.push_back(uint32_t(rng()));
    s.spheres.resize(2000);
    Mesh triangles{false, {}, {}}, balls{true, {}, {}};
    for (int g = 0; g < 4; ++g) {
        std::vector<float> v;
        for (int t = 0; t < 60; ++t) {
            float c[3];
            for (auto &x : c) x = uniform(-4, 4);
            for (int k = 0; k < 9; ++k) v.push_back(c[k % 3] + uniform(-2, 2));
        }
        triangles.geometries.push_back(v);
    }
    for (int t = 0; t < 60; ++t) triangles.limits.push_back(uniform(.1f, .7f));
    for (int g = 0; g < 2; ++g) {
        std::vector<float> v;
        for (int t = 0; t < 60; ++t) {
            Sphere &b = s.spheres[g * 1000 + t];
            for (auto &x : b.c) x = uniform(-4, 4);
            b.r = uniform(.2f, .9f);
            for (int k = 0; k < 6; ++k) v.push_back(b.c[k % 3] + (k < 3 ? -b.r : b.r));
        }
        balls.geometries.push_back(v);
    }
    s.meshes = {triangles, balls};
    for (const Mesh &m : s.meshes) {
        MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        NSMutableArray *list = [NSMutableArray array];
        for (size_t g = 0; g < m.geometries.size(); ++g) {
            MTLAccelerationStructureGeometryDescriptor *x;
            if (m.boxes) {
                auto *b = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
                b.boundingBoxBuffer = buffer(m.geometries[g]);
                b.boundingBoxCount = m.geometries[g].size() / 6;
                x = b;
            } else {
                auto *t = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                t.vertexBuffer = buffer(m.geometries[g]);
                t.vertexStride = 12;
                t.triangleCount = m.geometries[g].size() / 9;
                x = t;
                x.primitiveDataBuffer = buffer(m.limits);
                x.primitiveDataStride = x.primitiveDataElementSize = 4;
            }
            x.opaque = NO;
            x.intersectionFunctionTableOffset = g;
            [list addObject:x];
        }
        d.geometryDescriptors = list;
        [s.built addObject:build(d)];
    }
    std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> raw;
    for (int i = 0; i < 24; ++i) {
        Instance x{};
        const float a = uniform(0, 6.28f), b = uniform(0, 6.28f);
        const float r[3][3] = {{cosf(a), sinf(a), 0}, {-sinf(a) * cosf(b), cosf(a) * cosf(b), sinf(b)}, {sinf(a) * sinf(b), -cosf(a) * sinf(b), cosf(b)}};
        for (int c = 0; c < 3; ++c) {
            const float k = uniform(.4f, 1.2f);
            for (int e = 0; e < 3; ++e) x.m[c][e] = r[c][e] * k;
        }
        for (float &e : x.m[3]) e = uniform(-12, 12);
        x.mesh = i & 1;
        x.user = uint32_t(rng());
        x.offset = i & 1 ? (i & 2 ? 10 : 4) : (i % 4 ? 0 : 6); // triangles use entries 0-3 or 6-9, boxes 4-5 or 10-11
        invert(x);
        s.instances.push_back(x);
        MTLAccelerationStructureUserIDInstanceDescriptor d{};
        memcpy(&d.transformationMatrix, x.m, 48);
        d.mask = 0xff;
        d.accelerationStructureIndex = x.mesh;
        d.intersectionFunctionTableOffset = x.offset;
        d.userID = x.user;
        raw.push_back(d);
    }
    MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
    d.instanceCount = raw.size();
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    d.instanceDescriptorStride = sizeof raw[0];
    d.instanceDescriptorBuffer = buffer(raw);
    d.instancedAccelerationStructures = s.built;
    s.as = build(d);
    for (int i = 0; i < 4096; ++i) {
        Ray r{};
        for (float &x : r.o) x = uniform(-20, 20);
        for (int k = 0; k < 3; ++k) r.d[k] = (uniform(-10, 10) - r.o[k]) * .05f;
        r.tmin = i % 3 ? 0 : uniform(0, 10);
        r.tmax = i % 5 ? 1000 : uniform(10, 40);
        s.rays.push_back(r);
    }
    s.acceptBuffer = buffer(s.accept);
    s.sphereBuffer = buffer(s.spheres);
    const uint64_t addresses[] = {s.acceptBuffer.gpuAddress, s.sphereBuffer.gpuAddress};
    s.tables = buffer(addresses, sizeof addresses);
    return s;
}
static id<MTLIntersectionFunctionTable> fill(id<MTLIntersectionFunctionTable> t, id<MTLFunctionHandle> (^handle)(NSString *), id<MTLVisibleFunctionTable> twist) {
    for (size_t i = 0; i < std::size(table); ++i) {
        if (!table[i]) continue;
        if (!strcmp(table[i], "opaque"))
            [t setOpaqueTriangleIntersectionFunctionWithSignature:MTLIntersectionFunctionSignatureTriangleData | MTLIntersectionFunctionSignatureInstancing |
                                                                  MTLIntersectionFunctionSignatureWorldSpaceData atIndex:i];
        else {
            id<MTLFunctionHandle> h = handle(@(table[i]));
            if (!h) die(std::string("no handle for ") + table[i]);
            [t setFunction:h atIndex:i];
        }
    }
    [twist setFunction:handle(@"plus") atIndex:0];
    [t setBuffer:scene().tables offset:0 atIndex:3];
    [t setVisibleFunctionTable:twist atBufferIndex:7];
    return t;
}
static MTLIntersectionFunctionTableDescriptor *tableDescriptor(size_t n = std::size(table)) {
    auto *d = [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
    d.functionCount = n;
    return d;
}
static MTLVisibleFunctionTableDescriptor *visibleDescriptor() {
    auto *d = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
    d.functionCount = 1;
    return d;
}
static id<MTLIntersectionFunctionTable> tableFor(id<MTLComputePipelineState> p) {
    return fill([p newIntersectionFunctionTableWithDescriptor:tableDescriptor()], ^(NSString *n) { return [p functionHandleWithFunction:function(n)]; },
                [p newVisibleFunctionTableWithDescriptor:visibleDescriptor()]);
}

struct Expected { bool hit = false, unclear = false; double t = 0; uint32_t type = 0, prim = 0, geom = 0, inst = 0; bool counted = false; };
static Expected expect(const Scene &s, const Ray &ray) {
    Expected best;
    double second = INFINITY, doubt = INFINITY;
    for (size_t k = 0; k < s.instances.size(); ++k) {
        const Instance &x = s.instances[k];
        double o[3], d[3];
        for (int i = 0; i < 3; ++i) {
            o[i] = x.inv[i][3];
            d[i] = 0;
            for (int j = 0; j < 3; ++j) { o[i] += x.inv[i][j] * ray.o[j]; d[i] += x.inv[i][j] * ray.d[j]; }
        }
        const Mesh &m = s.meshes[x.mesh];
        for (uint32_t g = 0; g < m.geometries.size(); ++g) {
            const char *name = table[x.offset + g];
            if (!name) continue;
            const uint32_t count = uint32_t(m.geometries[g].size() / (m.boxes ? 6 : 9));
            for (uint32_t p = 0; p < count; ++p) {
                double t, margin;
                if (m.boxes) {
                    const Sphere &b = s.spheres[g * 1000 + p];
                    double a = 0, half = 0, c = -double(b.r) * b.r;
                    for (int i = 0; i < 3; ++i) { const double e = o[i] - b.c[i]; a += d[i] * d[i]; half += d[i] * e; c += e * e; }
                    const double disc = half * half - a * c;
                    margin = disc / (a * b.r * b.r);
                    if (disc < 0) { if (margin > -1e-3) doubt = std::min(doubt, -half / a - 1e-2); continue; }
                    t = (-half - sqrt(disc)) / a;
                    if (t < ray.tmin) {
                        if (t > ray.tmin - 1e-3) doubt = std::min(doubt, t);
                        t = (-half + sqrt(disc)) / a;
                    }
                } else {
                    const float *v = &m.geometries[g][p * 9];
                    double e1[3], e2[3], q[3], r[3], w[3];
                    for (int i = 0; i < 3; ++i) { e1[i] = double(v[3 + i]) - v[i]; e2[i] = double(v[6 + i]) - v[i]; w[i] = o[i] - v[i]; }
                    auto cross = [](const double *a, const double *b, double *c) { for (int i = 0; i < 3; ++i) c[i] = a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3]; };
                    auto dot = [](const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
                    cross(d, e2, q);
                    cross(w, e1, r);
                    const double det = dot(e1, q);
                    const double u = dot(w, q) / det, vv = dot(d, r) / det;
                    t = dot(e2, r) / det;
                    if (fabs(det) < 1e-4 * sqrt(dot(d, d) * dot(e1, e1) * dot(e2, e2))) { // nearly parallel
                        if (fabs(u - .5) < 1 && fabs(vv - .5) < 1) doubt = std::min(doubt, t);
                        continue;
                    }
                    margin = std::min({u, vv, 1 - u - vv});
                    if (margin < -1e-3) continue;
                    if (!strcmp(name, "above")) {
                        if (fabs(u - m.limits[p]) < 1e-3) doubt = std::min(doubt, t);
                        if (u <= m.limits[p]) continue;
                    } else if (!strncmp(name, "listed", 6)) {
                        if (((s.accept[p] + 1) & 3) != uint32_t(name[6] - '0') + (x.user & 1)) continue;
                    }
                }
                const double slack = 1e-3 * (1 + fabs(t));
                if (t < ray.tmin - slack || t > ray.tmax + slack) continue;
                if (margin < 1e-3 || t < ray.tmin + slack || t > ray.tmax - slack) { doubt = std::min(doubt, t); continue; }
                if (best.hit && t >= best.t) { second = std::min(second, t); continue; }
                if (best.hit) second = best.t;
                best = {true, false, t, m.boxes ? 2u : 1u, p, g, uint32_t(k), strcmp(name, "opaque") != 0};
            }
        }
    }
    const double reach = best.hit ? best.t + 2e-3 * (1 + best.t) : INFINITY;
    best.unclear = second < reach || doubt < reach;
    return best;
}
template <class F> static void check(const char *name, size_t count, F get) {
    const Scene &s = scene();
    size_t checked = 0, hits = 0, bad = 0;
    for (size_t i = 0; i < count; ++i) {
        const Expected e = expect(s, s.rays[i]);
        if (e.unclear) continue;
        const Hit h = get(i);
        ++checked;
        hits += e.hit;
        bool ok = (h.type != 0) == e.hit;
        if (ok && e.hit) {
            ok = h.type == e.type && h.prim == e.prim && h.geom == e.geom && h.inst == e.inst && fabs(h.t - e.t) < 2e-3 * (1 + e.t);
            // The payload saw the accepted distance, and no function ran for a builtin entry.
            if (h.calls != ~0u) ok = ok && h.user == s.instances[e.inst].user && (!e.counted || (h.calls && h.best == h.t));
        }
        if (!ok && bad++ < 4)
            printf("  ray %zu: type %u t %g prim %u geom %u inst %u best %g calls %u, expected %u %g %u %u %u\n", i, h.type, h.t, h.prim, h.geom, h.inst,
                   h.best, h.calls, e.type, e.t, e.prim, e.geom, e.inst);
    }
    if (bad) die(std::string(name) + ": " + std::to_string(bad) + " of " + std::to_string(checked) + " rays differ");
    if (checked < count / 2 || hits < count / 8) die(std::string(name) + ": too few clear rays");
    printf("PASS %-32s %zu rays checked, %zu hit\n", name, checked, hits);
}
static void compute(const char *name, bool arguments) {
    Scene &s = scene();
    id<MTLComputePipelineState> p = pipeline(arguments ? @"arguments" : @"scene", names);
    id<MTLIntersectionFunctionTable> t = tableFor(p);
    id<MTLBuffer> out = buffer(nullptr, s.rays.size() * sizeof(Hit)), total = buffer(nullptr, 4);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    if (arguments) {
        const uint64_t a[] = {s.as.gpuResourceID._impl, t.gpuResourceID._impl, t.gpuResourceID._impl};
        [e setBytes:a length:sizeof a atIndex:0];
        [e useResource:t usage:MTLResourceUsageRead];
        [e useResource:s.as usage:MTLResourceUsageRead];
    } else {
        [e setAccelerationStructure:s.as atBufferIndex:0];
        [e setIntersectionFunctionTable:t atBufferIndex:5];
    }
    for (id<MTLAccelerationStructure> as in s.built) [e useResource:as usage:MTLResourceUsageRead];
    for (id<MTLResource> r in @[s.tables, s.acceptBuffer, s.sphereBuffer]) [e useResource:r usage:MTLResourceUsageRead];
    [e setBuffer:buffer(s.rays) offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e setBuffer:total offset:0 atIndex:30];
    [e dispatchThreads:MTLSizeMake(s.rays.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    finish(cb, name);
    const Hit *h = (const Hit *)out.contents;
    check(name, s.rays.size(), [&](size_t i) { return h[i]; });
    uint32_t sum = 0;
    for (size_t i = 0; i < s.rays.size(); ++i) sum += h[i].calls;
    if (sum != *(uint32_t *)total.contents) die(std::string(name) + ": the pointer inside the payload lost calls");
}
// Commands of 1024 rays from an indirect command buffer, encoded by the CPU or by a kernel.
static void indirect(const char *name, bool gpu, bool inherit) {
    Scene &s = scene();
    auto *pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = function(@"arguments");
    pd.linkedFunctions = linked(names);
    pd.supportIndirectCommandBuffers = YES;
    NSError *error = nil;
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&error];
    if (!p) die(std::string(name) + ": " + error.description.UTF8String);
    id<MTLIntersectionFunctionTable> t = tableFor(p);
    id<MTLBuffer> rays = buffer(s.rays), out = buffer(nullptr, s.rays.size() * sizeof(Hit)), total = buffer(nullptr, 4);
    const uint64_t a[] = {s.as.gpuResourceID._impl, t.gpuResourceID._impl, t.gpuResourceID._impl};
    id<MTLBuffer> arguments = buffer(a, sizeof a);
    const size_t count = s.rays.size() / 1024;
    auto *d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    d.inheritBuffers = inherit;
    d.inheritPipelineState = inherit;
    d.maxKernelBufferBindCount = inherit ? 0 : 31;
    d.supportRayTracing = YES;
    id<MTLIndirectCommandBuffer> list = [device newIndirectCommandBufferWithDescriptor:d maxCommandCount:count options:gpu ? MTLResourceStorageModePrivate : 0];
    if (!list) die(std::string(name) + ": no indirect command buffer");
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (gpu) {
        id<MTLComputePipelineState> encode = pipeline(@"fill", @[]);
        const uint64_t ids[] = {list.gpuResourceID._impl, p.gpuResourceID._impl};
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:encode];
        [e setBytes:ids length:sizeof ids atIndex:0];
        id<MTLBuffer> all[] = {arguments, rays, out, total};
        for (int i = 0; i < 4; ++i) [e setBuffer:all[i] offset:0 atIndex:i + 1];
        [e useResource:list usage:MTLResourceUsageWrite];
        [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
    } else
        for (size_t i = 0; i < count; ++i) {
            id<MTLIndirectComputeCommand> c = [list indirectComputeCommandAtIndex:i];
            if (!inherit) {
                [c setComputePipelineState:p];
                [c setKernelBuffer:arguments offset:0 atIndex:0];
                [c setKernelBuffer:rays offset:i * 1024 * sizeof(Ray) atIndex:1];
                [c setKernelBuffer:out offset:i * 1024 * sizeof(Hit) atIndex:2];
                [c setKernelBuffer:total offset:0 atIndex:30];
            }
            // Inherited buffers are the same for all commands: the first one does everything.
            [c concurrentDispatchThreads:MTLSizeMake(inherit ? (i ? 0 : s.rays.size()) : 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (inherit) {
        [e setComputePipelineState:p];
        [e setBuffer:arguments offset:0 atIndex:0];
        [e setBuffer:rays offset:0 atIndex:1];
        [e setBuffer:out offset:0 atIndex:2];
        [e setBuffer:total offset:0 atIndex:30];
    }
    for (id<MTLAccelerationStructure> as in s.built) [e useResource:as usage:MTLResourceUsageRead];
    for (id<MTLResource> r in @[s.as, t, s.tables, s.acceptBuffer, s.sphereBuffer, arguments, rays]) [e useResource:r usage:MTLResourceUsageRead];
    for (id<MTLResource> r in @[out, total]) [e useResource:r usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [e executeCommandsInBuffer:list withRange:NSMakeRange(0, inherit ? 1 : count)];
    [e endEncoding];
    finish(cb, name);
    const Hit *h = (const Hit *)out.contents;
    check(name, count * 1024, [&](size_t i) { return h[i]; });
}
static void render(const char *name, int stage, bool list = false) { // 0 vertex, 1 fragment, 2 tile
    Scene &s = scene();
    NSError *error = nil;
    id<MTLRenderPipelineState> p;
    const MTLRenderStages where = stage == 0 ? MTLRenderStageVertex : stage == 1 ? MTLRenderStageFragment : MTLRenderStageTile;
    if (stage == 2) {
        MTLTileRenderPipelineDescriptor *d = [MTLTileRenderPipelineDescriptor new];
        d.tileFunction = function(@"tiles");
        d.linkedFunctions = linked(names);
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
        d.threadgroupSizeMatchesTileSize = YES;
        p = [device newRenderPipelineStateWithTileDescriptor:d options:0 reflection:nil error:&error];
    } else {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = function(stage ? @"screen" : @"points");
        d.fragmentFunction = function(stage ? @"pixels" : @"show");
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
        if (stage) d.fragmentLinkedFunctions = linked(names);
        else d.vertexLinkedFunctions = linked(names);
        d.supportIndirectCommandBuffers = list;
        p = [device newRenderPipelineStateWithDescriptor:d error:&error];
    }
    if (!p) die(std::string(name) + ": " + error.description.UTF8String);
    id<MTLIntersectionFunctionTable> t = fill([p newIntersectionFunctionTableWithDescriptor:tableDescriptor() stage:where],
        ^(NSString *n) { return [p functionHandleWithFunction:function(n) stage:where]; }, [p newVisibleFunctionTableWithDescriptor:visibleDescriptor() stage:where]);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:64 height:64 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> target = [device newTextureWithDescriptor:td];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(-1, -1, -1, -1);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (stage == 2) pass.tileWidth = pass.tileHeight = 16;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    id<MTLBuffer> rays = buffer(s.rays), total = buffer(nullptr, 4);
    if (stage == 0) {
        [e setVertexAccelerationStructure:s.as atBufferIndex:0];
        [e setVertexBuffer:rays offset:0 atIndex:1];
        [e setVertexIntersectionFunctionTable:t atBufferIndex:5];
        [e setVertexBuffer:total offset:0 atIndex:9];
    } else if (stage == 1) {
        [e setFragmentAccelerationStructure:s.as atBufferIndex:0];
        [e setFragmentBuffer:rays offset:0 atIndex:1];
        [e setFragmentIntersectionFunctionTable:t atBufferIndex:5];
        [e setFragmentBuffer:total offset:0 atIndex:9];
    } else {
        [e setTileAccelerationStructure:s.as atBufferIndex:0];
        [e setTileBuffer:rays offset:0 atIndex:1];
        [e setTileIntersectionFunctionTable:t atBufferIndex:5];
        [e setTileBuffer:total offset:0 atIndex:9];
    }
    for (id<MTLAccelerationStructure> as in s.built) [e useResource:as usage:MTLResourceUsageRead stages:where];
    for (id<MTLResource> r in @[s.tables, s.acceptBuffer, s.sphereBuffer]) [e useResource:r usage:MTLResourceUsageRead stages:where];
    if (stage == 2) [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    else if (list) {
        auto *d = [MTLIndirectCommandBufferDescriptor new];
        d.commandTypes = MTLIndirectCommandTypeDraw;
        d.inheritBuffers = d.inheritPipelineState = YES;
        d.supportRayTracing = YES;
        id<MTLIndirectCommandBuffer> commands = [device newIndirectCommandBufferWithDescriptor:d maxCommandCount:1 options:0];
        if (!commands) die(std::string(name) + ": no indirect command buffer");
        [[commands indirectRenderCommandAtIndex:0] drawPrimitives:stage ? MTLPrimitiveTypeTriangle : MTLPrimitiveTypePoint vertexStart:0
                                                      vertexCount:stage ? 3 : 4096 instanceCount:1 baseInstance:0];
        [e executeCommandsInBuffer:commands withRange:NSMakeRange(0, 1)];
    } else if (stage == 1) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    else [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:4096];
    [e endEncoding];
    id<MTLBuffer> out = buffer(nullptr, 64 * 64 * 16);
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 64, 1)
                 toBuffer:out destinationOffset:0 destinationBytesPerRow:1024 destinationBytesPerImage:65536];
    [blit endEncoding];
    finish(cb, name);
    const float *v = (const float *)out.contents;
    check(name, 4096, [&](size_t i) {
        return Hit{uint32_t(v[4 * i]), v[4 * i + 1], uint32_t(v[4 * i + 2]) % 1000, uint32_t(v[4 * i + 2]) / 1000, uint32_t(v[4 * i + 3]), 0, 0, ~0u};
    });
}

static void parameters() {
    Scene &s = scene();
    id<MTLComputePipelineState> p = pipeline(@"look", names);
    // One triangle seen through one instance with uneven scale and a shift.
    const float v[] = {0, 0, 0, 1, 0, 0, 0, 1, 0}, data[] = {-1, 42.5f};
    auto *t = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    std::vector<float> two(v, v + 9);
    for (int i = 0; i < 9; ++i) two.push_back(v[i] + (i % 3 == 0 ? 10 : 0));
    t.vertexBuffer = buffer(two);
    t.vertexStride = 12;
    t.triangleCount = 2;
    t.opaque = NO;
    t.intersectionFunctionTableOffset = 2;
    t.primitiveDataBuffer = buffer(data, 8);
    t.primitiveDataStride = t.primitiveDataElementSize = 4;
    auto *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[t];
    id<MTLAccelerationStructure> blas = build(d);
    MTLAccelerationStructureUserIDInstanceDescriptor x[2]{};
    const float m[4][3] = {{2, 0, 0}, {0, 4, 0}, {0, 0, .5f}, {1, 2, 3}};
    memcpy(&x[1].transformationMatrix, m, 48);
    x[1].mask = 1;
    x[1].intersectionFunctionTableOffset = 5;
    x[1].userID = 0xdeadbeef;
    auto *id_ = [MTLInstanceAccelerationStructureDescriptor descriptor];
    id_.instanceCount = 2;
    id_.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    id_.instanceDescriptorStride = sizeof x[0];
    id_.instanceDescriptorBuffer = buffer(x, sizeof x);
    id_.instancedAccelerationStructures = @[blas];
    id<MTLAccelerationStructure> as = build(id_);
    id<MTLIntersectionFunctionTable> ft = [p newIntersectionFunctionTableWithDescriptor:tableDescriptor()];
    [ft setFunction:[p functionHandleWithFunction:function(@"witness")] atIndex:7];
    id<MTLBuffer> seen = buffer(nullptr, 64 + 2 * sizeof(Seen)), out = buffer(nullptr, 64);
    [ft setBuffer:seen offset:64 atIndex:0];
    // World hit (21.5, 3, 3): object (10.25, 0.25, 0).
    const Ray r = {{21.5f, 3, 1}, .5f, {0, 0, 4}, 9};
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setAccelerationStructure:as atBufferIndex:0];
    [e setBytes:&r length:sizeof r atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e setIntersectionFunctionTable:ft atBufferIndex:5];
    [e useResource:blas usage:MTLResourceUsageRead];
    [e useResource:seen usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    finish(cb, "parameters");
    const Seen &g = *(const Seen *)((char *)seen.contents + 64 + sizeof(Seen));
    auto near = [](const float *a, std::initializer_list<float> b) {
        size_t i = 0;
        for (float x : b) if (fabs(a[i++] - x) > 1e-4) return false;
        return true;
    };
    int bad = 0;
#define SEE(x) if (!(x)) { printf("  %s\n", #x); ++bad; }
    SEE(near(g.o, {10.25f, .25f, -4})) SEE(near(g.d, {0, 0, 8})) SEE(near(&g.lo, {.5f})) SEE(near(&g.hi, {9})) SEE(near(&g.t, {.5f}))
    SEE(near(g.bc, {.25f, .25f})) SEE(g.front == 0) SEE(g.prim == 1) SEE(g.geom == 0) SEE(g.inst == 1) SEE(g.user == 0xdeadbeef)
    SEE(near(g.wo, {21.5f, 3, 1})) SEE(near(g.wd, {0, 0, 4})) SEE(g.data == 42.5f) SEE(g.go == 2) SEE(g.io == 5)
    for (int c = 0; c < 4; ++c) SEE(near(g.o2w[c], {m[c][0], m[c][1], m[c][2]}))
    SEE(near(g.w2o[0], {.5f, 0, 0})) SEE(near(g.w2o[1], {0, .25f, 0})) SEE(near(g.w2o[2], {0, 0, 2})) SEE(near(g.w2o[3], {-.5f, -.5f, -6}))
    if (bad || *(uint32_t *)out.contents) die("parameters");
    (void)s;
    printf("PASS every parameter\n");
}
static void inspect() {
    id<MTLComputePipelineState> p = pipeline(@"inspect", names), q = pipeline(@"inspect_again", names);
    const uint32_t a[] = {77, 88}, slot = 30;
    id<MTLIntersectionFunctionTable> t = tableFor(p);
    id<MTLVisibleFunctionTable> v = [p newVisibleFunctionTableWithDescriptor:visibleDescriptor()];
    [v setFunction:[p functionHandleWithFunction:function(@"plus")] atIndex:0];
    id<MTLBuffer> ab = buffer(a, 8), out = buffer(nullptr, 64);
    [t setBuffer:ab offset:0 atIndex:30];
    [t setVisibleFunctionTable:v atBufferIndex:9];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    for (id<MTLComputePipelineState> x : {p, q}) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:x];
        [e setIntersectionFunctionTable:t atBufferIndex:5];
        [e useResource:t usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e setBuffer:out offset:0 atIndex:2];
        if (x == p) {
            [e setVisibleFunctionTable:v atBufferIndex:6];
            [e setBuffer:ab offset:0 atIndex:7];
            [e setBytes:&slot length:4 atIndex:8];
        } else {
            [e useResource:ab usage:MTLResourceUsageRead];
            [e useResource:v usage:MTLResourceUsageRead];
        }
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
    }
    finish(cb, "inspect");
    const uint32_t *o = (const uint32_t *)out.contents, want[] = {12, 88, 42, 0, 77, 2};
    for (int i = 0; i < 6; ++i)
        if (o[i] != want[i]) die("table access " + std::to_string(i) + ": " + std::to_string(o[i]));
    printf("PASS tables read and written by shaders\n");
}

// ---------------------------------------------------------------- fixed cases

struct Params { uint32_t types = 3, opacity = 0, any = 0, opacityCull = 0; float lo = 0, hi = 100; uint32_t geometryCull = 0; };
struct Shape { bool box; float z; bool opaque; uint32_t entry; };
struct FixedCase { const char *name; std::vector<Shape> shapes; std::vector<const char *> table; Params p; std::vector<float> d; float type, t; int geometry, calls; };
static void fixed() {
    id<MTLComputePipelineState> p = pipeline(@"single", plain);
    Params any, opaque, transparent, from2, cullOpaque, cullTransparent, noBoxes, noTriangles;
    any.any = 1; opaque.opacity = 1; transparent.opacity = 2; from2.lo = 2; cullOpaque.opacityCull = 1; cullTransparent.opacityCull = 2;
    noTriangles.geometryCull = 1; noBoxes.geometryCull = 2;
    const Shape t1{false, 1, false, 0}, t2{false, 2, false, 0}, t3{false, 3, false, 0}, b1{true, 1, false, 0}, b4{true, 4, false, 0};
    // calls is -1 where the order of traversal decides.
    const FixedCase cases[] = {
        {"no table, triangle", {t1}, {}, {}, {}, 1, 1, 0, 0},
        {"no table, box", {b1}, {}, {}, {}, 0, 0, 0, 0},
        {"empty entry, triangle", {t1, t2}, {nullptr}, {}, {}, 0, 0, 0, 0},
        {"empty entry, box", {b1}, {nullptr}, {}, {}, 0, 0, 0, 0},
        {"builtin", {t2, t1}, {"opaque"}, {}, {}, 1, 1, 1, 0},
        {"accept", {t2, t1, t3}, {"yes"}, {}, {}, 1, 1, 1, -1},
        {"reject", {t2, t1, t3}, {"no"}, {}, {}, 0, 0, 0, 3},
        {"reject and stop goes on", {t2, t1, t3}, {"no_stop"}, {}, {}, 0, 0, 0, 3},
        {"accept any", {t1}, {"yes"}, any, {}, 1, 1, 0, 1},
        {"opaque skips the function", {{false, 1, true, 0}}, {"no"}, {}, {}, 1, 1, 0, 0},
        {"forced opaque", {t1}, {"no"}, opaque, {}, 1, 1, 0, 0},
        {"forced transparent", {{false, 1, true, 0}}, {"no"}, transparent, {}, 0, 0, 0, 1},
        {"box", {b1}, {"box_yes"}, {}, {5}, 2, 5, 0, 1},
        {"box rejected", {b1, b4}, {"box_no"}, {}, {5, 5}, 0, 0, 0, 2},
        {"box before the range", {b4}, {"box_yes"}, from2, {1}, 2, 1, 0, 1},
        {"box behind the range", {b1}, {"box_yes"}, {}, {500}, 2, 500, 0, 1},
        {"two boxes, nearer last", {b1, b4}, {"box_yes"}, {}, {7, 5}, 2, 5, 1, 2},
        {"box, stop", {b1}, {"box_yes_stop"}, {}, {5}, 2, 5, 0, 1},
        {"opaque box", {{true, 1, true, 0}}, {"box_opaque"}, {}, {}, 2, 21, 0, 1},
        {"transparent box", {b1}, {"box_opaque"}, {}, {}, 2, 20, 0, 1},
        {"box forced opaque", {b1}, {"box_opaque"}, opaque, {}, 2, 21, 0, 1},
        {"box forced transparent", {{true, 1, true, 0}}, {"box_opaque"}, transparent, {}, 2, 20, 0, 1},
        {"cull opaque box", {{true, 1, true, 0}}, {"box_yes"}, cullOpaque, {5}, 0, 0, 0, 0},
        {"cull transparent box", {b1}, {"box_yes"}, cullTransparent, {5}, 0, 0, 0, 0},
        {"cull opaque triangle", {{false, 1, true, 0}, t2}, {"yes"}, cullOpaque, {}, 1, 2, 1, 1},
        {"cull boxes", {b1}, {"box_yes"}, noBoxes, {5}, 0, 0, 0, 0},
        {"cull triangles", {t1}, {"yes"}, noTriangles, {}, 0, 0, 0, 0},
        {"entries by geometry", {{false, 1, false, 1}, {false, 2, false, 2}}, {"yes", "no", "yes"}, {}, {}, 1, 2, 1, 2},
    };
    for (const FixedCase &c : cases) @autoreleasepool {
        NSMutableArray *list = [NSMutableArray array];
        for (const Shape &s : c.shapes) {
            MTLAccelerationStructureGeometryDescriptor *x;
            if (s.box) {
                const float v[] = {-1, -1, s.z, 1, 1, s.z + .5f};
                auto *b = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
                b.boundingBoxBuffer = buffer(v, sizeof v);
                b.boundingBoxCount = 1;
                x = b;
            } else {
                const float v[] = {0, 0, s.z, 1, 0, s.z, 0, 1, s.z};
                auto *t = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                t.vertexBuffer = buffer(v, sizeof v);
                t.vertexStride = 12;
                t.triangleCount = 1;
                x = t;
            }
            x.opaque = s.opaque;
            x.intersectionFunctionTableOffset = s.entry;
            [list addObject:x];
        }
        auto *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        d.geometryDescriptors = list;
        id<MTLAccelerationStructure> as = build(d);
        id<MTLBuffer> calls = buffer(nullptr, 4), distances = buffer(c.d), out = buffer(nullptr, 16);
        id<MTLIntersectionFunctionTable> t = nil;
        if (!c.table.empty()) {
            t = [p newIntersectionFunctionTableWithDescriptor:tableDescriptor(c.table.size())];
            for (size_t i = 0; i < c.table.size(); ++i) {
                if (!c.table[i]) continue;
                if (!strcmp(c.table[i], "opaque")) [t setOpaqueTriangleIntersectionFunctionWithSignature:MTLIntersectionFunctionSignatureTriangleData atIndex:i];
                else [t setFunction:[p functionHandleWithFunction:function(@(c.table[i]))] atIndex:i];
            }
            [t setBuffer:calls offset:0 atIndex:0];
            [t setBuffer:distances offset:0 atIndex:1];
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setAccelerationStructure:as atBufferIndex:0];
        [e setBytes:&c.p length:sizeof c.p atIndex:1];
        [e setBuffer:out offset:0 atIndex:2];
        [e setIntersectionFunctionTable:t atBufferIndex:5];
        [e useResource:calls usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResource:distances usage:MTLResourceUsageRead];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        finish(cb, c.name);
        const float *o = (const float *)out.contents;
        const int n = *(int *)calls.contents;
        if (o[0] != c.type || (c.type && (o[1] != c.t || o[2] != c.geometry)) || (c.calls >= 0 && n != c.calls))
            die(std::string(c.name) + ": type " + std::to_string(o[0]) + " t " + std::to_string(o[1]) + " geometry " + std::to_string(o[2]) + " calls " + std::to_string(n));
    }
    printf("PASS %zu fixed cases\n", std::size(cases));
}

// Different trees at one address, each traced right after it was built. The hardware has a cache
// of its own for nodes, which must not serve those of the tree before.
static void rebuilt() {
    id<MTLComputePipelineState> p = pipeline(@"single", plain);
    id<MTLAccelerationStructure> as = nil;
    id<MTLBuffer> scratch = nil;
    size_t bad = 0;
    const int rounds = 400;
    for (int i = 0; i < rounds; ++i) @autoreleasepool {
        const int count = i % 7 + 1; // triangles, the nearest at a depth that depends on the round
        std::vector<float> v;
        for (int k = 0; k < 7; ++k) {
            const float z = 1 + (k * 3 + i) % 7 + i % 3 * .25f;
            v.insert(v.end(), {0, 0, z, 1, 0, z, 0, 1, z});
        }
        float nearest = 100;
        for (int k = 0; k < count; ++k) nearest = std::min(nearest, v[9 * k + 2]);
        auto *t = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        t.vertexBuffer = buffer(v);
        t.vertexStride = 12;
        t.triangleCount = count;
        auto *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        d.geometryDescriptors = @[t];
        if (!as) {
            t.triangleCount = 7;
            const MTLAccelerationStructureSizes s = [device accelerationStructureSizesWithDescriptor:d];
            as = [device newAccelerationStructureWithSize:s.accelerationStructureSize];
            scratch = [device newBufferWithLength:s.buildScratchBufferSize options:MTLResourceStorageModePrivate];
            t.triangleCount = count;
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> b = [cb accelerationStructureCommandEncoder];
        [b buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
        [b endEncoding];
        id<MTLBuffer> out = buffer(nullptr, 16);
        const Params params;
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setAccelerationStructure:as atBufferIndex:0];
        [e setBytes:&params length:sizeof params atIndex:1];
        [e setBuffer:out offset:0 atIndex:2];
        [e setIntersectionFunctionTable:nil atBufferIndex:5];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        finish(cb, "rebuilt");
        const float *o = (const float *)out.contents;
        if ((o[0] != 1 || fabs(o[1] - nearest) > 1e-4) && bad++ < 4) printf("  round %d: type %g t %g, expected %g\n", i, o[0], o[1], nearest);
    }
    if (bad) die("rebuilt at one address: " + std::to_string(bad) + " of " + std::to_string(rounds) + " rounds saw another tree");
    printf("PASS %d trees at one address\n", rounds);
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
            {"fixed cases", ^{ fixed(); }},
            {"parameters", ^{ parameters(); }},
            {"rebuilt", ^{ rebuilt(); }},
            {"table access", ^{ inspect(); }},
            {"scene, compute", ^{ compute("scene, compute", false); }},
            {"scene, argument buffer", ^{ compute("scene, argument buffer", true); }},
            {"scene, indirect commands", ^{ indirect("scene, indirect commands", false, false); }},
            {"scene, indirect inherited", ^{ indirect("scene, indirect inherited", false, true); }},
            {"scene, indirect from a kernel", ^{ indirect("scene, indirect from a kernel", true, false); }},
            {"scene, indirect vertex", ^{ render("scene, indirect vertex", 0, true); }},
            {"scene, indirect fragment", ^{ render("scene, indirect fragment", 1, true); }},
            {"scene, vertex", ^{ render("scene, vertex", 0); }},
            {"scene, fragment", ^{ render("scene, fragment", 1); }},
            {"scene, tile", ^{ render("scene, tile", 2); }},
        };
        for (const auto &c : cases)
            if (argc < 2 || strstr(c.name, argv[1])) @autoreleasepool { c.run(); }
        printf("OK\n");
    }
}
