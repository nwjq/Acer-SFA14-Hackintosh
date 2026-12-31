// SPDX-License-Identifier: MIT
// Ray traversal in shaders, compared with double precision intersection on the CPU: closest and any
// hits, ranges, culling, opacity, instances, queries and argument buffers.
//   raytracing_core [case]     run every case, or the ones whose name contains the argument
//   raytracing_core bench      measure rays per second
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
struct Ray { packed_float3 o; float tmin; packed_float3 d; float tmax; };
struct Hit { uint type; float t; uint prim, geom, inst, user; float u, v; uint front, count; };
struct Params { uint winding, cull, geometry, opacityCull, opacity, any, maskSeed, mode; };
#define RAY ray r(rays[i].o, rays[i].d, rays[i].tmin, rays[i].tmax)
#define BUFFERS device const Ray *rays [[buffer(1)]], device Hit *out [[buffer(2)]], constant Params &p [[buffer(3)]], \
                uint i [[thread_position_in_grid]]
template <typename T> void setup(thread T &t, constant Params &p) {
    t.set_triangle_front_facing_winding(winding(p.winding));
    t.set_triangle_cull_mode(triangle_cull_mode(p.cull));
    t.set_geometry_cull_mode(geometry_cull_mode(p.geometry));
    t.set_opacity_cull_mode(opacity_cull_mode(p.opacityCull));
    t.force_opacity(forced_opacity(p.opacity));
    t.accept_any_intersection(p.any);
}
uint ray_mask(uint i, constant Params &p) { return p.maskSeed ? (i * p.maskSeed) >> 8 : ~0u; }

kernel void primitive(primitive_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data> it; setup(it, p);
    auto h = it.intersect(r, as);
    out[i] = {uint(h.type), h.distance, h.primitive_id, h.geometry_id, 0, 0, h.triangle_barycentric_coord.x,
              h.triangle_barycentric_coord.y, h.triangle_front_facing, 0};
}
kernel void bare(primitive_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersector<> it; setup(it, p);
    auto h = it.intersect(r, as);
    out[i] = {uint(h.type), h.distance, h.primitive_id, h.geometry_id, 0, 0, 0, 0, 0, 0};
}
kernel void instanced(instance_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data, instancing> it; setup(it, p);
    auto h = it.intersect(r, as, ray_mask(i, p));
    out[i] = {uint(h.type), h.distance, h.primitive_id, h.geometry_id, h.instance_id, h.user_instance_id,
              h.triangle_barycentric_coord.x, h.triangle_barycentric_coord.y, h.triangle_front_facing, 0};
}
// The object space hit point goes through both matrices and has to end on the world space ray.
kernel void matrices(instance_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersector<instancing, world_space_data> it; setup(it, p);
    auto h = it.intersect(r, as, ray_mask(i, p));
    float3 world = r.origin + r.direction * h.distance;
    float3 object = h.world_to_object_transform * float4(world, 1);
    float3 back = h.object_to_world_transform * float4(object, 1);
    out[i] = {uint(h.type), h.distance, h.primitive_id, h.geometry_id, h.instance_id, h.user_instance_id,
              distance(world, back), length(object - world), 0, 0};
}
struct Sphere { packed_float3 c; float r; };
bool sphere(float3 o, float3 d, float lo, float hi, device const Sphere &s, thread float &t) {
    float3 m = o - float3(s.c);
    float a = dot(d, d), middle = -dot(m, d) / a;
    float3 nearest = m + d * middle;
    float q = s.r * s.r - dot(nearest, nearest);
    if (q < 0) return false;
    float half_chord = sqrt(q / a);
    t = middle - half_chord;
    if (t < lo) t = middle + half_chord;
    return t >= lo && t <= hi;
}
// Mode 0 accepts odd triangles, 1 counts candidates and accepts none, 2 looks for spheres in boxes,
// 3 stops at the first candidate.
template <typename Q> void judge(thread Q &q, ray r, constant Params &p, device const Sphere *spheres, thread uint &n) {
    while (q.next()) {
        ++n;
        if (p.mode == 3) { q.abort(); continue; }
        if (p.mode == 1) continue;
        uint prim = q.get_candidate_primitive_id();
        if (q.get_candidate_intersection_type() == intersection_type::triangle) {
            if (prim & 1) q.commit_triangle_intersection();
        } else if (p.mode == 2) {
            float t;
            if (sphere(q.get_candidate_ray_origin(), q.get_candidate_ray_direction(), q.get_ray_min_distance(),
                       q.get_committed_distance(), spheres[prim], t))
                q.commit_bounding_box_intersection(t);
        }
    }
}
kernel void query(primitive_acceleration_structure as [[buffer(0)]], BUFFERS, device const Sphere *spheres [[buffer(4)]]) {
    RAY; intersection_params ip; setup(ip, p);
    intersection_query<triangle_data> q(r, as, ip);
    uint n = 0;
    judge(q, r, p, spheres, n);
    out[i] = {uint(q.get_committed_intersection_type()), q.get_committed_distance(), q.get_committed_primitive_id(),
              q.get_committed_geometry_id(), 0, 0, q.get_committed_triangle_barycentric_coord().x,
              q.get_committed_triangle_barycentric_coord().y, q.is_committed_triangle_front_facing(), n};
}
kernel void instanced_query(instance_acceleration_structure as [[buffer(0)]], BUFFERS, device const Sphere *spheres [[buffer(4)]]) {
    RAY; intersection_params ip; setup(ip, p);
    intersection_query<triangle_data, instancing> q(r, as, ray_mask(i, p), ip);
    uint n = 0;
    judge(q, r, p, spheres, n);
    out[i] = {uint(q.get_committed_intersection_type()), q.get_committed_distance(), q.get_committed_primitive_id(),
              q.get_committed_geometry_id(), q.get_committed_instance_id(), q.get_committed_user_instance_id(),
              q.get_committed_triangle_barycentric_coord().x, q.get_committed_triangle_barycentric_coord().y,
              q.is_committed_triangle_front_facing(), n};
}
struct Arguments { uint pad; primitive_acceleration_structure one; array<primitive_acceleration_structure, 3> many; };
kernel void arguments(constant Arguments &a [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data> it; setup(it, p);
    auto h = it.intersect(r, i % 4 == 3 ? a.one : a.many[i % 4]);
    out[i] = {uint(h.type), h.distance, h.primitive_id, h.geometry_id, 0, 0, h.triangle_barycentric_coord.x,
              h.triangle_barycentric_coord.y, h.triangle_front_facing, uint(is_null_primitive_acceleration_structure(a.one))};
}
kernel void missing(primitive_acceleration_structure as [[buffer(0)]], BUFFERS) {
    RAY; intersector<triangle_data> it;
    auto h = it.intersect(r, as);
    out[i] = {uint(h.type), h.distance, h.primitive_id, h.geometry_id, 0, 0, 0, 0, 0, uint(is_null_primitive_acceleration_structure(as))};
}

// Measurements keep the distances only.
kernel void bench_closest(primitive_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                          device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    RAY; intersector<triangle_data> it; it.assume_geometry_type(geometry_type::triangle);
    auto h = it.intersect(r, as); out[i] = h.type == intersection_type::none ? -1 : h.distance;
}
kernel void bench_any(primitive_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                      device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    RAY; intersector<> it; it.assume_geometry_type(geometry_type::triangle); it.accept_any_intersection(true);
    auto h = it.intersect(r, as); out[i] = h.type == intersection_type::none ? -1 : 1;
}
kernel void bench_instanced(instance_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                            device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    RAY; intersector<triangle_data, instancing> it; it.assume_geometry_type(geometry_type::triangle);
    auto h = it.intersect(r, as); out[i] = h.type == intersection_type::none ? -1 : h.distance;
}
kernel void bench_query(instance_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                        device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    RAY; intersection_query<triangle_data, instancing> q(r, as);
    while (q.next()) q.commit_triangle_intersection();
    out[i] = q.get_committed_intersection_type() == intersection_type::none ? -1 : q.get_committed_distance();
}

struct V { float4 position [[position]]; float first [[flat]]; };
vertex V full(primitive_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]], uint i [[vertex_id]]) {
    RAY; intersector<triangle_data> it; auto h = it.intersect(r, as);
    return {float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1), h.distance};
}
fragment float4 trace(V in [[stage_in]], primitive_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]]) {
    uint i = uint(in.position.y) * 64 + uint(in.position.x);
    RAY; intersector<triangle_data> it; auto h = it.intersect(r, as);
    return float4(h.distance, float(h.primitive_id), float(uint(h.type)), in.first);
}
)MSL";

struct Ray { float o[3], tmin, d[3], tmax; };
struct Hit { uint32_t type; float t; uint32_t prim, geom, inst, user; float u, v; uint32_t front, count; };
struct Params { uint32_t winding = 0, cull = 0, geometry = 0, opacityCull = 0, opacity = 0, any = 0, maskSeed = 0, mode = 0; };
struct Sphere { float c[3], r; };
using V3 = std::array<double, 3>;
static V3 operator-(V3 a, V3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
static V3 cross(V3 a, V3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
static double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

struct Geometry {
    std::vector<float> data; // nine floats for a triangle, six for a box
    bool boxes = false, opaque = true;
    size_t count() const { return data.size() / (boxes ? 6 : 9); }
};
struct Instance {
    float m[4][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}; // columns
    uint32_t options = 0, mask = 0xff, mesh = 0, user = 0;
};

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSMutableArray *resident;
static std::mt19937 rng(7);
static float uniform(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

[[noreturn]] static void die(const std::string &what) {
    printf("FAIL %s\n", what.c_str());
    fflush(stdout);
    _exit(1);
}
static id<MTLBuffer> buffer(const void *data, size_t bytes) {
    return data ? [device newBufferWithBytes:data length:bytes options:0] : [device newBufferWithLength:bytes options:0];
}
static id build(MTLAccelerationStructureDescriptor *descriptor) {
    auto sizes = [device accelerationStructureSizesWithDescriptor:descriptor];
    id<MTLAccelerationStructure> result = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
    [encoder buildAccelerationStructure:result descriptor:descriptor
                          scratchBuffer:buffer(nullptr, sizes.buildScratchBufferSize + 16) scratchBufferOffset:0];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.error) die(commands.error.description.UTF8String);
    return result;
}
static id build_mesh(const std::vector<Geometry> &mesh) {
    NSMutableArray *list = [NSMutableArray new];
    for (auto &g : mesh) {
        id<MTLBuffer> data = buffer(g.data.data(), g.data.size() * 4);
        MTLAccelerationStructureGeometryDescriptor *x;
        if (g.boxes) {
            auto *box = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
            box.boundingBoxBuffer = data;
            box.boundingBoxStride = 24;
            box.boundingBoxCount = g.count();
            x = box;
        } else {
            auto *triangles = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            triangles.vertexBuffer = data;
            triangles.vertexStride = 12;
            triangles.triangleCount = g.count();
            x = triangles;
        }
        x.opaque = g.opaque;
        x.allowDuplicateIntersectionFunctionInvocation = NO;
        [list addObject:x];
    }
    auto *descriptor = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    descriptor.geometryDescriptors = list;
    return build(descriptor);
}
static id build_scene(const std::vector<Instance> &instances, NSArray *meshes) {
    std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> list;
    for (auto &i : instances) {
        MTLAccelerationStructureUserIDInstanceDescriptor d{};
        for (int c = 0; c < 4; ++c) d.transformationMatrix.columns[c] = MTLPackedFloat3Make(i.m[c][0], i.m[c][1], i.m[c][2]);
        d.options = i.options;
        d.mask = i.mask;
        d.accelerationStructureIndex = i.mesh;
        d.userID = i.user;
        list.push_back(d);
    }
    for (id mesh in meshes) [resident addObject:mesh];
    auto *descriptor = [MTLInstanceAccelerationStructureDescriptor descriptor];
    descriptor.instancedAccelerationStructures = meshes;
    descriptor.instanceCount = list.size();
    descriptor.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    descriptor.instanceDescriptorBuffer = buffer(list.data(), list.size() * sizeof list[0]);
    return build(descriptor);
}

static id<MTLComputePipelineState> pipeline(NSString *name) {
    NSError *error = nil;
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
    if (!p) die(std::string("pipeline ") + name.UTF8String + ": " + error.description.UTF8String);
    return p;
}
static double run(id<MTLComputePipelineState> p, id structure, id<MTLBuffer> rays, id<MTLBuffer> out, size_t count,
                  Params params = {}, id<MTLBuffer> spheres = nil, bool arguments = false) {
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:p];
    if (arguments) [encoder setBuffer:structure offset:0 atIndex:0];
    else [encoder setAccelerationStructure:structure atBufferIndex:0];
    for (id r in resident) [encoder useResource:r usage:MTLResourceUsageRead];
    [encoder setBuffer:rays offset:0 atIndex:1];
    [encoder setBuffer:out offset:0 atIndex:2];
    [encoder setBytes:&params length:sizeof params atIndex:3];
    if (spheres) [encoder setBuffer:spheres offset:0 atIndex:4];
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.error) die(commands.error.description.UTF8String);
    return commands.GPUEndTime - commands.GPUStartTime;
}

// The CPU reference tests every primitive. A ray is unclear when rounding may change its answer.
struct Expected {
    bool hit = false, unclear = false;
    double t = 0, u = 0, v = 0;
    uint32_t type = 0, prim = 0, geom = 0, inst = 0, count = 0;
    bool front = false;
};
struct Scene {
    std::vector<std::vector<Geometry>> meshes;
    std::vector<Instance> instances; // empty for a primitive structure
    std::vector<Sphere> spheres;
};
static uint32_t ray_mask(uint32_t i, const Params &p) { return p.maskSeed ? (i * p.maskSeed) >> 8 : ~0u; }

static Expected expect(const Scene &scene, const Ray &ray, uint32_t index, const Params &p, bool query) {
    Expected best;
    double second = INFINITY; // the next closest distance, to detect ties
    std::vector<double> doubtful;
    const Instance identity;
    const size_t n = scene.instances.empty() ? 1 : scene.instances.size();
    for (size_t k = 0; k < n; ++k) {
        const Instance &instance = scene.instances.empty() ? identity : scene.instances[k];
        if (!(instance.mask & ray_mask(index, p) & 0xff)) continue;
        V3 c[4];
        for (int a = 0; a < 4; ++a) c[a] = {instance.m[a][0], instance.m[a][1], instance.m[a][2]};
        const double det = dot(c[0], cross(c[1], c[2]));
        const V3 row[3] = {cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])};
        const V3 wo = V3{ray.o[0], ray.o[1], ray.o[2]} - c[3], wd = {ray.d[0], ray.d[1], ray.d[2]};
        V3 o, d;
        for (int a = 0; a < 3; ++a) { o[a] = dot(row[a], wo) / det; d[a] = dot(row[a], wd) / det; }
        const bool ccw = p.winding || (instance.options & 2);
        const auto &mesh = scene.meshes[instance.mesh];
        for (uint32_t g = 0; g < mesh.size(); ++g) {
            const Geometry &geometry = mesh[g];
            if (p.geometry & (geometry.boxes ? 2 : 1)) continue;
            const bool opaque = p.opacity ? p.opacity == 1 : instance.options & 4 ? true : instance.options & 8 ? false : geometry.opaque;
            if (p.opacityCull == (opaque ? 1u : 2u)) continue;
            for (uint32_t i = 0; i < geometry.count(); ++i) {
                Expected h;
                double margin; // distance from a changed answer, relative to the primitive
                if (geometry.boxes) {
                    if (!query || p.mode != 2) continue;
                    const Sphere &s = scene.spheres[i];
                    const V3 m = o - V3{s.c[0], s.c[1], s.c[2]};
                    const double a = dot(d, d), b = dot(m, d), q = b * b - a * (dot(m, m) - double(s.r) * s.r);
                    margin = q / (a * s.r * s.r);
                    if (margin < -1e-3) continue;
                    h.t = (-b - sqrt(std::max(q, 0.))) / a;
                    if (h.t < ray.tmin) h.t = (-b + sqrt(std::max(q, 0.))) / a;
                    h.type = 2;
                } else {
                    const float *f = &geometry.data[i * 9];
                    const V3 a = {f[0], f[1], f[2]}, e1 = V3{f[3], f[4], f[5]} - a, e2 = V3{f[6], f[7], f[8]} - a;
                    const V3 q = cross(d, e2), s = o - a, r = cross(s, e1);
                    const double det = dot(e1, q);
                    if (fabs(det) < 1e-4 * sqrt(dot(e1, e1) * dot(e2, e2) * dot(d, d))) {
                        // Nearly parallel. Ignore the ray if it comes close.
                        if (det != 0 && fabs(dot(s, q) / det - .5) < 1 && fabs(dot(d, r) / det - .5) < 1) doubtful.push_back(dot(e2, r) / det);
                        continue;
                    }
                    h.u = dot(s, q) / det;
                    h.v = dot(d, r) / det;
                    h.t = dot(e2, r) / det;
                    h.front = (det > 0) != ccw;
                    margin = std::min({h.u, h.v, 1 - h.u - h.v});
                    h.type = 1;
                    if (margin < -1e-3) continue;
                    if (!(instance.options & 1) && p.cull == (h.front ? 1u : 2u)) continue;
                }
                const double slack = 1e-3 * (fabs(h.t) + 1e-2);
                if (h.t < ray.tmin - slack || h.t > ray.tmax + slack) continue;
                const bool ends = h.t < ray.tmin + slack || h.t > ray.tmax - slack;
                h.hit = true; h.prim = i; h.geom = g; h.inst = uint32_t(k);
                if (query && !opaque && h.type == 1) {
                    if (margin < 1e-3 || ends) best.unclear |= p.mode & 1;
                    ++best.count;
                    if (p.mode == 1 || p.mode == 3 || (p.mode == 0 && !(i & 1))) continue;
                }
                if (margin < 1e-3 || ends) { doubtful.push_back(h.t); continue; }
                if (best.hit && h.t >= best.t) { second = std::min(second, h.t); continue; }
                if (best.hit) second = best.t;
                h.unclear = best.unclear; h.count = best.count;
                best = h;
            }
        }
    }
    const double reach = best.hit ? best.t * (1 + 2e-3) + 1e-4 : INFINITY;
    for (double t : doubtful) best.unclear |= p.any || t < reach;
    best.unclear |= !p.any && second < reach;
    return best;
}

static bool same(const Expected &e, const Hit &h, const Scene &scene, const Params &p, bool instanced, bool triangle_data) {
    if (e.hit != (h.type != 0)) return false;
    if (!e.hit || p.any) return true; // which hit wins is open, the distances below cover the rest
    if (h.type != e.type || h.prim != e.prim || h.geom != e.geom || fabs(h.t - e.t) > 1e-4 * (1 + e.t)) return false;
    if (instanced && (h.inst != e.inst || h.user != scene.instances[e.inst].user)) return false;
    if (e.type == 1 && triangle_data && (fabs(h.u - e.u) > 2e-3 || fabs(h.v - e.v) > 2e-3 || h.front != e.front)) return false;
    return true;
}

static std::vector<Ray> random_rays(size_t n, float radius) {
    std::vector<Ray> rays(n);
    for (auto &r : rays) {
        for (int a = 0; a < 3; ++a) r.o[a] = uniform(-radius, radius);
        float target[3];
        for (int a = 0; a < 3; ++a) target[a] = uniform(-6, 6);
        const float scale = uniform(.3f, 2);
        for (int a = 0; a < 3; ++a) r.d[a] = (target[a] - r.o[a]) * scale / radius;
        r.tmin = 0;
        r.tmax = 1000;
    }
    return rays;
}
static Geometry soup(size_t n, float size, bool opaque = true) {
    Geometry g;
    g.opaque = opaque;
    for (size_t i = 0; i < n; ++i) {
        float c[3];
        for (auto &x : c) x = uniform(-10, 10);
        for (int v = 0; v < 9; ++v) g.data.push_back(c[v % 3] + uniform(-size, size));
    }
    return g;
}

static void compare(const char *name, const Scene &scene, id structure, NSString *function, std::vector<Ray> rays, Params p = {}) {
    const bool query = [function hasSuffix:@"query"], instanced = !scene.instances.empty();
    const bool bary = ![function isEqual:@"bare"] && ![function isEqual:@"matrices"];
    id<MTLBuffer> out = buffer(nullptr, rays.size() * sizeof(Hit));
    memset(out.contents, 0x5a, out.length);
    id<MTLBuffer> spheres = scene.spheres.empty() ? buffer(nullptr, 16) : buffer(scene.spheres.data(), scene.spheres.size() * sizeof(Sphere));
    run(pipeline(function), structure, buffer(rays.data(), rays.size() * sizeof(Ray)), out, rays.size(), p, spheres);
    auto *hits = (const Hit *)out.contents;
    size_t checked = 0, found = 0, bad = 0;
    for (uint32_t i = 0; i < rays.size(); ++i) {
        const Expected e = expect(scene, rays[i], i, p, query);
        if (e.unclear) continue;
        ++checked;
        found += e.hit;
        const Hit &h = hits[i];
        bool ok = p.mode == 3 ? h.count == (e.count ? 1 : 0) : same(e, h, scene, p, instanced, bary);
        if (p.mode == 1) ok = ok && h.count == e.count;
        if ([function isEqual:@"matrices"] && e.hit) ok = ok && h.u < 1e-3 && (h.v > 0 || !e.inst);
        if (!ok && bad++ < 5)
            printf("  %s ray %u: type %u t %g prim %u geom %u inst %u user %x uv %g %g front %u count %u\n"
                   "     expected type %u t %g prim %u geom %u inst %u uv %g %g front %d count %u\n", name, i, h.type, h.t, h.prim,
                   h.geom, h.inst, h.user, h.u, h.v, h.front, h.count, e.type, e.t, e.prim, e.geom, e.inst, e.u, e.v, e.front, e.count);
    }
    if (bad) die(std::string(name) + ": " + std::to_string(bad) + " of " + std::to_string(checked) + " rays differ");
    if (checked < rays.size() / 2) die(std::string(name) + ": too few clear rays");
    printf("PASS %-34s %zu rays checked, %zu hit\n", name, checked, found);
}

static std::vector<Instance> random_instances(size_t n, uint32_t meshes) {
    std::vector<Instance> list(n);
    for (size_t i = 0; i < n; ++i) {
        auto &x = list[i];
        // A rotation with uneven scale, every third one mirrored.
        const float a = uniform(0, 6.28f), b = uniform(0, 6.28f);
        const float r[3][3] = {{cosf(a), sinf(a), 0}, {-sinf(a) * cosf(b), cosf(a) * cosf(b), sinf(b)}, {sinf(a) * sinf(b), -cosf(a) * sinf(b), cosf(b)}};
        for (int c = 0; c < 3; ++c) {
            const float s = uniform(.05f, .3f) * (c == 0 && i % 3 == 0 ? -1 : 1);
            for (int k = 0; k < 3; ++k) x.m[c][k] = r[c][k] * s;
        }
        for (int k = 0; k < 3; ++k) x.m[3][k] = uniform(-9, 9);
        x.mesh = uint32_t(i) % meshes;
        x.user = 0xf0000000u + uint32_t(i) * 77;
    }
    return list;
}


static void bench();

int main(int argc, char **argv) { @autoreleasepool {
    setbuf(stdout, nullptr);
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    resident = [NSMutableArray new];
    if (!device.supportsRaytracing) die("no ray tracing");
    printf("%s\n", device.name.UTF8String);
    NSError *error = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_1;
    library = [device newLibraryWithSource:source options:options error:&error];
    if (!library) die(error.description.UTF8String);
    const std::string only = argc > 1 ? argv[1] : "";
    if (only == "bench") { bench(); return 0; }
    auto want = [&](const char *name) { return std::string(name).find(only) != std::string::npos; };

    if (want("single")) {
        Scene s;
        s.meshes = {{{{0, 0, 5, 4, 0, 5, 0, 4, 6}}}};
        std::vector<Ray> rays = {{{1, 1, 0}, 0, {0, 0, 1}, 100}, {{1, 1, 20}, 0, {0, 0, -1}, 100}, {{3, 3, 0}, 0, {0, 0, 1}, 100},
                                 {{.5f, 2, 0}, 0, {0, 0, 2}, 100}, {{1, 1, 0}, 0, {.1f, -.1f, 1}, 100}, {{1, 1, 0}, 6, {0, 0, 1}, 100},
                                 {{1, 1, 0}, 0, {0, 0, 1}, 4}, {{-9, 1, 0}, 0, {0, 0, 1}, 100}, {{1, 1, 0}, 0, {0, 0, 1}, INFINITY}};
        compare("single triangle", s, build_mesh(s.meshes[0]), @"primitive", rays);
        // Both ends of the range count. A negative or empty range hits nothing.
        s.meshes = {{{{0, 0, 5, 4, 0, 5, 0, 4, 5}}}};
        const Ray exact[] = {{{1, 1, 0}, 5, {0, 0, 1}, 9}, {{1, 1, 0}, 1, {0, 0, 1}, 5}, {{1, 1, 5}, 0, {0, 0, 1}, 5}, {{1, 1, 0}, 5.00001f, {0, 0, 1}, 9},
                             {{1, 1, 0}, 1, {0, 0, 1}, 4.99999f}, {{1, 1, 8}, -10, {0, 0, 1}, 9}, {{1, 1, 0}, 9, {0, 0, 1}, 1}, {{1, 1, 0}, 0, {0, 0, NAN}, 9},
                             {{1, 1, 0}, NAN, {0, 0, 1}, 9}};
        const int answer[] = {1, 1, 1, 0, 0, 0, 0, 0, 0};
        id<MTLBuffer> out = buffer(nullptr, 9 * sizeof(Hit));
        id mesh = build_mesh(s.meshes[0]);
        run(pipeline(@"primitive"), mesh, buffer(exact, sizeof exact), out, 9);
        for (int i = 0; i < 9; ++i) {
            const Hit &h = ((const Hit *)out.contents)[i];
            if (int(h.type) != answer[i] || (!h.type && (h.t || h.prim))) die("range " + std::to_string(i));
        }
        // No structure at all.
        run(pipeline(@"missing"), nil, buffer(rays.data(), rays.size() * sizeof(Ray)), out, 9);
        for (int i = 0; i < 9; ++i)
            if (((const Hit *)out.contents)[i].type || ((const Hit *)out.contents)[i].count != 1) die("null structure");
        printf("PASS range ends, invalid rays, null structure\n");
    }
    Scene random;
    random.meshes = {{soup(3000, .7f), soup(1500, .7f, false)}};
    if (want("closest") || want("any") || want("cull") || want("opacity") || want("query")) {
        id mesh = build_mesh(random.meshes[0]);
        auto rays = random_rays(20000, 15);
        if (want("closest")) {
            compare("closest", random, mesh, @"primitive", rays);
            compare("closest without triangle_data", random, mesh, @"bare", rays);
            auto ranges = rays;
            for (auto &r : ranges) { r.tmin = uniform(0, 12); r.tmax = r.tmin + uniform(0, 12); }
            compare("closest in a range", random, mesh, @"primitive", ranges);
        }
        Params p;
        if (want("any")) { p.any = 1; compare("any", random, mesh, @"primitive", rays, p); }
        if (want("cull"))
            for (uint32_t w = 0; w < 2; ++w)
                for (uint32_t c = 1; c < 3; ++c) {
                    p = {}; p.winding = w; p.cull = c;
                    compare(("cull winding " + std::to_string(w) + " mode " + std::to_string(c)).c_str(), random, mesh, @"primitive", rays, p);
                }
        if (want("opacity"))
            for (uint32_t f = 0; f < 3; ++f)
                for (uint32_t c = 0; c < 3; ++c) {
                    p = {}; p.opacity = f; p.opacityCull = c;
                    const auto tag = " opacity " + std::to_string(f) + " cull " + std::to_string(c);
                    compare(("intersector" + tag).c_str(), random, mesh, @"primitive", rays, p);
                    compare(("query" + tag).c_str(), random, mesh, @"query", rays, p);
                }
        if (want("query")) {
            // Without opaque triangles nothing shortens the ray, so the count does not depend on the order.
            p = {}; p.opacity = 2;
            p.mode = 1; compare("query counting candidates", random, mesh, @"query", rays, p);
            p.mode = 3; compare("query abort", random, mesh, @"query", rays, p);
        }
    }
    if (want("boxes")) {
        Scene s;
        Geometry boxes;
        boxes.boxes = true;
        for (int i = 0; i < 1500; ++i) {
            Sphere x;
            for (auto &c : x.c) c = uniform(-10, 10);
            x.r = uniform(.1f, .8f);
            for (int e = 0; e < 6; ++e) boxes.data.push_back(x.c[e % 3] + (e < 3 ? -x.r : x.r));
            s.spheres.push_back(x);
        }
        // Metal keeps boxes and triangles in separate structures.
        s.meshes = {{boxes}, {soup(100, 9)}};
        Params p; p.mode = 2;
        NSArray *meshes = @[build_mesh(s.meshes[0]), build_mesh(s.meshes[1])];
        compare("boxes with spheres", s, meshes[0], @"query", random_rays(20000, 15), p);
        p.any = 1; compare("boxes, any sphere", s, meshes[0], @"query", random_rays(20000, 15), p);
        p.any = 0; p.geometry = 2; compare("boxes skipped", s, meshes[0], @"query", random_rays(5000, 15), p);
        compare("boxes without a function table", s, meshes[0], @"primitive", random_rays(5000, 15));
        s.instances = random_instances(40, 2);
        resident = [NSMutableArray new];
        id scene = build_scene(s.instances, meshes);
        for (p.geometry = 0; p.geometry < 4; ++p.geometry)
            compare(("instances of boxes and triangles, skip " + std::to_string(p.geometry)).c_str(), s, scene, @"instanced_query", random_rays(10000, 15), p);
    }
    if (want("instances")) {
        Scene s;
        s.meshes = {{soup(200, 2)}, {soup(100, 2, false), soup(100, 2)}, {soup(1, 9)}};
        NSArray *meshes = @[build_mesh(s.meshes[0]), build_mesh(s.meshes[1]), build_mesh(s.meshes[2])];
        s.instances = random_instances(100, 3);
        resident = [NSMutableArray new];
        const auto rays = random_rays(10000, 15);
        id scene = build_scene(s.instances, meshes);
        compare("instances", s, scene, @"instanced", rays);
        compare("instances matrices", s, scene, @"matrices", rays);
        compare("instances query", s, scene, @"instanced_query", rays);
        Params p;
        for (size_t i = 0; i < s.instances.size(); ++i) {
            s.instances[i].mask = 1u << (i % 8) | (i % 5 == 0 ? 0x81 : 0) | (i % 7 == 0 ? 0xff00 : 0);
            s.instances[i].options = (i / 3) % 12;
        }
        scene = build_scene(s.instances, meshes);
        p.maskSeed = 0x9e3779b1u;
        compare("instances masks and options", s, scene, @"instanced", rays, p);
        for (uint32_t c = 1; c < 3; ++c) {
            p.cull = c; p.opacityCull = c;
            compare(("instances culling " + std::to_string(c)).c_str(), s, scene, @"instanced", rays, p);
        }
        p.cull = p.opacityCull = 0; p.winding = 1;
        compare("instances winding", s, scene, @"instanced", rays, p);
        p.any = 1;
        compare("instances any", s, scene, @"instanced", rays, p);
        s.instances = {s.instances[4]};
        s.instances[0].mask = 0xff;
        compare("instances, only one", s, build_scene(s.instances, meshes), @"instanced", rays);
    }
    if (want("large")) {
        // More levels than the traversal keeps in registers. Counting all candidates visits every one.
        Scene s;
        s.meshes = {{soup(30000, 1.f, false)}};
        id mesh = build_mesh(s.meshes[0]);
        resident = [NSMutableArray new];
        Params p;
        p.mode = 1;
        compare("large tree, all candidates", s, mesh, @"query", random_rays(400, 15), p);
        s.instances = random_instances(8, 1);
        for (auto &i : s.instances) for (int c = 0; c < 3; ++c) for (float &x : i.m[c]) x *= 3;
        compare("large trees in instances", s, build_scene(s.instances, @[mesh]), @"instanced_query", random_rays(400, 15), p);
    }
    if (want("arguments")) {
        std::vector<Scene> s(4);
        struct { uint32_t pad[2]; uint64_t one, many[3]; } table{};
        resident = [NSMutableArray new];
        auto rays = random_rays(8000, 15);
        for (int i = 0; i < 4; ++i) {
            s[i].meshes = {{soup(400, 1)}};
            id mesh = build_mesh(s[i].meshes[0]);
            [resident addObject:mesh];
            uint64_t handle;
            const MTLResourceID name = [(id<MTLAccelerationStructure>)mesh gpuResourceID];
            memcpy(&handle, &name, 8);
            (i == 3 ? table.one : table.many[i]) = handle;
        }
        id<MTLBuffer> out = buffer(nullptr, rays.size() * sizeof(Hit));
        run(pipeline(@"arguments"), buffer(&table, sizeof table), buffer(rays.data(), rays.size() * sizeof(Ray)), out, rays.size(), {}, nil, true);
        size_t found = 0;
        for (uint32_t i = 0; i < rays.size(); ++i) {
            const Expected e = expect(s[i % 4], rays[i], i, {}, false);
            const Hit &h = ((const Hit *)out.contents)[i];
            if (!e.unclear && (!same(e, h, s[i % 4], {}, false, true) || h.count)) die("argument buffer ray " + std::to_string(i));
            found += !e.unclear && e.hit;
        }
        printf("PASS argument buffer, %zu hit\n", found);
    }
    if (want("fragment") && device.supportsRaytracingFromRender) {
        Scene s;
        s.meshes = {{soup(400, 1.5f)}};
        id mesh = build_mesh(s.meshes[0]);
        auto rays = random_rays(4096, 15);
        while (true) { // the first vertex needs a clear hit
            const Expected e = expect(s, rays[0], 0, {}, false);
            if (e.hit && !e.unclear) break;
            rays[0] = random_rays(1, 15)[0];
        }
        auto *descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:64 height:64 mipmapped:NO];
        descriptor.usage = MTLTextureUsageRenderTarget;
        descriptor.storageMode = MTLStorageModeShared;
        id<MTLTexture> target = [device newTextureWithDescriptor:descriptor];
        auto *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [library newFunctionWithName:@"full"];
        pd.fragmentFunction = [library newFunctionWithName:@"trace"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
        id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:pd error:&error];
        if (!state) die(std::string("fragment pipeline: ") + error.description.UTF8String);
        auto *pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:state];
        [encoder setVertexAccelerationStructure:mesh atBufferIndex:0];
        [encoder setFragmentAccelerationStructure:mesh atBufferIndex:0];
        id<MTLBuffer> input = buffer(rays.data(), rays.size() * sizeof(Ray));
        [encoder setVertexBuffer:input offset:0 atIndex:1];
        [encoder setFragmentBuffer:input offset:0 atIndex:1];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.error) die(commands.error.description.UTF8String);
        std::vector<float> pixels(4096 * 4);
        [target getBytes:pixels.data() bytesPerRow:1024 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
        size_t found = 0;
        const double first = expect(s, rays[0], 0, {}, false).t;
        if (fabs(pixels[3] - first) > 1e-4 * (1 + first)) die("vertex shader");
        for (uint32_t i = 0; i < 4096; ++i) {
            const Expected e = expect(s, rays[i], i, {}, false);
            const float *x = &pixels[i * 4];
            if (!e.unclear && (e.hit != (x[2] == 1) || (e.hit && (x[1] != e.prim || fabs(x[0] - e.t) > 1e-4 * (1 + e.t))))) die("fragment " + std::to_string(i));
            found += !e.unclear && e.hit;
        }
        printf("PASS vertex and fragment shader, %zu hit\n", found);
    }
    printf("PASS raytracing_core\n");
}}

// A bumpy sphere of 2 * n * n triangles.
static Geometry ball(int n) {
    Geometry g;
    auto point = [&](int i, int j) {
        const float a = float(j % n) / n * 6.2831853f, b = float(i) / n * 3.14159265f, r = 8 + .3f * sinf(9 * a) * sinf(11 * b);
        for (float x : {r * sinf(b) * cosf(a), r * cosf(b), r * sinf(b) * sinf(a)}) g.data.push_back(x);
    };
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            point(i, j); point(i + 1, j); point(i, j + 1);
            point(i + 1, j); point(i + 1, j + 1); point(i, j + 1);
        }
    return g;
}
static void bench() {
    const size_t side = 1024, n = side * side;
    std::vector<Ray> camera(n), scattered = random_rays(n, 15);
    for (size_t i = 0; i < n; ++i)
        camera[i] = {{0, 0, -20}, 0, {(i % side) / 512.f - 1, (i / side) / 512.f - 1, 2}, 1000};
    id<MTLBuffer> rays[] = {buffer(camera.data(), n * sizeof(Ray)), buffer(scattered.data(), n * sizeof(Ray))};
    id<MTLBuffer> out = buffer(nullptr, n * 4);
    struct { const char *name; Geometry g; } scenes[] = {{"sphere, 131072 triangles", ball(256)}, {"loose, 100000 triangles", soup(100000, .15f)}};
    for (auto &s : scenes) {
        id mesh = build_mesh({s.g});
        resident = [NSMutableArray new];
        std::vector<Instance> list(1000);
        for (int i = 0; i < 1000; ++i) {
            for (int c = 0; c < 3; ++c) list[i].m[c][c] = .06f;
            const int at[] = {i % 10, i / 10 % 10, i / 100};
            for (int k = 0; k < 3; ++k) list[i].m[3][k] = at[k] * 1.6f - 7.2f;
        }
        id scene = build_scene(list, @[mesh]);
        for (NSString *k in @[@"bench_closest", @"bench_any", @"bench_instanced", @"bench_query"]) {
            const bool instanced = [k isEqual:@"bench_instanced"] || [k isEqual:@"bench_query"];
            printf("%-26s %-16s", s.name, k.UTF8String);
            for (int r = 0; r < 2; ++r) {
                double best = 1e9;
                auto p = pipeline(k);
                for (int t = 0; t < 6; ++t) best = std::min(best, run(p, instanced ? scene : mesh, rays[r], out, n));
                size_t hits = 0;
                for (size_t i = 0; i < n; ++i) hits += ((const float *)out.contents)[i] >= 0;
                printf("  %s %6.1f Mrays/s (%2zu%% hit)", r ? "scattered" : "camera", n / best / 1e6, hits * 100 / n);
            }
            printf("\n");
        }
    }
}
