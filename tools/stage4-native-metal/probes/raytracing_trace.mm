// SPDX-License-Identifier: MIT
// End to end through public Metal only: build acceleration structures, trace
// rays in shaders and compare with double precision intersection on the CPU.
// Runs unchanged on Apple GPUs.
// raytracing_trace [name]  runs the cases whose name contains the argument.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static int failures, checks;

#define EXPECT(condition) \
    do { \
        if (!(condition)) { \
            printf("  line %d: %s\n", __LINE__, #condition); \
            return false; \
        } \
    } while (0)

static const char *kSource = R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
struct Ray { packed_float3 o; float tmin; packed_float3 d; float tmax; };
struct Hit { uint type; float t; uint primitive; uint instance; };
static Hit trace(Ray in, primitive_acceleration_structure as) {
    ray r(in.o, in.d, in.tmin, in.tmax);
    intersector<triangle_data> it;
    auto h = it.intersect(r, as);
    return {uint(h.type), h.distance, h.primitive_id, 0};
}
kernel void closest(primitive_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                    device Hit *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = trace(rays[i], as);
}
struct Args { primitive_acceleration_structure as; };
kernel void fromArguments(constant Args &a [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                          device Hit *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = trace(rays[i], a.as);
}
kernel void instanced(instance_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]],
                      device Hit *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    ray r(rays[i].o, rays[i].d, rays[i].tmin, rays[i].tmax);
    intersector<triangle_data, instancing> it;
    auto h = it.intersect(r, as);
    out[i] = {uint(h.type), h.distance, h.primitive_id, h.instance_id};
}
// Triangle t has corners (4t,0,z), (4t+3,0,z), (4t,3,z).
kernel void writeTriangles(device float *v [[buffer(0)]], constant float &z [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    uint t = i / 3, c = i % 3;
    v[3 * i] = float(4 * t) + 3 * (c == 1);
    v[3 * i + 1] = 3 * (c == 2);
    v[3 * i + 2] = z;
}
)MSL";

struct Ray { float o[3], tmin, d[3], tmax; };
struct Hit { uint32_t type; float t; uint32_t primitive, instance; };
struct Triangle { float v[3][3]; uint32_t primitive, instance; };

static id<MTLBuffer> shared(size_t bytes) {
    return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
}
static std::vector<float> strip(uint32_t count, float z) {
    std::vector<float> v;
    for (uint32_t t = 0; t < count; ++t)
        for (int c = 0; c < 3; ++c) {
            v.push_back(float(4 * t) + 3 * (c == 1));
            v.push_back(3 * (c == 2));
            v.push_back(z);
        }
    return v;
}
static std::vector<Triangle> scene(uint32_t count, float z) {
    std::vector<Triangle> out;
    const std::vector<float> v = strip(count, z);
    for (uint32_t t = 0; t < count; ++t) {
        Triangle triangle{};
        memcpy(triangle.v, &v[9 * t], 36);
        triangle.primitive = t;
        out.push_back(triangle);
    }
    return out;
}
// Rays along +z over every triangle, plus misses. Points stay away from edges.
static std::vector<Ray> raysFor(uint32_t count) {
    std::vector<Ray> rays;
    const float at[][2] = {{0.4f, 0.7f}, {1.9f, 0.45f}, {0.35f, 2.2f}, {1.1f, 1.3f}, {2.6f, 2.4f}, {3.5f, 0.5f}, {-0.5f, 1}};
    for (uint32_t t = 0; t < count; ++t)
        for (auto &p : at) rays.push_back({{4 * t + p[0], p[1], 0}, 0, {0, 0, 1}, 100});
    rays.push_back({{0.5f, 0.5f, 0}, 50, {0, 0, 1}, 100}); // starts behind
    rays.push_back({{0.5f, 0.5f, 0}, 0, {0, 0, 1}, 0.5f}); // ends before
    return rays;
}
static Hit expected(const Ray &r, const std::vector<Triangle> &triangles) {
    Hit best{0, 0, 0, 0};
    double closest = r.tmax;
    for (const Triangle &tri : triangles) {
        double e1[3], e2[3], s[3], d[3], p[3], q[3];
        for (int a = 0; a < 3; ++a) {
            e1[a] = double(tri.v[1][a]) - tri.v[0][a];
            e2[a] = double(tri.v[2][a]) - tri.v[0][a];
            s[a] = double(r.o[a]) - tri.v[0][a];
            d[a] = r.d[a];
        }
        for (int a = 0; a < 3; ++a) {
            p[a] = d[(a + 1) % 3] * e2[(a + 2) % 3] - d[(a + 2) % 3] * e2[(a + 1) % 3];
            q[a] = s[(a + 1) % 3] * e1[(a + 2) % 3] - s[(a + 2) % 3] * e1[(a + 1) % 3];
        }
        const double det = p[0] * e1[0] + p[1] * e1[1] + p[2] * e1[2];
        if (det == 0) continue;
        const double u = (p[0] * s[0] + p[1] * s[1] + p[2] * s[2]) / det;
        const double v = (q[0] * d[0] + q[1] * d[1] + q[2] * d[2]) / det;
        const double t = (q[0] * e2[0] + q[1] * e2[1] + q[2] * e2[2]) / det;
        if (u < 0 || v < 0 || u + v > 1 || t < r.tmin || t > closest) continue;
        closest = t;
        best = {1, float(t), tri.primitive, tri.instance};
    }
    return best;
}
static bool matches(id<MTLBuffer> out, const std::vector<Ray> &rays, const std::vector<Triangle> &triangles) {
    const Hit *hits = (const Hit *)out.contents;
    size_t wrong = 0, expectedHits = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        const Hit want = expected(rays[i], triangles), &got = hits[i];
        expectedHits += want.type;
        const bool same = got.type == want.type &&
                          (!want.type || (std::fabs(got.t - want.t) < 1e-4f && got.primitive == want.primitive &&
                                          got.instance == want.instance));
        if (!same && !wrong++)
            printf("  ray %zu: got type %u t %g primitive %u instance %u, want %u %g %u %u\n", i, got.type, got.t,
                   got.primitive, got.instance, want.type, want.t, want.primitive, want.instance);
    }
    if (wrong) printf("  %zu of %zu rays differ\n", wrong, rays.size());
    return !wrong && expectedHits;
}

static id<MTLComputePipelineState> pipeline(NSString *name) {
    NSError *error = nil;
    MTLAutoreleasedComputePipelineReflection reflection = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                                     options:MTLPipelineOptionBindingInfo
                                                                  reflection:&reflection
                                                                       error:&error];
    if (!p) printf("  pipeline %s: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
    return p;
}
static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return true;
    printf("  command buffer failed: %s\n", cb.error.localizedDescription.UTF8String);
    return false;
}
static id<MTLBuffer> dispatch(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso,
                              id<MTLAccelerationStructure> as, const std::vector<Ray> &rays,
                              NSArray<id<MTLAccelerationStructure>> *used = nil) {
    id<MTLBuffer> in = shared(rays.size() * sizeof(Ray)), out = shared(rays.size() * sizeof(Hit));
    memcpy(in.contents, rays.data(), rays.size() * sizeof(Ray));
    memset(out.contents, 0xff, out.length);
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c setComputePipelineState:pso];
    [c setAccelerationStructure:as atBufferIndex:0];
    for (id<MTLAccelerationStructure> a in used) [c useResource:a usage:MTLResourceUsageRead];
    [c setBuffer:in offset:0 atIndex:1];
    [c setBuffer:out offset:0 atIndex:2];
    [c dispatchThreads:MTLSizeMake(rays.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [c endEncoding];
    return out;
}
static MTLPrimitiveAccelerationStructureDescriptor *descriptor(id<MTLBuffer> vertices, uint32_t count) {
    auto g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = vertices;
    g.vertexStride = 12;
    g.triangleCount = count;
    g.opaque = YES;
    auto d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[ g ];
    return d;
}
static void encodeBuild(id<MTLCommandBuffer> cb, id<MTLAccelerationStructure> as,
                        MTLAccelerationStructureDescriptor *d, id<MTLBuffer> scratch) {
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
    [e endEncoding];
}
static id<MTLBuffer> scratchFor(MTLAccelerationStructureDescriptor *d) {
    const auto sizes = [dev accelerationStructureSizesWithDescriptor:d];
    return [dev newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, sizes.refitScratchBufferSize) + 16
                            options:MTLResourceStorageModePrivate];
}
static id<MTLAccelerationStructure> allocate(MTLAccelerationStructureDescriptor *d) {
    return [dev newAccelerationStructureWithSize:[dev accelerationStructureSizesWithDescriptor:d].accelerationStructureSize];
}

// ---------------------------------------------------------------- cases

static bool reflection() {
    NSString *names[2] = {@"closest", @"instanced"};
    const MTLBindingType types[2] = {MTLBindingTypePrimitiveAccelerationStructure,
                                     MTLBindingTypeInstanceAccelerationStructure};
    for (int i = 0; i < 2; ++i) {
        NSError *error = nil;
        MTLAutoreleasedComputePipelineReflection r = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:names[i]]
                                                                         options:MTLPipelineOptionBindingInfo
                                                                      reflection:&r
                                                                           error:&error];
        EXPECT(p && r);
        bool found = false;
        for (id<MTLBinding> b in r.bindings)
            if (b.index == 0) found = b.type == types[i];
        EXPECT(found);
    }
    return true;
}

// The GPU writes the vertices, the structure is built and traced in one command buffer.
static bool build(uint32_t count) {
    id<MTLBuffer> vertices = [dev newBufferWithLength:count * 36 options:MTLResourceStorageModePrivate];
    auto d = descriptor(vertices, count);
    id<MTLAccelerationStructure> as = allocate(d);
    id<MTLComputePipelineState> closest = pipeline(@"closest"), write = pipeline(@"writeTriangles");
    EXPECT(as && closest && write);
    for (int round = 0; round < 2; ++round) {
        const float z = 5 + round;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
        [c setComputePipelineState:write];
        [c setBuffer:vertices offset:0 atIndex:0];
        [c setBytes:&z length:4 atIndex:1];
        [c dispatchThreads:MTLSizeMake(count * 3, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [c endEncoding];
        encodeBuild(cb, as, d, scratchFor(d));
        auto out = dispatch(cb, closest, as, raysFor(count));
        EXPECT(finish(cb));
        EXPECT(matches(out, raysFor(count), scene(count, z)));
    }
    return true;
}

static bool refitAndCompact(uint32_t count) {
    id<MTLBuffer> vertices = shared(count * 36);
    memcpy(vertices.contents, strip(count, 5).data(), count * 36);
    auto d = descriptor(vertices, count);
    d.usage = MTLAccelerationStructureUsageRefit;
    id<MTLAccelerationStructure> as = allocate(d), moved = allocate(d), compact;
    id<MTLComputePipelineState> closest = pipeline(@"closest");
    EXPECT(as && moved && closest);
    id<MTLBuffer> size = shared(4), out;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    encodeBuild(cb, as, d, scratchFor(d));
    EXPECT(finish(cb));
    memcpy(vertices.contents, strip(count, 8).data(), count * 36);
    cb = [queue commandBuffer];
    auto before = dispatch(cb, closest, as, raysFor(count));
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e refitAccelerationStructure:as descriptor:d destination:moved scratchBuffer:scratchFor(d) scratchBufferOffset:0];
    [e writeCompactedAccelerationStructureSize:moved toBuffer:size offset:0];
    [e endEncoding];
    auto after = dispatch(cb, closest, moved, raysFor(count));
    EXPECT(finish(cb));
    EXPECT(matches(before, raysFor(count), scene(count, 5)) && matches(after, raysFor(count), scene(count, 8)));
    const uint32_t bytes = *(uint32_t *)size.contents;
    EXPECT(bytes && bytes <= moved.size);
    @autoreleasepool {
        compact = [dev newAccelerationStructureWithSize:bytes];
        cb = [queue commandBuffer];
        e = [cb accelerationStructureCommandEncoder];
        [e copyAndCompactAccelerationStructure:moved toAccelerationStructure:compact];
        [e endEncoding];
        EXPECT(finish(cb));
        moved = nil;
        as = nil;
    }
    for (int i = 0; i < 32; ++i) EXPECT([dev newAccelerationStructureWithSize:bytes]);
    cb = [queue commandBuffer];
    out = dispatch(cb, closest, compact, raysFor(count));
    EXPECT(finish(cb));
    EXPECT(matches(out, raysFor(count), scene(count, 8)));
    return true;
}

static bool arguments() {
    id<MTLBuffer> vertices = shared(36);
    memcpy(vertices.contents, strip(1, 3).data(), 36);
    auto d = descriptor(vertices, 1);
    id<MTLAccelerationStructure> as = allocate(d);
    id<MTLFunction> function = [library newFunctionWithName:@"fromArguments"];
    id<MTLComputePipelineState> pso = pipeline(@"fromArguments");
    EXPECT(as && pso);
    id<MTLArgumentEncoder> encoder = [function newArgumentEncoderWithBufferIndex:0];
    EXPECT(encoder);
    id<MTLBuffer> table = shared(encoder.encodedLength), rays = shared(raysFor(1).size() * sizeof(Ray)),
                  out = shared(raysFor(1).size() * sizeof(Hit));
    memcpy(rays.contents, raysFor(1).data(), raysFor(1).size() * sizeof(Ray));
    [encoder setArgumentBuffer:table offset:0];
    [encoder setAccelerationStructure:as atIndex:0];
    EXPECT(*(uint64_t *)table.contents);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    encodeBuild(cb, as, d, scratchFor(d));
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c setComputePipelineState:pso];
    [c setBuffer:table offset:0 atIndex:0];
    [c useResource:as usage:MTLResourceUsageRead];
    [c setBuffer:rays offset:0 atIndex:1];
    [c setBuffer:out offset:0 atIndex:2];
    [c dispatchThreads:MTLSizeMake(raysFor(1).size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [c endEncoding];
    EXPECT(finish(cb));
    EXPECT(matches(out, raysFor(1), scene(1, 3)));
    return true;
}

static bool instances() {
    id<MTLBuffer> vertices = shared(72);
    memcpy(vertices.contents, strip(2, 1).data(), 72);
    auto d = descriptor(vertices, 2);
    id<MTLAccelerationStructure> blas = allocate(d);
    // Two instances: moved to z = 4 and, 100 along x, to z = 7.
    id<MTLBuffer> records = shared(2 * sizeof(MTLAccelerationStructureInstanceDescriptor));
    auto *r = (MTLAccelerationStructureInstanceDescriptor *)records.contents;
    std::vector<Triangle> triangles;
    std::vector<Ray> rays = raysFor(2);
    for (int i = 0; i < 2; ++i) {
        memset(&r[i], 0, sizeof(r[i]));
        const float x = 100.0f * i, z = i ? 6 : 3;
        r[i].transformationMatrix.columns[0] = MTLPackedFloat3Make(1, 0, 0);
        r[i].transformationMatrix.columns[1] = MTLPackedFloat3Make(0, 1, 0);
        r[i].transformationMatrix.columns[2] = MTLPackedFloat3Make(0, 0, 1);
        r[i].transformationMatrix.columns[3] = MTLPackedFloat3Make(x, 0, z);
        r[i].mask = 0xff;
        for (Triangle t : scene(2, 1 + z)) {
            for (auto &v : t.v) v[0] += x;
            t.instance = i;
            triangles.push_back(t);
        }
    }
    for (Ray ray : raysFor(2)) {
        ray.o[0] += 100;
        rays.push_back(ray);
    }
    auto t = [MTLInstanceAccelerationStructureDescriptor descriptor];
    t.instancedAccelerationStructures = @[ blas ];
    t.instanceCount = 2;
    t.instanceDescriptorBuffer = records;
    id<MTLAccelerationStructure> tlas = allocate(t);
    id<MTLComputePipelineState> pso = pipeline(@"instanced");
    EXPECT(blas && tlas && pso);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    encodeBuild(cb, blas, d, scratchFor(d));
    encodeBuild(cb, tlas, t, scratchFor(t));
    auto out = dispatch(cb, pso, tlas, rays, @[ blas ]);
    EXPECT(finish(cb));
    EXPECT(matches(out, rays, triangles));
    return true;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        printf("device %s\n", dev.name.UTF8String);
        queue = [dev newCommandQueue];
        NSError *error = nil;
        library = [dev newLibraryWithSource:@(kSource) options:nil error:&error];
        if (!library || !dev.supportsRaytracing) {
            printf("FAIL %s\n", library ? "no ray tracing" : error.localizedDescription.UTF8String);
            return 1;
        }
        struct {
            const char *name;
            bool (*run)();
        } const cases[] = {
            {"reflection types", reflection},
            {"one triangle, GPU vertices, build and trace", [] { return build(1); }},
            {"one triangle, refit, compact, release", [] { return refitAndCompact(1); }},
            {"one triangle from an argument buffer", arguments},
            {"200 triangles, GPU vertices, build and trace", [] { return build(200); }},
            {"200 triangles, refit, compact, release", [] { return refitAndCompact(200); }},
            {"instances", instances},
        };
        for (const auto &c : cases) {
            if (argc > 1 && !strstr(c.name, argv[1])) continue;
            @autoreleasepool {
                const bool pass = c.run();
                printf("%s %s\n", pass ? "PASS" : "FAIL", c.name);
                ++checks;
                failures += !pass;
            }
        }
        printf("raytracing_trace failures=%d/%d\n", failures, checks);
        return failures ? 1 : 0;
    }
}
