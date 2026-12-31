// SPDX-License-Identifier: MIT
// Time to build and refit acceleration structures, and the speed and result of tracing them.
//   raytracing_build [triangles...]   10000, 100000 and 1000000 without arguments
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static NSString *const source = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
struct Ray { packed_float3 o; float tmin; packed_float3 d; float tmax; };
kernel void closest(primitive_acceleration_structure as [[buffer(0)]], device const Ray *rays [[buffer(1)]], device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    intersector<triangle_data> it; it.assume_geometry_type(geometry_type::triangle);
    auto h = it.intersect(ray(rays[i].o, rays[i].d, rays[i].tmin, rays[i].tmax), as);
    out[i] = h.type == intersection_type::none ? -1 : h.distance;
}
)MSL";
struct Ray { float o[3], tmin, d[3], tmax; };
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static void die(NSString *why) { printf("FAIL %s\n", why.UTF8String); exit(1); }

// Milliseconds from commit to completion, the middle one of several. The first is not counted:
// it has to touch new memory.
template <class F> static double median(int rounds, F encode) {
    std::vector<double> all;
    for (int r = 0; r <= rounds; ++r) @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        encode(cb);
        const CFAbsoluteTime start = CFAbsoluteTimeGetCurrent();
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) die(cb.error.description);
        if (r) all.push_back((CFAbsoluteTimeGetCurrent() - start) * 1e3);
    }
    std::sort(all.begin(), all.end());
    return all[all.size() / 2];
}

int main(int argc, char **argv) { @autoreleasepool {
    setbuf(stdout, nullptr);
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    if (!device.supportsRaytracing) die(@"no ray tracing");
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    id<MTLComputePipelineState> trace = library ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"closest"] error:&error] : nil;
    if (!trace) die(error.description);
    printf("%s\n", device.name.UTF8String);
    auto sized = [&](MTLAccelerationStructureDescriptor *d, __strong id<MTLBuffer> &scratch) {
        const auto s = [device accelerationStructureSizesWithDescriptor:d];
        scratch = [device newBufferWithLength:std::max(s.buildScratchBufferSize, s.refitScratchBufferSize) + 16 options:MTLResourceStorageModePrivate];
        return [device newAccelerationStructureWithSize:s.accelerationStructureSize];
    };
    std::vector<uint32_t> counts;
    for (int i = 1; i < argc; ++i) counts.push_back(uint32_t(atoi(argv[i])));
    if (counts.empty()) counts = {10000, 100000, 1000000};
    std::mt19937 rng(3);
    auto uniform = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };
    const uint32_t side = 1024;
    std::vector<Ray> camera(side * side), scattered(side * side);
    for (uint32_t i = 0; i < side * side; ++i) {
        camera[i] = {{0, 0, -20}, 0, {(i % side) / 512.f - 1, (i / side) / 512.f - 1, 2}, 1000};
        Ray &r = scattered[i];
        r = {{uniform(-9, 9), uniform(-9, 9), uniform(-9, 9)}, 0, {uniform(-1, 1), uniform(-1, 1), uniform(-1, 1)}, 1000};
    }
    id<MTLBuffer> rays[] = {[device newBufferWithBytes:camera.data() length:camera.size() * sizeof(Ray) options:0],
                            [device newBufferWithBytes:scattered.data() length:scattered.size() * sizeof(Ray) options:0]};
    id<MTLBuffer> out = [device newBufferWithLength:side * side * 4 options:0];
    for (const bool loose : {false, true}) for (const uint32_t count : counts) @autoreleasepool {
        // A bumpy sphere with shared vertices, or triangles all over the place.
        std::vector<float> v;
        std::vector<uint32_t> index;
        if (loose) {
            const float size = 6 / std::cbrt(float(count));
            for (uint32_t t = 0; t < count; ++t) {
                const float c[3] = {uniform(-8, 8), uniform(-8, 8), uniform(-8, 8)};
                for (int k = 0; k < 9; ++k) v.push_back(c[k % 3] + uniform(-size, size));
                for (int k = 0; k < 3; ++k) index.push_back(3 * t + k);
            }
        } else {
            const uint32_t n = uint32_t(std::sqrt(count / 4.0)), m = count / 2 / n;
            for (uint32_t i = 0; i <= m; ++i) for (uint32_t j = 0; j <= n; ++j) {
                const float a = i * 6.2831853f / m, b = j * 3.14159265f / n, r = 7 + .3f * sinf(9 * a) * sinf(11 * b);
                for (float x : {r * cosf(a) * sinf(b), r * cosf(b), r * sinf(a) * sinf(b)}) v.push_back(x);
            }
            for (uint32_t i = 0; i < m; ++i) for (uint32_t j = 0; j < n; ++j) {
                const uint32_t q = i * (n + 1) + j;
                for (uint32_t k : {q, q + 1, q + n + 1, q + 1, q + n + 2, q + n + 1}) index.push_back(k);
            }
        }
        auto *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        g.vertexBuffer = [device newBufferWithBytes:v.data() length:v.size() * 4 options:0];
        g.vertexStride = 12;
        g.indexBuffer = [device newBufferWithBytes:index.data() length:index.size() * 4 options:0];
        g.indexType = MTLIndexTypeUInt32;
        g.triangleCount = index.size() / 3;
        g.opaque = YES;
        auto *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        d.geometryDescriptors = @[g];
        d.usage = MTLAccelerationStructureUsageRefit;
        id<MTLBuffer> scratch;
        id<MTLAccelerationStructure> as = sized(d, scratch);
        const double built = median(count > 300000 ? 3 : 7, [&](id<MTLCommandBuffer> cb) {
            id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
            [e buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
            [e endEncoding];
        });
        double speed[2], sum[2] = {};
        size_t hits[2] = {};
        for (int k = 0; k < 2; ++k) {
            double best = 1e9;
            for (int r = 0; r < 12; ++r) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:trace];
                [e setAccelerationStructure:as atBufferIndex:0];
                [e setBuffer:rays[k] offset:0 atIndex:1];
                [e setBuffer:out offset:0 atIndex:2];
                [e dispatchThreads:MTLSizeMake(side * side, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) die(cb.error.description);
                best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
            }
            speed[k] = side * side / best / 1e6;
            for (uint32_t i = 0; i < side * side; ++i)
                if (const float t = ((const float *)out.contents)[i]; t >= 0) ++hits[k], sum[k] += t;
        }
        const double refitted = median(count > 300000 ? 3 : 7, [&](id<MTLCommandBuffer> cb) {
            id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
            [e refitAccelerationStructure:as descriptor:d destination:as scratchBuffer:scratch scratchBufferOffset:0];
            [e endEncoding];
        });
        printf("%-6s %7lu triangles: build %8.2f ms, refit %7.2f ms; camera %6.1f, scattered %6.1f Mrays/s; %zu and %zu hits, sums %.2f %.2f\n",
               loose ? "loose" : "sphere", (unsigned long)g.triangleCount, built, refitted, speed[0], speed[1], hits[0], hits[1], sum[0], sum[1]);
    }
    // Instances, all new in every build as when objects move.
    id<MTLBuffer> scratch;
    const float corners[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    auto *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = [device newBufferWithBytes:corners length:36 options:0];
    g.triangleCount = 1;
    auto *mesh = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    mesh.geometryDescriptors = @[g];
    NSMutableArray *parts = [NSMutableArray array];
    for (int i = 0; i < 2000; ++i) [parts addObject:sized(mesh, scratch)];
    median(1, [&](id<MTLCommandBuffer> cb) {
        id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
        for (id<MTLAccelerationStructure> part in parts) [e buildAccelerationStructure:part descriptor:mesh scratchBuffer:scratch scratchBufferOffset:0];
        [e endEncoding];
    });
    struct { uint32_t count, meshes; } const scenes[] = {{100, 1}, {1000, 1}, {10000, 1}, {100000, 1}, {10000, 2000}};
    for (const auto [count, meshes] : scenes) @autoreleasepool {
        std::vector<MTLAccelerationStructureInstanceDescriptor> list(count);
        for (auto &x : list) {
            x = {};
            for (int k = 0; k < 3; ++k) x.transformationMatrix.columns[k].elements[k] = 1, x.transformationMatrix.columns[3].elements[k] = uniform(-50, 50);
            x.mask = 0xff;
            x.accelerationStructureIndex = uint32_t(&x - list.data()) % meshes;
        }
        auto *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
        d.instanceCount = count;
        d.instanceDescriptorBuffer = [device newBufferWithBytes:list.data() length:count * sizeof list[0] options:0];
        d.instancedAccelerationStructures = [parts subarrayWithRange:NSMakeRange(0, meshes)];
        d.usage = MTLAccelerationStructureUsageRefit;
        id<MTLAccelerationStructure> as = sized(d, scratch);
        const double built = median(7, [&](id<MTLCommandBuffer> cb) {
            id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
            [e buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
            [e endEncoding];
        });
        const double refitted = median(7, [&](id<MTLCommandBuffer> cb) {
            id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
            [e refitAccelerationStructure:as descriptor:d destination:as scratchBuffer:scratch scratchBufferOffset:0];
            [e endEncoding];
        });
        printf("%6u instances of %4u meshes: build %7.2f ms, refit %7.2f ms\n", count, meshes, built, refitted);
    }
    printf("OK\n");
} }
