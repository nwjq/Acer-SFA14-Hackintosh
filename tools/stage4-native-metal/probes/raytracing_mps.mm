// SPDX-License-Identifier: MIT
// MPSRayIntersector over the driver: triangles, instances, any and nearest hits, refit, compared with
// intersection on the CPU in double precision.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct Ray { float o[3], d[3]; };
struct Hit { float t; uint32_t prim, inst, pad; float u, v; };
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static std::mt19937 rng(5);
static float uniform(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

static bool compare(const char *name, const std::vector<float> &v, const std::vector<std::vector<float>> &shifts, const std::vector<Ray> &rays, const Hit *hits, bool any) {
    size_t checked = 0, found = 0, bad = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        double best = INFINITY, second = INFINITY, doubt = INFINITY;
        uint32_t prim = 0, inst = 0;
        for (uint32_t k = 0; k < shifts.size(); ++k)
            for (uint32_t t = 0; t < v.size() / 9; ++t) {
                double e1[3], e2[3], s[3], p[3], q[3], det = 0, a = 0, b = 0, z = 0;
                const Ray &r = rays[i];
                for (int c = 0; c < 3; ++c) { e1[c] = double(v[9 * t + 3 + c]) - v[9 * t + c]; e2[c] = double(v[9 * t + 6 + c]) - v[9 * t + c]; s[c] = double(r.o[c]) - shifts[k][c] - v[9 * t + c]; }
                for (int c = 0; c < 3; ++c) { p[c] = r.d[(c + 1) % 3] * e2[(c + 2) % 3] - r.d[(c + 2) % 3] * e2[(c + 1) % 3]; q[c] = s[(c + 1) % 3] * e1[(c + 2) % 3] - s[(c + 2) % 3] * e1[(c + 1) % 3]; }
                for (int c = 0; c < 3; ++c) { det += p[c] * e1[c]; a += p[c] * s[c]; b += q[c] * r.d[c]; z += q[c] * e2[c]; }
                a /= det; b /= det; z /= det;
                const double margin = std::min({a, b, 1 - a - b});
                if (margin < -1e-3 || z < -1e-3) continue;
                if (margin < 1e-3 || z < 1e-3) { doubt = std::min(doubt, z); continue; }
                if (z >= best) { second = std::min(second, z); continue; }
                second = best; best = z; prim = t; inst = k;
            }
        const bool hit = best < INFINITY;
        if (any ? !hit && doubt < INFINITY : std::min(second, doubt) < (hit ? best * 1.002 + 1e-3 : INFINITY)) continue;
        ++checked;
        found += hit;
        const Hit &h = hits[i];
        const bool ok = (h.t >= 0) == hit && (!hit || any || (h.prim == prim && h.inst == inst && fabs(h.t - best) < 1e-3 * (1 + best)));
        if (!ok && bad++ < 4) printf("  %s ray %zu: t %g prim %u inst %u, expected %g %u %u\n", name, i, h.t, h.prim, h.inst, best, prim, inst);
    }
    const bool pass = !bad && checked > rays.size() / 2 && found > rays.size() / 10;
    printf("%s %-24s %zu rays checked, %zu hit\n", pass ? "PASS" : "FAIL", name, checked, found);
    return pass;
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!MPSSupportsMTLDevice(device)) { printf("FAIL MPS does not support the device\n"); return 1; }
        queue = [device newCommandQueue];
        std::vector<float> v;
        for (int t = 0; t < 500; ++t) {
            float c[3];
            for (float &x : c) x = uniform(-6, 6);
            for (int k = 0; k < 9; ++k) v.push_back(c[k % 3] + uniform(-1, 1));
        }
        std::vector<Ray> rays(4096);
        for (Ray &r : rays) {
            for (float &x : r.o) x = uniform(-15, 15);
            for (int k = 0; k < 3; ++k) r.d[k] = (uniform(-6, 6) - r.o[k]) / 10;
        }
        id<MTLBuffer> vertices = [device newBufferWithBytes:v.data() length:v.size() * 4 options:0];
        id<MTLBuffer> input = [device newBufferWithBytes:rays.data() length:rays.size() * sizeof(Ray) options:0];
        id<MTLBuffer> output = [device newBufferWithLength:rays.size() * sizeof(Hit) options:0];
        MPSAccelerationStructureGroup *group = [[MPSAccelerationStructureGroup alloc] initWithDevice:device];
        MPSTriangleAccelerationStructure *mesh = [[MPSTriangleAccelerationStructure alloc] initWithGroup:group];
        mesh.vertexBuffer = vertices;
        mesh.vertexStride = 12;
        mesh.triangleCount = v.size() / 9;
        mesh.usage = MPSAccelerationStructureUsageRefit;
        [mesh rebuild];
        MPSRayIntersector *it = [[MPSRayIntersector alloc] initWithDevice:device];
        it.rayDataType = MPSRayDataTypePackedOriginDirection;
        it.rayStride = sizeof(Ray);
        it.intersectionDataType = MPSIntersectionDataTypeDistancePrimitiveIndexInstanceIndexCoordinates;
        auto trace = [&](MPSAccelerationStructure *as, MPSIntersectionType type) {
            memset(output.contents, 0, output.length);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            [it encodeIntersectionToCommandBuffer:cb intersectionType:type rayBuffer:input rayBufferOffset:0 intersectionBuffer:output intersectionBufferOffset:0
                                         rayCount:rays.size() accelerationStructure:as];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) printf("  %s\n", cb.error.description.UTF8String);
            return (const Hit *)output.contents;
        };
        bool ok = compare("nearest", v, {{0, 0, 0}}, rays, trace(mesh, MPSIntersectionTypeNearest), false);
        ok &= compare("any", v, {{0, 0, 0}}, rays, trace(mesh, MPSIntersectionTypeAny), true);
        // Move the vertices on the GPU timeline and refit there.
        for (float &x : v) x += uniform(-.3f, .3f);
        memcpy(vertices.contents, v.data(), vertices.length);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        [mesh encodeRefitToCommandBuffer:cb];
        [cb commit];
        [cb waitUntilCompleted];
        ok &= compare("refit", v, {{0, 0, 0}}, rays, trace(mesh, MPSIntersectionTypeNearest), false);

        std::vector<std::vector<float>> shifts;
        std::vector<matrix_float4x4> matrices;
        for (int i = 0; i < 4; ++i) {
            shifts.push_back({uniform(-5, 5), uniform(-5, 5), uniform(-5, 5)});
            matrix_float4x4 m = matrix_identity_float4x4;
            m.columns[3] = simd_make_float4(shifts[i][0], shifts[i][1], shifts[i][2], 1);
            matrices.push_back(m);
        }
        MPSInstanceAccelerationStructure *scene = [[MPSInstanceAccelerationStructure alloc] initWithGroup:group];
        scene.accelerationStructures = @[mesh];
        const uint32_t which[4] = {};
        scene.instanceBuffer = [device newBufferWithBytes:which length:16 options:0];
        scene.transformBuffer = [device newBufferWithBytes:matrices.data() length:matrices.size() * 64 options:0];
        scene.transformType = MPSTransformTypeFloat4x4;
        scene.instanceCount = 4;
        [scene rebuild];
        ok &= compare("instances", v, shifts, rays, trace(scene, MPSIntersectionTypeNearest), false);
        printf(ok ? "OK\n" : "FAILED\n");
        return !ok;
    }
}
