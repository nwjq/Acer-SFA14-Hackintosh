// SPDX-License-Identifier: MIT
// A small scene the way an application would trace it: instanced meshes with per-primitive colors,
// spheres from an intersection function, curves, two reflections and a shadow ray for each hit.
//   raytracing_scene write FILE [NAME...]     render and store the image as raw RGBA8
//   raytracing_scene compare FILE [NAME...]   render and compare with an image from another GPU
//   raytracing_scene                render, and report the best of a few frames
//   raytracing_scene time [NAME...] the median of many frames at full clock, with macros that leave out parts:
//                                   NO_HAIR, NO_SHADOW, NO_HAIR_SHADOW, ONE_BOUNCE, NO_TABLE, NO_SHADE, PAD_INSIDE=1 to 8, PAD_BEFORE,
//                                   or add shadow rays to more lamps: LAMPS=1 to 3
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/sysctl.h>
#include <vector>

static NSString *const source = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
#ifdef ONE_BOUNCE
#define BOUNCES 1
#else
#define BOUNCES 3
#endif
#ifdef NO_TABLE
#define TABLE
#else
#define TABLE , table, normal
#endif
// Code that never runs, to see what the size of a shader costs. PAD: how many times 64 operations.
#define PAD4(x) x x x x
#define COLD(n) if (image.get_width() == 7) { uint a = at.x, b = at.y; switch (n) { \
    case 8: MORE case 7: MORE case 6: MORE case 5: MORE case 4: MORE case 3: MORE case 2: MORE case 1: MORE } color += a + b; }
#define MORE PAD4(PAD4(a = (a ^ b) + 3; b = (b ^ a) + 5;))
#define TAGS triangle_data, instancing, world_space_data
struct Ball { packed_float3 c; float r; };
struct Hit { bool accept [[accept_intersection]]; float t [[distance]]; };
[[intersection(bounding_box, TAGS)]] Hit ball(float3 o [[origin]], float3 d [[direction]], float lo [[min_distance]], float hi [[max_distance]],
                                              uint i [[primitive_id]], device const Ball *balls [[buffer(0)]], ray_data float3 &normal [[payload]]) {
    float3 c = balls[i].c, m = o - c;
    float a = dot(d, d), b = dot(m, d), q = b * b - a * (dot(m, m) - balls[i].r * balls[i].r);
    if (q < 0) return {false, 0};
    float t = (-b - sqrt(q)) / a;
    if (t < lo || t > hi) return {false, 0};
    normal = (m + t * d) / balls[i].r;
    return {true, t};
}
// Every other stripe of these triangles is cut out.
[[intersection(triangle, TAGS)]] bool grid(float2 bc [[barycentric_coord]]) { return fract(bc.x * 6) > .35f; }

struct Face { packed_float3 color; float mirror; packed_float3 n; };
static float3 sky(float3 d) { return mix(float3(.9, .8, .7), float3(.25, .45, .8), saturate(d.y * 1.5f + .2f)); }
kernel void render(texture2d<float, access::write> image [[texture(0)]], instance_acceleration_structure scene [[buffer(0)]],
                   primitive_acceleration_structure hair [[buffer(1)]], intersection_function_table<TAGS> table [[buffer(2)]],
                   device const Ball *balls [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    float2 p = (float2(at) + .5f) / float2(image.get_width(), image.get_height()) * 2 - 1;
    ray r(float3(0, 2.2, -7), normalize(float3(p.x, -p.y - .25f, 1.7f)), 0, 100);
    const float3 light = normalize(float3(.6, 1, -.5));
    float3 color = 0, weight = 1;
#ifdef PAD_BEFORE
    COLD(PAD_BEFORE)
#endif
    for (int bounce = 0; bounce < BOUNCES; ++bounce) {
#ifdef PAD_INSIDE
        COLD(PAD_INSIDE)
#endif
        intersector<TAGS> it;
        float3 normal = 0;
        auto h = it.intersect(r, scene, 0xff TABLE);
        intersector<curve_data> strands;
        strands.assume_geometry_type(geometry_type::curve);
        ray near = r;
        if (h.type != intersection_type::none) near.max_distance = h.distance;
#ifdef NO_HAIR
        intersector<curve_data>::result_type s;
        s.type = intersection_type::none;
#else
        auto s = strands.intersect(near, hair);
#endif
#ifdef NO_SHADE
        color += h.distance + s.distance;
        break;
#endif
        float3 base;
        float mirror = 0, t = h.distance;
        if (s.type == intersection_type::curve) {
            t = s.distance;
            base = mix(float3(.8, .5, .1), float3(.9, .2, .3), s.curve_parameter);
            normal = -normalize(r.direction + float3(0, 0, 0));
        } else if (h.type == intersection_type::none) {
            color += weight * sky(r.direction);
            break;
        } else if (h.type == intersection_type::triangle) {
            const device Face &f = *(const device Face *)h.primitive_data;
            base = f.color;
            mirror = f.mirror;
            normal = normalize(transpose(float3x3(h.world_to_object_transform[0], h.world_to_object_transform[1], h.world_to_object_transform[2])) * float3(f.n));
            if (h.user_instance_id == 1) { // the floor is a chessboard
                float3 x = r.origin + r.direction * t;
                if ((int(floor(x.x)) + int(floor(x.z))) & 1) base *= .35f;
            } else {
                base *= .6f + .4f * float3(h.user_instance_id % 3 == 0, h.user_instance_id % 3 == 1, h.user_instance_id % 3 == 2);
            }
        } else {
            base = .5f + .5f * float3(h.primitive_id & 1, h.primitive_id >> 1 & 1, h.primitive_id >> 2 & 1);
            normal = normalize(h.object_to_world_transform * float4(normal, 0));
            mirror = .6f;
        }
        if (dot(normal, r.direction) > 0) normal = -normal;
        float3 x = r.origin + r.direction * t + normal * 2e-3f;
        intersector<TAGS> shadow;
        shadow.accept_any_intersection(true);
        float3 unused = 0;
#ifdef NO_SHADOW
        bool dark = false;
#elif defined(SKIP_SHADOW)
        bool dark = image.get_width() == 7 && shadow.intersect(ray(x, light, 0, 100), scene, 0x1, table, unused).type != intersection_type::none;
#elif defined(NO_TABLE)
        bool dark = shadow.intersect(ray(x, light, 0, 100), scene, 0x1).type != intersection_type::none;
#else
        bool dark = shadow.intersect(ray(x, light, 0, 100), scene, 0x1, table, unused).type != intersection_type::none;
#endif
#ifndef NO_HAIR_SHADOW
#ifdef SKIP_HAIR_SHADOW
        if (image.get_width() == 7) {
#else
        {
#endif
        intersection_params any;
        any.accept_any_intersection(true);
        any.assume_geometry_type(geometry_type::curve);
        intersection_query<curve_data> q(ray(x, light, .02f, 100), hair, any);
        q.next();
        dark = dark || q.get_committed_intersection_type() != intersection_type::none;
        }
#endif
#define LAMP(...) { const float3 to = normalize(float3(__VA_ARGS__)); \
        if (shadow.intersect(ray(x, to, 0, 100), scene, 0x1 TABLE).type == intersection_type::none) color += weight * base * .1f * saturate(dot(normal, to)); }
#ifdef LAMPS
        LAMP(-.6, 1, -.3)
#if LAMPS > 1
        LAMP(.1, 1, .6)
#endif
#if LAMPS > 2
        LAMP(-.2, 1, -.8)
#endif
#endif
        float lit = .2f + (dark ? 0 : .8f * saturate(dot(normal, light)));
        color += weight * base * lit * (1 - mirror);
        weight *= base * mirror;
        if (mirror == 0) break;
        r = ray(x, reflect(r.direction, normal), 0, 100);
    }
    image.write(float4(saturate(color), 1), at);
}
)MSL";

struct Ball { float c[3], r; };
struct Face { float color[3], mirror, n[3]; };
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static void die(const std::string &why) { printf("FAIL %s\n", why.c_str()); exit(1); }
template <class T> static id<MTLBuffer> buffer(const std::vector<T> &v) { return [device newBufferWithBytes:v.data() length:v.size() * sizeof(T) options:0]; }
static id<MTLAccelerationStructure> build(id<MTLCommandBuffer> cb, MTLAccelerationStructureDescriptor *d) {
    const MTLAccelerationStructureSizes s = [device accelerationStructureSizesWithDescriptor:d];
    id<MTLAccelerationStructure> as = [device newAccelerationStructureWithSize:s.accelerationStructureSize];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:as descriptor:d scratchBuffer:[device newBufferWithLength:s.buildScratchBufferSize + 16 options:MTLResourceStorageModePrivate] scratchBufferOffset:0];
    [e endEncoding];
    return as;
}
struct Mesh { std::vector<float> v; std::vector<Face> f; };
static void add(Mesh &m, const float *a, const float *b, const float *c, Face f) {
    float x[3], y[3];
    for (int i = 0; i < 3; ++i) { x[i] = b[i] - a[i]; y[i] = c[i] - a[i]; }
    float l = 0;
    for (int i = 0; i < 3; ++i) { f.n[i] = x[(i + 1) % 3] * y[(i + 2) % 3] - x[(i + 2) % 3] * y[(i + 1) % 3]; l += f.n[i] * f.n[i]; }
    for (float &n : f.n) n /= sqrtf(l);
    for (const float *p : {a, b, c}) m.v.insert(m.v.end(), p, p + 3);
    m.f.push_back(f);
}
static id mesh(const Mesh &m, bool cut) {
    auto *t = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    t.vertexBuffer = buffer(m.v);
    t.vertexStride = 12;
    t.triangleCount = m.f.size();
    t.opaque = !cut;
    t.intersectionFunctionTableOffset = 1;
    t.primitiveDataBuffer = buffer(m.f);
    t.primitiveDataStride = t.primitiveDataElementSize = sizeof(Face);
    auto *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[t];
    return d;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device.supportsRaytracing) die("no ray tracing");
        queue = [device newCommandQueue];
        const NSUInteger side = 512;

        Mesh floor, torus, panel;
        const float q[4][3] = {{-20, 0, -20}, {20, 0, -20}, {-20, 0, 20}, {20, 0, 20}};
        add(floor, q[0], q[2], q[1], {{.9f, .9f, .85f}, .15f, {}});
        add(floor, q[1], q[2], q[3], {{.9f, .9f, .85f}, .15f, {}});
        const int n = 48, k = 24;
        auto point = [&](int i, int j, float *p) {
            const float a = i % n * 6.2831853f / n, b = j % k * 6.2831853f / k, r = 1 + .35f * cosf(b);
            p[0] = r * cosf(a); p[1] = r * sinf(a); p[2] = .35f * sinf(b);
        };
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < k; ++j) {
                float a[3], b[3], c[3], d[3];
                point(i, j, a); point(i + 1, j, b); point(i, j + 1, c); point(i + 1, j + 1, d);
                const Face f{{.9f, .85f, .8f}, (i / 6 + j / 6) & 1 ? .5f : 0, {}};
                add(torus, a, b, c, f);
                add(torus, b, d, c, f);
            }
        const float w[4][3] = {{-1, 0, 0}, {1, 0, 0}, {-1, 2, 0}, {1, 2, 0}};
        add(panel, w[0], w[1], w[2], {{.3f, .8f, .5f}, 0, {}});
        add(panel, w[3], w[2], w[1], {{.8f, .7f, .2f}, 0, {}});
        std::vector<Ball> balls;
        std::vector<float> boxes;
        for (int i = 0; i < 7; ++i) {
            const float a = i * .9f;
            const Ball b{{3.2f * cosf(a), .55f, 1.5f + 3.2f * sinf(a)}, .55f};
            balls.push_back(b);
            for (int s : {-1, 1}) for (int c = 0; c < 3; ++c) boxes.push_back(b.c[c] + s * b.r);
        }
        auto *g = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
        g.boundingBoxBuffer = buffer(boxes);
        g.boundingBoxCount = balls.size();
        g.opaque = NO;
        auto *spheres = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        spheres.geometryDescriptors = @[g];
        std::vector<float> points, radii;
        std::vector<uint32_t> segments;
        for (int s = 0; s < 40; ++s) {
            const float x = -4 + s * .06f, z = -1.5f + .35f * sinf(s * 1.7f);
            for (int i = 0; i < 6; ++i) {
                points.insert(points.end(), {x + .12f * sinf(i * 1.3f + s), .32f * i - .3f, z + .1f * cosf(i * 1.1f + s * 2)});
                radii.push_back(.022f - .003f * i);
                if (i < 3) segments.push_back(s * 6 + i);
            }
        }
        auto *c = [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
        c.controlPointBuffer = buffer(points);
        c.controlPointCount = radii.size();
        c.radiusBuffer = buffer(radii);
        c.indexBuffer = buffer(segments);
        c.indexType = MTLIndexTypeUInt32;
        c.segmentCount = segments.size();
        c.segmentControlPointCount = 4;
        auto *strands = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        strands.geometryDescriptors = @[c];

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        NSArray *parts = @[build(cb, mesh(floor, false)), build(cb, mesh(torus, false)), build(cb, mesh(panel, true)), build(cb, spheres)];
        id<MTLAccelerationStructure> hair = build(cb, strands);
        std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> list;
        auto place = [&](uint32_t part, uint32_t user, uint32_t mask, float turn, float x, float y, float z, float s) {
            MTLAccelerationStructureUserIDInstanceDescriptor d{};
            const float m[12] = {s * cosf(turn), 0, -s * sinf(turn), 0, s, 0, s * sinf(turn), 0, s * cosf(turn), x, y, z};
            memcpy(&d.transformationMatrix, m, 48);
            d.accelerationStructureIndex = part;
            d.userID = user;
            d.mask = mask;
            list.push_back(d);
        };
        place(0, 1, 2, 0, 0, 0, 0, 1); // the floor casts no shadow
        for (int i = 0; i < 5; ++i) place(1, 3 + i, 3, .5f * i, -2.6f + 1.4f * i, .95f + .15f * i, .4f * i, .65f);
        place(2, 0, 3, -.5f, 2.6f, 0, -2.2f, 1);
        place(3, 0, 3, 0, 0, 0, 0, 1);
        auto *top = [MTLInstanceAccelerationStructureDescriptor descriptor];
        top.instanceCount = list.size();
        top.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
        top.instanceDescriptorStride = sizeof list[0];
        top.instanceDescriptorBuffer = buffer(list);
        top.instancedAccelerationStructures = parts;
        id<MTLAccelerationStructure> scene = build(cb, top);

        const bool timing = argc > 1 && !strcmp(argv[1], "time");
        auto *options = [MTLCompileOptions new];
        NSMutableDictionary *macros = [NSMutableDictionary dictionary];
        for (int i = timing ? 2 : 3; i < argc; ++i) {
            const char *value = strchr(argv[i], '=');
            macros[value ? [[NSString alloc] initWithBytes:argv[i] length:value - argv[i] encoding:NSUTF8StringEncoding] : @(argv[i])] = value ? @(value + 1) : @"1";
        }
        options.preprocessorMacros = macros;
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
        if (!library) die(error.description.UTF8String);
        auto *pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = [library newFunctionWithName:@"render"];
        id<MTLFunction> functions[] = {[library newFunctionWithName:@"ball"], [library newFunctionWithName:@"grid"]};
        pd.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
        pd.linkedFunctions.functions = @[functions[0], functions[1]];
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&error];
        if (!p) die(error.description.UTF8String);
        auto *fd = [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
        fd.functionCount = 2;
        id<MTLIntersectionFunctionTable> table = [p newIntersectionFunctionTableWithDescriptor:fd];
        for (int i = 0; i < 2; ++i) [table setFunction:[p functionHandleWithFunction:functions[i]] atIndex:i];
        [table setBuffer:buffer(balls) offset:0 atIndex:0];

        auto *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:side height:side mipmapped:NO];
        td.usage = MTLTextureUsageShaderWrite;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> image = [device newTextureWithDescriptor:td];
        id<MTLBuffer> out = [device newBufferWithLength:side * side * 4 options:0];
        double best = 1e9;
        std::vector<double> times;
        std::vector<double> cycles, clocks; // in millions, MHz
        for (int round = 0; round < (timing ? 160 : 5); ++round) {
            if (!cb) cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p];
            [e setTexture:image atIndex:0];
            [e setAccelerationStructure:scene atBufferIndex:0];
            [e setAccelerationStructure:hair atBufferIndex:1];
            [e setIntersectionFunctionTable:table atBufferIndex:2];
            for (id<MTLAccelerationStructure> part in parts) [e useResource:part usage:MTLResourceUsageRead];
            [e dispatchThreads:MTLSizeMake(side, side, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
            [cb commit];
            char state[1024];
            size_t length = sizeof state;
            double mhz = 0;
            if (timing && !sysctlbyname("debug.x1e_gpu_slumber_stats", state, &length, nullptr, 0))
                if (const char *p = strstr(state, "cur_mhz=")) mhz = atof(p + 8);
            [cb waitUntilCompleted];
            if (cb.error) die(cb.error.description.UTF8String);
            if (round >= 60) times.push_back(cb.GPUEndTime - cb.GPUStartTime), cycles.push_back(times.back() * mhz), clocks.push_back(mhz);
            best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
            cb = nil;
        }
        if (timing) {
            std::sort(times.begin(), times.end());
            std::sort(cycles.begin(), cycles.end());
            std::sort(clocks.begin(), clocks.end());
            printf("%s: median %.3f ms, best %.3f ms, median %.2f million cycles at %.0f to %.0f MHz\n", device.name.UTF8String,
                   times[times.size() / 2] * 1e3, times[0] * 1e3, cycles[cycles.size() / 2], clocks[0], clocks.back());
            return 0;
        }
        cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromTexture:image sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(side, side, 1)
                  toBuffer:out destinationOffset:0 destinationBytesPerRow:side * 4 destinationBytesPerImage:side * side * 4];
        [b endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        printf("%s: %.2f ms per frame of %lux%lu\n", device.name.UTF8String, best * 1e3, (unsigned long)side, (unsigned long)side);
        NSData *data = [NSData dataWithBytes:out.contents length:out.length];
        if (argc > 2 && !strcmp(argv[1], "write")) {
            if (![data writeToFile:@(argv[2]) atomically:YES]) die("cannot write the image");
        } else if (argc > 2) {
            NSData *other = [NSData dataWithContentsOfFile:@(argv[2])];
            if (other.length != data.length) die("no image to compare with");
            const uint8_t *x = (const uint8_t *)data.bytes, *y = (const uint8_t *)other.bytes;
            size_t off[4] = {};
            for (size_t i = 0; i < side * side; ++i) {
                int most = 0;
                for (int k = 0; k < 4; ++k) most = std::max(most, abs(x[4 * i + k] - y[4 * i + k]));
                ++off[most == 0 ? 0 : most <= 2 ? 1 : most <= 8 ? 2 : 3];
            }
            printf("equal %zu, off by up to 2: %zu, up to 8: %zu, more: %zu\n", off[0], off[1], off[2], off[3]);
            // Edges of shapes fall on one side or the other.
            if (off[3] > side * side / 500) die("the images differ");
        }
        printf("OK\n");
    }
}
