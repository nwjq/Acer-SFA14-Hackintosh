// SPDX-License-Identifier: MIT
// Acceleration structure objects, encoder and bindings, without intersecting:
// compute, fragment and tile shaders read the structure as plain memory and the
// CPU checks headers, geometry records, nodes and leaves of the X1EAccel.hpp
// layout against values computed here. Needs the
// X1E driver (the layout is private to it).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> dumpPso, dumpArgPso, writePso;
static id<MTLLibrary> library;
static int failures, checks;

static void report(const char *name, bool pass) {
    printf("%s %s\n", pass ? "PASS" : "FAIL", name);
    ++checks;
    failures += !pass;
}
#define EXPECT(condition) \
    do { \
        if (!(condition)) { \
            printf("  line %d: %s\n", __LINE__, #condition); \
            return false; \
        } \
    } while (0)

static const char *kSource = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void dump(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                 constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    dst[i] = i < n ? src[i] : 0;
}
struct Args { device const uint *structure; };
kernel void dumpArg(constant Args &a [[buffer(0)]], device uint *dst [[buffer(1)]],
                    constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    dst[i] = i < n ? a.structure[i] : 0;
}
// Triangle t has corners (t,0,z), (t+1,0,z), (t,1,z).
kernel void writeTriangles(device float *v [[buffer(0)]], constant float &z [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    uint t = i / 3, c = i % 3;
    v[3 * i] = float(t) + (c == 1);
    v[3 * i + 1] = c == 2;
    v[3 * i + 2] = z;
}
vertex float4 fullscreenVertex(uint i [[vertex_id]], device const uint *as [[buffer(0)]],
                               device uint *out [[buffer(1)]]) {
    if (i == 0) out[0] = as[9];
    return float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1);
}
fragment float4 fullscreenFragment(device const uint *as [[buffer(0)]]) {
    uint m = as[9];
    return float4((m & 255) / 255.0, ((m >> 8) & 255) / 255.0, ((m >> 16) & 255) / 255.0, (m >> 24) / 255.0);
}
kernel void tileRead(device const uint *as [[buffer(0)]], device uint *out [[buffer(1)]]) { out[0] = as[9]; }
)MSL";

// ---------------------------------------------------------------- helpers

static id<MTLBuffer> shared(size_t bytes) {
    return [dev newBufferWithLength:std::max<size_t>(bytes, 4) options:MTLResourceStorageModeShared];
}
template <class T> static id<MTLBuffer> bufferOf(const std::vector<T> &data) {
    id<MTLBuffer> b = shared(data.size() * sizeof(T));
    memcpy(b.contents, data.data(), data.size() * sizeof(T));
    return b;
}
static id<MTLBuffer> privateCopy(id<MTLBuffer> source) {
    id<MTLBuffer> b = [dev newBufferWithLength:source.length options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e copyFromBuffer:source sourceOffset:0 toBuffer:b destinationOffset:0 size:source.length];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return b;
}
static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return true;
    printf("  command buffer failed: %s\n", cb.error.localizedDescription.UTF8String);
    return false;
}
static void writeTriangles(id<MTLComputeCommandEncoder> e, id<MTLBuffer> vertices, NSUInteger triangles, float z) {
    [e setComputePipelineState:writePso];
    [e setBuffer:vertices offset:0 atIndex:0];
    [e setBytes:&z length:4 atIndex:1];
    [e dispatchThreads:MTLSizeMake(triangles * 3, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}
static std::vector<float> triangles(NSUInteger count, float z) {
    std::vector<float> v;
    for (NSUInteger t = 0; t < count; ++t)
        for (int c = 0; c < 3; ++c) {
            v.push_back(float(t) + (c == 1));
            v.push_back(c == 2);
            v.push_back(z);
        }
    return v;
}
// Copy the whole structure into a shared buffer with a shader.
static id<MTLBuffer> dumpInto(id<MTLComputeCommandEncoder> e, id<MTLAccelerationStructure> as) {
    id<MTLBuffer> out = shared(as.size);
    uint32_t words = uint32_t(as.size / 4);
    [e setComputePipelineState:dumpPso];
    [e setAccelerationStructure:as atBufferIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    [e setBytes:&words length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    return out;
}
static id<MTLBuffer> dumpInto(id<MTLCommandBuffer> cb, id<MTLAccelerationStructure> as) {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    id<MTLBuffer> out = dumpInto(e, as);
    [e endEncoding];
    return out;
}
static id<MTLBuffer> dumpNow(id<MTLAccelerationStructure> as) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBuffer> out = dumpInto(cb, as);
    return finish(cb) ? out : nil;
}
static void build(id<MTLCommandBuffer> cb, id<MTLAccelerationStructure> as, MTLAccelerationStructureDescriptor *d) {
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:as descriptor:d scratchBuffer:shared(16) scratchBufferOffset:0];
    [e endEncoding];
}
static id<MTLAccelerationStructure> built(MTLAccelerationStructureDescriptor *d) {
    id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithDescriptor:d];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    build(cb, as, d);
    return finish(cb) ? as : nil;
}
static MTLAccelerationStructureTriangleGeometryDescriptor *triangleGeometry(id<MTLBuffer> vertices, NSUInteger count) {
    auto g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = vertices;
    g.vertexStride = 12;
    g.triangleCount = count;
    g.opaque = YES;
    return g;
}
static MTLPrimitiveAccelerationStructureDescriptor *primitive(NSArray *geometries) {
    auto d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = geometries;
    return d;
}

// ---------------------------------------------------------------- reader

struct Box {
    float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    void add(float x, float y, float z) {
        const float p[3] = {x, y, z};
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], p[a]);
            hi[a] = std::max(hi[a], p[a]);
        }
    }
};
struct Leaf {
    float c[9];
    uint32_t flags;
};
struct Tree {
    const uint8_t *data = nullptr;
    size_t bytes = 0;
    std::map<std::pair<uint32_t, uint32_t>, Leaf> leaves;
    Box bounds;
    template <class T> T at(size_t offset) const {
        T v{};
        if (offset + sizeof(T) <= bytes) memcpy(&v, data + offset, sizeof(T));
        return v;
    }
    uint32_t u32(size_t o) const { return at<uint32_t>(o); }
    uint64_t u64(size_t o) const { return at<uint64_t>(o); }
    float f32(size_t o) const { return at<float>(o); }

    bool walk(uint32_t node, Box &box, uint32_t depth) {
        const size_t p = u32(72) + size_t(node) * 64;
        EXPECT(depth < 40 && node < u32(76) && p + 64 <= bytes);
        const uint32_t parent = u32(u32(72) - 4 - 4 * size_t(node));
        EXPECT((node == 0) == (parent == ~0u));
        if (u32(p + 60) & (1u << 25)) {
            Leaf leaf{};
            for (int i = 0; i < 9; ++i) leaf.c[i] = f32(p + 4 + 4 * i);
            leaf.flags = u32(p + 60);
            const int corners = leaf.flags & ((1u << 24) | (1u << 27)) ? 2 : 3;
            for (int c = 0; c < corners; ++c) box.add(leaf.c[3 * c], leaf.c[3 * c + 1], leaf.c[3 * c + 2]);
            EXPECT(leaves.emplace(std::make_pair(u32(p + 40), u32(p)), leaf).second);
            return true;
        }
        const uint32_t first = u32(p), count = at<uint8_t>(p + 61);
        EXPECT(count <= 8);
        for (uint32_t c = 0; c < count; ++c) {
            Box child;
            if (!walk(first + c, child, depth + 1)) return false;
            EXPECT(u32(u32(72) - 4 - 4 * size_t(first + c)) == node);
            for (int a = 0; a < 3; ++a) {
                const uint32_t high = uint32_t(at<uint16_t>(p + 4 + 2 * a)) << 16;
                float base;
                memcpy(&base, &high, 4);
                const double scale = std::ldexp(1.0, int(at<uint8_t>(p + 58 + a)) - 134);
                const double lo = base + at<uint8_t>(p + 10 + c * 6 + a) * scale;
                const double hi = base + at<uint8_t>(p + 10 + c * 6 + 3 + a) * scale;
                EXPECT(lo <= child.lo[a] && hi >= child.hi[a]);
                box.hi[a] = std::max(box.hi[a], child.hi[a]);
                box.lo[a] = std::min(box.lo[a], child.lo[a]);
            }
        }
        return true;
    }
    // Checks the header against the structure and collects the leaves.
    bool parse(id<MTLBuffer> dump, id<MTLAccelerationStructure> as, uint32_t type) {
        leaves.clear();
        bounds = Box{};
        EXPECT(dump);
        data = (const uint8_t *)dump.contents;
        bytes = dump.length;
        const uint64_t address = as.gpuResourceID._impl;
        EXPECT(u32(36) == 0x53414258u && u32(40) == 2 && u32(44) == type);
        EXPECT(u64(64) == address && u64(24) == address + u32(72));
        EXPECT(u64(56) == u64(48) && u64(56) <= bytes && u32(72) + 64ull * u32(76) == u64(56));
        if (!walk(0, bounds, 0)) return false;
        EXPECT(u32(96) == leaves.size());
        for (int a = 0; a < 3; ++a)
            EXPECT(leaves.empty() || (f32(4 * a) == bounds.lo[a] && f32(12 + 4 * a) == bounds.hi[a]));
        return true;
    }
    // Geometry 0 holds triangle t at (t,0,z), (t+1,0,z), (t,1,z).
    bool isStrip(NSUInteger count, float z) const {
        EXPECT(leaves.size() == count);
        const std::vector<float> v = triangles(count, z);
        for (uint32_t t = 0; t < count; ++t) {
            auto i = leaves.find({0, t});
            EXPECT(i != leaves.end() && !memcmp(i->second.c, &v[9 * t], 36));
        }
        return true;
    }
};
static bool strip(id<MTLBuffer> dump, id<MTLAccelerationStructure> as, NSUInteger count, float z) {
    Tree tree;
    return tree.parse(dump, as, 0) && tree.isStrip(count, z);
}

// ---------------------------------------------------------------- cases

static bool objects() {
    EXPECT(dev.supportsRaytracing && dev.supportsRaytracingFromRender);
    auto vertices = bufferOf(triangles(5, 1));
    auto d = primitive(@[ triangleGeometry(vertices, 5) ]);
    const MTLAccelerationStructureSizes sizes = [dev accelerationStructureSizesWithDescriptor:d];
    EXPECT(sizes.accelerationStructureSize >= 128 + 9 * 68 && sizes.buildScratchBufferSize > 0);
    id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithDescriptor:d];
    EXPECT(as && as.size == sizes.accelerationStructureSize && as.allocatedSize >= as.size);
    EXPECT(as.device == dev && as.storageMode == MTLStorageModePrivate && !as.heap);
    EXPECT(as.gpuResourceID._impl && !(as.gpuResourceID._impl & 63));
    as.label = @"one";
    EXPECT([as.label isEqualToString:@"one"]);
    id<MTLAccelerationStructure> small = [dev newAccelerationStructureWithSize:4096];
    EXPECT(small && small.size == 4096 && small.gpuResourceID._impl != as.gpuResourceID._impl);
    const MTLSizeAndAlign a = [dev heapAccelerationStructureSizeAndAlignWithSize:1000];
    const MTLSizeAndAlign b = [dev heapAccelerationStructureSizeAndAlignWithDescriptor:d];
    EXPECT(a.size >= 1000 && a.align >= 64 && b.size >= sizes.accelerationStructureSize);
    return true;
}

static bool basic() {
    auto vertices = bufferOf(triangles(37, 2));
    auto d = primitive(@[ triangleGeometry(vertices, 37) ]);
    id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithDescriptor:d];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    e.label = @"build";
    [e pushDebugGroup:@"group"];
    [e insertDebugSignpost:@"here"];
    [e buildAccelerationStructure:as descriptor:d scratchBuffer:shared(16) scratchBufferOffset:0];
    [e popDebugGroup];
    [e endEncoding];
    auto out = dumpInto(cb, as);
    EXPECT(finish(cb));
    return strip(out, as, 37, 2);
}

static bool geometries() {
    // Indexed uint16 triangles with offsets, a wide stride and a column-major transform.
    std::vector<float> v(8 + 4 * 8, 0.0f);
    const float quad[4][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
    for (int i = 0; i < 4; ++i) memcpy(&v[8 + 8 * i], quad[i], 12);
    std::vector<uint16_t> indices = {9, 9, 0, 1, 2, 0, 2, 3};
    std::vector<float> column = {1, 0, 0, 0, 1, 0, 0, 0, 1, 10, 20, 30};
    std::vector<uint32_t> data = {0, 111, 222, 0, 333, 0};
    auto g0 = triangleGeometry(bufferOf(v), 2);
    g0.vertexBufferOffset = 32;
    g0.vertexStride = 32;
    g0.indexBuffer = privateCopy(bufferOf(indices));
    g0.indexBufferOffset = 4;
    g0.indexType = MTLIndexTypeUInt16;
    g0.transformationMatrixBuffer = bufferOf(column);
    g0.primitiveDataBuffer = bufferOf(data);
    g0.primitiveDataBufferOffset = 4;
    g0.primitiveDataStride = 12;
    g0.primitiveDataElementSize = 8;
    g0.intersectionFunctionTableOffset = 3;
    g0.opaque = NO;
    // uint32 indices, Half4 vertices and a row-major transform.
    std::vector<uint16_t> half = {0x3c00, 0x4000, 0x4200, 0, 0x4000, 0x4000, 0x4200, 0, 0x3c00, 0x4400, 0x4200, 0};
    std::vector<uint32_t> wide = {0, 1, 2};
    std::vector<float> row = {2, 0, 0, 1, 0, 2, 0, 2, 0, 0, 2, 3};
    auto g1 = triangleGeometry(bufferOf(half), 1);
    g1.vertexFormat = MTLAttributeFormatHalf4;
    g1.vertexStride = 8;
    g1.indexBuffer = bufferOf(wide);
    g1.indexType = MTLIndexTypeUInt32;
    g1.transformationMatrixBuffer = bufferOf(row);
    g1.transformationMatrixLayout = MTLMatrixLayoutRowMajor;
    auto d = primitive(@[ g0, g1 ]);
    Tree tree;
    id<MTLAccelerationStructure> as = built(d);
    EXPECT(as);
    auto out = dumpNow(as);
    EXPECT(tree.parse(out, as, 0) && tree.u32(84) == 2 && tree.leaves.size() == 3);
    const float want0[9] = {10, 20, 30, 11, 20, 30, 11, 21, 30}, want1[9] = {10, 20, 30, 11, 21, 30, 10, 21, 30};
    const float want2[9] = {3, 6, 9, 5, 6, 9, 3, 10, 9};
    EXPECT(!memcmp(tree.leaves[{0, 0}].c, want0, 36) && !memcmp(tree.leaves[{0, 1}].c, want1, 36));
    EXPECT(!memcmp(tree.leaves[{1, 0}].c, want2, 36));
    EXPECT((tree.leaves[{0, 0}].flags & (1u << 26)) && !(tree.leaves[{1, 0}].flags & (1u << 26)));
    const size_t r0 = tree.u32(80), r1 = r0 + 32;
    EXPECT(tree.u32(r0) == 3 && !(tree.u32(r0 + 4) & 1) && tree.u32(r0 + 8) == 2 && tree.u32(r1 + 8) == 1);
    EXPECT(tree.u32(r1 + 4) & 1);
    const size_t at = tree.u32(r0 + 12), stride = tree.u32(r0 + 16);
    EXPECT(at && tree.u32(r0 + 20) == 8);
    EXPECT(tree.u32(at) == 111 && tree.u32(at + 4) == 222 && tree.u32(at + stride) == 333);
    return true;
}

static bool boxes() {
    std::vector<float> b(2 + 3 * 8, -1.0f);
    for (int i = 0; i < 3; ++i) {
        const float box[6] = {float(i * 2), 0, 0, float(i * 2 + 1), 1, 1};
        memcpy(&b[2 + 8 * i], box, 24);
    }
    auto g = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
    g.boundingBoxBuffer = bufferOf(b);
    g.boundingBoxBufferOffset = 8;
    g.boundingBoxStride = 32;
    g.boundingBoxCount = 3;
    g.intersectionFunctionTableOffset = 7;
    id<MTLAccelerationStructure> as = built(primitive(@[ g ]));
    EXPECT(as);
    Tree tree;
    auto out = dumpNow(as);
    EXPECT(tree.parse(out, as, 0) && tree.leaves.size() == 3 && tree.u32(tree.u32(80)) == 7);
    for (uint32_t i = 0; i < 3; ++i) {
        const Leaf &leaf = tree.leaves[{0, i}];
        EXPECT(!memcmp(leaf.c, &b[2 + 8 * i], 24) && (leaf.flags & (1u << 27)));
    }
    return true;
}

// The GPU produces the input just before the build, in the same command buffer.
static bool gpuInput(bool privateSource, bool throughBlit, NSUInteger count) {
    id<MTLBuffer> vertices = [dev newBufferWithLength:count * 36
                                              options:privateSource ? MTLResourceStorageModePrivate
                                                                    : MTLResourceStorageModeShared];
    id<MTLBuffer> scratch = throughBlit ? shared(count * 36) : nil;
    auto d = primitive(@[ triangleGeometry(vertices, count) ]);
    id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithDescriptor:d];
    for (int round = 1; round <= 3; ++round) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
        writeTriangles(c, throughBlit ? scratch : vertices, count, float(round));
        [c endEncoding];
        if (throughBlit) {
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            [b copyFromBuffer:scratch sourceOffset:0 toBuffer:vertices destinationOffset:0 size:count * 36];
            [b endEncoding];
        }
        build(cb, as, d);
        auto out = dumpInto(cb, as);
        EXPECT(finish(cb));
        EXPECT(strip(out, as, count, float(round)));
    }
    return true;
}

static bool refit() {
    const NSUInteger count = 61;
    id<MTLBuffer> vertices = [dev newBufferWithLength:count * 36 options:MTLResourceStorageModePrivate];
    std::vector<uint32_t> data(count);
    for (uint32_t i = 0; i < count; ++i) data[i] = 1000 + i;
    auto dataBuffer = bufferOf(data);
    auto g = triangleGeometry(vertices, count);
    g.primitiveDataBuffer = dataBuffer;
    g.primitiveDataStride = 4;
    g.primitiveDataElementSize = 4;
    auto d = primitive(@[ g ]);
    d.usage = MTLAccelerationStructureUsageRefit;
    id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithDescriptor:d];
    id<MTLAccelerationStructure> other = [dev newAccelerationStructureWithDescriptor:d];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    writeTriangles(c, vertices, count, 1);
    [c endEncoding];
    build(cb, as, d);
    auto before = dumpInto(cb, as);
    c = [cb computeCommandEncoder];
    writeTriangles(c, vertices, count, 5);
    [c endEncoding];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e refitAccelerationStructure:as descriptor:d destination:nil scratchBuffer:nil scratchBufferOffset:0];
    [e endEncoding];
    auto inPlace = dumpInto(cb, as);
    c = [cb computeCommandEncoder];
    writeTriangles(c, vertices, count, 9);
    [c endEncoding];
    e = [cb accelerationStructureCommandEncoder];
    [e refitAccelerationStructure:as descriptor:d destination:other scratchBuffer:nil scratchBufferOffset:0];
    [e endEncoding];
    auto outOther = dumpInto(cb, other), outOld = dumpInto(cb, as);
    EXPECT(finish(cb));
    EXPECT(strip(before, as, count, 1) && strip(inPlace, as, count, 5));
    EXPECT(strip(outOther, other, count, 9) && strip(outOld, as, count, 5));

    // Only the primitive data changes: coordinates stay, then only the vertices.
    for (uint32_t i = 0; i < count; ++i) ((uint32_t *)dataBuffer.contents)[i] = 2000 + i;
    cb = [queue commandBuffer];
    e = [cb accelerationStructureCommandEncoder];
    [e refitAccelerationStructure:as descriptor:d destination:nil scratchBuffer:nil scratchBufferOffset:0
                          options:MTLAccelerationStructureRefitOptionPerPrimitiveData];
    [e endEncoding];
    auto dataOnly = dumpInto(cb, as);
    EXPECT(finish(cb));
    Tree tree;
    EXPECT(tree.parse(dataOnly, as, 0) && tree.isStrip(count, 5));
    size_t at = tree.u32(tree.u32(80) + 12);
    EXPECT(tree.u32(at) == 2000 && tree.u32(at + 4 * 60) == 2060);
    for (uint32_t i = 0; i < count; ++i) ((uint32_t *)dataBuffer.contents)[i] = 3000 + i;
    cb = [queue commandBuffer];
    e = [cb accelerationStructureCommandEncoder];
    [e refitAccelerationStructure:as descriptor:d destination:other scratchBuffer:nil scratchBufferOffset:0
                          options:MTLAccelerationStructureRefitOptionVertexData];
    [e endEncoding];
    auto vertexOnly = dumpInto(cb, other);
    EXPECT(finish(cb));
    EXPECT(tree.parse(vertexOnly, other, 0) && tree.isStrip(count, 9));
    at = tree.u32(tree.u32(80) + 12);
    EXPECT(tree.u32(at) == 2000 && tree.u32(at + 4 * 60) == 2060);
    return true;
}

static bool compaction() {
    const NSUInteger count = 301;
    auto d = primitive(@[ triangleGeometry(bufferOf(triangles(count, 4)), count) ]);
    id<MTLBuffer> sizes = [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> read = shared(64);
    id<MTLAccelerationStructure> compact, copy;
    NSUInteger compacted = 0;
    @autoreleasepool {
        // Twice the bound, so that compaction has something to save.
        id<MTLAccelerationStructure> as = [dev
            newAccelerationStructureWithSize:2 * [dev accelerationStructureSizesWithDescriptor:d].accelerationStructureSize];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
        [e buildAccelerationStructure:as descriptor:d scratchBuffer:shared(16) scratchBufferOffset:0];
        [e writeCompactedAccelerationStructureSize:as toBuffer:sizes offset:4];
        [e writeCompactedAccelerationStructureSize:as toBuffer:sizes offset:16 sizeDataType:MTLDataTypeULong];
        [e endEncoding];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromBuffer:sizes sourceOffset:0 toBuffer:read destinationOffset:0 size:64];
        [b endEncoding];
        EXPECT(finish(cb));
        uint32_t narrow;
        uint64_t wide;
        memcpy(&narrow, (uint8_t *)read.contents + 4, 4);
        memcpy(&wide, (uint8_t *)read.contents + 16, 8);
        EXPECT(narrow && narrow == wide && narrow < as.size);
        compacted = narrow;
        compact = [dev newAccelerationStructureWithSize:compacted];
        copy = [dev newAccelerationStructureWithSize:as.size];
        cb = [queue commandBuffer];
        e = [cb accelerationStructureCommandEncoder];
        [e copyAndCompactAccelerationStructure:as toAccelerationStructure:compact];
        [e copyAccelerationStructure:as toAccelerationStructure:copy];
        [e endEncoding];
        [cb commit]; // the original goes away while the copy is pending
    }
    Tree tree;
    auto out = dumpNow(compact);
    EXPECT(tree.parse(out, compact, 0) && tree.isStrip(count, 4) && tree.u64(56) == compacted);
    // Churn the allocator: the released original must not be part of the copy.
    for (int i = 0; i < 32; ++i) EXPECT([dev newAccelerationStructureWithSize:compacted * 2]);
    auto again = dumpNow(compact), outCopy = dumpNow(copy);
    EXPECT(strip(again, compact, count, 4) && strip(outCopy, copy, count, 4));
    return true;
}

struct Instance {
    float matrix[4][3]; // columns
    uint32_t options, mask, table, index, userID;
};
struct Indirect {
    float matrix[4][3];
    uint32_t options, mask, table, userID;
    uint64_t structure;
};
static_assert(sizeof(Instance) == 68 && sizeof(Indirect) == 72);

// Instance i is scaled by (i + 1) and moved to x = 100 * i.
static void place(float m[4][3], int i) {
    memset(m, 0, 48);
    m[0][0] = m[1][1] = m[2][2] = float(i + 1);
    m[3][0] = float(100 * i);
}
static bool checkInstances(id<MTLBuffer> dump, id<MTLAccelerationStructure> tlas,
                           NSArray<id<MTLAccelerationStructure>> *blas, const std::vector<int> &which) {
    Tree tree;
    EXPECT(tree.parse(dump, tlas, 1) && tree.u32(92) == which.size());
    for (size_t i = 0; i < which.size(); ++i) {
        const size_t r = 128 + 128 * i;
        const float s = float(i + 1), x = float(100 * i);
        EXPECT(tree.u64(r) > blas[which[i]].gpuResourceID._impl);
        EXPECT(tree.u64(r) - tree.u32(r + 64) == blas[which[i]].gpuResourceID._impl);
        EXPECT(tree.u32(r + 8) == 0x1000000u + i && tree.u32(r + 68) == 0x81 && tree.u32(r + 72) == i);
        EXPECT(std::fabs(tree.f32(r + 16) - 1 / s) < 1e-6f && std::fabs(tree.f32(r + 16 + 12) + x / s) < 1e-4f);
        EXPECT(tree.f32(r + 80) == s && tree.f32(r + 80 + 12) == x);
        auto leaf = tree.leaves.find({0, uint32_t(i)});
        EXPECT(leaf != tree.leaves.end());
        // Object space is [0, n] x [0, 1] x {z}, z = 1 or 2.
        const float n = which[i] ? 3 : 2, z = float(which[i] + 1);
        const float lo[3] = {x, 0, z * s}, hi[3] = {x + n * s, s, z * s};
        for (int a = 0; a < 3; ++a) {
            EXPECT(leaf->second.c[a] <= lo[a] && lo[a] - leaf->second.c[a] < 0.01f);
            EXPECT(leaf->second.c[3 + a] >= hi[a] && leaf->second.c[3 + a] - hi[a] < 0.01f);
        }
        uint32_t cull;
        memcpy(&cull, &leaf->second.c[6], 4);
        EXPECT((cull >> 8) == 0x81);
    }
    return true;
}

static bool instances() {
    id<MTLAccelerationStructure> a = [dev newAccelerationStructureWithSize:4096],
                                 b = [dev newAccelerationStructureWithSize:4096];
    auto da = primitive(@[ triangleGeometry(bufferOf(triangles(2, 1)), 2) ]);
    auto db = primitive(@[ triangleGeometry(bufferOf(triangles(3, 2)), 3) ]);
    NSArray<id<MTLAccelerationStructure>> *blas = @[ a, b ];
    const std::vector<int> which = {1, 0, 1};
    std::vector<Instance> list(which.size());
    for (size_t i = 0; i < which.size(); ++i) {
        place(list[i].matrix, int(i));
        list[i].options = 0;
        list[i].mask = 0x81;
        list[i].table = uint32_t(i);
        list[i].index = uint32_t(which[i]);
        list[i].userID = 0x1000000u + uint32_t(i);
    }
    auto records = bufferOf(list);
    id<MTLBuffer> hidden = [dev newBufferWithLength:records.length options:MTLResourceStorageModePrivate];
    auto d = [MTLInstanceAccelerationStructureDescriptor descriptor];
    d.instancedAccelerationStructures = blas;
    d.instanceCount = which.size();
    d.instanceDescriptorBuffer = hidden;
    d.instanceDescriptorStride = sizeof(Instance);
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    id<MTLAccelerationStructure> tlas = [dev newAccelerationStructureWithDescriptor:d];
    EXPECT(tlas);
    // The GPU writes the instance descriptors, both levels build and are read in one command buffer.
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:records sourceOffset:0 toBuffer:hidden destinationOffset:0 size:records.length];
    [blit endEncoding];
    build(cb, a, da);
    build(cb, b, db);
    build(cb, tlas, d);
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c useResource:tlas usage:MTLResourceUsageRead];
    auto out = dumpInto(c, tlas);
    auto inner = dumpInto(c, b);
    [c endEncoding];
    EXPECT(finish(cb));
    EXPECT(checkInstances(out, tlas, blas, which) && strip(inner, b, 3, 2));
    // Refit with another assignment of primitive structures.
    ((Instance *)records.contents)[0].index = 0;
    d.instanceDescriptorBuffer = records;
    id<MTLAccelerationStructure> refitted = [dev newAccelerationStructureWithDescriptor:d];
    cb = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e refitAccelerationStructure:tlas descriptor:d destination:refitted scratchBuffer:nil scratchBufferOffset:0];
    [e endEncoding];
    auto out2 = dumpInto(cb, refitted);
    EXPECT(finish(cb));
    EXPECT(checkInstances(out2, refitted, blas, {0, 0, 1}));
    return true;
}

static bool indirectInstances() {
    auto da = primitive(@[ triangleGeometry(bufferOf(triangles(2, 1)), 2) ]);
    auto db = primitive(@[ triangleGeometry(bufferOf(triangles(3, 2)), 3) ]);
    id<MTLAccelerationStructure> a = built(da), b = built(db);
    EXPECT(a && b);
    NSArray<id<MTLAccelerationStructure>> *blas = @[ a, b ];
    const std::vector<int> which = {0, 1};
    std::vector<Indirect> list(4);
    for (size_t i = 0; i < 2; ++i) {
        place(list[i].matrix, int(i));
        list[i].mask = 0x81;
        list[i].table = uint32_t(i);
        list[i].userID = 0x1000000u + uint32_t(i);
        list[i].structure = blas[i].gpuResourceID._impl;
    }
    auto records = bufferOf(list);
    auto count = bufferOf(std::vector<uint32_t>{0, 2});
    id<MTLBuffer> hidden = [dev newBufferWithLength:8 options:MTLResourceStorageModePrivate];
    auto d = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
    d.instanceDescriptorBuffer = records;
    d.instanceDescriptorStride = sizeof(Indirect);
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    d.maxInstanceCount = 4;
    d.instanceCountBuffer = hidden;
    d.instanceCountBufferOffset = 4;
    id<MTLAccelerationStructure> tlas = [dev newAccelerationStructureWithDescriptor:d];
    EXPECT(tlas);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:count sourceOffset:0 toBuffer:hidden destinationOffset:0 size:8];
    [blit endEncoding];
    build(cb, tlas, d);
    auto out = dumpInto(cb, tlas);
    EXPECT(finish(cb));
    return checkInstances(out, tlas, blas, which);
}

static bool argumentBuffer() {
    auto d = primitive(@[ triangleGeometry(bufferOf(triangles(9, 3)), 9) ]);
    id<MTLAccelerationStructure> as = built(d);
    EXPECT(as);
    MTLArgumentDescriptor *argument = [MTLArgumentDescriptor argumentDescriptor];
    argument.dataType = MTLDataTypePrimitiveAccelerationStructure;
    argument.index = 0;
    id<MTLArgumentEncoder> encoder = [dev newArgumentEncoderWithArguments:@[ argument ]];
    EXPECT(encoder && encoder.encodedLength == 8);
    id<MTLBuffer> table = shared(8), manual = shared(8);
    [encoder setArgumentBuffer:table offset:0];
    [encoder setAccelerationStructure:as atIndex:0];
    const uint64_t handle = as.gpuResourceID._impl;
    memcpy(manual.contents, &handle, 8);
    EXPECT(!memcmp(table.contents, manual.contents, 8));
    for (id<MTLBuffer> arguments in @[ table, manual ]) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
        id<MTLBuffer> out = shared(as.size);
        uint32_t words = uint32_t(as.size / 4);
        [c setComputePipelineState:dumpArgPso];
        [c setBuffer:arguments offset:0 atIndex:0];
        [c setBuffer:out offset:0 atIndex:1];
        [c setBytes:&words length:4 atIndex:2];
        [c useResource:as usage:MTLResourceUsageRead];
        [c dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [c endEncoding];
        EXPECT(finish(cb));
        EXPECT(strip(out, as, 9, 3));
    }
    return true;
}

static bool heaps() {
    auto d = primitive(@[ triangleGeometry(bufferOf(triangles(12, 6)), 12) ]);
    const MTLSizeAndAlign need = [dev heapAccelerationStructureSizeAndAlignWithDescriptor:d];
    MTLHeapDescriptor *descriptor = [MTLHeapDescriptor new];
    descriptor.size = need.size * 4 + 65536;
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.type = MTLHeapTypeAutomatic;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:descriptor];
    EXPECT(heap);
    id<MTLAccelerationStructure> a = [heap newAccelerationStructureWithDescriptor:d];
    id<MTLAccelerationStructure> b = [heap newAccelerationStructureWithSize:need.size];
    EXPECT(a && b && a.heap == heap && b.heap == heap && a.gpuResourceID._impl != b.gpuResourceID._impl);
    EXPECT(heap.usedSize >= a.size + b.size);
    MTLHeapDescriptor *placed = [descriptor copy];
    placed.type = MTLHeapTypePlacement;
    id<MTLHeap> fixed = [dev newHeapWithDescriptor:placed];
    id<MTLAccelerationStructure> at = [fixed newAccelerationStructureWithSize:need.size offset:need.align * 16];
    EXPECT(at && at.heapOffset == need.align * 16);
    // The instance structure lives outside the heap of the structure it points at, and the reverse.
    Instance one{};
    place(one.matrix, 0);
    one.mask = 0x81;
    one.userID = 0x1000000u;
    auto t = [MTLInstanceAccelerationStructureDescriptor descriptor];
    t.instancedAccelerationStructures = @[ a ];
    t.instanceCount = 1;
    t.instanceDescriptorBuffer = bufferOf(std::vector<Instance>{one});
    t.instanceDescriptorStride = sizeof(Instance);
    t.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    id<MTLAccelerationStructure> tlas = [fixed newAccelerationStructureWithDescriptor:t offset:0];
    EXPECT(tlas);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    build(cb, a, d);
    build(cb, b, d);
    build(cb, at, d);
    build(cb, tlas, t);
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c useHeap:heap];
    [c useHeap:fixed];
    auto outA = dumpInto(c, a), outB = dumpInto(c, b), outAt = dumpInto(c, at);
    [c endEncoding];
    EXPECT(finish(cb));
    EXPECT(strip(outA, a, 12, 6) && strip(outB, b, 12, 6) && strip(outAt, at, 12, 6));
    MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
    id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:rsd error:nil];
    [set addAllocation:tlas];
    [set commit];
    cb = [queue commandBuffer];
    [cb useResidencySet:set];
    auto outT = dumpInto(cb, tlas);
    EXPECT(finish(cb));
    Tree tree;
    EXPECT(tree.parse(outT, tlas, 1) && tree.leaves.size() == 1);
    return true;
}

static bool rendering() {
    id<MTLAccelerationStructure> as = built(primitive(@[ triangleGeometry(bufferOf(triangles(1, 0)), 1) ]));
    EXPECT(as);
    NSError *error = nil;
    MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = [library newFunctionWithName:@"fullscreenVertex"];
    p.fragmentFunction = [library newFunctionWithName:@"fullscreenFragment"];
    p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:p error:&error];
    MTLTileRenderPipelineDescriptor *t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [library newFunctionWithName:@"tileRead"];
    t.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> tile = [dev newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil
                                                                              error:&error];
    EXPECT(pso && tile);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:32
                                                                                 height:32
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> target = [dev newTextureWithDescriptor:td];
    for (int parallel = 0; parallel < 2; ++parallel) {
        id<MTLBuffer> fromVertex = shared(4), fromTile = shared(4), pixels = shared(32 * 32 * 4);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.tileWidth = pass.tileHeight = 32;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLParallelRenderCommandEncoder> group = parallel ? [cb parallelRenderCommandEncoderWithDescriptor:pass] : nil;
        id<MTLRenderCommandEncoder> r = parallel ? [group renderCommandEncoder]
                                                 : [cb renderCommandEncoderWithDescriptor:pass];
        [r setRenderPipelineState:pso];
        [r setVertexAccelerationStructure:as atBufferIndex:0];
        [r setVertexBuffer:fromVertex offset:0 atIndex:1];
        [r setFragmentAccelerationStructure:as atBufferIndex:0];
        [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (!parallel) {
            [r setRenderPipelineState:tile];
            [r setTileAccelerationStructure:as atBufferIndex:0];
            [r setTileBuffer:fromTile offset:0 atIndex:1];
            [r dispatchThreadsPerTile:MTLSizeMake(1, 1, 1)];
        }
        [r endEncoding];
        [group endEncoding];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(32, 32, 1) toBuffer:pixels destinationOffset:0
            destinationBytesPerRow:128 destinationBytesPerImage:4096];
        [b endEncoding];
        EXPECT(finish(cb));
        const uint32_t magic = 0x53414258u;
        EXPECT(*(uint32_t *)fromVertex.contents == magic);
        EXPECT(((uint32_t *)pixels.contents)[17 * 32 + 5] == magic);
        if (!parallel) EXPECT(*(uint32_t *)fromTile.contents == magic);
    }
    return true;
}

static bool ordering() {
    const NSUInteger count = 40;
    id<MTLBuffer> vertices = [dev newBufferWithLength:count * 36 options:MTLResourceStorageModePrivate];
    auto d = primitive(@[ triangleGeometry(vertices, count) ]);
    d.usage = MTLAccelerationStructureUsageRefit;
    id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithDescriptor:d];
    id<MTLFence> fence = [dev newFence];
    NSMutableArray<id<MTLBuffer>> *outs = [NSMutableArray array];
    NSMutableArray<id<MTLCommandBuffer>> *buffers = [NSMutableArray array];
    for (int i = 0; i < 12; ++i) {
        id<MTLCommandBuffer> write = [queue commandBuffer];
        id<MTLComputeCommandEncoder> c = [write computeCommandEncoder];
        writeTriangles(c, vertices, count, float(i));
        [c endEncoding];
        [write commit];
        id<MTLCommandBuffer> make = [queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> e = [make accelerationStructureCommandEncoder];
        if (i % 4 == 0)
            [e buildAccelerationStructure:as descriptor:d scratchBuffer:shared(16) scratchBufferOffset:0];
        else
            [e refitAccelerationStructure:as descriptor:d destination:as scratchBuffer:nil scratchBufferOffset:0];
        [e updateFence:fence];
        [e endEncoding];
        [make commit];
        id<MTLCommandBuffer> read = [queue commandBuffer];
        c = [read computeCommandEncoder];
        [c waitForFence:fence];
        [outs addObject:dumpInto(c, as)];
        [c endEncoding];
        [read commit];
        [buffers addObject:make];
        [buffers addObject:read];
    }
    for (id<MTLCommandBuffer> cb in buffers) {
        [cb waitUntilCompleted];
        EXPECT(cb.status == MTLCommandBufferStatusCompleted);
    }
    for (int i = 0; i < 12; ++i) EXPECT(strip(outs[i], as, count, float(i)));
    // Several encoders and builds of different inputs in one command buffer.
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    [outs removeAllObjects];
    for (int i = 0; i < 4; ++i) {
        id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
        writeTriangles(c, vertices, count, float(20 + i));
        [c endEncoding];
        build(cb, as, d);
        [outs addObject:dumpInto(cb, as)];
    }
    EXPECT(finish(cb));
    for (int i = 0; i < 4; ++i) EXPECT(strip(outs[i], as, count, float(20 + i)));
    return true;
}

static bool churn() {
    auto d = primitive(@[ triangleGeometry(bufferOf(triangles(1, 8)), 1) ]);
    for (int round = 0; round < 8; ++round) {
        @autoreleasepool {
            NSMutableArray *all = [NSMutableArray array];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
            for (int i = 0; i < 500; ++i) {
                id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithDescriptor:d];
                EXPECT(as);
                [e buildAccelerationStructure:as descriptor:d scratchBuffer:shared(16) scratchBufferOffset:0];
                [all addObject:as];
            }
            [e endEncoding];
            auto first = dumpInto(cb, all.firstObject), last = dumpInto(cb, all.lastObject);
            EXPECT(finish(cb));
            EXPECT(strip(first, all.firstObject, 1, 8) && strip(last, all.lastObject, 1, 8));
        }
    }
    // Released right after encoding: the command buffer keeps what it needs.
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    @autoreleasepool {
        id<MTLAccelerationStructure> a = [dev newAccelerationStructureWithDescriptor:d];
        id<MTLAccelerationStructure> b = [dev newAccelerationStructureWithDescriptor:d];
        build(cb, a, d);
        id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
        [e copyAccelerationStructure:a toAccelerationStructure:b];
        [e endEncoding];
    }
    EXPECT(finish(cb));
    return true;
}

static bool counters() {
    id<MTLCounterSet> set = nil;
    for (id<MTLCounterSet> s in dev.counterSets)
        if ([s.name isEqualToString:MTLCommonCounterSetTimestamp]) set = s;
    if (!set || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return true;
    MTLCounterSampleBufferDescriptor *descriptor = [MTLCounterSampleBufferDescriptor new];
    descriptor.counterSet = set;
    descriptor.sampleCount = 2;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLCounterSampleBuffer> samples = [dev newCounterSampleBufferWithDescriptor:descriptor error:nil];
    EXPECT(samples);
    auto pass = [MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor];
    pass.sampleBufferAttachments[0].sampleBuffer = samples;
    pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
    pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
    auto d = primitive(@[ triangleGeometry(bufferOf(triangles(2000, 1)), 2000) ]);
    id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithDescriptor:d];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoderWithDescriptor:pass];
    [e buildAccelerationStructure:as descriptor:d scratchBuffer:shared(16) scratchBufferOffset:0];
    [e endEncoding];
    EXPECT(finish(cb));
    NSData *data = [samples resolveCounterRange:NSMakeRange(0, 2)];
    EXPECT(data.length >= 16);
    const uint64_t *t = (const uint64_t *)data.bytes;
    EXPECT(t[0] && t[1] > t[0]);
    return true;
}

// Unsupported input is refused with a message; nothing crashes or succeeds silently.
static bool failsToEncode(void (^encode)(id<MTLAccelerationStructureCommandEncoder>)) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    encode(e);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    printf("  refused: %s\n", cb.error.localizedDescription.UTF8String);
    return cb.status == MTLCommandBufferStatusError && cb.error;
}

static bool unsupported() {
    auto vertices = bufferOf(triangles(4, 1));
    auto good = primitive(@[ triangleGeometry(vertices, 4) ]);
    // Linear segments have two control points, and a moving geometry as many keys as the structure.
    auto curve = [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
    curve.curveBasis = MTLCurveBasisLinear;
    curve.segmentControlPointCount = 3;
    curve.segmentCount = 1;
    auto keys = [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
    keys.vertexBuffers = @[ [MTLMotionKeyframeData data], [MTLMotionKeyframeData data] ];
    keys.triangleCount = 1;
    auto moving = primitive(@[ keys ]);
    moving.motionKeyframeCount = 3;
    auto components = [MTLInstanceAccelerationStructureDescriptor descriptor];
    components.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
    components.motionTransformType = MTLTransformTypeComponent;
    components.instanceCount = components.motionTransformCount = 1;
    for (MTLAccelerationStructureDescriptor *d in @[ primitive(@[ curve ]), moving, components ]) {
        EXPECT([dev accelerationStructureSizesWithDescriptor:d].accelerationStructureSize == 0);
        EXPECT(![dev newAccelerationStructureWithDescriptor:d]);
        id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithSize:65536];
        EXPECT(failsToEncode(^(id<MTLAccelerationStructureCommandEncoder> e) {
            [e buildAccelerationStructure:as descriptor:d scratchBuffer:shared(16) scratchBufferOffset:0];
        }));
    }
    id<MTLAccelerationStructure> ok = built(good), tiny = [dev newAccelerationStructureWithSize:192],
                                 never = [dev newAccelerationStructureWithSize:4096],
                                 other = [dev newAccelerationStructureWithSize:4096];
    EXPECT(ok && tiny && never && other);
    EXPECT(failsToEncode(^(id<MTLAccelerationStructureCommandEncoder> e) {
        [e buildAccelerationStructure:tiny descriptor:good scratchBuffer:shared(16) scratchBufferOffset:0];
    }));
    auto more = primitive(@[ triangleGeometry(vertices, 3) ]);
    EXPECT(failsToEncode(^(id<MTLAccelerationStructureCommandEncoder> e) {
        [e refitAccelerationStructure:ok descriptor:more destination:nil scratchBuffer:nil scratchBufferOffset:0];
    }));
    EXPECT(failsToEncode(^(id<MTLAccelerationStructureCommandEncoder> e) {
        [e copyAccelerationStructure:never toAccelerationStructure:other];
    }));
    EXPECT(failsToEncode(^(id<MTLAccelerationStructureCommandEncoder> e) {
        [e writeCompactedAccelerationStructureSize:never toBuffer:shared(8) offset:0];
    }));
    auto outOfRange = primitive(@[ triangleGeometry(vertices, 400) ]);
    EXPECT(failsToEncode(^(id<MTLAccelerationStructureCommandEncoder> e) {
        [e buildAccelerationStructure:other descriptor:outOfRange scratchBuffer:shared(16) scratchBufferOffset:0];
    }));
    Instance one{};
    place(one.matrix, 0);
    one.mask = 0xff;
    auto level1 = [MTLInstanceAccelerationStructureDescriptor descriptor];
    level1.instancedAccelerationStructures = @[ ok ];
    level1.instanceCount = 1;
    level1.instanceDescriptorBuffer = bufferOf(std::vector<Instance>{one});
    level1.instanceDescriptorStride = sizeof(Instance);
    level1.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    id<MTLAccelerationStructure> tlas = built(level1);
    EXPECT(tlas);
    MTLInstanceAccelerationStructureDescriptor *level2 = [level1 copy];
    level2.instancedAccelerationStructures = @[ never ]; // not built
    EXPECT(failsToEncode(^(id<MTLAccelerationStructureCommandEncoder> e) {
        [e buildAccelerationStructure:other descriptor:level2 scratchBuffer:shared(16) scratchBufferOffset:0];
    }));
    // A structure whose build failed is an empty tree, and the queue still works.
    Tree tree;
    auto out = dumpNow(other);
    EXPECT(out);
    tree.data = (const uint8_t *)out.contents;
    tree.bytes = out.length;
    EXPECT(tree.u32(36) == 0 && tree.u64(24) == other.gpuResourceID._impl + tree.u32(72));
    EXPECT(tree.u32(76) == 1 && tree.at<uint8_t>(tree.u32(72) + 61) == 0);
    auto after = dumpNow(ok);
    EXPECT(strip(after, ok, 4, 1));
    return true;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        printf("device %s\n", dev.name.UTF8String);
        if (![dev.name containsString:@"Snapdragon"]) {
            printf("SKIP raytracing_objects: it reads the X1E structure layout\n");
            return 0;
        }
        queue = [dev newCommandQueue];
        NSError *error = nil;
        library = [dev newLibraryWithSource:@(kSource) options:nil error:&error];
        if (!library) {
            printf("FAIL library: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        auto pipeline = [&](NSString *name) {
            return [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
        };
        dumpPso = pipeline(@"dump");
        dumpArgPso = pipeline(@"dumpArg");
        writePso = pipeline(@"writeTriangles");
        if (!dumpPso || !dumpArgPso || !writePso) {
            printf("FAIL pipelines: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        struct {
            const char *name;
            bool (*run)();
        } const cases[] = {
            {"objects and sizes", objects},
            {"build then read in one command buffer", basic},
            {"geometries, indices, transforms, data", geometries},
            {"bounding boxes", boxes},
            {"GPU-written shared vertices", [] { return gpuInput(false, false, 50); }},
            {"GPU-written private vertices", [] { return gpuInput(true, false, 700); }},
            {"blit-written private vertices", [] { return gpuInput(true, true, 3000); }},
            {"refit in place, to another, partial options", refit},
            {"compacted size, compact, copy, release", compaction},
            {"instances, private descriptors, refit", instances},
            {"indirect instances", indirectInstances},
            {"argument buffers", argumentBuffer},
            {"heaps and residency", heaps},
            {"vertex, fragment, tile, parallel bindings", rendering},
            {"ordering across encoders and command buffers", ordering},
            {"many small structures", churn},
            {"counter samples", counters},
            {"unsupported input", unsupported},
        };
        for (const auto &c : cases) {
            @autoreleasepool {
                report(c.name, c.run());
            }
        }
        printf("raytracing_objects failures=%d/%d\n", failures, checks);
        return failures ? 1 : 0;
    }
}
