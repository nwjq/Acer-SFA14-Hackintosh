// SPDX-License-Identifier: MIT
// Vertex functions encode draws into an indirect command buffer, the way a
// WebGPU implementation validates indirect draws inside render bundles: the
// handle sits in an argument buffer next to a device pointer, the host records
// pipeline and bindings for each slot, and the GPU adds only the draw.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <algorithm>

static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Box {
    device uint *flag [[id(0)]];
    command_buffer list [[id(1)]];
};
// vertex function, one point per command. slot = {index, topology, first index}.
vertex void plain(device const MTLDrawPrimitivesIndirectArguments &a [[buffer(0)]],
                  device Box *box [[buffer(1)]], const constant uint *slot [[buffer(2)]]) {
    render_command cmd(box->list, slot[0]);
    cmd.draw_primitives(primitive_type(slot[1]), a.vertexStart, a.vertexCount, a.instanceCount,
                        a.baseInstance);
}
vertex void wide(device const MTLDrawIndexedPrimitivesIndirectArguments &a [[buffer(0)]],
                 device Box *box [[buffer(1)]], device uint *indices [[buffer(2)]],
                 const constant uint *slot [[buffer(3)]]) {
    render_command cmd(box->list, slot[0]);
    device uint *first = indices + slot[2] + a.indexStart;
    cmd.draw_indexed_primitives(primitive_type(slot[1]), a.indexCount, first, a.instanceCount,
                                a.baseVertex, a.baseInstance);
}
vertex void narrow(device const MTLDrawIndexedPrimitivesIndirectArguments &a [[buffer(0)]],
                   device Box *box [[buffer(1)]], device ushort *indices [[buffer(2)]],
                   const constant uint *slot [[buffer(3)]]) {
    render_command cmd(box->list, slot[0]);
    device ushort *first = indices + slot[2] + a.indexStart;
    cmd.draw_indexed_primitives(primitive_type(slot[1]), a.indexCount, first, a.instanceCount,
                                a.baseVertex, a.baseInstance);
}
// One vertex per index. An index past the limit empties the command.
struct Check {
    uint64_t command;
    uint32_t limit, last;
    device uint *indices;
    uint32_t instances;
    primitive_type topology;
};
struct ShortCheck {
    uint64_t command;
    uint32_t limit, last;
    device ushort *indices;
    uint32_t instances;
    primitive_type topology;
};
vertex void check(device const Check *c [[buffer(0)]], device Box *box [[buffer(1)]],
                  uint id [[vertex_id]]) {
    device const Check &d = *c;
    if (addsat(d.indices[min(d.last, id)], 0u) >= d.limit) {
        *box->flag = 1;
        render_command cmd(box->list, d.command);
        cmd.draw_indexed_primitives(d.topology, 0u, d.indices, d.instances, 0, 0);
    }
}
vertex void shortCheck(device const ShortCheck *c [[buffer(0)]], device Box *box [[buffer(1)]],
                       uint id [[vertex_id]]) {
    device const ShortCheck &d = *c;
    if (uint(d.indices[min(d.last, id)]) >= d.limit) {
        *box->flag = 1;
        render_command cmd(box->list, d.command);
        cmd.draw_indexed_primitives(d.topology, 0u, d.indices, d.instances, 0, 0);
    }
}
vertex void clearOne(device Box *box [[buffer(1)]], const constant uint *slot [[buffer(2)]],
                     uint id [[vertex_id]]) {
    if (id == slot[1]) {
        render_command cmd(box->list, slot[0]);
        cmd.reset();
    }
}
// The argument clamp that runs before the draw is encoded uses madsat.
template <typename T> struct Triple { T a, b, c; };
vertex void saturate32(device const Triple<uint> *in [[buffer(0)]], device uint *out [[buffer(1)]],
                       uint id [[vertex_id]]) {
    Triple<uint> t = in[id];
    out[id * 2] = madsat(t.a, t.b, t.c);
    out[id * 2 + 1] = uint(madsat(int(t.a), int(t.b), int(t.c)));
}
vertex void saturate16(device const Triple<uint> *in [[buffer(0)]], device uint *out [[buffer(1)]],
                       uint id [[vertex_id]]) {
    Triple<uint> t = in[id];
    out[id * 2] = uint(madsat(ushort(t.a), ushort(t.b), ushort(t.c))) |
                  uint(ushort(madsat(short(t.a), short(t.b), short(t.c)))) << 16;
    uint2 v = madsat(uint2(t.a, t.b), uint2(t.b, t.c), uint2(t.c, t.a));
    out[id * 2 + 1] = v.x ^ v.y;
}
struct Point { float4 position [[position]]; float size [[point_size]]; };
vertex Point point(uint v [[vertex_id]], uint i [[instance_id]], device uint *out [[buffer(0)]],
                   constant uint &row [[buffer(1)]]) {
    out[row * 64 + (i % 4) * 16 + v % 16] = 1000 * (row + 1) + 100 * i + v;
    return {float4((float(v % 16) + 0.5f) / 8 - 1, 1 - (float(row * 4 + i % 4) + 0.5f) / 16, 0.5f, 1), 1};
}
fragment float4 tint(constant float4 &c [[buffer(0)]]) { return c; }
)";

constexpr unsigned slots = 5;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static id<MTLRenderPipelineState> shown;
static NSMutableDictionary<NSString *, id<MTLRenderPipelineState>> *encoders;

struct CheckData {
    uint64_t command;
    uint32_t limit, last;
    uint64_t indices;
    uint32_t instances, topology;
};
struct Draw {
    uint32_t count, instances, start;
    int32_t baseVertex;
    uint32_t baseInstance;
};

static id<MTLBuffer> shared(NSUInteger length) {
    id<MTLBuffer> b = [dev newBufferWithLength:length options:MTLResourceStorageModeShared];
    memset(b.contents, 0, length);
    return b;
}
static bool setup() {
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
    NSError *error = nil;
    library = [dev newLibraryWithSource:source options:nil error:&error];
    if (!library) {
        NSLog(@"MSL %@", error);
        return false;
    }
    encoders = [NSMutableDictionary new];
    bool ok = true;
    for (NSString *name in @[ @"plain", @"wide", @"narrow", @"check", @"shortCheck", @"clearOne" ]) {
        auto d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [library newFunctionWithName:name];
        d.rasterizationEnabled = NO;
        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&error];
        if (!p) {
            printf("pipeline %s failed: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
            ok = false;
        } else
            encoders[name] = p;
    }
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"point"];
    d.fragmentFunction = [library newFunctionWithName:@"tint"];
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.supportIndirectCommandBuffers = YES;
    shown = [dev newRenderPipelineStateWithDescriptor:d error:&error];
    if (!shown) {
        NSLog(@"point %@", error);
        ok = false;
    }
    return ok;
}

enum Kind { Plain, Wide, Narrow };
// splitPass selects how the encoding draws are ordered before the execute:
// a second render encoder, or a vertex barrier inside one encoder.
static bool test(Kind kind, bool splitPass) {
    auto d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = kind == Plain ? MTLIndirectCommandTypeDraw : MTLIndirectCommandTypeDrawIndexed;
    d.inheritBuffers = NO;
    d.inheritPipelineState = NO;
    d.maxVertexBufferBindCount = 4;
    d.maxFragmentBufferBindCount = 4;
    id<MTLIndirectCommandBuffer> list = [dev newIndirectCommandBufferWithDescriptor:d
                                                                   maxCommandCount:slots
                                                                           options:0];
    if (!list)
        return false;
    auto out = shared(slots * 64 * 4);
    id<MTLBuffer> rows[slots], colors[slots];
    for (unsigned s = 0; s < slots; ++s) {
        rows[s] = shared(16);
        *(uint32_t *)rows[s].contents = s;
        colors[s] = shared(16);
        const float c[4] = {s / 4.f, 1 - s / 4.f, 1, 1};
        memcpy(colors[s].contents, c, sizeof(c));
        id<MTLIndirectRenderCommand> command = [list indirectRenderCommandAtIndex:s];
        [command setRenderPipelineState:shown];
        [command setVertexBuffer:out offset:0 atIndex:0];
        [command setVertexBuffer:rows[s] offset:0 atIndex:1];
        [command setFragmentBuffer:colors[s] offset:0 atIndex:0];
    }
    NSString *name = kind == Plain ? @"plain" : kind == Wide ? @"wide" : @"narrow";
    id<MTLArgumentEncoder> arguments =
        [[library newFunctionWithName:name] newArgumentEncoderWithBufferIndex:1];
    if (!arguments || !arguments.encodedLength) {
        puts("no argument encoder");
        return false;
    }
    auto box = shared(arguments.encodedLength), flag = shared(16);
    [arguments setArgumentBuffer:box offset:0];
    [arguments setBuffer:flag offset:0 atIndex:0];
    [arguments setIndirectCommandBuffer:list atIndex:1];

    // Indices 0..15 after a four element gap. Element 9 is replaced below.
    auto indices = shared(64 * 4);
    auto put = [&](unsigned i, uint32_t v) {
        if (kind == Narrow)
            ((uint16_t *)indices.contents)[i] = uint16_t(v);
        else
            ((uint32_t *)indices.contents)[i] = v;
    };
    for (unsigned i = 0; i < 32; ++i)
        put(i, i < 4 ? 15 : (i - 4) % 16);
    const uint32_t indexSize = kind == Narrow ? 2 : 4;
    const uint32_t bufferOffset = 2 * indexSize;

    auto args = shared(slots * 32), checks = shared(slots * 256);
    bool good = true;
    Draw draws[slots] = {};
    // The last slot is a direct draw the host records, next to the GPU ones.
    // In indexed lists the bounds check empties it in round 0, for good.
    const unsigned direct = slots - 1;
    draws[direct] = {7, 2, 5, kind == Plain ? 0 : 2, 0};
    if (kind == Plain)
        [[list indirectRenderCommandAtIndex:direct] drawPrimitives:MTLPrimitiveTypePoint
                                                       vertexStart:draws[direct].start
                                                       vertexCount:draws[direct].count
                                                     instanceCount:draws[direct].instances
                                                      baseInstance:draws[direct].baseInstance];
    else
        [[list indirectRenderCommandAtIndex:direct]
            drawIndexedPrimitives:MTLPrimitiveTypePoint
                       indexCount:draws[direct].count
                        indexType:kind == Narrow ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32
                      indexBuffer:indices
                indexBufferOffset:bufferOffset + draws[direct].start * indexSize
                    instanceCount:draws[direct].instances
                       baseVertex:draws[direct].baseVertex
                     baseInstance:draws[direct].baseInstance];
    // Round 1 has new arguments, round 2 runs the stored commands again.
    for (unsigned round = 0; round < 3; ++round) {
        const bool encode = round != 2;
        if (encode)
            for (unsigned s = 0; s < direct; ++s) {
                draws[s] = {3 + s + round, 1 + s % 3, 1 + s, kind == Plain ? 0 : int32_t(s % 3) - 1,
                            s % 2 + round};
                if (kind != Plain)
                    draws[s].baseVertex = 1 + int32_t(s % 3);
                auto p = (uint32_t *)((uint8_t *)args.contents + s * 32);
                p[0] = draws[s].count;
                p[1] = draws[s].instances;
                p[2] = draws[s].start;
                p[3] = kind == Plain ? draws[s].baseInstance : uint32_t(draws[s].baseVertex);
                p[4] = draws[s].baseInstance;
            }
        // Slot 3 is emptied by a conditional reset in every encoding round.
        if (kind != Plain) {
            const unsigned at = 2 + draws[direct].start + 1;
            put(at, round == 0 ? 40 : (at - 4) % 16);
        }
        memset(out.contents, 0xcd, out.length);
        *(uint32_t *)flag.contents = 0;

        auto texture = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                          width:16
                                                                         height:32
                                                                      mipmapped:NO];
        texture.usage = MTLTextureUsageRenderTarget;
        texture.storageMode = MTLStorageModeShared;
        id<MTLTexture> target = [dev newTextureWithDescriptor:texture];
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto cb = [queue commandBuffer];
        auto e = [cb renderCommandEncoderWithDescriptor:pass];
        if (encode) {
            auto run = [&](NSString *which, id<MTLBuffer> source, NSUInteger offset, const uint32_t *slot,
                           MTLPrimitiveType type, NSUInteger vertices) {
                [e setRenderPipelineState:encoders[which]];
                if (source)
                    [e setVertexBuffer:source offset:offset atIndex:0];
                [e setVertexBuffer:box offset:0 atIndex:1];
                if ([which isEqualToString:@"wide"] || [which isEqualToString:@"narrow"]) {
                    [e setVertexBuffer:indices offset:0 atIndex:2];
                    [e setVertexBytes:slot length:12 atIndex:3];
                    [e useResource:indices usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                } else if (slot)
                    [e setVertexBytes:slot length:8 atIndex:2];
                [e useResource:list
                         usage:MTLResourceUsageRead | MTLResourceUsageWrite
                        stages:MTLRenderStageVertex];
                [e useResource:flag usage:MTLResourceUsageWrite stages:MTLRenderStageVertex];
                [e drawPrimitives:type vertexStart:0 vertexCount:vertices];
            };
            for (unsigned s = 0; s < direct; ++s) {
                const uint32_t slot[] = {s, MTLPrimitiveTypePoint, bufferOffset / indexSize};
                run(name, args, s * 32, slot, MTLPrimitiveTypePoint, 1);
            }
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers
                          afterStages:MTLRenderStageVertex
                         beforeStages:MTLRenderStageVertex];
            if (kind != Plain) {
                const unsigned s = direct;
                const CheckData data = {s, 32, 63,
                                        indices.gpuAddress + bufferOffset + draws[s].start * indexSize,
                                        draws[s].instances, MTLPrimitiveTypePoint};
                memcpy((uint8_t *)checks.contents + s * 256, &data, sizeof(data));
                run(kind == Narrow ? @"shortCheck" : @"check", checks, s * 256, nullptr,
                    MTLPrimitiveTypePoint, draws[s].count);
            }
            const uint32_t clear[] = {3, 2};
            run(@"clearOne", nil, 0, clear, MTLPrimitiveTypePoint, 4);
            if (splitPass) {
                [e endEncoding];
                pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
                e = [cb renderCommandEncoderWithDescriptor:pass];
            } else {
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers
                              afterStages:MTLRenderStageVertex
                             beforeStages:MTLRenderStageVertex];
            }
        }
        [e useResource:out usage:MTLResourceUsageWrite stages:MTLRenderStageVertex];
        if (kind != Plain)
            [e useResource:indices usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        for (unsigned s = 0; s < slots; ++s) {
            [e useResource:rows[s] usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
            [e useResource:colors[s] usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        }
        [e executeCommandsInBuffer:list withRange:NSMakeRange(0, slots)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            printf("round %u GPU error %s\n", round, cb.error.localizedDescription.UTF8String);
            return false;
        }

        uint32_t expected[slots * 64], pixels[32][16];
        memset(expected, 0xcd, sizeof(expected));
        for (auto &row : pixels)
            for (auto &p : row)
                p = 0xff000000;
        for (unsigned s = 0; s < slots; ++s) {
            if (s == 3 || (s == direct && kind != Plain))
                continue;
            const Draw &w = draws[s];
            for (unsigned i = w.baseInstance; i < w.baseInstance + w.instances; ++i)
                for (unsigned j = 0; j < w.count; ++j) {
                    uint32_t v = w.start + j;
                    if (kind != Plain) {
                        const unsigned at = bufferOffset / indexSize + w.start + j;
                        v = (kind == Narrow ? ((uint16_t *)indices.contents)[at]
                                            : ((uint32_t *)indices.contents)[at]) +
                            w.baseVertex;
                    }
                    expected[s * 64 + (i % 4) * 16 + v % 16] = 1000 * (s + 1) + 100 * i + v;
                    const uint8_t rgba[4] = {uint8_t(s / 4.f * 255 + 0.5f),
                                             uint8_t((1 - s / 4.f) * 255 + 0.5f), 255, 255};
                    memcpy(&pixels[s * 4 + i % 4][v % 16], rgba, 4);
                }
        }
        uint32_t got[32][16] = {};
        [target getBytes:got bytesPerRow:64 fromRegion:MTLRegionMake2D(0, 0, 16, 32) mipmapLevel:0];
        for (unsigned i = 0; i < slots * 64; ++i)
            if (((uint32_t *)out.contents)[i] != expected[i]) {
                printf("round %u word %u got %u expected %u\n", round, i, ((uint32_t *)out.contents)[i],
                       expected[i]);
                good = false;
                break;
            }
        for (unsigned y = 0; y < slots * 4; ++y)
            for (unsigned x = 0; x < 16; ++x) {
                // Color channels may round either way by one step.
                auto a = (const uint8_t *)&got[y][x], b = (const uint8_t *)&pixels[y][x];
                for (unsigned c = 0; c < 4; ++c)
                    if (abs(int(a[c]) - int(b[c])) > 1) {
                        printf("round %u pixel %u,%u got %08x expected %08x\n", round, x, y, got[y][x],
                               pixels[y][x]);
                        good = false;
                        x = 16;
                        y = 32;
                        break;
                    }
                if (y >= 32)
                    break;
            }
        const uint32_t flagged = *(uint32_t *)flag.contents;
        if (flagged != (kind != Plain && round == 0 ? 1u : 0u)) {
            printf("round %u flag %u\n", round, flagged);
            good = false;
        }
    }
    return good;
}

template <typename T> static T clampTo(__int128 v) {
    const __int128 low = std::numeric_limits<T>::min(), high = std::numeric_limits<T>::max();
    return T(v < low ? low : v > high ? high : v);
}
static bool testSaturate(bool narrow) {
    const uint32_t values[] = {0,          1,          2,          3,          255,        32767,
                               32768,      65535,      65536,      0x7fffffff, 0x80000000, 0x80000001,
                               0xfffffffe, 0xffffffff, 46341,      181};
    constexpr unsigned n = 16, count = n * n * n;
    auto in = shared(count * 12), out = shared(count * 8);
    auto p = (uint32_t *)in.contents;
    for (unsigned i = 0; i < count; ++i) {
        p[i * 3] = values[i % n];
        p[i * 3 + 1] = values[i / n % n];
        p[i * 3 + 2] = values[i / n / n];
    }
    NSError *error = nil;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:narrow ? @"saturate16" : @"saturate32"];
    d.rasterizationEnabled = NO;
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
    id<MTLRenderPipelineState> pipeline = [dev newRenderPipelineStateWithDescriptor:d error:&error];
    if (!pipeline) {
        printf("saturate pipeline failed: %s\n", error.localizedDescription.UTF8String);
        return false;
    }
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.renderTargetWidth = 16;
    pass.renderTargetHeight = 16;
    pass.defaultRasterSampleCount = 1;
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipeline];
    [e setVertexBuffer:in offset:0 atIndex:0];
    [e setVertexBuffer:out offset:0 atIndex:1];
    [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:count];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    auto u32 = [](uint32_t a, uint32_t b, uint32_t c) {
        // The full product and sum of two 32-bit values fits in 64 bits.
        return uint32_t(std::min<uint64_t>(uint64_t(a) * b + c, UINT32_MAX));
    };
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t a = p[i * 3], b = p[i * 3 + 1], c = p[i * 3 + 2];
        uint32_t expected[2];
        if (narrow) {
            const uint16_t u = clampTo<uint16_t>(__int128(uint16_t(a)) * uint16_t(b) + uint16_t(c));
            const uint16_t v = uint16_t(clampTo<int16_t>(__int128(int16_t(a)) * int16_t(b) + int16_t(c)));
            expected[0] = u | uint32_t(v) << 16;
            expected[1] = u32(a, b, c) ^ u32(b, c, a);
        } else {
            expected[0] = u32(a, b, c);
            expected[1] = uint32_t(clampTo<int32_t>(__int128(int32_t(a)) * int32_t(b) + int32_t(c)));
        }
        auto got = (uint32_t *)out.contents + i * 2;
        if (got[0] != expected[0] || got[1] != expected[1]) {
            printf("saturate %08x %08x %08x got %08x %08x expected %08x %08x\n", a, b, c, got[0], got[1],
                   expected[0], expected[1]);
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        // "same" adds the form that stays in one render encoder.
        const bool same = argc > 1 && !strcmp(argv[1], "same");
        if (!setup()) {
            puts("Passed 0 failed 1");
            return 1;
        }
        const char *names[] = {"plain", "uint32", "uint16"};
        unsigned passed = 0, failed = 0;
        for (unsigned split = same ? 0 : 1; split < 2; ++split)
            for (unsigned kind = 0; kind < 3; ++kind)
                @autoreleasepool {
                    const bool ok = test(Kind(kind), split);
                    printf("%s %s %s\n", names[kind], split ? "split" : "same-pass", ok ? "ok" : "FAIL");
                    fflush(stdout);
                    ok ? ++passed : ++failed;
                }
        for (unsigned width = 0; width < 2; ++width)
            @autoreleasepool {
                const bool narrow = width;
                const bool ok = testSaturate(narrow);
                printf("madsat %s %s\n", narrow ? "16" : "32", ok ? "ok" : "FAIL");
                ok ? ++passed : ++failed;
            }
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
