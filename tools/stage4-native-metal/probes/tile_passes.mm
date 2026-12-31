// SPDX-License-Identifier: MIT
// Tile work inside render passes that carry more than color: visibility queries, separate depth and stencil
// attachments, load actions, and several tile functions in a row;
// which threads share a quad; and a pass with layers after one without. The expected values are computed here.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct Image { half4 c [[color(0)]]; };
struct Args { float depth; uint value; };
vertex float4 vs(uint i [[vertex_id]], constant Args &a [[buffer(0)]]) {
    return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, a.depth, 1);
}
struct Layer { float4 p [[position]]; uint layer [[render_target_array_index]]; };
vertex Layer vs_layer(uint i [[vertex_id]], uint layer [[instance_id]], constant Args &a [[buffer(0)]]) {
    return {float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, a.depth, 1), layer + 1};
}
fragment half4 fs(constant Args &a [[buffer(0)]]) { return half4(a.value / 255.h, 0, 0, 1); }
// Every tile function adds a step to green and keeps the rest.
kernel void add_kernel(imageblock<Image> block, ushort2 p [[thread_position_in_threadgroup]],
                       constant uint &step [[buffer(0)]]) {
    Image v = block.read(p);
    v.c.g += step / 255.h;
    block.write(v, p, ushort(15)); // all samples
}
fragment half4 add_fragment(half4 c [[color(0)]], constant uint &step [[buffer(0)]]) {
    return half4(c.r, c.g + step / 255.h, c.b, c.a);
}
// The step comes from a buffer behind a pointer, and through a table of functions.
struct Table { device uint *step; };
[[visible]] uint twice(uint v) { return v * 2; }
[[visible]] uint thrice(uint v) { return v * 3; }
kernel void bump(device uint *step [[buffer(0)]]) { *step += 1; }
kernel void call_kernel(imageblock<Image> block, ushort2 p [[thread_position_in_threadgroup]], constant uint &which [[buffer(0)]],
                        const device Table &table [[buffer(1)]], visible_function_table<uint(uint)> f [[buffer(2)]]) {
    Image v = block.read(p);
    v.c.g += f[which](*table.step) / 255.h;
    block.write(v, p, ushort(15));
}
fragment half4 call_fragment(half4 c [[color(0)]], constant uint &which [[buffer(0)]],
                             const device Table &table [[buffer(1)]], visible_function_table<uint(uint)> f [[buffer(2)]]) {
    return half4(c.r, c.g + f[which](*table.step) / 255.h, c.b, c.a);
}
kernel void quads(imageblock<Image> block, ushort2 at [[thread_position_in_threadgroup]], ushort2 grid [[thread_position_in_grid]],
                  uint index [[thread_index_in_threadgroup]]) {
    const ushort2 across = quad_shuffle_xor(at, 1), down = quad_shuffle_xor(at, 2);
    const ushort2 size = simd_max(at) - simd_min(at);
    Image p;
    p.c = half4(across.x * 8, down.y * 8, (index + grid.x - at.x) % 64 * 4, size.x * 16 + size.y * 8) / 255;
    block.write(p, at);
}
)";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static constexpr int W = 53, H = 37;
static int samples = 1; // edges are at pixel borders, so all samples of a pixel are the same
struct Args { float depth; uint32_t value; };

static id<MTLTexture> target(MTLPixelFormat format, MTLStorageMode mode = MTLStorageModePrivate) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:W height:H mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = mode;
    if (samples > 1) d.textureType = MTLTextureType2DMultisample, d.sampleCount = samples;
    return [device newTextureWithDescriptor:d];
}

struct Pipelines { id<MTLRenderPipelineState> draw, tile; };
static Pipelines pipelines(bool fragment, MTLPixelFormat depth, MTLPixelFormat stencil) {
    NSError *error = nil;
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [library newFunctionWithName:@"vs"];
    r.fragmentFunction = [library newFunctionWithName:@"fs"];
    r.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    r.rasterSampleCount = samples;
    r.depthAttachmentPixelFormat = depth;
    r.stencilAttachmentPixelFormat = stencil;
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [library newFunctionWithName:fragment ? @"add_fragment" : @"add_kernel"];
    t.rasterSampleCount = samples;
    t.threadgroupSizeMatchesTileSize = YES;
    t.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    Pipelines p{[device newRenderPipelineStateWithDescriptor:r error:&error], nil};
    if (p.draw) p.tile = [device newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil error:&error];
    if (!p.tile) printf("pipeline: %s\n", error.description.UTF8String);
    return p;
}

static void tile(id<MTLRenderCommandEncoder> e, const Pipelines &p, uint32_t step) {
    [e setRenderPipelineState:p.tile];
    [e setTileBytes:&step length:4 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
}
static void draw(id<MTLRenderCommandEncoder> e, const Pipelines &p, float depth, uint32_t value, int x, int y, int w, int h) {
    Args a{depth, value};
    [e setRenderPipelineState:p.draw];
    [e setVertexBytes:&a length:sizeof(a) atIndex:0];
    [e setFragmentBytes:&a length:sizeof(a) atIndex:0];
    [e setScissorRect:MTLScissorRect{NSUInteger(x), NSUInteger(y), NSUInteger(w), NSUInteger(h)}];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}
static MTLRenderPassDescriptor *pass(id<MTLTexture> color, MTLLoadAction load) {
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = p.tileHeight = 16;
    p.colorAttachments[0].texture = color;
    p.colorAttachments[0].loadAction = load;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    p.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    return p;
}
static bool finish(id<MTLCommandBuffer> cb, id<MTLTexture> color, uint8_t (*pixels)[W][4]) {
    if (color) {
        if (samples > 1) {
            const int n = samples;
            samples = 1;
            auto resolved = target(MTLPixelFormatRGBA8Unorm);
            samples = n;
            auto p = pass(color, MTLLoadActionLoad);
            p.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            p.colorAttachments[0].resolveTexture = resolved;
            [[cb renderCommandEncoderWithDescriptor:p] endEncoding];
            color = resolved;
        }
        auto b = [device newBufferWithLength:256 * H options:MTLResourceStorageModeShared];
        auto e = [cb blitCommandEncoder];
        [e copyFromTexture:color sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                sourceSize:MTLSizeMake(W, H, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:256
  destinationBytesPerImage:256 * H];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        for (int y = 0; y < H; ++y) memcpy(pixels[y], (uint8_t *)b.contents + 256 * y, W * 4);
    } else {
        [cb commit];
        [cb waitUntilCompleted];
    }
    if (cb.error) printf("command: %s\n", cb.error.description.UTF8String);
    return !cb.error;
}
static bool same(const char *name, const uint8_t (*got)[W][4], int (^want)(int x, int y, int c)) {
    int bad = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 4; ++c)
                if (abs(got[y][x][c] - want(x, y, c)) > 1 && bad++ < 3)
                    printf("%s: %d,%d channel %d is %d, want %d\n", name, x, y, c, got[y][x][c], want(x, y, c));
    return !bad;
}

// Samples counted before and after tile work add up, offsets that start later start from zero, and the tile work
// itself does not count. `accumulate` keeps what was in the buffer.
static bool visibility(bool fragment, bool accumulate) {
    auto p = pipelines(fragment, MTLPixelFormatInvalid, MTLPixelFormatInvalid);
    if (!p.tile) return false;
    auto results = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    memset(results.contents, 0x11, 64);
    auto counts = (uint64_t *)results.contents;
    if (accumulate) for (int i = 0; i < 6; ++i) counts[i] = 1000 * (i + 1);
    auto color = target(MTLPixelFormatRGBA8Unorm);
    auto rp = pass(color, MTLLoadActionClear);
    rp.visibilityResultBuffer = results;
    if (@available(macOS 26.0, *)) {
        if (accumulate) rp.visibilityResultType = MTLVisibilityResultTypeAccumulate;
    }
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:rp];
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
    draw(e, p, 0, 10, 0, 0, 10, 10);
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
    draw(e, p, 0, 20, 5, 5, 20, 3);
    tile(e, p, 1);
    draw(e, p, 0, 30, 30, 0, 7, 7);
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
    draw(e, p, 0, 40, 40, 20, 5, 5);
    tile(e, p, 2);
    tile(e, p, 4);
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:16];
    draw(e, p, 0, 50, 0, 30, 9, 2);
    [e setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:24];
    draw(e, p, 0, 60, 20, 30, 2, 2);
    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:32];
    tile(e, p, 8);
    [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    draw(e, p, 0, 70, 50, 0, 1, 1);
    [e endEncoding];
    uint8_t pixels[H][W][4];
    if (!finish(cb, color, pixels)) return false;
    const uint64_t base = accumulate ? 1000 : 0;
    const uint64_t n = samples;
    const uint64_t want[] = {base + n * (100 + 25), 2 * base + n * (60 + 49), 3 * base + n * 18, 1, 5 * base,
                             accumulate ? 6000 : 0x1111111111111111ull};
    bool ok = true;
    for (int i = 0; i < 6; ++i) {
        const bool good = i == 3 ? counts[i] != 0 : counts[i] == want[i];
        if (!good) printf("offset %d is %llu, want %llu\n", 8 * i, counts[i], want[i]);
        ok &= good;
    }
    auto inside = [](int x, int y, int l, int t, int w, int h) { return x >= l && x < l + w && y >= t && y < t + h; };
    ok &= same("visibility", pixels, ^(int x, int y, int c) {
        if (c == 3) return 255;
        if (c == 2) return 0;
        int r = 0, g = 0;
        if (inside(x, y, 0, 0, 10, 10)) r = 10;
        if (inside(x, y, 5, 5, 20, 3)) r = 20;
        g += 1;
        if (inside(x, y, 30, 0, 7, 7)) r = 30, g = 0;
        if (inside(x, y, 40, 20, 5, 5)) r = 40, g = 0;
        g += 6;
        if (inside(x, y, 0, 30, 9, 2)) r = 50, g = 0;
        if (inside(x, y, 20, 30, 2, 2)) r = 60, g = 0;
        g += 8;
        if (inside(x, y, 50, 0, 1, 1)) r = 70, g = 0;
        return c ? g : r;
    });
    return ok;
}

// Depth and stencil written before the tile work decide what is drawn after it.
static bool depthStencil(bool fragment, int kind, bool memoryless) {
    const auto df = kind == 1 ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatDepth32Float;
    const auto sf = kind == 0 ? MTLPixelFormatInvalid : kind == 1 ? df : MTLPixelFormatStencil8;
    auto p = pipelines(fragment, df, sf);
    if (!p.tile) return false;
    const auto mode = memoryless ? MTLStorageModeMemoryless : MTLStorageModePrivate;
    auto color = target(MTLPixelFormatRGBA8Unorm), depth = target(df, mode);
    auto stencil = kind == 2 ? target(sf, mode) : kind == 1 ? depth : nil;
    auto rp = pass(color, MTLLoadActionClear);
    rp.depthAttachment.texture = depth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1;
    if (stencil) {
        rp.stencilAttachment.texture = stencil;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        rp.stencilAttachment.clearStencil = 3;
    }
    auto ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLess;
    ds.depthWriteEnabled = YES;
    if (stencil) {
        ds.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
        ds.backFaceStencil = ds.frontFaceStencil;
    }
    auto write = [device newDepthStencilStateWithDescriptor:ds];
    if (stencil) {
        auto s = ds.frontFaceStencil;
        s.stencilCompareFunction = MTLCompareFunctionEqual;
        s.depthStencilPassOperation = MTLStencilOperationKeep;
        ds.frontFaceStencil = s;
        ds.backFaceStencil = s;
    }
    auto test = [device newDepthStencilStateWithDescriptor:ds];
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:rp];
    [e setDepthStencilState:write];
    [e setStencilReferenceValue:7];
    draw(e, p, .5, 10, 0, 0, 20, H);    // depth .5, stencil 7
    draw(e, p, .25, 20, 10, 0, 20, 20); // depth .25, stencil 7
    tile(e, p, 5);
    [e setDepthStencilState:test];
    draw(e, p, .4, 30, 0, 0, W, 30); // passes over .5 where the stencil is 7
    [e setStencilReferenceValue:3];
    draw(e, p, .6, 40, 0, 0, W, H); // passes over the cleared part only
    [e endEncoding];
    uint8_t pixels[H][W][4];
    return finish(cb, color, pixels) && same("depth and stencil", pixels, ^(int x, int y, int c) {
        if (c >= 2) return c == 3 ? 255 : 0;
        int r = 0, g = 5, s = 3;
        float z = 1;
        if (x < 20) r = 10, z = .5, s = 7;
        if (x >= 10 && x < 30 && y < 20) r = 20, z = .25, s = 7;
        if (y < 30 && z > .4f && (!stencil || s == 7)) r = 30, g = 0, z = .4f;
        if (z > .6f && (!stencil || s == 3)) r = 40, g = 0;
        return c ? g : r;
    });
}

// Passes that begin with tile work, end with it or hold nothing else.
static bool order(bool fragment, int kind) {
    auto p = pipelines(fragment, MTLPixelFormatInvalid, MTLPixelFormatInvalid);
    if (!p.tile) return false;
    auto color = target(MTLPixelFormatRGBA8Unorm);
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass(color, MTLLoadActionClear)];
    if (kind != 1) draw(e, p, 0, 90, 7, 9, 30, 20);
    [e endEncoding];
    const bool load = kind != 1;
    e = [cb renderCommandEncoderWithDescriptor:pass(color, load ? MTLLoadActionLoad : MTLLoadActionClear)];
    for (int i = 0; i < 3; ++i) tile(e, p, 1 << i);
    if (kind == 2) {
        draw(e, p, 0, 50, 0, 0, 12, 12);
        tile(e, p, 16);
        tile(e, p, 32);
    }
    [e endEncoding];
    uint8_t pixels[H][W][4];
    return finish(cb, color, pixels) && same("order", pixels, ^(int x, int y, int c) {
        if (c >= 2) return c == 3 ? 255 : 0;
        int r = load && x >= 7 && x < 37 && y >= 9 && y < 29 ? 90 : 0, g = 7;
        if (kind == 2) {
            if (x < 12 && y < 12) r = 50, g = 0;
            g += 48;
        }
        return c ? g : r;
    });
}

// A plain pass and then one with layers on the same texture, which starts at the same address. Each layer keeps its draw.
static bool layersAfterPlain(bool clear) {
    auto p = [MTLRenderPipelineDescriptor new];
    p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    p.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    p.fragmentFunction = [library newFunctionWithName:@"fs"];
    id<MTLRenderPipelineState> pipe[2];
    for (int i = 0; i < 2; ++i) {
        p.vertexFunction = [library newFunctionWithName:i ? @"vs_layer" : @"vs"];
        pipe[i] = [device newRenderPipelineStateWithDescriptor:p error:nil];
    }
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = 3;
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> color = [device newTextureWithDescriptor:d];
    id<MTLBuffer> out = [device newBufferWithLength:256 * H * 3 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    for (int i = 0; i < 3; ++i) { // clear all layers, draw into the first, draw into the others
        auto rp = pass(color, i == 0 || (i == 1 && clear) ? MTLLoadActionClear : MTLLoadActionLoad);
        if (i != 1) rp.renderTargetArrayLength = 3;
        auto e = [cb renderCommandEncoderWithDescriptor:rp];
        if (i) {
            [e setRenderPipelineState:pipe[i == 2]];
            const Args a = {0, uint32_t(i == 1 ? 50 : 100)};
            [e setVertexBytes:&a length:sizeof a atIndex:0];
            [e setFragmentBytes:&a length:sizeof a atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:i == 2 ? 2 : 1];
        }
        [e endEncoding];
    }
    auto b = [cb blitCommandEncoder];
    for (int i = 0; i < 3; ++i)
        [b copyFromTexture:color sourceSlice:i sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1)
                  toBuffer:out destinationOffset:256 * H * i destinationBytesPerRow:256 destinationBytesPerImage:256 * H];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    int wrong = cb.status != MTLCommandBufferStatusCompleted;
    for (int i = 0; i < 3; ++i)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) wrong += ((uint8_t *)out.contents)[256 * (H * i + y) + 4 * x] != (i ? 100 : 50);
    return !wrong;
}

static bool resources(bool fragment, bool incremental) {
    NSError *error = nil;
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [library newFunctionWithName:fragment ? @"call_fragment" : @"call_kernel"];
    t.rasterSampleCount = samples;
    t.threadgroupSizeMatchesTileSize = YES;
    t.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    t.supportAddingBinaryFunctions = incremental;
    auto linked = [MTLLinkedFunctions linkedFunctions];
    id<MTLFunction> f[2] = {[library newFunctionWithName:@"twice"], nil};
    auto fd = [MTLFunctionDescriptor functionDescriptor];
    fd.name = @"thrice";
    fd.options = incremental ? MTLFunctionOptionCompileToBinary : MTLFunctionOptionNone;
    f[1] = [library newFunctionWithDescriptor:fd error:&error];
    linked.functions = incremental ? @[f[0]] : @[f[0], f[1]];
    t.linkedFunctions = linked;
    auto pipe = [device newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil error:&error];
    if (pipe && incremental) {
        auto more = [MTLRenderPipelineFunctionsDescriptor new];
        more.tileAdditionalBinaryFunctions = @[f[1]];
        pipe = [pipe newRenderPipelineStateWithAdditionalBinaryFunctions:more error:&error];
    }
    if (!pipe) return printf("pipeline: %s\n", error.description.UTF8String), false;
    auto td = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
    td.functionCount = 2;
    auto table = [pipe newVisibleFunctionTableWithDescriptor:td stage:MTLRenderStageTile];
    for (int i = 0; i < 2; ++i) {
        auto h = [pipe functionHandleWithFunction:f[i] stage:MTLRenderStageTile];
        if (!h) return printf("no function handle\n"), false;
        [table setFunction:h atIndex:i];
    }
    auto bump = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"bump"] error:&error];
    auto step = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    *(uint32_t *)step.contents = 6;
    const uint64_t address = step.gpuAddress;
    auto arguments = [device newBufferWithBytes:&address length:8 options:MTLResourceStorageModeShared];
    auto color = target(MTLPixelFormatRGBA8Unorm);
    auto cb = [queue commandBuffer];
    auto c = [cb computeCommandEncoder];
    [c setComputePipelineState:bump];
    [c setBuffer:step offset:0 atIndex:0];
    [c dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [c endEncoding];
    auto e = [cb renderCommandEncoderWithDescriptor:pass(color, MTLLoadActionClear)];
    [e useResource:step usage:MTLResourceUsageRead stages:MTLRenderStageTile];
    [e setRenderPipelineState:pipe];
    [e setTileBuffer:arguments offset:0 atIndex:1];
    [e setTileVisibleFunctionTable:table atBufferIndex:2];
    for (uint32_t which = 0; which < 2; ++which) {
        [e setTileBytes:&which length:4 atIndex:0];
        [e dispatchThreadsPerTile:MTLSizeMake(e.tileWidth, e.tileHeight, 1)];
    }
    [e endEncoding];
    uint8_t pixels[H][W][4];
    return finish(cb, color, pixels) && same("resources", pixels, ^(int, int, int c) { return c == 1 ? 7 * 2 + 7 * 3 : c == 3 ? 255 : 0; });
}

// The threads of a tile kernel form quads of 2x2 pixels and SIMD-groups of 8x4 pixels, unlike in a compute kernel.
static bool quads(int tw, int th, int w, int h) {
    NSError *error = nil;
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [library newFunctionWithName:@"quads"];
    t.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto pipe = [device newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil error:&error];
    if (!pipe) return printf("pipeline: %s\n", error.description.UTF8String), false;
    auto color = target(MTLPixelFormatRGBA8Unorm);
    auto rp = pass(color, MTLLoadActionClear);
    rp.tileWidth = tw;
    rp.tileHeight = th;
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:pipe];
    [e dispatchThreadsPerTile:MTLSizeMake(w, h, 1)];
    [e endEncoding];
    uint8_t pixels[H][W][4];
    return finish(cb, color, pixels) && same("quads", pixels, ^(int px, int py, int c) {
        const int x = px % tw, y = py % th;
        if (x >= w || y >= h) return c == 3 ? 255 : 0;
        const int index = (x / 2 + y / 2 * (w / 2)) * 4 + (x & 1) + (y & 1) * 2;
        if (c == 0) return (x ^ 1) * 8;
        if (c == 1) return (y ^ 1) * 8;
        if (c == 2) return (index + px / tw * w) % 64 * 4;
        return (MIN(w, 8) - 1) * 16 + (MIN(h, 4) - 1) * 8;
    });
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (!library) return printf("library: %s\n", error.description.UTF8String), 1;
        int cases = 0, failures = 0;
        auto check = [&](const char *name, int a, int b, bool ok) {
            ++cases;
            if (!ok) ++failures, printf("FAIL %s %d %d\n", name, a, b);
        };
        samples = 1;
        for (auto &n : {std::array{32, 32}, std::array{32, 16}, std::array{16, 16}}) {
            check("quads", n[0], n[1], quads(n[0], n[1], n[0], n[1]));
            for (int w = 4; w < 32; w *= 2) check("quads", n[0], w, quads(n[0], n[1], w, MIN(w, n[1])));
        }
        for (int clear = 0; clear < 2; ++clear) check("layers after a plain pass", clear, 0, layersAfterPlain(clear));
        for (int f = 0; f < 6; ++f) {
            samples = 1 << (f / 2);
            for (int a = 0; a < 2; ++a) check("visibility", f, a, visibility(f & 1, a));
            for (int k = 0; k < 6; ++k) check("depth and stencil", f, k, depthStencil(f & 1, k % 3, k > 2));
            for (int k = 0; k < 2; ++k) check("resources", f, k, resources(f & 1, k));
            for (int k = 0; k < 3; ++k) check("order", f, k, order(f & 1, k));
        }
        printf("%s: %d cases, %d failures\n", device.name.UTF8String, cases, failures);
        return failures != 0;
    }
}
