// SPDX-License-Identifier: MIT
// Tile functions in passes with several samples per pixel or several layers. A list of draws and tile functions runs on
// the GPU and on a model of the tile memory here, which sorts the samples of a pixel into colors: a draw makes the
// samples it covers one color, a write to some samples splits the colors, and they are numbered by their lowest sample.
// Metal does not say how a write divides the samples it covers. M1 Pro joins them if the last one is among them and
// keeps them apart otherwise. So after such writes any division is accepted that goes with the values of the samples. The rules were
// measured on M1 Pro. Checked are the number of colors, their masks, the values of all colors and samples as a kernel
// sees them, and the resolved attachments.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static NSString *const kSource = @R"(#include <metal_stdlib>
using namespace metal;
struct Image { half4 a [[color(0)]]; uint b [[color(1)]]; half4 c [[color(2)]]; };
struct Block { uint a [[raster_order_group(0)]]; uint pad [[raster_order_group(0)]]; float2 b [[raster_order_group(0)]]; };
struct Op { float4 rect; uint value, index, layers; };
struct Seen { uint samples, colors; uint mask[4], color[4], sample[4], plain; uint layer; };
static Image image(uint v) { return {half4(v, 255 - v, v / 2, 255) / 255.h, v * 1000003u, half4(v * 0.5h, -half(v), 7, 1)}; }
// A value that did not come through all three targets intact is reported as 999.
static uint value(Image i) {
    uint v = uint(i.a.r * 255.h + .5h);
    Image w = image(v);
    if (i.a.r == 0 && i.a.g == 0 && i.b == 0) return 0;
    return all(abs(i.a - w.a) < 0.003h) && i.b == w.b && all(i.c == w.c) ? v : 999;
}
static Block block(uint v) { return {v * 7919u, 1, float2(v, -float(v))}; }
static uint value(Block b) {
    uint v = b.a / 7919u;
    return b.a % 7919u == 0 && all(b.b == float2(v, -float(v))) ? v : 999;
}
struct V { float4 p [[position]]; uint layer [[render_target_array_index]]; uint l [[flat]]; };
struct V1 { float4 p [[position]]; };
// One triangle that covers everything right of and below a point. A second one would be another color.
static float4 corner(uint i, float4 r) { return float4(i == 1 ? 3.5 : r.x, i == 2 ? -3.5 : r.y, 0, 1); }
vertex V vs_layers(uint i [[vertex_id]], uint n [[instance_id]], constant Op &o [[buffer(0)]]) { return {corner(i, o.rect), n, n}; }
vertex V1 vs(uint i [[vertex_id]], constant Op &o [[buffer(0)]]) { return {corner(i, o.rect)}; }
fragment Image draw_image(constant Op &o [[buffer(0)]]) { return image(o.value); }
fragment Image draw_image_layers(constant Op &o [[buffer(0)]], uint l [[render_target_array_index]]) { return image(o.value + l); }
struct ImageBlock { Image i; Block b [[imageblock_data(Block)]]; };
struct Out { half4 a [[color(0)]]; uint b [[color(1)]]; half4 c [[color(2)]]; Block block [[imageblock_data(Block)]]; };
static Out both(uint v) { Image i = image(v); return {i.a, i.b, i.c, block(v)}; }
fragment Out draw_block(constant Op &o [[buffer(0)]]) { return both(o.value); }
fragment Out draw_block_layers(constant Op &o [[buffer(0)]], uint l [[render_target_array_index]]) { return both(o.value + l); }
fragment Out add_block(constant Op &o [[buffer(0)]], Block b [[imageblock_data(Block)]]) { return both(value(b) + o.value); }
fragment Image add_image(constant Op &o [[buffer(0)]], Image i) { return image(value(i) + o.value); }

#define ARGS ushort2 p [[thread_position_in_threadgroup]], constant Op &o [[buffer(0)]], uint l [[render_target_array_index]]
kernel void image_all(imageblock<Image> b, ARGS) { b.write(image(o.value + l), p); }
kernel void image_mask(imageblock<Image> b, ARGS) { b.write(image(o.value + l), p, ushort(o.index)); }
kernel void image_color(imageblock<Image> b, ARGS) { b.write(image(o.value + l), p, ushort(o.index), imageblock_data_rate::color); }
kernel void image_sample(imageblock<Image> b, ARGS) { b.write(image(o.value + l), p, ushort(o.index), imageblock_data_rate::sample); }
// The usual way to light a multisample G-buffer: once per color, while the loop runs over them.
kernel void image_each(imageblock<Image> b, ARGS) {
    for (ushort i = 0; i < b.get_num_colors(p); ++i)
        b.write(image(value(b.read(p, i, imageblock_data_rate::color)) + o.value), p, i, imageblock_data_rate::color);
}
kernel void block_all(imageblock<Block> b, ARGS) { *b.data(p) = block(o.value + l); }
kernel void block_mask(imageblock<Block> b, ARGS) { b.write(block(o.value + l), p, ushort(o.index)); }
kernel void block_color(imageblock<Block> b, ARGS) { if (o.index < b.get_num_colors(p)) *b.data(p, ushort(o.index), imageblock_data_rate::color) = block(o.value + l); }
kernel void block_sample(imageblock<Block> b, ARGS) { *b.data(p, ushort(o.index), imageblock_data_rate::sample) = block(o.value + l); }
kernel void block_each(imageblock<Block> b, ARGS) {
    for (ushort i = 0; i < b.get_num_colors(p); ++i) {
        threadgroup_imageblock Block *d = b.data(p, i, imageblock_data_rate::color);
        *d = block(value(*d) + o.value);
    }
}
template <typename B>
static void look(B b, ushort2 p, uint2 at, uint l, constant Op &o, device Seen *out, thread uint *color, thread uint *sample, uint plain) {
    if (at.x >= WIDTH || at.y >= HEIGHT) return;
    device Seen &s = out[(l * HEIGHT + at.y) * WIDTH + at.x];
    s.samples = b.get_num_samples();
    s.colors = b.get_num_colors(p);
    s.layer = l;
    s.plain = plain;
    for (ushort i = 0; i < 4; ++i) {
        s.mask[i] = b.get_color_coverage_mask(p, i);
        s.color[i] = color[i];
        s.sample[i] = sample[i];
    }
}
kernel void image_look(imageblock<Image> b, ARGS, uint2 at [[thread_position_in_grid]], device Seen *out [[buffer(1)]]) {
    uint color[4] = {}, sample[4] = {};
    for (ushort i = 0; i < b.get_num_colors(p); ++i) color[i] = value(b.read(p, i, imageblock_data_rate::color));
    for (ushort i = 0; i < b.get_num_samples(); ++i) sample[i] = value(b.read(p, i, imageblock_data_rate::sample));
    look(b, p, at, l, o, out, color, sample, value(b.read(p)));
}
kernel void block_look(imageblock<Block> b, ARGS, uint2 at [[thread_position_in_grid]], device Seen *out [[buffer(1)]]) {
    uint color[4] = {}, sample[4] = {};
    for (ushort i = 0; i < b.get_num_colors(p); ++i) color[i] = value(*b.data(p, i, imageblock_data_rate::color));
    for (ushort i = 0; i < b.get_num_samples(); ++i) sample[i] = value(*b.data(p, i, imageblock_data_rate::sample));
    look(b, p, at, l, o, out, color, sample, value(*b.data(p)));
}
// Memory that persists between tile functions, separate for every tile and layer.
kernel void memory_fill(threadgroup uint *m [[threadgroup(0)]], uint i [[thread_index_in_threadgroup]],
                        uint2 g [[threadgroup_position_in_grid]], uint l [[render_target_array_index]]) {
    m[i] = l * 100 + g.y * 10 + g.x;
}
struct Lit { half4 a [[color(0)]]; };
fragment Lit memory_show(threadgroup uint *m [[threadgroup(0)]], ushort2 p [[pixel_position_in_tile]], ushort2 size [[pixels_per_tile]]) {
    return {half4(m[p.y * size.x + p.x]) / 255.h};
}
)";

static constexpr int W = 37, H = 21, T = 16;
struct Op { float rect[4]; uint32_t value, index, layers, pad; };
struct Seen { uint32_t samples, colors, mask[4], color[4], sample[4], plain, layer; };
static const MTLPixelFormat kFormats[] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatR32Uint, MTLPixelFormatRGBA16Float};

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;

// Left and top edges in half pixels, right and bottom ones in pixels.
struct Step { const char *what; int value, index, l, t, r, b; };

struct Pixel { int value[4], color[4]; }; // color: the lowest sample of the same color

static void sort(Pixel &p, int samples, int mask, bool joined) {
    int old[4];
    memcpy(old, p.color, sizeof(old));
    for (int s = 0; s < samples; ++s)
        for (p.color[s] = 0; p.color[s] < s; ++p.color[s]) {
            const int t = p.color[s], inside = mask >> s & 1;
            if (inside == (mask >> t & 1) && ((joined && inside) || old[s] == old[t])) break;
        }
}
static int covered(const Step &s, int x, int y, int samples) {
    static const float two[][2] = {{.75, .75}, {.25, .25}}, four[][2] = {{.375, .125}, {.875, .375}, {.125, .625}, {.625, .875}};
    int mask = 0;
    for (int i = 0; i < samples; ++i) {
        const float px = x + (samples == 1 ? .5f : samples == 2 ? two[i][0] : four[i][0]);
        const float py = y + (samples == 1 ? .5f : samples == 2 ? two[i][1] : four[i][1]);
        // Left and top edges belong to the triangle.
        if (px * 2 >= s.l && x < s.r && py * 2 >= s.t && y < s.b) mask |= 1 << i;
    }
    return mask;
}
static void apply(Pixel &p, const Step &s, int samples, int mask, int layer) {
    const std::string what = s.what;
    const int v = s.value + layer;
    auto write = [&](int m, bool joined = false) {
        m &= (1 << samples) - 1;
        if (!m) return;
        for (int i = 0; i < samples; ++i)
            if (m >> i & 1) p.value[i] = v;
        sort(p, samples, m, joined);
    };
    if (what == "draw") return write(mask, true);
    if (what == "all") return write(1);
    if (what == "mask") return write(s.index);
    if (what == "sample") return write(1 << s.index);
    if (what == "color") {
        int n = 0;
        for (int i = 0; i < samples; ++i)
            if (p.color[i] == i && n++ == s.index)
                for (int k = 0; k < samples; ++k)
                    if (p.color[k] == i) p.value[k] = v;
        return;
    }
    if (what == "add" || what == "add tile") { // runs for every covered sample
        for (int i = 0; i < samples; ++i)
            if (mask >> i & 1) p.value[i] += s.value, sort(p, samples, 1 << i, false);
        return;
    }
    for (int i = 0; i < samples; ++i) p.value[i] += s.value; // each color
}

static id<MTLRenderPipelineState> pipeline(NSString *name, bool tile, int samples, int layers) {
    static NSMutableDictionary *cache = [NSMutableDictionary dictionary];
    NSString *key = [NSString stringWithFormat:@"%@ %d %d %d", name, tile, samples, layers > 1];
    if (id p = cache[key]) return p;
    NSError *error = nil;
    id<MTLRenderPipelineState> p = nil;
    if (tile) {
        auto d = [MTLTileRenderPipelineDescriptor new];
        d.tileFunction = [library newFunctionWithName:name];
        d.rasterSampleCount = samples;
        d.threadgroupSizeMatchesTileSize = YES;
        for (int i = 0; i < 3; ++i) d.colorAttachments[i].pixelFormat = kFormats[i];
        p = [device newRenderPipelineStateWithTileDescriptor:d options:0 reflection:nil error:&error];
    } else {
        auto d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [library newFunctionWithName:layers > 1 ? @"vs_layers" : @"vs"];
        d.fragmentFunction = [library newFunctionWithName:name];
        d.rasterSampleCount = samples;
        if (layers > 1) d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        for (int i = 0; i < 3; ++i) d.colorAttachments[i].pixelFormat = kFormats[i];
        p = [device newRenderPipelineStateWithDescriptor:d error:&error];
    }
    if (!p) printf("%s: %s\n", key.UTF8String, error.localizedDescription.UTF8String);
    else cache[key] = p;
    return p;
}

struct Pass {
    MTLRenderPassDescriptor *descriptor;
    id<MTLTexture> result[3]; // resolved, or the attachment itself
};
static Pass makePass(int samples, int layers) {
    Pass pass{[MTLRenderPassDescriptor renderPassDescriptor], {}};
    for (int i = 0; i < 3; ++i) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kFormats[i] width:W height:H mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModePrivate;
        d.arrayLength = layers;
        d.textureType = layers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
        pass.result[i] = [device newTextureWithDescriptor:d];
        auto a = pass.descriptor.colorAttachments[i];
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.texture = pass.result[i];
        if (samples > 1) {
            d.sampleCount = samples;
            d.textureType = layers > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample;
            d.usage = MTLTextureUsageRenderTarget;
            a.texture = [device newTextureWithDescriptor:d];
            a.storeAction = MTLStoreActionDontCare;
            if (i != 1) { // integers do not resolve
                a.storeAction = MTLStoreActionMultisampleResolve;
                a.resolveTexture = pass.result[i];
            }
        }
    }
    pass.descriptor.tileWidth = pass.descriptor.tileHeight = T;
    if (layers > 1) pass.descriptor.renderTargetArrayLength = layers;
    return pass;
}
static bool readBack(id<MTLCommandBuffer> cb, id<MTLTexture> t, int layers, std::vector<uint8_t> &out) {
    auto b = [device newBufferWithLength:256 * H * layers options:MTLResourceStorageModeShared];
    auto e = [cb blitCommandEncoder];
    for (int l = 0; l < layers; ++l)
        [e copyFromTexture:t sourceSlice:l sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                sourceSize:MTLSizeMake(W, H, 1) toBuffer:b destinationOffset:256 * H * l destinationBytesPerRow:256
  destinationBytesPerImage:256 * H];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return printf("command: %s\n", cb.error.description.UTF8String), false;
    out.assign((uint8_t *)b.contents, (uint8_t *)b.contents + b.length);
    return true;
}

static bool run(const std::vector<Step> &steps, bool explicitBlock, int samples, int layers) {
    NSString *kind = explicitBlock ? @"block" : @"image";
    auto look = pipeline([kind stringByAppendingString:@"_look"], true, samples, layers);
    if (!look) return false;
    auto pass = makePass(samples, layers);
    pass.descriptor.imageblockSampleLength = explicitBlock ? look.imageblockSampleLength : 0;
    auto seen = [device newBufferWithLength:sizeof(Seen) * W * H * layers options:MTLResourceStorageModeShared];
    auto cb = [queue commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass.descriptor];
    std::vector<Pixel> model(W * H * layers);
    for (auto &p : model) p = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    for (const Step &s : steps) {
        const bool tile = strcmp(s.what, "draw") && strcmp(s.what, "add");
        NSString *name = !strcmp(s.what, "draw") ? [NSString stringWithFormat:@"draw_%@%s", kind, layers > 1 ? "_layers" : ""]
                       : !strncmp(s.what, "add", 3) ? [@"add_" stringByAppendingString:kind]
                                                : [NSString stringWithFormat:@"%@_%s", kind, s.what];
        auto p = pipeline(name, tile, samples, layers);
        if (!p) return false;
        Op op{{s.l / float(W) - 1, 1 - s.t / float(H)}, uint32_t(s.value), uint32_t(s.index), uint32_t(layers), 0};
        [e setRenderPipelineState:p];
        if (tile) {
            [e setTileBytes:&op length:sizeof(op) atIndex:0];
            [e dispatchThreadsPerTile:MTLSizeMake(T, T, 1)];
        } else {
            [e setVertexBytes:&op length:sizeof(op) atIndex:0];
            [e setFragmentBytes:&op length:sizeof(op) atIndex:0];
            [e setScissorRect:MTLScissorRect{0, 0, NSUInteger(s.r), NSUInteger(s.b)}];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
        }
        for (int l = 0; l < layers; ++l)
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    apply(model[(l * H + y) * W + x], s, samples, tile ? (1 << samples) - 1 : covered(s, x, y, samples), l);
    }
    Op op{};
    [e setRenderPipelineState:look];
    [e setTileBytes:&op length:sizeof(op) atIndex:0];
    [e setTileBuffer:seen offset:0 atIndex:1];
    [e dispatchThreadsPerTile:MTLSizeMake(T, T, 1)];
    [e endEncoding];
    std::vector<uint8_t> pixels;
    if (!readBack(cb, pass.result[0], layers, pixels)) return false;
    int bad = 0, divided = 0;
    bool onlyDraws = true;
    for (size_t i = 1; i < steps.size(); ++i) onlyDraws &= !strcmp(steps[i].what, "draw");
    auto s = (const Seen *)seen.contents;
    for (int l = 0; l < layers; ++l)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x, ++s) {
                const Pixel &p = model[(l * H + y) * W + x];
                float sum[4] = {};
                bool good = s->samples == uint32_t(samples) && s->layer == uint32_t(l) && s->plain == uint32_t(p.value[0]);
                uint32_t all = 0, colors = 0, last = 0;
                for (int i = 0; i < 4; ++i) {
                    const int v = i < samples ? p.value[i] : 0, c[4] = {v, 255 - v, v / 2, 255};
                    good &= s->sample[i] == uint32_t(v);
                    for (int k = 0; k < 4 && v; ++k) sum[k] += c[k] / float(samples);
                    const uint32_t mask = s->mask[i];
                    if (!mask) continue;
                    ++colors;
                    const uint32_t first = __builtin_ctz(mask);
                    good &= colors == uint32_t(i) + 1 && !(all & mask) && (!i || first > last);
                    all |= mask;
                    last = first;
                    for (int k = 0; k < samples; ++k)
                        if (mask >> k & 1) good &= s->color[i] == uint32_t(p.value[k]);
                }
                good &= all == (1u << samples) - 1 && s->colors == colors;
                uint32_t expected = 0;
                for (int i = 0; i < samples; ++i) expected += p.color[i] == i;
                divided += onlyDraws && colors > expected;
                if (!good && bad++ < 3) {
                    printf("layer %d pixel %d,%d: %u samples, %u colors, masks %x %x %x %x, colors %u %u %u %u, samples %u %u %u %u, "
                           "plain %u, layer %u\n  want samples %d %d %d %d\n", l, x, y, s->samples, s->colors, s->mask[0], s->mask[1],
                           s->mask[2], s->mask[3], s->color[0], s->color[1], s->color[2], s->color[3], s->sample[0], s->sample[1],
                           s->sample[2], s->sample[3], s->plain, s->layer, p.value[0], p.value[1], p.value[2], p.value[3]);
                }
                const uint8_t *q = &pixels[256 * (l * H + y) + 4 * x];
                for (int k = 0; k < 4 && !explicitBlock; ++k)
                    if (fabsf(q[k] - sum[k]) > 1.1f && bad++ < 3)
                        printf("layer %d pixel %d,%d channel %d resolves to %d, want %.2f\n", l, x, y, k, q[k], sum[k]);
            }
    // M1 Pro divides a few pixels in the middle of a triangle as well.
    if (divided > W * H * layers / 100) printf("%d pixels have more colors than draws\n", divided);
    return !bad && divided <= W * H * layers / 100;
}

static bool memory(int samples, int layers) {
    auto fill = pipeline(@"memory_fill", true, samples, layers), show = pipeline(@"memory_show", false, samples, layers),
         show2 = pipeline(@"memory_show", true, samples, layers);
    if (!fill || !show || !show2) return false;
    for (int way = 0; way < 2; ++way) {
        auto pass = makePass(samples, layers);
        pass.descriptor.threadgroupMemoryLength = T * T * 4;
        auto cb = [queue commandBuffer];
        auto e = [cb renderCommandEncoderWithDescriptor:pass.descriptor];
        [e setThreadgroupMemoryLength:T * T * 4 offset:0 atIndex:0];
        [e setRenderPipelineState:fill];
        [e dispatchThreadsPerTile:MTLSizeMake(T, T, 1)];
        [e setRenderPipelineState:way ? show2 : show];
        Op op{{-1, 1}, 0, 0, uint32_t(layers), 0};
        [e setVertexBytes:&op length:sizeof(op) atIndex:0];
        if (way) [e dispatchThreadsPerTile:MTLSizeMake(T, T, 1)];
        else [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
        [e endEncoding];
        std::vector<uint8_t> pixels;
        if (!readBack(cb, pass.result[0], layers, pixels)) return false;
        for (int l = 0; l < layers; ++l)
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    const int got = pixels[256 * (l * H + y) + 4 * x], want = l * 100 + y / T * 10 + x / T;
                    if (abs(got - want) > 1) return printf("way %d layer %d pixel %d,%d is %d, want %d\n", way, l, x, y, got, want), false;
                }
    }
    return true;
}

// A kernel that changes one sample keeps all others bit for bit, in every format.
static NSString *const kFormatSource = @R"(#include <metal_stdlib>
using namespace metal;
struct Image { TYPE4 v [[color(0)]]; };
vertex float4 vs(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? -3 : 1, 0, 1); }
fragment Image fill(float4 p [[position]], uint s [[sample_id]]) {
    uint4 n = uint4(uint(p.x) + 37 * uint(p.y)) * uint4(1, 3, 7, 11) + s * uint4(13, 5, 3, 1);
    return {VALUE};
}
kernel void change(imageblock<Image> b, ushort2 p [[thread_position_in_threadgroup]]) {
    Image i = b.read(p, b.get_num_samples() - 1, imageblock_data_rate::sample);
    b.write(i, p, ushort(1), imageblock_data_rate::sample);
}
kernel void read(texture2d_ms<TYPE, access::read> t [[texture(0)]], device TYPE4 *out [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    for (uint s = 0; s < t.get_num_samples(); ++s) out[(p.y * t.get_width() + p.x) * 4 + s] = t.read(p, s);
}
)";
static bool format(MTLPixelFormat f, const char *type, int samples) {
    NSError *error = nil;
    // Fractions reach all values of small formats. Integers stay in the range of 8 bits.
    NSString *value = !strcmp(type, "float") ? @"float4(n % 256) / 255" : @"TYPE4(n % 120)";
    NSString *source = [[kFormatSource stringByReplacingOccurrencesOfString:@"VALUE" withString:value]
        stringByReplacingOccurrencesOfString:@"TYPE" withString:@(type)];
    auto lib = [device newLibraryWithSource:source options:nil error:&error];
    if (!lib) return printf("library: %s\n", error.description.UTF8String), false;
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [lib newFunctionWithName:@"vs"];
    r.fragmentFunction = [lib newFunctionWithName:@"fill"];
    r.rasterSampleCount = samples;
    r.colorAttachments[0].pixelFormat = f;
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [lib newFunctionWithName:@"change"];
    t.rasterSampleCount = samples;
    t.threadgroupSizeMatchesTileSize = YES;
    t.colorAttachments[0].pixelFormat = f;
    auto draw = [device newRenderPipelineStateWithDescriptor:r error:&error];
    auto change = draw ? [device newRenderPipelineStateWithTileDescriptor:t options:0 reflection:nil error:&error] : nil;
    auto read = change ? [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"read"] error:&error] : nil;
    if (!read) return printf("pipeline: %s\n", error.description.UTF8String), false;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:W height:H mipmapped:NO];
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = samples;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    auto texture = [device newTextureWithDescriptor:d];
    auto cb = [queue commandBuffer];
    id<MTLBuffer> seen[2];
    for (int k = 0; k < 2; ++k) {
        auto p = [MTLRenderPassDescriptor renderPassDescriptor];
        p.tileWidth = p.tileHeight = T;
        p.colorAttachments[0].texture = texture;
        p.colorAttachments[0].loadAction = k ? MTLLoadActionLoad : MTLLoadActionDontCare;
        p.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto e = [cb renderCommandEncoderWithDescriptor:p];
        [e setRenderPipelineState:k ? change : draw];
        if (k) [e dispatchThreadsPerTile:MTLSizeMake(T, T, 1)];
        else [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        seen[k] = [device newBufferWithLength:W * H * 64 options:MTLResourceStorageModeShared];
        auto c = [cb computeCommandEncoder];
        [c setComputePipelineState:read];
        [c setTexture:texture atIndex:0];
        [c setBuffer:seen[k] offset:0 atIndex:0];
        [c dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [c endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return printf("command: %s\n", cb.error.description.UTF8String), false;
    auto a = (const uint32_t *)seen[0].contents, b = (const uint32_t *)seen[1].contents;
    int bad = 0, varied = 0;
    for (int i = 0; i < W * H; ++i)
        for (int s = 0; s < samples; ++s) {
            const uint32_t *want = a + 16 * i + 4 * (s == 1 ? samples - 1 : s), *got = b + 16 * i + 4 * s;
            varied += s && memcmp(a + 16 * i, a + 16 * i + 4 * s, 16);
            if (memcmp(want, got, 16) && bad++ < 2)
                printf("format %lu pixel %d sample %d is %08x %08x %08x %08x, want %08x %08x %08x %08x\n", (unsigned long)f, i, s, got[0], got[1],
                       got[2], got[3], want[0], want[1], want[2], want[3]);
        }
    return !bad && varied > W * H / 2;
}

int main() {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        auto options = [MTLCompileOptions new];
        options.preprocessorMacros = @{@"WIDTH" : @(W), @"HEIGHT" : @(H)};
        library = [device newLibraryWithSource:kSource options:options error:&error];
        if (!library) return printf("library: %s\n", error.description.UTF8String), 1;
        // The left edges are inside pixels, so that the draws cover two of four samples there.
        const Step base{"mask", 5, 15}, left{"draw", 40, 0, 3, 5, 21, 16}, right{"draw", 70, 0, 21, 2, 33, 12};
        const std::vector<std::vector<Step>> lists = {
            {base},
            {base, left},
            {base, left, right},
            {base, left, {"all", 90}},
            {base, left, {"mask", 90, 6}},
            {base, {"mask", 90, 4}, {"mask", 91, 2}, {"mask", 92, 1}, {"mask", 93, 8}},
            {base, left, {"mask", 90, 0}},
            {base, left, {"color", 90, 0}},
            {base, left, {"color", 90, 1}},
            {base, left, right, {"color", 90, 2}},
            {base, left, {"sample", 90, 0}},
            {base, left, {"sample", 90, 1}},
            {base, left, {"sample", 90, 0}, {"color", 110, 1}},
            {base, left, right, {"each", 60}},
            {base, left, {"each", 60}, right, {"each", 33}, {"mask", 200, 3}},
            {base, left, {"mask", 90, 9}, right, {"each", 20}},
            {base, left, {"each", 60}, {"each", 20}, {"each", 10}, right},
            {base, left, {"add", 30, 0, 9, 7, 30, 20}, {"each", 20}},
            {base, {"add tile", 30}, left, {"each", 7}},
            // Implicit only: on M1 Pro, tile fragment functions get explicit data of the first color alone.
            {base, left, {"add tile", 30}, right, {"each", 7}, {"add tile", 7}},
        };
        int cases = 0, failures = 0;
        auto check = [&](const char *name, int a, int samples, int layers, bool ok) {
            ++cases;
            if (!ok) ++failures, printf("FAIL %s %d, %d samples, %d layers\n", name, a, samples, layers);
        };
        for (int samples : {1, 2, 4})
            for (int layers : {1, 3})
                @autoreleasepool {
                    for (int b = 0; b < 2; ++b)
                        for (size_t i = 0; i + b < lists.size(); ++i) {
                            auto steps = lists[i];
                            for (auto &s : steps)
                                if (!strcmp(s.what, "sample") && s.index >= samples) s.index = 0;
                            check(b ? "explicit" : "implicit", int(i), samples, layers, run(steps, b, samples, layers));
                        }
                    check("memory", 0, samples, layers, memory(samples, layers));
                }
        const struct { MTLPixelFormat format; const char *type; } formats[] = {
            {MTLPixelFormatR8Unorm, "float"}, {MTLPixelFormatRG8Unorm, "float"}, {MTLPixelFormatBGRA8Unorm, "float"},
            {MTLPixelFormatRGBA8Unorm_sRGB, "float"}, {MTLPixelFormatBGRA8Unorm_sRGB, "float"}, {MTLPixelFormatRGBA8Snorm, "float"},
            {MTLPixelFormatRGB10A2Unorm, "float"}, {MTLPixelFormatRG11B10Float, "float"}, {MTLPixelFormatRGB9E5Float, "float"},
            {MTLPixelFormatR16Float, "float"}, {MTLPixelFormatRG16Float, "float"}, {MTLPixelFormatRGBA16Float, "float"},
            {MTLPixelFormatR16Unorm, "float"}, {MTLPixelFormatRGBA16Unorm, "float"}, {MTLPixelFormatRG16Snorm, "float"},
            {MTLPixelFormatR32Float, "float"}, {MTLPixelFormatRG32Float, "float"}, {MTLPixelFormatRGBA32Float, "float"},
            {MTLPixelFormatR8Uint, "uint"}, {MTLPixelFormatRGBA8Sint, "int"}, {MTLPixelFormatRG16Sint, "int"},
            {MTLPixelFormatRGB10A2Uint, "uint"}, {MTLPixelFormatRGBA16Uint, "uint"}, {MTLPixelFormatRGBA32Uint, "uint"}};
        for (int samples : {2, 4})
            for (auto &f : formats) check("format", int(f.format), samples, 1, format(f.format, f.type, samples));
        printf("%s: %d cases, %d failures\n", device.name.UTF8String, cases, failures);
        return failures != 0;
    }
}
