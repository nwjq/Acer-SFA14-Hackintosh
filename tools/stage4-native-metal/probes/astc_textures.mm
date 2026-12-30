// SPDX-License-Identifier: MIT
// xcrun clang++ -std=c++17 -O2 -fobjc-arc astc_textures.mm -framework Metal -framework Foundation -o astc_textures
// ./astc_textures write ref.bin     on a Mac with an Apple GPU
// ./astc_textures check ref.bin     on the machine under test
//
// Decodes the same ASTC blocks on both machines: all 14 block sizes in LDR and sRGB, 7 levels, 2 slices, and four ways to
// fill the texture. Add "hdr" after the reference path to test HDR with FP16 readback instead.
// Add "etc2" to cover all 10 ETC2/EAC encodings, including signed channels, with the same copy paths.
// Every texel is read once and sampled once with a linear filter, and every level is copied back.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct Args { uint w, h, level, slice, first; };
kernel void decode(texture2d_array<float> t [[texture(0)]], device uint2 *out [[buffer(0)]],
                   constant Args &a [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(coord::normalized, filter::linear, mip_filter::nearest, address::clamp_to_edge);
    const float2 uv = (float2(p) + 0.8) / float2(a.w, a.h);
    out[a.first + p.y * a.w + p.x] = uint2(pack_float_to_unorm4x8(t.read(p, a.slice, a.level)),
                                           pack_float_to_unorm4x8(t.sample(s, uv, a.slice, level(a.level))));
}
kernel void decodeHDR(texture2d_array<float> t [[texture(0)]], device half4 *out [[buffer(0)]],
                      constant Args &a [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(coord::normalized, filter::linear, mip_filter::nearest, address::clamp_to_edge);
    const float2 uv = (float2(p) + 0.8) / float2(a.w, a.h);
    uint i = 2 * (a.first + p.y * a.w + p.x);
    out[i] = half4(t.read(p, a.slice, a.level));
    out[i + 1] = half4(t.sample(s, uv, a.slice, level(a.level)));
})";
struct Args { uint32_t w, h, level, slice, first; };

struct Block { uint64_t lo, hi; };
struct Format { MTLPixelFormat sRGB, LDR, HDR; unsigned w, h; };
#define ASTC(W, H) {MTLPixelFormatASTC_##W##x##H##_sRGB, MTLPixelFormatASTC_##W##x##H##_LDR, MTLPixelFormatASTC_##W##x##H##_HDR, W, H}
static const Format kFormats[] = {ASTC(4, 4),  ASTC(5, 4),  ASTC(5, 5),  ASTC(6, 5),   ASTC(6, 6),   ASTC(8, 5),  ASTC(8, 6),
                                  ASTC(8, 8),  ASTC(10, 5), ASTC(10, 6), ASTC(10, 8),  ASTC(10, 10), ASTC(12, 10), ASTC(12, 12)};

enum Fill { ReplaceRegion, BufferCopy, Heap, TextureCopy, FillCount };
static const char *const kFillName[] = {"replaceRegion", "buffer copy", "heap", "texture copy"};
static const unsigned kWidth = 101, kHeight = 67, kLevels = 7, kSlices = 2;
static const uint32_t kErrorColour = 0xFFFF00FF;
static const int kTolerance = 2;  // of 255; the two GPUs round differently

struct Region { unsigned level, slice, w, h, across = 0, down = 0; size_t offset = 0; uint32_t first = 0; };

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> decode;

static bool hdr, etc2;
static uint64_t seed;
static uint64_t next() {
    uint64_t z = (seed += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static MTLTextureDescriptor *describe(MTLPixelFormat format, unsigned w, unsigned h, unsigned slices, unsigned levels) {
    auto *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = slices;
    d.mipmapLevelCount = levels;
    d.usage = MTLTextureUsageShaderRead;
    return d;
}

static void dispatch(id<MTLComputeCommandEncoder> c, id<MTLTexture> t, id<MTLBuffer> out, Args a) {
    [c setComputePipelineState:decode];
    [c setTexture:t atIndex:0];
    [c setBuffer:out offset:0 atIndex:0];
    [c setBytes:&a length:sizeof a atIndex:1];
    [c dispatchThreads:MTLSizeMake(a.w, a.h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
}

// Most random blocks are not valid ASTC, and GPUs may disagree on the texels of an invalid block. Keep the ones that the
// reference GPU decodes without its error colour.
static std::vector<Block> validBlocks(MTLPixelFormat format, unsigned bw, unsigned bh) {
    const unsigned side = hdr ? 48 : 96, w = side * bw, h = side * bh;
    std::vector<Block> random(side * side), valid;
    for (Block &b : random) b = {next(), next()};
    auto *d = describe(format, w, h, 1, 1);
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    if (!t) return {};
    [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 slice:0 withBytes:random.data()
         bytesPerRow:side * sizeof(Block) bytesPerImage:random.size() * sizeof(Block)];
    id<MTLBuffer> out = [device newBufferWithLength:size_t(w) * h * (hdr ? 16 : 8) options:0];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    dispatch(c, t, out, {w, h, 0, 0, 0});
    [c endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (!out || cb.status != MTLCommandBufferStatusCompleted) return {};
    auto *texel = static_cast<const uint32_t *>(out.contents);
    for (unsigned n = 0; n < random.size(); n++) {
        if (hdr) {
            // Select nonconstant, finite HDR blocks with at least one RGB component
            // above 1.0. Invalid blocks and a decoder clamping to UNorm cannot pass.
            const auto *fp = static_cast<const _Float16 *>(out.contents);
            float peak = 0.f;
            bool varied = false, finite = true;
            const auto *first = fp + 8 * (n / side * bh * w + n % side * bw);
            for (unsigned y = 0; y < bh; ++y) for (unsigned x = 0; x < bw; ++x) {
                const auto *v = first + 8 * (y * w + x);
                for (unsigned c = 0; c < 4; ++c) {
                    finite &= v[c] >= 0.f && v[c] <= 32.f;
                    if (c < 3) {
                        peak = std::max(peak, float(v[c]));
                        varied |= std::fabs(float(v[c]) - first[c]) > .125f;
                    }
                }
            }
            if (finite && varied && peak > 1.5f) valid.push_back(random[n]);
            continue;
        }
        bool ok = true;
        for (unsigned y = 0; y < bh; y++)
            for (unsigned x = 0; x < bw; x++)
                ok &= texel[2 * ((n / side * bh + y) * w + n % side * bw + x)] != kErrorColour;
        if (ok) valid.push_back(random[n]);
    }
    return valid;
}

static int channelDifference(uint32_t a, uint32_t b) {
    int worst = 0;
    for (int shift = 0; shift < 32; shift += 8) worst = std::max(worst, std::abs(int(a >> shift & 255) - int(b >> shift & 255)));
    return worst;
}

// Direct FP16 reads must match the reference exactly, except for hardware sRGB
// conversion (up to one 8-bit step). For filtering, check each GPU
// against bilinear interpolation at (0.3, 0.3) within the four texels. At an HDR
// edge, a single 1/256 change in a filter weight can exceed a constant tolerance.
struct FloatPixel { _Float16 read[4], filtered[4]; };
static_assert(sizeof(FloatPixel) == 16);

static bool checkFloat(MTLPixelFormat format, Fill fill, const std::vector<Region> &regions,
                     const void *output, const std::vector<uint32_t> &want, bool copied) {
    const auto *pixels = static_cast<const FloatPixel *>(output);
    const _Float16 known[] = {.25f, 2.f, 8.f, 1.f};
    size_t wrong = 0, filtered = 0;
    const bool srgb = format == MTLPixelFormatEAC_RGBA8_sRGB || format == MTLPixelFormatETC2_RGB8_sRGB ||
                      format == MTLPixelFormatETC2_RGB8A1_sRGB;
    const bool snorm = format == MTLPixelFormatEAC_R11Snorm || format == MTLPixelFormatEAC_RG11Snorm;
    bool negative = false, positive = false;
    float worst = 0, readError = 0, linearError = 0;
    for (const Region &r : regions) {
        // Every level and slice begins with a known, bright void extent.
        if (hdr) wrong += std::memcmp(pixels[r.first].read, known, sizeof known) != 0;
        for (unsigned y = 0; y < r.h; ++y) for (unsigned x = 0; x < r.w; ++x) {
            const size_t i = r.first + y * r.w + x;
            const unsigned dx = x + 1 < r.w ? 1 : 0, dy = y + 1 < r.h ? r.w : 0;
            FloatPixel expected;
            memcpy(&expected, want.data() + 4 * i, sizeof expected);
            if (!srgb) wrong += std::memcmp(pixels[i].read, expected.read, sizeof known) != 0;
            for (unsigned c = 0; c < 4; ++c) {
                const float p = pixels[i].read[c], q = pixels[i + dx].read[c];
                const float s = pixels[i + dy].read[c], t = pixels[i + dx + dy].read[c];
                negative |= p < -.25f;
                positive |= c < 3 && p > .25f;
                if (srgb) {
                    float delta = std::fabs(p - expected.read[c]);
                    readError = std::max(readError, delta);
                    wrong += !(delta <= (c == 3 ? 0.f : 1.f / 255));
                }
                const float v = .49f * p + .21f * (q + s) + .09f * t;
                const float error = std::fabs(float(pixels[i].filtered[c]) - v);
                const float gradient = std::max(std::fabs(q - p), std::fabs(t - s))
                                     + std::max(std::fabs(s - p), std::fabs(t - q));
                const float rounding = .001f * std::max(1.f, std::fabs(v));
                linearError = std::max(linearError, error);
                filtered += !(error <= rounding + gradient / 256.f);
                if (gradient > 0) worst = std::max(worst, (error - rounding) / gradient);
            }
        }
    }
    const bool ok = copied && !wrong && !filtered && (!etc2 || (positive && negative == snorm));
    if (!ok || fill == ReplaceRegion)
        printf("%3lu %-13s %s copied=%d read_errors=%zu filter_errors=%zu max_weight_error=%g direct=%g bilinear=%g\n",
               (unsigned long)format, kFillName[fill], ok ? "ok" : "FAIL", copied, wrong, filtered, worst, readError, linearError);
    return ok;
}

template<class Storage>
static bool run(MTLPixelFormat format, unsigned bw, unsigned bh, Fill fill, const std::vector<Region> &regions,
                const std::vector<Storage> &blocks, std::vector<uint32_t> &want, bool record) {
    auto *d = describe(format, kWidth, kHeight, kSlices, kLevels);
    d.storageMode = fill == ReplaceRegion ? MTLStorageModeShared : MTLStorageModePrivate;
    id<MTLHeap> heap = nil;
    id<MTLTexture> t = nil, upload = nil;
    if (fill == Heap) {
        const MTLSizeAndAlign need = [device heapTextureSizeAndAlignWithDescriptor:d];
        auto *hd = [MTLHeapDescriptor new];
        hd.size = need.size * 2 + need.align;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
        heap = need.size ? [device newHeapWithDescriptor:hd] : nil;
        id<MTLTexture> before = [heap newTextureWithDescriptor:d];  // so that the tested one does not start at 0
        t = before ? [heap newTextureWithDescriptor:d] : nil;
    } else {
        t = [device newTextureWithDescriptor:d];
    }
    upload = fill == TextureCopy ? [device newTextureWithDescriptor:d] : t;
    if (!t || !upload || t.pixelFormat != format || upload.pixelFormat != format) {
        printf("%3lu %2ux%-2u %-13s FAIL refused\n", (unsigned long)format, bw, bh, kFillName[fill]);
        return false;
    }

    const size_t bytes = blocks.size() * sizeof(Storage);
    id<MTLBuffer> in = [device newBufferWithBytes:blocks.data() length:bytes options:0];
    id<MTLBuffer> back = [device newBufferWithLength:bytes options:0];
    id<MTLBuffer> out = [device newBufferWithLength:want.size() * sizeof(uint32_t) options:0];
    const MTLOrigin zero = MTLOriginMake(0, 0, 0);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (fill == ReplaceRegion) {
        for (const Region &r : regions)
            [t replaceRegion:MTLRegionMake2D(0, 0, r.w, r.h) mipmapLevel:r.level slice:r.slice
                   withBytes:reinterpret_cast<const uint8_t *>(blocks.data()) + r.offset
                 bytesPerRow:r.across * sizeof(Storage) bytesPerImage:r.across * r.down * sizeof(Storage)];
    } else {
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        for (const Region &r : regions)
            [b copyFromBuffer:in sourceOffset:r.offset sourceBytesPerRow:r.across * sizeof(Storage)
                 sourceBytesPerImage:r.across * r.down * sizeof(Storage) sourceSize:MTLSizeMake(r.w, r.h, 1)
                       toTexture:upload destinationSlice:r.slice destinationLevel:r.level destinationOrigin:zero];
        if (fill == TextureCopy)
            for (const Region &r : regions)
                [b copyFromTexture:upload sourceSlice:r.slice sourceLevel:r.level sourceOrigin:zero
                        sourceSize:MTLSizeMake(r.w, r.h, 1) toTexture:t destinationSlice:r.slice destinationLevel:r.level
                 destinationOrigin:zero];
        [b endEncoding];
    }
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    for (const Region &r : regions) dispatch(c, t, out, {r.w, r.h, r.level, r.slice, r.first});
    [c endEncoding];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    for (const Region &r : regions)
        [b copyFromTexture:t sourceSlice:r.slice sourceLevel:r.level sourceOrigin:zero sourceSize:MTLSizeMake(r.w, r.h, 1)
                       toBuffer:back destinationOffset:r.offset destinationBytesPerRow:r.across * sizeof(Storage)
         destinationBytesPerImage:r.across * r.down * sizeof(Storage)];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    auto *got = static_cast<const uint32_t *>(out.contents);
    if (!got || !back || cb.status != MTLCommandBufferStatusCompleted) return false;
    if (record) memcpy(want.data(), got, out.length);
    if (hdr || etc2) return checkFloat(format, fill, regions, got, want, !memcmp(back.contents, blocks.data(), bytes));
    size_t wrong[2] = {};
    int worst[2] = {};
    for (size_t n = 0; n < want.size(); n++) {
        const int difference = channelDifference(got[n], want[n]);
        worst[n & 1] = std::max(worst[n & 1], difference);
        wrong[n & 1] += difference > kTolerance;
    }
    const bool copied = !memcmp(back.contents, blocks.data(), bytes);
    const bool ok = cb.status == MTLCommandBufferStatusCompleted && !wrong[0] && !wrong[1] && copied;
    if (!ok || fill == ReplaceRegion)
        printf("%3lu %2ux%-2u %-13s %s read: %zu wrong, worst %d/255; linear: %zu wrong, worst %d/255; copied back %s\n",
               (unsigned long)format, bw, bh, kFillName[fill], ok ? "ok  " : "FAIL", wrong[0], worst[0], wrong[1], worst[1],
               copied ? "intact" : "CHANGED");
    return ok;
}

template<class Storage>
static int runETC2(MTLPixelFormat format, FILE *ref, bool write) {
    std::vector<Storage> blocks;
    std::vector<Region> regions;
    seed = format;
    uint32_t texels = 0;
    for (unsigned level=0; level<kLevels; ++level) for (unsigned slice=0; slice<kSlices; ++slice) {
        Region r = {level, slice, std::max(1u, kWidth >> level), std::max(1u, kHeight >> level)};
        r.across = (r.w + 3) / 4;
        r.down = (r.h + 3) / 4;
        r.offset = blocks.size()*sizeof(Storage);
        r.first = texels;
        texels += r.w*r.h;
        for (unsigned n=0; n<r.across*r.down; ++n) {
            Storage data{};
            for (size_t i=0; i<sizeof(Storage); i+=8) {
                uint64_t word = next();
                // -128 is reserved as a signed EAC base codeword.
                if ((format == MTLPixelFormatEAC_R11Snorm || format == MTLPixelFormatEAC_RG11Snorm) &&
                    (word & 255) == 128) ++word;
                memcpy(reinterpret_cast<uint8_t *>(&data)+i, &word, 8);
            }
            blocks.push_back(data);
        }
        regions.push_back(r);
    }
    std::vector<uint32_t> want(size_t(texels)*4);
    if (!write && fread(want.data(), sizeof(uint32_t), want.size(), ref) != want.size()) return -1;
    int good = 0;
    for (int fill = 0; fill < FillCount; ++fill) @autoreleasepool {
        const bool record = write && fill == ReplaceRegion;
        good += run(format, 4, 4, Fill(fill), regions, blocks, want, record);
        if (record && fwrite(want.data(), sizeof(uint32_t), want.size(), ref) != want.size()) return -1;
    }
    return good;
}

int main(int argc, char **argv) { @autoreleasepool {
    hdr = argc == 4 && !strcmp(argv[3], "hdr");
    etc2 = argc == 4 && !strcmp(argv[3], "etc2");
    if (hdr || etc2) --argc;
    const bool write = argc == 3 && !strcmp(argv[1], "write");
    if (!write && (argc != 3 || strcmp(argv[1], "check"))) {
        fprintf(stderr, "usage: %s write|check ref.bin [hdr|etc2]\n", argv[0]);
        return 2;
    }
    FILE *ref = fopen(argv[2], write ? "wb" : "rb");
    if (!ref) { perror(argv[2]); return 2; }
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
    decode = [device newComputePipelineStateWithFunction:[library newFunctionWithName:(hdr || etc2) ? @"decodeHDR" : @"decode"] error:&error];
    if (!decode) { printf("no pipeline: %s\n", error.localizedDescription.UTF8String); return 2; }

    int total = 0, good = 0;
    if (etc2) {
        for (auto format : {MTLPixelFormatEAC_R11Unorm, MTLPixelFormatEAC_R11Snorm, MTLPixelFormatEAC_RG11Unorm,
                            MTLPixelFormatEAC_RG11Snorm, MTLPixelFormatEAC_RGBA8, MTLPixelFormatEAC_RGBA8_sRGB,
                            MTLPixelFormatETC2_RGB8, MTLPixelFormatETC2_RGB8_sRGB,
                            MTLPixelFormatETC2_RGB8A1, MTLPixelFormatETC2_RGB8A1_sRGB}) {
            bool wide = format >= MTLPixelFormatEAC_RG11Unorm && format <= MTLPixelFormatEAC_RGBA8_sRGB;
            int result = wide ? runETC2<Block>(format, ref, write) : runETC2<uint64_t>(format, ref, write);
            if (result < 0) return 2;
            good += result;
            total += FillCount;
        }
    } else for (const Format &f : kFormats) for (const bool sRGB : {true, false}) {
        if (hdr && sRGB) continue;
        const MTLPixelFormat format = hdr ? f.HDR : sRGB ? f.sRGB : f.LDR;
        seed = format;
        std::vector<Block> valid;
        uint32_t count = 0;
        if (write) {
            valid = validBlocks(format, f.w, f.h);
            count = uint32_t(valid.size());
            fwrite(&count, sizeof count, 1, ref);
            fwrite(valid.data(), sizeof(Block), count, ref);
        } else {
            if (fread(&count, sizeof count, 1, ref) != 1 || count > 1u << 16) { puts("bad reference file"); return 2; }
            valid.resize(count);
            if (fread(valid.data(), sizeof(Block), count, ref) != count) { puts("bad reference file"); return 2; }
        }
        if (valid.empty()) { puts("no valid blocks"); return 2; }

        std::vector<Region> regions;
        std::vector<Block> blocks;
        uint32_t texels = 0;
        seed = format + 1000;
        for (unsigned level = 0; level < kLevels; level++) for (unsigned slice = 0; slice < kSlices; slice++) {
            Region r = {level, slice, std::max(1u, kWidth >> level), std::max(1u, kHeight >> level)};
            r.across = (r.w + f.w - 1) / f.w;
            r.down = (r.h + f.h - 1) / f.h;
            r.offset = blocks.size() * sizeof(Block);
            r.first = texels;
            texels += r.w * r.h;
            for (unsigned n = 0; n < r.across * r.down; n++) {
                // One block in 16 is a constant colour (a void extent), which random bits almost never give.
                const bool constant = next() % 16 == 0;
                if (hdr) {
                    // FP16 void extent RGBA = (0.25, 2, 8, 1).
                    blocks.push_back((n == 0 || constant) ? Block{0xFFFFFFFFFFFFFFFCull, 0x3C00480040003400ull}
                                                        : valid[next() % valid.size()]);
                } else blocks.push_back(constant ? Block{0xFFFFFFFFFFFFFDFCull, next()} : valid[next() % valid.size()]);
            }
            regions.push_back(r);
        }

        std::vector<uint32_t> want(size_t(texels) * (hdr ? 4 : 2));
        if (!write && fread(want.data(), sizeof(uint32_t), want.size(), ref) != want.size()) { puts("bad reference file"); return 2; }
        for (int fill = 0; fill < FillCount; fill++) @autoreleasepool {
            const bool record = write && fill == ReplaceRegion;
            total++;
            good += run(format, f.w, f.h, Fill(fill), regions, blocks, want, record);
            if (record) fwrite(want.data(), sizeof(uint32_t), want.size(), ref);
        }
    }
    if (!write && fgetc(ref) != EOF) { puts("trailing texture reference data"); return 2; }
    if (ferror(ref)) { perror(argv[2]); return 2; }
    if (fclose(ref)) { perror(argv[2]); return 2; }
    printf("%s %d of %d\n", good == total ? "PASS" : "FAIL", good, total);
    return good != total;
}}
