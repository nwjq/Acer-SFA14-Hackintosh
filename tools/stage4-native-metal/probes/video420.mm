// SPDX-License-Identifier: MIT
// Compare bi-planar Metal video imports against an Apple GPU with synthetic CoreVideo surfaces.
// Each view is reused for four different frames, alternating the first encoder and testing direct and indirect access.
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

constexpr unsigned W = 74, H = 42, N = W * H;
static NSString *const msl = @R"(
#include <metal_stdlib>
using namespace metal;
struct Video { texture2d<float> image [[id(0)]]; };
inline void extract(texture2d<float> t, texture2d<float> luma, texture2d<float> chroma,
                    device float4* out, uint2 p){
    constexpr sampler n(coord::normalized,filter::nearest,address::clamp_to_edge);
    constexpr sampler l(coord::normalized,filter::linear,address::clamp_to_edge);
    uint2 size=uint2(t.get_width(),t.get_height());
    float2 xy=(float2(p)+0.5f)/float2(size);
    uint k=p.y*size.x+p.x, count=size.x*size.y;
    out[k]=t.read(p);
    out[k+count]=t.sample(n,xy);
    out[k+2*count]=t.sample(l,xy+float2(0.5f,0.25f)/float2(size));
    out[k+3*count]=float4(luma.read(p).r,chroma.read(p/2).rg,1);
}
kernel void cs(texture2d<float> t [[texture(0)]], texture2d<float> y [[texture(1)]],
               texture2d<float> uv [[texture(2)]], device float4* out [[buffer(0)]],
               uint2 p [[thread_position_in_grid]]){
    extract(t,y,uv,out,p);
}
kernel void indirectCS(constant Video &v [[buffer(1)]], texture2d<float> y [[texture(1)]],
                       texture2d<float> uv [[texture(2)]], device float4* out [[buffer(0)]],
                       uint2 p [[thread_position_in_grid]]){
    extract(v.image,y,uv,out,p);
}
fragment void indirectFS(float4 p [[position]],constant Video &v [[buffer(1)]],
                         device float4 *out [[buffer(0)]]) {
    out[uint(p.y)*v.image.get_width()+uint(p.x)]=v.image.read(uint2(p.xy));
}
vertex float4 vs(uint i [[vertex_id]]) {
    return float4(i==1?3:-1,i==2?3:-1,0,1);
}
fragment void fs(float4 p [[position]],texture2d<float> t [[texture(0)]],
                 device float4 *out [[buffer(0)]]) {
    out[uint(p.y)*t.get_width()+uint(p.x)]=t.read(uint2(p.xy));
}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLArgumentEncoder> ae;
static id<MTLComputePipelineState> compute, indirectCompute;
static id<MTLRenderPipelineState> render, indirectRender;

static bool fill(CVPixelBufferRef pb, bool ten, unsigned frame) {
    if (CVPixelBufferLockBaseAddress(pb, 0))
        return false;
    for (unsigned i = 0; i < 2; i++) {
        auto base = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, i);
        size_t pitch = CVPixelBufferGetBytesPerRowOfPlane(pb, i);
        for (unsigned y = 0; y < (H >> i); y++)
            for (unsigned x = 0; x < W; x++) {
                unsigned v = (x * 17 + y * 3 + frame * 91) & 255;
                if (i) {
                    unsigned delta = (x * 9 + y * 23 + frame * 81) % 173;
                    v = (x & 1) ? 218 - delta : 32 + delta;
                }
                if (ten)
                    ((uint16_t *)(base + y * pitch))[x] = (v * 4 + ((x + y) & 3)) << 6;
                else
                    base[y * pitch + x] = v;
            }
    }
    return CVPixelBufferUnlockBaseAddress(pb, 0) == kCVReturnSuccess;
}

static bool run(CVPixelBufferRef pb, OSType fmt, CFStringRef matrix, FILE *file, bool write) {
    bool ten = fmt == 'x420' || fmt == 'xf20';
    if (matrix)
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, matrix, kCVAttachmentMode_ShouldPropagate);
    auto surf = CVPixelBufferGetIOSurface(pb);
    auto view = [&](MTLPixelFormat pixelFormat, unsigned plane) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixelFormat
                                                                    width:W >> plane
                                                                   height:H >> plane
                                                                mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead;
        return [dev newTextureWithDescriptor:d iosurface:surf plane:plane];
    };
    auto tex = view(MTLPixelFormat(ten ? 505 : 500), 0);
    auto y = view(ten ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm, 0);
    auto uv = view(ten ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm, 1);
    if (!tex || !y || !uv || tex.pixelFormat != MTLPixelFormat(ten ? 505 : 500))
        return false;
    constexpr size_t bytes = N * 4 * sizeof(float);
    auto out = [dev newBufferWithLength:5 * bytes options:MTLResourceStorageModeShared];
    auto args = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
    if (!out || !args)
        return false;
    [ae setArgumentBuffer:args offset:0];
    [ae setTexture:tex atIndex:0];
    std::vector<float> ref(4 * N);
    bool ok = true;
    for (unsigned frame = 0; frame < 4; frame++) {
        bool indirect = frame >= 2;
        if (!fill(pb, ten, frame))
            return false;
        memset(out.contents, 0xff, out.length);
        auto cb = [q commandBuffer];
        for (unsigned pass : {0u, 1u}) {
            if (pass == (frame & 1)) {
                auto c = [cb computeCommandEncoder];
                [c setComputePipelineState:indirect ? indirectCompute : compute];
                [c setBuffer:out offset:0 atIndex:0];
                [c setTexture:y atIndex:1];
                [c setTexture:uv atIndex:2];
                if (indirect) {
                    [c setBuffer:args offset:0 atIndex:1];
                    [c useResource:tex usage:MTLResourceUsageRead];
                } else
                    [c setTexture:tex atIndex:0];
                [c dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [c endEncoding];
            } else {
                auto desc = [MTLRenderPassDescriptor renderPassDescriptor];
                desc.renderTargetWidth = W;
                desc.renderTargetHeight = H;
                desc.defaultRasterSampleCount = 1;
                auto e = [cb renderCommandEncoderWithDescriptor:desc];
                [e setRenderPipelineState:indirect ? indirectRender : render];
                [e setFragmentBuffer:out offset:4 * bytes atIndex:0];
                if (indirect) {
                    [e setFragmentBuffer:args offset:0 atIndex:1];
                    [e useResource:tex usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                } else
                    [e setFragmentTexture:tex atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
            }
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"GPU %@", cb.error);
            return false;
        }
        auto a = (const float *)out.contents;
        for (unsigned k = 0; k < 5; k++) {
            const float *b = a + k * 4 * N;
            if (write) {
                if (fwrite(b, bytes, 1, file) != 1)
                    return false;
                std::copy(b, b + 4 * N, ref.begin());
            } else if (fread(ref.data(), bytes, 1, file) != 1)
                return false;
            unsigned bad = 0;
            float maxDiff = 0;
            for (unsigned i = 0; i < 4 * N; i++) {
                float delta = std::abs(b[i] - ref[i]);
                maxDiff = std::max(maxDiff, delta);
                if (!std::isfinite(b[i]) || b[i] < 0 || b[i] > 1 || (i % 4 == 3 && b[i] != 1) ||
                    delta > (k == 3 ? 0.000001f : 1.f / 1024)) {
                    if (!bad)
                        printf("first %u %.6f/%.6f ", i, b[i], ref[i]);
                    bad++;
                }
            }
            printf("frame=%u mode=%u bad=%u max=%.6f\n", frame, k, bad, maxDiff);
            ok &= bad == 0;
        }
    }
    return ok;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 || (strcmp(argv[1], "write") && strcmp(argv[1], "check")))
            return 2;
        bool write = !strcmp(argv[1], "write");
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib) {
            NSLog(@"library %@", err);
            return 2;
        }
        compute = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cs"] error:&err];
        auto d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"vs"];
        d.fragmentFunction = [lib newFunctionWithName:@"fs"];
        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        render = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        auto fn = [lib newFunctionWithName:@"indirectCS"];
        ae = [fn newArgumentEncoderWithBufferIndex:1];
        indirectCompute = [dev newComputePipelineStateWithFunction:fn error:&err];
        d.fragmentFunction = [lib newFunctionWithName:@"indirectFS"];
        indirectRender = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!compute || !render || !q || !ae || !indirectCompute || !indirectRender) {
            NSLog(@"pipeline %@", err);
            return 2;
        }
        FILE *file = fopen(argv[2], write ? "wb" : "rb");
        if (!file)
            return 2;
        unsigned total = 0, failed = 0;
        CFStringRef matrices[] = {nullptr, kCVImageBufferYCbCrMatrix_ITU_R_601_4,
                                  kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVImageBufferYCbCrMatrix_ITU_R_2020,
                                  kCVImageBufferYCbCrMatrix_SMPTE_240M_1995};
        for (OSType f : {'420v', '420f', 'x420', 'xf20'})
            for (auto matrix : matrices)
                @autoreleasepool {
                    NSDictionary *attr = @{
                        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
                        (id)kCVPixelBufferMetalCompatibilityKey : @YES
                    };
                    CVPixelBufferRef pb = nullptr;
                    if (CVPixelBufferCreate(kCFAllocatorDefault, W, H, f, (__bridge CFDictionaryRef)attr, &pb))
                        return 2;
                    printf("fmt=%08x matrix=%s\n", f,
                           matrix ? [(__bridge NSString *)matrix UTF8String] : "default");
                    bool ok = run(pb, f, matrix, file, write);
                    CVPixelBufferRelease(pb);
                    failed += !ok;
                    total++;
                }
        if (!write && fgetc(file) != EOF)
            return 2;
        if (fclose(file))
            return 2;
        printf("Passed %u failed %u\n", total - failed, failed);
        return failed ? 1 : 0;
    }
}
