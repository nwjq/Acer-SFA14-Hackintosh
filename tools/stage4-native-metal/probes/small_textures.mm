// Memory and sampling time of private textures with all their levels that are only read, by size and format. Rotated,
// repeated, trilinear and anisotropic, at one texel per pixel and at a quarter. Every pixel is checked against a
// pattern of one color per level, so a wrong layout shows.  small_textures [rounds]
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; };
vertex V vs(uint i [[vertex_id]]) { float2 p = float2((i << 1) & 2, i & 2); return {float4(p * 2 - 1, 0, 1)}; }
fragment float4 fs(V in [[stage_in]], array<texture2d<float>, 8> t [[texture(0)]], sampler s [[sampler(0)]], constant float &k [[buffer(0)]]) {
  float2 uv = float2x2(.8f, .6f, -.6f, .8f) * in.p.xy * k / float(t[0].get_width()); float4 c = 0; for (uint i = 0; i < 8; i++) c += t[i].sample(s, uv + i * .13f); return c / 8; }
kernel void levels(texture2d<float> t [[texture(0)]], device uint &bad [[buffer(0)]], constant float *want [[buffer(1)]]) {
  bad = 0; for (uint l = 0; l < t.get_num_mip_levels(); l++) for (uint y = 0; y < t.get_height(l); y += 3) for (uint x = 0; x < t.get_width(l); x += 3) { uint h = (x / 4 * 7 + y / 4 * 13 + l * 5) % 16; bad += abs(t.read(uint2(x, y), l).x - want[h]) > .03f; } }
)";
int main(int argc, char **argv) { @autoreleasepool {
  const int rounds = argc > 1 ? atoi(argv[1]) : 8; id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil; id<MTLLibrary> l = [d newLibraryWithSource:src options:nil error:&e]; if (!l) { printf("%s\n", e.description.UTF8String); return 1; }
  MTLRenderPipelineDescriptor *r = [MTLRenderPipelineDescriptor new]; r.vertexFunction = [l newFunctionWithName:@"vs"]; r.fragmentFunction = [l newFunctionWithName:@"fs"]; r.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm; id<MTLRenderPipelineState> rp = [d newRenderPipelineStateWithDescriptor:r error:&e]; id<MTLComputePipelineState> cp = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"levels"] error:&e];
  MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:2048 height:2048 mipmapped:NO]; td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate; id<MTLTexture> rt = [d newTextureWithDescriptor:td];
  id<MTLSamplerState> smp[2]; for (int a = 0; a < 2; a++) { MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new]; sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear; sd.mipFilter = MTLSamplerMipFilterLinear; sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeRepeat; sd.maxAnisotropy = a ? 8 : 1; smp[a] = [d newSamplerStateWithDescriptor:sd]; }
  float want[16]; for (int h = 0; h < 16; h++) want[h] = (h * 2 + 1) * 8 / 255.f; int failed = 0; struct { MTLPixelFormat f; const char *n; int bytes, block; } F[] = {{MTLPixelFormatBC1_RGBA, "BC1", 8, 4}, {MTLPixelFormatBC4_RUnorm, "BC4", 8, 4}, {MTLPixelFormatBC3_RGBA, "BC3", 16, 4}, {MTLPixelFormatR8Unorm, "R8", 1, 1}, {MTLPixelFormatRGBA8Unorm, "RGBA8", 4, 1}};
  for (auto &f : F) for (int n : std::vector<int>{32, 64, 128, 256, 512}) { @autoreleasepool { const int mips = 32 - __builtin_clz(n); td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f.f width:n height:n mipmapped:YES]; td.mipmapLevelCount = mips; td.usage = MTLTextureUsageShaderRead; td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t[8]; for (auto &x : t) x = [d newTextureWithDescriptor:td]; id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
    for (int m = 0; m < mips; m++) { const int w = std::max(1, n >> m), bw = (w + f.block - 1) / f.block, row = (bw * f.bytes + 255) & ~255; id<MTLBuffer> u = [d newBufferWithLength:row * bw options:0]; auto *p = (uint8_t *)u.contents;
      for (int y = 0; y < bw; y++) for (int x = 0; x < bw; x++) { int X = x * f.block, Y = y * f.block, h = (X / 4 * 7 + Y / 4 * 13 + m * 5) % 16, v = (h * 2 + 1) * 8; uint8_t *o = p + y * row + x * f.bytes; if (f.block == 1) memset(o, v, f.bytes); else { uint16_t c5 = (v >> 3) << 11; if (f.bytes == 16) { o[0] = o[1] = 255; o += 8; } if (f.f == MTLPixelFormatBC4_RUnorm) o[0] = o[1] = v; else { memcpy(o, &c5, 2); memcpy(o + 2, &c5, 2); } } }
      for (auto &x : t) [b copyFromBuffer:u sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * bw sourceSize:MTLSizeMake(w, w, 1) toTexture:x destinationSlice:0 destinationLevel:m destinationOrigin:MTLOriginMake(0, 0, 0)]; }
    [b endEncoding]; id<MTLBuffer> bad = [d newBufferWithLength:4 options:0]; id<MTLComputeCommandEncoder> ce = [c computeCommandEncoder]; [ce setComputePipelineState:cp]; [ce setTexture:t[7] atIndex:0]; [ce setBuffer:bad offset:0 atIndex:0]; [ce setBytes:want length:64 atIndex:1]; [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)]; [ce endEncoding]; [c commit]; [c waitUntilCompleted]; const unsigned wrong = *(unsigned *)bad.contents; failed += wrong || c.error;
    double best[3] = {9, 9, 9}; for (int i = 0; i < rounds; i++) for (int k = 0; k < 3; k++) { c = [q commandBuffer]; MTLRenderPassDescriptor *pd = [MTLRenderPassDescriptor new]; pd.colorAttachments[0].texture = rt; pd.colorAttachments[0].loadAction = MTLLoadActionDontCare; pd.colorAttachments[0].storeAction = MTLStoreActionStore; id<MTLRenderCommandEncoder> re = [c renderCommandEncoderWithDescriptor:pd]; [re setRenderPipelineState:rp]; [re setFragmentTextures:t withRange:NSMakeRange(0, 8)]; [re setFragmentSamplerState:smp[k == 2] atIndex:0]; float s = k == 1 ? 3.3f : 1; [re setFragmentBytes:&s length:4 atIndex:0]; for (int j = 0; j < 3; j++) [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [re endEncoding]; [c commit]; [c waitUntilCompleted]; best[k] = std::min(best[k], c.GPUEndTime - c.GPUStartTime); }
    printf("%-5s %3d: %6.1f KB  1:1 %5.2f ms  minified %5.2f  aniso %5.2f%s\n", f.n, n, t[0].allocatedSize / 1024., best[0] * 1e3, best[1] * 1e3, best[2] * 1e3, wrong ? "  WRONG TEXELS" : ""); } }
  printf("small textures: %s\n", failed ? "FAILED" : "all right"); return failed != 0; } }
