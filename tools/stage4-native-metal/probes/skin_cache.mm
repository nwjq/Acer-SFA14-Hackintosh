// Typed buffers bound the way a skin cache binds them: written by compute, read by a vertex shader.
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
static NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
struct G { uint count; uint inPos; uint outPos; uint inTan; uint outTan; };
kernel void skin(constant G &g [[buffer(2)]],
  texture_buffer<float, access::write> tanOut [[texture(0)]],
  texture_buffer<float, access::write> posOut [[texture(1)]],
  texture_buffer<float> bones [[texture(2)]],
  texture_buffer<uint> weights [[texture(3)]],
  texture_buffer<float> tanIn [[texture(4)]],
  texture_buffer<float> posIn [[texture(5)]],
  uint i [[thread_position_in_grid]]) {
  if (i >= g.count) return;
  uint p = g.inPos + i * 3;
  float3 v = float3(posIn.read(p).x, posIn.read(p + 1).x, posIn.read(p + 2).x);
  uint b = (weights.read(i).x & 0xffu) * 3;
  float3 r = float3(dot(bones.read(b), float4(v, 1)), dot(bones.read(b + 1), float4(v, 1)), dot(bones.read(b + 2), float4(v, 1)));
  uint q = g.outPos + i * 3;
  posOut.write(float4(r.x), q); posOut.write(float4(r.y), q + 1); posOut.write(float4(r.z), q + 2);
  tanOut.write(tanIn.read(g.inTan + i * 2), g.outTan + i * 2);
  tanOut.write(tanIn.read(g.inTan + i * 2 + 1), g.outTan + i * 2 + 1);
}
struct O { float4 p [[position]]; float s [[point_size]]; float4 c; };
vertex O vs(uint i [[vertex_id]], texture_buffer<float> pos [[texture(0)]], texture_buffer<float> tan [[texture(1)]], constant G &g [[buffer(0)]]) {
  O o; uint q = g.outPos + i * 3; float3 v = float3(pos.read(q).x, pos.read(q + 1).x, pos.read(q + 2).x);
  o.p = float4((v.x + .5) / 32 - 1, 1 - (v.y + .5) / 32, 0, 1); o.s = 1; o.c = tan.read(g.outTan + i * 2) * .5 + .5; return o; }
fragment float4 fs(O o [[stage_in]]) { return o.c; }
)";
int main() { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil;
  id<MTLLibrary> l = [d newLibraryWithSource:src options:nil error:&e]; if (!l) { printf("library %s\n", e.description.UTF8String); return 1; }
  id<MTLComputePipelineState> cp = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"skin"] error:&e];
  MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new]; rd.vertexFunction = [l newFunctionWithName:@"vs"]; rd.fragmentFunction = [l newFunctionWithName:@"fs"];
  rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm; id<MTLRenderPipelineState> rp = [d newRenderPipelineStateWithDescriptor:rd error:&e];
  if (!cp || !rp) { printf("pipeline %s\n", e.description.UTF8String); return 1; }
  const unsigned n = 4096; int bad = 0;
  for (MTLPixelFormat tf : {MTLPixelFormatRGBA8Snorm, MTLPixelFormatRGBA16Snorm, MTLPixelFormatRGBA16Float})
  for (int mode = 0; mode < 6; mode++) {           // storage of inputs, offset of the views, encoder kind
    bool priv = mode & 1, conc = mode >= 4; size_t off = mode >= 2 ? 1024 : 0;
    size_t ts = tf == MTLPixelFormatRGBA8Snorm ? 4 : 8;
    auto buf = [&](size_t len, bool gpu) { return [d newBufferWithLength:len + off options:gpu ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared]; };
    auto view = [&](id<MTLBuffer> b, MTLPixelFormat f, size_t width, MTLTextureUsage u) {
      MTLTextureDescriptor *t = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:f width:width resourceOptions:b.resourceOptions usage:u];
      return [b newTextureWithDescriptor:t offset:off bytesPerRow:0 + b.length - off]; };
    uint32_t g[5] = {n, 6, 12, 2, 4};
    id<MTLBuffer> posIn = buf((n * 3 + 64) * 4, false), bones = buf(64 * 48, false), w = buf(n * 4, false), tanIn = buf((n * 2 + 32) * ts, false);
    float *p = (float *)((char *)posIn.contents + off) + g[1]; float *b = (float *)((char *)bones.contents + off); uint32_t *wp = (uint32_t *)((char *)w.contents + off);
    for (unsigned i = 0; i < n; i++) { p[i * 3] = i % 64; p[i * 3 + 1] = i / 64; p[i * 3 + 2] = 1; wp[i] = i % 64; }
    memset(b, 0, 64 * 48); for (unsigned k = 0; k < 64; k++) { b[k * 12] = b[k * 12 + 5] = b[k * 12 + 10] = 1; b[k * 12 + 11] = k; }
    for (size_t i = 0; i < (n * 2 + 32) * 4; i++) { char *t = (char *)tanIn.contents + off; if (ts == 4) ((int8_t *)t)[i] = 127; else ((uint16_t *)t)[i] = tf == MTLPixelFormatRGBA16Snorm ? 32767 : 0x3c00; }
    id<MTLCommandBuffer> c = [q commandBuffer];
    if (priv) { id<MTLBlitCommandEncoder> bl = [c blitCommandEncoder]; for (id<MTLBuffer> __strong *x : {&posIn, &bones, &w, &tanIn}) { id<MTLBuffer> y = [d newBufferWithLength:(*x).length options:MTLResourceStorageModePrivate]; [bl copyFromBuffer:*x sourceOffset:0 toBuffer:y destinationOffset:0 size:(*x).length]; *x = y; } [bl endEncoding]; }
    id<MTLBuffer> posOut = buf((n * 3 + 64) * 4, priv), tanOut = buf((n * 2 + 32) * ts, priv);
    id<MTLTexture> po = view(posOut, MTLPixelFormatR32Float, n * 3 + 64, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite), to = view(tanOut, tf, n * 2 + 32, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    id<MTLTexture> all[6] = {to, po, view(bones, MTLPixelFormatRGBA32Float, 192, MTLTextureUsageShaderRead), view(w, MTLPixelFormatR32Uint, n, MTLTextureUsageShaderRead), view(tanIn, tf, n * 2 + 32, MTLTextureUsageShaderRead), view(posIn, MTLPixelFormatR32Float, n * 3 + 64, MTLTextureUsageShaderRead)};
    for (auto t : all) if (!t) { printf("no view, format %lu mode %d\n", tf, mode); bad++; goto next; }
    {
    id<MTLComputeCommandEncoder> ce = [c computeCommandEncoderWithDispatchType:conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
    [ce setComputePipelineState:cp]; [ce setBytes:g length:20 atIndex:2]; for (int i = 0; i < 6; i++) [ce setTexture:all[i] atIndex:i];
    [ce dispatchThreadgroups:MTLSizeMake(n / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [ce endEncoding];
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO]; t.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> rt = [d newTextureWithDescriptor:t]; MTLRenderPassDescriptor *pd = [MTLRenderPassDescriptor new]; pd.colorAttachments[0].texture = rt; pd.colorAttachments[0].loadAction = MTLLoadActionClear; pd.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> re = [c renderCommandEncoderWithDescriptor:pd]; [re setRenderPipelineState:rp]; [re setVertexBytes:g length:20 atIndex:0]; [re setVertexTexture:po atIndex:0]; [re setVertexTexture:to atIndex:1];
    [re drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:n]; [re endEncoding];
    id<MTLBuffer> out = [d newBufferWithLength:64 * 64 * 4 options:0], outP = [d newBufferWithLength:posOut.length options:0];
    id<MTLBlitCommandEncoder> bl = [c blitCommandEncoder]; [bl copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 64, 1) toBuffer:out destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:0];
    [bl copyFromBuffer:posOut sourceOffset:0 toBuffer:outP destinationOffset:0 size:posOut.length]; [bl endEncoding]; [c commit]; [c waitUntilCompleted];
    unsigned wrongV = 0, px = 0; float *r = (float *)((char *)outP.contents + off) + g[2];
    for (unsigned i = 0; i < n; i++) wrongV += r[i * 3] != i % 64 || r[i * 3 + 1] != i / 64 || r[i * 3 + 2] != 1 + i % 64;
    for (unsigned i = 0; i < n; i++) px += ((uint32_t *)out.contents)[i] == 0xffffffff;
    printf("format %lu mode %d: %u of %u vertices wrong (first %g %g %g), %u of %u points drawn, %s\n", tf, mode, wrongV, n, r[3], r[4], r[5], px, n, c.error ? c.error.localizedDescription.UTF8String : "ok"); bad += wrongV || px != n || c.error;
    }
    next:;
  }
  {  // More queries in one pass than the 2048 that used to fit. Every third one tests an empty scissor.
    const unsigned m = 5000; id<MTLBuffer> vis = [d newBufferWithLength:m * 8 options:0], pos = [d newBufferWithLength:12 * 4 options:0], tan = [d newBufferWithLength:64 options:0];
    auto view = [&](id<MTLBuffer> b, MTLPixelFormat f, size_t w) { return [b newTextureWithDescriptor:[MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:f width:w resourceOptions:0 usage:MTLTextureUsageShaderRead] offset:0 bytesPerRow:b.length]; };
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO]; t.usage = MTLTextureUsageRenderTarget;
    MTLRenderPassDescriptor *pd = [MTLRenderPassDescriptor new]; pd.colorAttachments[0].texture = [d newTextureWithDescriptor:t]; pd.colorAttachments[0].loadAction = MTLLoadActionClear; pd.visibilityResultBuffer = vis;
    id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLRenderCommandEncoder> re = [c renderCommandEncoderWithDescriptor:pd]; uint32_t g[5] = {}; [re setRenderPipelineState:rp]; [re setVertexBytes:g length:20 atIndex:0];
    [re setVertexTexture:view(pos, MTLPixelFormatR32Float, 12) atIndex:0]; [re setVertexTexture:view(tan, MTLPixelFormatRGBA8Snorm, 16) atIndex:1];
    for (unsigned i = 0; i < m; i++) { [re setScissorRect:i % 3 ? MTLScissorRect{0, 0, 64, 64} : MTLScissorRect{32, 32, 8, 8}]; [re setVisibilityResultMode:i & 1 ? MTLVisibilityResultModeCounting : MTLVisibilityResultModeBoolean offset:i * 8]; [re drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:1]; }
    [re endEncoding]; [c commit]; [c waitUntilCompleted]; unsigned wrong = 0; for (unsigned i = 0; i < m; i++) wrong += (((uint64_t *)vis.contents)[i] != 0) != (i % 3 != 0);
    printf("queries: %u of %u wrong, %s\n", wrong, m, c.error ? c.error.localizedDescription.UTF8String : "ok"); bad += wrong || c.error; }
  printf("%s\n", bad ? "FAILED" : "PASSED"); return bad != 0; } }
