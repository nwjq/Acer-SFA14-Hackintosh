// Typed buffers rewritten by compute and read again in every frame. A stale cache line shows as a point of an older frame.
#import <Metal/Metal.h>
#include <cstdio>
static NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void move(texture_buffer<float, access::write> out [[texture(0)]], texture_buffer<float> in [[texture(1)]], constant float &k [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float w = 0; for (uint n = 0; n < 200; n++) w += sin(float(n + i)) * 1e-9f; out.write(float4(in.read(i).x + k + w), i); }
kernel void copy(texture_buffer<float, access::write> out [[texture(0)]], texture_buffer<float> in [[texture(1)]], constant float &k [[buffer(0)]], uint i [[thread_position_in_grid]]) { out.write(in.read(i), i); }
kernel void rawcopy(texture_buffer<float, access::write> out [[texture(0)]], device const float *in [[buffer(1)]], constant float &k [[buffer(0)]], uint i [[thread_position_in_grid]]) { out.write(float4(in[i]), i); }
struct O { float4 p [[position]]; float s [[point_size]]; float4 c [[flat]]; };
vertex O vs(uint i [[vertex_id]], texture_buffer<float> v [[texture(0)]], texture_buffer<float> prev [[texture(1)]], constant float &k [[buffer(0)]], constant float &pk [[buffer(1)]]) {
  O o; o.p = float4((i % 64 + .5) / 32 - 1, 1 - (i / 64 + .5) / 32, 0, 1); o.s = 1; o.c = float4(round(v.read(i).x) == float(i) + k, round(prev.read(i).x) == float(i) + pk, 0, 1); return o; }
fragment float4 fs(O o [[stage_in]]) { return o.c; }
)";
int main() { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil;
  id<MTLLibrary> l = [d newLibraryWithSource:src options:nil error:&e]; if (!l) { printf("%s\n", e.description.UTF8String); return 1; }
  auto cp = [&](NSString *n) { return [d newComputePipelineStateWithFunction:[l newFunctionWithName:n] error:nil]; };
  id<MTLComputePipelineState> move = cp(@"move"), copy = cp(@"copy"), raw = cp(@"rawcopy");
  MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new]; rd.vertexFunction = [l newFunctionWithName:@"vs"]; rd.fragmentFunction = [l newFunctionWithName:@"fs"]; rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
  id<MTLRenderPipelineState> rp = [d newRenderPipelineStateWithDescriptor:rd error:&e]; const unsigned n = 4096; int bad = 0;
  // How the writes are ordered against the next use.
  const char *names[] = {"serial encoder", "concurrent, memory barrier buffers", "concurrent, memory barrier textures", "concurrent, barrier on the buffer", "concurrent, fence, untracked", "concurrent, barrier on the view"};
  for (int mode = 0; mode < 6; mode++) for (int chain = 0; chain < 3; chain++) { @autoreleasepool {
    MTLResourceOptions o = MTLResourceStorageModePrivate | (mode == 4 ? MTLResourceHazardTrackingModeUntracked : 0);
    id<MTLBuffer> in = [d newBufferWithLength:n * 4 options:0], b[4]; id<MTLTexture> t[4]; for (unsigned i = 0; i < n; i++) ((float *)in.contents)[i] = i;
    auto view = [&](id<MTLBuffer> x) { return [x newTextureWithDescriptor:[MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatR32Float width:n resourceOptions:x.resourceOptions usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite] offset:0 bytesPerRow:n * 4]; };
    for (int i = 0; i < 4; i++) { b[i] = [d newBufferWithLength:n * 4 options:o]; t[i] = view(b[i]); } id<MTLTexture> ti = view(in); id<MTLFence> f = [d newFence];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO]; td.usage = MTLTextureUsageRenderTarget;
    const int frames = 60; id<MTLBuffer> res = [d newBufferWithLength:frames * 64 * 64 * 4 options:0]; id<MTLCommandBuffer> c = nil;
    for (int fr = 0; fr < frames; fr++) { c = [q commandBuffer]; float k = fr * 7 + 1, pk = fr ? k - 7 : 1; int cur = fr & 1, old = fr ? cur ^ 1 : cur;  // current and previous positions change places
      id<MTLComputeCommandEncoder> ce = [c computeCommandEncoderWithDispatchType:mode ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial]; if (mode == 4) [ce waitForFence:f];
      auto barrier = [&](int i) { if (mode == 1) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers]; if (mode == 2) [ce memoryBarrierWithScope:MTLBarrierScopeTextures | MTLBarrierScopeBuffers]; if (mode == 3) { id<MTLResource> r = b[i]; [ce memoryBarrierWithResources:&r count:1]; } if (mode == 5) { id<MTLResource> r = t[i]; [ce memoryBarrierWithResources:&r count:1]; } if (mode == 4) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
      auto run = [&](id<MTLComputePipelineState> p, int to, id<MTLTexture> from, id<MTLBuffer> fb) { [ce setComputePipelineState:p]; [ce setBytes:&k length:4 atIndex:0]; [ce setTexture:t[to] atIndex:0]; [ce setTexture:from atIndex:1]; if (fb) [ce setBuffer:fb offset:0 atIndex:1]; [ce dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; };
      if (!chain) run(move, cur, ti, nil); else { run(move, 2, ti, nil); barrier(2); run(chain == 1 ? copy : raw, cur, t[2], b[2]); } barrier(cur);
      if (mode == 4) [ce updateFence:f]; [ce endEncoding];
      id<MTLTexture> rt = [d newTextureWithDescriptor:td]; MTLRenderPassDescriptor *pd = [MTLRenderPassDescriptor new]; pd.colorAttachments[0].texture = rt; pd.colorAttachments[0].loadAction = MTLLoadActionClear; pd.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> re = [c renderCommandEncoderWithDescriptor:pd]; if (mode == 4) [re waitForFence:f beforeStages:MTLRenderStageVertex]; [re setRenderPipelineState:rp]; [re setVertexTexture:t[cur] atIndex:0]; [re setVertexTexture:t[old] atIndex:1]; [re setVertexBytes:&k length:4 atIndex:0]; [re setVertexBytes:&pk length:4 atIndex:1];
      [re drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:n]; if (mode == 4) [re updateFence:f afterStages:MTLRenderStageVertex]; [re endEncoding];
      id<MTLBlitCommandEncoder> bl = [c blitCommandEncoder]; [bl copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(64, 64, 1) toBuffer:res destinationOffset:fr * 64 * 64 * 4 destinationBytesPerRow:256 destinationBytesPerImage:0]; [bl endEncoding]; [c commit]; }
    [c waitUntilCompleted]; unsigned wc = 0, wp = 0, wf = 0; for (int fr = 0; fr < frames; fr++) { unsigned x = 0; for (unsigned i = 0; i < n; i++) { uint32_t v = ((uint32_t *)res.contents)[fr * n + i]; wc += (v & 255) != 255; wp += (v >> 8 & 255) != 255; x += (v & 0xffff) != 0xffff; } wf += x != 0; }
    printf("%-36s %-22s current wrong %u, previous wrong %u, in %u of %d frames\n", names[mode], chain == 0 ? "one dispatch" : chain == 1 ? "then typed read" : "then buffer read", wc, wp, wf, frames); bad += wf != 0; } }
  printf("%s\n", bad ? "FAILED" : "PASSED"); return bad != 0; } }
