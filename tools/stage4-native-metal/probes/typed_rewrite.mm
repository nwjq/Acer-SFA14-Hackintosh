// Shaders read memory through the texture units, compute rewrites it, shaders read it again, all in one encoder.
#import <Metal/Metal.h>
#include <cstdio>
static NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void wt(texture_buffer<uint, access::write> t [[texture(0)]], device uint *b [[buffer(0)]], constant uint &k [[buffer(1)]], uint i [[thread_position_in_grid]]) { t.write(uint4(i * 4 + k), i); }
kernel void wb(texture_buffer<uint, access::read> t [[texture(0)]], device uint *b [[buffer(0)]], constant uint &k [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = i * 4 + k; }
kernel void wa(texture_buffer<uint, access::read> t [[texture(0)]], device atomic_uint *b [[buffer(0)]], constant uint &k [[buffer(1)]], uint i [[thread_position_in_grid]]) { atomic_exchange_explicit(&b[i], i * 4 + k, memory_order_relaxed); }
kernel void rt(texture_buffer<uint, access::read> t [[texture(0)]], device const uint *b [[buffer(0)]], constant uint &k [[buffer(1)]], device uint *o [[buffer(2)]], uint i [[thread_position_in_grid]]) { o[i] = t.read(i).x; }
kernel void rb(texture_buffer<uint, access::read> t [[texture(0)]], device const uint *b [[buffer(0)]], constant uint &k [[buffer(1)]], device uint *o [[buffer(2)]], uint i [[thread_position_in_grid]]) { o[i] = b[i]; }
kernel void rc(texture_buffer<uint, access::read> t [[texture(0)]], constant uint *b [[buffer(0)]], constant uint &k [[buffer(1)]], device uint *o [[buffer(2)]], uint i [[thread_position_in_grid]]) { o[i] = b[i]; }
)";
int main() { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil;
  id<MTLLibrary> l = [d newLibraryWithSource:src options:nil error:&e]; if (!l) { printf("%s\n", e.description.UTF8String); return 1; }
  const char *ws[] = {"wt", "wb", "wa"}, *rs[] = {"rt", "rb", "rc"}, *wn[] = {"typed write", "buffer write", "atomic write"}, *rn[] = {"typed read", "buffer read", "constant read"};
  const char *modes[] = {"serial", "scope buffers", "scope textures", "resource buffer", "resource view", "fences between encoders", "indirect, scope buffers"};
  const unsigned n = 2048, rounds = 24; int bad = 0;
  for (int mode = 0; mode < 7; mode++) for (int w = 0; w < 3; w++) for (int r = 0; r < 3; r++) { @autoreleasepool {
    id<MTLComputePipelineState> pw = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@(ws[w])] error:&e], pr = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@(rs[r])] error:&e]; if (!pw || !pr) { printf("%s\n", e.description.UTF8String); return 1; }
    MTLResourceOptions o = MTLResourceStorageModePrivate | (mode == 5 ? MTLResourceHazardTrackingModeUntracked : 0);
    id<MTLBuffer> b = [d newBufferWithLength:n * 4 options:o], out = [d newBufferWithLength:n * 4 * rounds options:0], args = [d newBufferWithBytes:(uint32_t[3]){n / 64, 1, 1} length:12 options:0];
    id<MTLTexture> t = [b newTextureWithDescriptor:[MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:n resourceOptions:o usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite] offset:0 bytesPerRow:n * 4];
    id<MTLFence> f = [d newFence]; id<MTLCommandBuffer> c = [q commandBuffer]; MTLDispatchType dt = mode ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial; id<MTLComputeCommandEncoder> ce = [c computeCommandEncoderWithDispatchType:dt];
    auto sync = [&] { id<MTLResource> res = mode == 3 ? (id<MTLResource>)b : t; if (mode == 1 || mode == 6) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers]; else if (mode == 2) [ce memoryBarrierWithScope:MTLBarrierScopeTextures]; else if (mode == 3 || mode == 4) [ce memoryBarrierWithResources:&res count:1];
      else if (mode == 5) { [ce updateFence:f]; [ce endEncoding]; ce = [c computeCommandEncoderWithDispatchType:dt]; [ce waitForFence:f]; } };
    auto go = [&](id<MTLComputePipelineState> p, uint32_t k, int at) { [ce setComputePipelineState:p]; [ce setTexture:t atIndex:0]; [ce setBuffer:b offset:0 atIndex:0]; [ce setBytes:&k length:4 atIndex:1]; if (at >= 0) [ce setBuffer:out offset:at * n * 4 atIndex:2];
      if (mode == 6) [ce dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; else [ce dispatchThreadgroups:MTLSizeMake(n / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; sync(); };
    for (unsigned k = 0; k < rounds; k++) { go(pw, k + 1, -1); go(pr, 0, k); }
    [ce endEncoding]; [c commit]; [c waitUntilCompleted]; unsigned wrong = 0, late = 0; uint32_t *v = (uint32_t *)out.contents;
    for (unsigned k = 0; k < rounds; k++) for (unsigned i = 0; i < n; i++) { uint32_t got = v[k * n + i], want = i * 4 + k + 1; wrong += got != want; late += got < want; }
    // A barrier for textures alone does not have to order buffer accesses, and the other way round.
    bool counts = !(mode == 2 && (w || r)) ; if (wrong) printf("%-24s %-12s %-13s %u of %u wrong, %u old%s\n", modes[mode], wn[w], rn[r], wrong, n * rounds, late, counts ? "" : " (not counted)"); bad += wrong && counts; } }
  printf("%s\n", bad ? "FAILED" : "PASSED"); return bad != 0; } }
