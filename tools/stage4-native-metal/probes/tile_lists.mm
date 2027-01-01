// Tile classification as renderers do it: count tiles and list them on the GPU, then run one group for each listed
// tile through an indirect dispatch. A count or list read too early leaves tiles out or runs old ones.
#import <Metal/Metal.h>
#include <cstdio>
#include <initializer_list>
static NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
constant uint W = 190, H = 120;
static bool wanted(uint2 t, uint k) { uint h = t.x * 73856093u ^ t.y * 19349663u ^ k * 83492791u; return ((h >> 7) & 7u) < (k & 7u) + 1u; }
kernel void clear(device uint *args [[buffer(0)]], uint i [[thread_position_in_grid]]) { args[i] = i % 3 ? 1 : 0; }
kernel void clear_t(texture_buffer<uint, access::write> args [[texture(0)]], uint i [[thread_position_in_grid]]) { args.write(uint4(i % 3 ? 1 : 0), i); }
kernel void classify(device atomic_uint *args [[buffer(0)]], device uint *list [[buffer(1)]], constant uint &k [[buffer(2)]], uint2 t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], threadgroup atomic_uint &any [[threadgroup(0)]]) {
  if (i == 0) atomic_store_explicit(&any, 0, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup); atomic_fetch_or_explicit(&any, wanted(t, k), memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0 && atomic_load_explicit(&any, memory_order_relaxed)) list[atomic_fetch_add_explicit(&args[0], 1, memory_order_relaxed)] = t.x | t.y << 16; }
kernel void classify_t(device atomic_uint *args [[buffer(0)]], texture_buffer<uint, access::write> list [[texture(1)]], constant uint &k [[buffer(2)]], uint2 t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) { if (i == 0 && wanted(t, k)) list.write(uint4(t.x | t.y << 16), atomic_fetch_add_explicit(&args[0], 1, memory_order_relaxed)); }
kernel void shade(texture2d<float, access::write> o [[texture(2)]], device const uint *list [[buffer(1)]], constant uint &k [[buffer(2)]], uint2 g2 [[threadgroup_position_in_grid]], uint2 p [[thread_position_in_threadgroup]]) { uint v = list[g2.x]; o.write(float4(k, 1, 0, 0), uint2(v & 0xffff, v >> 16) * 8 + p); }
kernel void shade_t(texture2d<float, access::write> o [[texture(2)]], texture_buffer<uint> list [[texture(1)]], constant uint &k [[buffer(2)]], uint2 g2 [[threadgroup_position_in_grid]], uint2 p [[thread_position_in_threadgroup]]) { uint v = list.read(g2.x).x; o.write(float4(k, 1, 0, 0), uint2(v & 0xffff, v >> 16) * 8 + p); }
kernel void wipe(texture2d<float, access::write> o [[texture(2)]], uint2 p [[thread_position_in_grid]]) { o.write(float4(0), p); }
kernel void check(texture2d<float> o [[texture(2)]], constant uint &k [[buffer(2)]], device atomic_uint *r [[buffer(3)]], uint2 p [[thread_position_in_grid]]) { float v = o.read(p).x; if (v != (wanted(p / 8, k) ? float(k) : 0.f)) atomic_fetch_add_explicit(&r[v == 0 ? 0 : 1], 1, memory_order_relaxed); }
)";
int main() { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil;
  id<MTLLibrary> l = [d newLibraryWithSource:src options:nil error:&e]; if (!l) { printf("%s\n", e.description.UTF8String); return 1; }
  auto cp = [&](NSString *n) { return [d newComputePipelineStateWithFunction:[l newFunctionWithName:n] error:nil]; }; int bad = 0; const unsigned W = 190, H = 120, rounds = 40;
  const char *modes[] = {"serial", "concurrent, buffers and textures", "concurrent, resources", "encoder each", "encoder each, fences, untracked"};
  for (int typed = 0; typed < 2; typed++) for (int mode = 0; mode < 5; mode++) for (MTLPixelFormat pf : {MTLPixelFormatRGBA16Float, MTLPixelFormatRG11B10Float}) { @autoreleasepool {
    id<MTLComputePipelineState> pc = cp(typed ? @"clear_t" : @"clear"), pl = cp(typed ? @"classify_t" : @"classify"), ps = cp(typed ? @"shade_t" : @"shade"), pw = cp(@"wipe"), pk = cp(@"check");
    MTLResourceOptions o = MTLResourceStorageModePrivate | (mode == 4 ? MTLResourceHazardTrackingModeUntracked : 0); id<MTLBuffer> args = [d newBufferWithLength:256 options:o], list = [d newBufferWithLength:W * H * 4 options:o], res = [d newBufferWithLength:rounds * 8 options:0];
    auto view = [&](id<MTLBuffer> b) { return [b newTextureWithDescriptor:[MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:b.length / 4 resourceOptions:o usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite] offset:0 bytesPerRow:b.length]; };
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:W * 8 height:H * 8 mipmapped:NO]; td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; td.storageMode = MTLStorageModePrivate; if (mode == 4) td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    id<MTLTexture> ta = view(args), tl = view(list), img = [d newTextureWithDescriptor:td]; id<MTLFence> f = [d newFence]; id<MTLCommandBuffer> c = [q commandBuffer]; MTLDispatchType dt = mode == 1 || mode == 2 ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial; id<MTLComputeCommandEncoder> ce = [c computeCommandEncoderWithDispatchType:dt];
    auto bind = [&](id<MTLComputePipelineState> p, uint32_t k) { [ce setComputePipelineState:p]; [ce setBuffer:args offset:0 atIndex:0]; [ce setBuffer:list offset:0 atIndex:1]; [ce setBytes:&k length:4 atIndex:2]; [ce setTexture:ta atIndex:0]; [ce setTexture:tl atIndex:1]; [ce setTexture:img atIndex:2]; [ce setThreadgroupMemoryLength:16 atIndex:0]; };
    auto sync = [&] { if (mode == 1) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures]; else if (mode == 2) { id<MTLResource> r[] = {args, list, img}; [ce memoryBarrierWithResources:r count:3]; } else if (mode >= 3) { if (mode == 4) [ce updateFence:f]; [ce endEncoding]; ce = [c computeCommandEncoderWithDispatchType:dt]; if (mode == 4) [ce waitForFence:f]; } };
    MTLSize g = MTLSizeMake(8, 8, 1);
    for (unsigned k = 1; k <= rounds; k++) {
      bind(pc, k); [ce dispatchThreads:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(3, 1, 1)]; bind(pw, k); [ce dispatchThreadgroups:MTLSizeMake(W, H, 1) threadsPerThreadgroup:g]; sync();
      bind(pl, k); [ce dispatchThreadgroups:MTLSizeMake(W, H, 1) threadsPerThreadgroup:g]; sync();
      bind(ps, k); [ce dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerThreadgroup:g]; sync();
      bind(pk, k); [ce setBuffer:res offset:(k - 1) * 8 atIndex:3]; [ce dispatchThreadgroups:MTLSizeMake(W, H, 1) threadsPerThreadgroup:g]; sync(); }
    [ce endEncoding]; [c commit]; [c waitUntilCompleted]; unsigned miss = 0, extra = 0, r = 0; for (unsigned k = 0; k < rounds; k++) { uint32_t *v = (uint32_t *)res.contents + k * 2; miss += v[0]; extra += v[1]; r += v[0] || v[1]; }
    printf("%-7s %-34s format %3lu: %u pixels missing, %u wrong, in %u of %u rounds %s\n", typed ? "typed" : "buffers", modes[mode], pf, miss, extra, r, rounds, c.error ? c.error.localizedDescription.UTF8String : ""); bad += r || c.error; } }
  printf("%s\n", bad ? "FAILED" : "PASSED"); return bad != 0; } }
