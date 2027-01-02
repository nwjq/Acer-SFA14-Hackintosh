// Indirect draws without instances between others, with shaders that expect different things in the same buffer slot.
// The firmware skips the state of an empty draw but may still run the preamble of the fragment shader before it. Prints
// wrong tiles. On the X1E no new address may appear in `sysctl debug.x1e_gpu_fault` either.
// Arguments: [frames] [percent of empty draws]
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
static NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
struct O { float4 p [[position]]; };
struct Big { float4 v[48]; };
vertex O vs(uint v [[vertex_id]], constant uint &tile [[buffer(0)]]) { float2 c = float2(v & 1, v >> 1); O o; o.p = float4((float2(tile % 32, tile / 32) + c) / 16 - 1, 0, 1); return o; }
vertex O vs2(uint v [[vertex_id]], uint i [[instance_id]], uint b [[base_instance]], device const uint *tile [[buffer(0)]], constant Big &s [[buffer(5)]]) { float2 c = float2(v & 1, v >> 1); O o; o.p = float4((float2(tile[0] % 32, tile[0] / 32) + c * s.v[i + b].x) / 16 - 1, 0, 1); return o; }
fragment float4 a(constant Big &b [[buffer(4)]]) { return b.v[0] + b.v[17] + b.v[44]; }
fragment float4 b(device const Big *b [[buffer(4)]], O o [[stage_in]]) { return b->v[uint(o.p.x) & 3] + b->v[16 + (uint(o.p.y) & 3)] + b->v[44]; }
fragment float4 c(texture2d<float> t [[texture(3)]], constant float4 &x [[buffer(2)]], O o [[stage_in]]) { return t.read(uint2(o.p.xy) % 16) + x; }
)";
int main(int argc, char **argv) { @autoreleasepool {
  const int frames = argc > 1 ? atoi(argv[1]) : 200, empty = argc > 2 ? atoi(argv[2]) : 50, N = 1024; id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; NSError *e = nil;
  id<MTLLibrary> l = [d newLibraryWithSource:src options:nil error:&e]; if (!l) { printf("%s\n", e.description.UTF8String); return 1; } id<MTLRenderPipelineState> rp[6];
  for (int i = 0; i < 6; i++) { MTLRenderPipelineDescriptor *r = [MTLRenderPipelineDescriptor new]; r.vertexFunction = [l newFunctionWithName:i < 3 ? @"vs" : @"vs2"]; r.fragmentFunction = [l newFunctionWithName:@[@"a", @"b", @"c"][i % 3]]; r.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float; if (!(rp[i] = [d newRenderPipelineStateWithDescriptor:r error:&e])) { printf("%s\n", e.description.UTF8String); return 1; } }
  MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:512 height:512 mipmapped:NO]; td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModeShared; id<MTLTexture> rt = [d newTextureWithDescriptor:td]; td.width = td.height = 16; td.usage = MTLTextureUsageShaderRead; id<MTLTexture> zero = [d newTextureWithDescriptor:td]; static float px[512 * 512 * 4]; [zero replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:px bytesPerRow:256];
  id<MTLBuffer> data = [d newBufferWithLength:N * 768 options:0], args = [d newBufferWithLength:N * 16 options:0], ones = [d newBufferWithLength:768 options:0]; for (int i = 0; i < 192; i++) ((float *)ones.contents)[i] = 1; srandom(7); int bad = 0;
  for (int f = 0; f < frames && bad < 20; f++) { @autoreleasepool { bool on[N]; float want[N]; int kind[N];
    for (int i = 0; i < N; i++) { float *p = (float *)data.contents + i * 192; want[i] = 1 + random() % 1000; kind[i] = random() % 6; on[i] = random() % 100 >= empty; for (int k = 0; k < 192; k++) p[k] = k < 16 || kind[i] % 3 == 2 ? want[i] : 0; uint32_t *a = (uint32_t *)args.contents + i * 4; a[0] = 4; a[1] = on[i]; a[2] = a[3] = 0; }
    MTLRenderPassDescriptor *pd = [MTLRenderPassDescriptor new]; pd.colorAttachments[0].texture = rt; pd.colorAttachments[0].loadAction = MTLLoadActionClear; pd.colorAttachments[0].storeAction = MTLStoreActionStore; pd.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0); id<MTLCommandBuffer> cmd = [q commandBuffer]; id<MTLRenderCommandEncoder> re = [cmd renderCommandEncoderWithDescriptor:pd];
    for (uint32_t i = 0; i < N; i++) { [re setRenderPipelineState:rp[kind[i]]]; [re setVertexBytes:&i length:4 atIndex:0]; if (kind[i] > 2) [re setVertexBuffer:ones offset:0 atIndex:5]; if (kind[i] % 3 == 2) { [re setFragmentTexture:zero atIndex:3]; [re setFragmentBuffer:data offset:i * 768 atIndex:2]; } else [re setFragmentBuffer:data offset:i * 768 atIndex:4]; [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:args indirectBufferOffset:i * 16]; }
    [re endEncoding]; [cmd commit]; [cmd waitUntilCompleted]; if (cmd.error) { printf("frame %d: %s\n", f, cmd.error.localizedDescription.UTF8String); bad++; continue; } [rt getBytes:px bytesPerRow:8192 fromRegion:MTLRegionMake2D(0, 0, 512, 512) mipmapLevel:0];
    for (int y = 0; y < 512 && bad < 20; y++) for (int x = 0; x < 512; x++) { int i = (31 - y / 16) * 32 + x / 16; float w = on[i] ? want[i] : 0, g = px[(y * 512 + x) * 4]; if (g != w) { printf("frame %d tile %d kind %d: %g instead of %g\n", f, i, kind[i], g, w); bad++; break; } } } }
  printf("empty draws: %s\n", bad ? "FAILED" : "all right"); return bad != 0; } }
