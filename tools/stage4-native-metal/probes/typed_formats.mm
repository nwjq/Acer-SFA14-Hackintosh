// Typed buffer views: every format, sizes around the limits of the descriptor fields, and offsets. Written and read by shaders.
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <vector>
struct Fmt { MTLPixelFormat f; const char *name; int bytes; char type; }; // f float, u uint, i int
static const Fmt fmts[] = {
  {MTLPixelFormatR8Unorm,"R8Unorm",1,'f'},{MTLPixelFormatR8Snorm,"R8Snorm",1,'f'},{MTLPixelFormatR8Uint,"R8Uint",1,'u'},{MTLPixelFormatR8Sint,"R8Sint",1,'i'},
  {MTLPixelFormatR16Unorm,"R16Unorm",2,'f'},{MTLPixelFormatR16Snorm,"R16Snorm",2,'f'},{MTLPixelFormatR16Uint,"R16Uint",2,'u'},{MTLPixelFormatR16Sint,"R16Sint",2,'i'},{MTLPixelFormatR16Float,"R16Float",2,'f'},
  {MTLPixelFormatRG8Unorm,"RG8Unorm",2,'f'},{MTLPixelFormatRG8Snorm,"RG8Snorm",2,'f'},{MTLPixelFormatRG8Uint,"RG8Uint",2,'u'},{MTLPixelFormatRG8Sint,"RG8Sint",2,'i'},
  {MTLPixelFormatR32Uint,"R32Uint",4,'u'},{MTLPixelFormatR32Sint,"R32Sint",4,'i'},{MTLPixelFormatR32Float,"R32Float",4,'f'},
  {MTLPixelFormatRG16Unorm,"RG16Unorm",4,'f'},{MTLPixelFormatRG16Snorm,"RG16Snorm",4,'f'},{MTLPixelFormatRG16Uint,"RG16Uint",4,'u'},{MTLPixelFormatRG16Sint,"RG16Sint",4,'i'},{MTLPixelFormatRG16Float,"RG16Float",4,'f'},
  {MTLPixelFormatRGBA8Unorm,"RGBA8Unorm",4,'f'},{MTLPixelFormatRGBA8Snorm,"RGBA8Snorm",4,'f'},{MTLPixelFormatRGBA8Uint,"RGBA8Uint",4,'u'},{MTLPixelFormatRGBA8Sint,"RGBA8Sint",4,'i'},{MTLPixelFormatBGRA8Unorm,"BGRA8Unorm",4,'f'},
  {MTLPixelFormatRGB10A2Unorm,"RGB10A2Unorm",4,'f'},{MTLPixelFormatRGB10A2Uint,"RGB10A2Uint",4,'u'},{MTLPixelFormatRG11B10Float,"RG11B10Float",4,'f'},
  {MTLPixelFormatRG32Uint,"RG32Uint",8,'u'},{MTLPixelFormatRG32Sint,"RG32Sint",8,'i'},{MTLPixelFormatRG32Float,"RG32Float",8,'f'},
  {MTLPixelFormatRGBA16Unorm,"RGBA16Unorm",8,'f'},{MTLPixelFormatRGBA16Snorm,"RGBA16Snorm",8,'f'},{MTLPixelFormatRGBA16Uint,"RGBA16Uint",8,'u'},{MTLPixelFormatRGBA16Sint,"RGBA16Sint",8,'i'},{MTLPixelFormatRGBA16Float,"RGBA16Float",8,'f'},
  {MTLPixelFormatRGBA32Uint,"RGBA32Uint",16,'u'},{MTLPixelFormatRGBA32Sint,"RGBA32Sint",16,'i'},{MTLPixelFormatRGBA32Float,"RGBA32Float",16,'f'}};
int main() { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; std::map<char, id<MTLLibrary>> libs; int bad = 0, cases = 0; NSError *e = nil;
  for (char c : {'f', 'u', 'i'}) { const char *t = c == 'f' ? "float" : c == 'u' ? "uint" : "int"; const char *v = c == 'f' ? "float4(i % 2, i / 2 % 2, i / 4 % 2, i / 8 % 2)" : "4(i % 100, i / 100 % 100, i / 10000 % 100, i % 3)"; std::string val = c == 'f' ? v : std::string(t) + v;
    NSString *s = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void w(texture_buffer<%s, access::write> t [[texture(0)]], constant uint &n [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i < n) t.write(%s, i); }\n"
      "kernel void wr(texture_buffer<%s, access::read_write> t [[texture(0)]], constant uint &n [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i < n) t.write(%s, i); }\n"
      "kernel void r(texture_buffer<%s> t [[texture(0)]], constant uint &n [[buffer(0)]], device %s4 *o [[buffer(1)]], constant uint &first [[buffer(2)]], uint i [[thread_position_in_grid]]) { o[i] = first + i < n ? t.read(first + i) : %s4(0); o[i].w += %s(first + i < n && t.get_width() != n) * 1000; }", t, val.c_str(), t, val.c_str(), t, t, t, t];
    libs[c] = [d newLibraryWithSource:s options:nil error:&e]; if (!libs[c]) { printf("%s\n", e.description.UTF8String); return 1; } }
  for (const Fmt &f : fmts) for (int rw = 0; rw < 2; rw++) { if (rw && ![d supportsFamily:MTLGPUFamilyMac2]) continue;
    id<MTLComputePipelineState> pw = [d newComputePipelineStateWithFunction:[libs[f.type] newFunctionWithName:rw ? @"wr" : @"w"] error:&e], pr = [d newComputePipelineStateWithFunction:[libs[f.type] newFunctionWithName:@"r"] error:&e]; if (!pw || !pr) { printf("%s: %s\n", f.name, e.description.UTF8String); bad++; continue; }
    const NSUInteger align = [d minimumTextureBufferAlignmentForPixelFormat:f.f];
    for (unsigned n : {1u, 63u, 1000u, 16384u, 16385u, 32767u, 32768u, 32769u, 65536u, 65537u, 131072u, 200001u, 1048577u}) for (unsigned off : {0u, 1u, 5u}) { if (off && n != 1000 && n != 32769 && n != 200001) continue; @autoreleasepool { cases++;
      const size_t start = off * align, total = (size_t)n * f.bytes; id<MTLBuffer> b = [d newBufferWithLength:start + ((total + 255) & ~255ull) + 256 options:0]; memset(b.contents, 0x5a, b.length);
      id<MTLTexture> t = [b newTextureWithDescriptor:[MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:f.f width:n resourceOptions:0 usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite] offset:start bytesPerRow:(total + align - 1) / align * align]; if (!t) { printf("%-13s n=%u offset=%zu: no view\n", f.name, n, start); bad++; continue; }
      const unsigned m = n < 4096 ? n : 4096; id<MTLBuffer> o[3]; unsigned first[3] = {0, n / 2 > m ? n / 2 - m / 2 : 0, n - m}; id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [c computeCommandEncoder];
      [ce setComputePipelineState:pw]; [ce setTexture:t atIndex:0]; [ce setBytes:&n length:4 atIndex:0]; [ce dispatchThreads:MTLSizeMake(n + 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [ce setComputePipelineState:pr];
      for (int k = 0; k < 3; k++) { o[k] = [d newBufferWithLength:m * 16 options:0]; [ce setBuffer:o[k] offset:0 atIndex:1]; [ce setBytes:&first[k] length:4 atIndex:2]; [ce dispatchThreads:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; }
      [ce endEncoding]; [c commit]; [c waitUntilCompleted]; const int ch = strstr(f.name, "RGBA") || strstr(f.name, "RGB10") || strstr(f.name, "BGRA") ? 4 : strstr(f.name, "RG11") ? 3 : strncmp(f.name, "RG", 2) == 0 ? 2 : 1; unsigned wrong = 0; double got[4] = {}, want[4] = {};
      for (int k = 0; k < 3; k++) for (unsigned j = 0; j < m; j++) { const unsigned i = first[k] + j; double w[4]; if (f.type == 'f') { w[0] = i % 2; w[1] = i / 2 % 2; w[2] = i / 4 % 2; w[3] = i / 8 % 2; } else { w[0] = i % 100; w[1] = i / 100 % 100; w[2] = i / 10000 % 100; w[3] = i % 3; } for (int x = ch; x < 4; x++) w[x] = x == 3; double g[4]; for (int x = 0; x < 4; x++) g[x] = f.type == 'f' ? ((float *)o[k].contents)[j * 4 + x] : f.type == 'u' ? ((uint32_t *)o[k].contents)[j * 4 + x] : ((int32_t *)o[k].contents)[j * 4 + x];
        bool ok = true; for (int x = 0; x < 4; x++) ok &= fabs(g[x] - w[x]) < .02; if (!ok && !wrong++) { memcpy(got, g, 32); memcpy(want, w, 32); } }
      unsigned spill = 0; for (size_t i = 0; i < start; i++) spill += ((uint8_t *)b.contents)[i] != 0x5a; for (size_t i = start + total; i < b.length; i++) spill += ((uint8_t *)b.contents)[i] != 0x5a;
      if (wrong || spill || c.error) { bad++; printf("%-13s %s n=%u offset=%zu: %u of %u wrong, first got %g %g %g %g want %g %g %g %g, %u bytes written outside %s\n", f.name, rw ? "rw" : "w ", n, start, wrong, m * 3, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3], spill, c.error ? c.error.localizedDescription.UTF8String : ""); } } } }
  printf("%d of %d cases wrong\n%s\n", bad, cases, bad ? "FAILED" : "PASSED"); return bad != 0; } }
