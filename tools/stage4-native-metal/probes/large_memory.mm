// More GPU memory in one process than one slice of the address space held. Every block keeps its own contents.
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>
int main(int argc, char **argv) { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; const size_t size = 128u << 20; const int n = argc > 1 ? atoi(argv[1]) : 80; int bad = 0;
  for (int round = 0; round < 2; round++) { @autoreleasepool { std::vector<id<MTLBuffer>> b;
    for (int i = 0; i < n; i++) { id<MTLBuffer> x = [d newBufferWithLength:size options:MTLResourceStorageModePrivate]; if (!x) { printf("round %d: no memory after %zu MiB\n", round, b.size() * (size >> 20)); bad++; break; } b.push_back(x); }
    id<MTLBuffer> out = [d newBufferWithLength:b.size() * 8 + 8 options:0];
    for (int pass = 0; pass < 2; pass++) { id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
      for (size_t i = 0; i < b.size(); i++) { if (!pass) { for (size_t at : {size_t(0), size - 4096}) [e fillBuffer:b[i] range:NSMakeRange(at, 4096) value:(uint8_t)(i + 1 + round)]; } else { [e copyFromBuffer:b[i] sourceOffset:64 toBuffer:out destinationOffset:i * 8 size:4]; [e copyFromBuffer:b[i] sourceOffset:size - 64 toBuffer:out destinationOffset:i * 8 + 4 size:4]; } }
      [e endEncoding]; [c commit]; [c waitUntilCompleted]; if (c.error) { printf("%s\n", c.error.localizedDescription.UTF8String); bad++; } }
    unsigned wrong = 0; for (size_t i = 0; i < b.size() * 2; i++) wrong += ((uint32_t *)out.contents)[i] != 0x01010101u * (uint8_t)(i / 2 + 1 + round); printf("round %d: %zu MiB, %u wrong\n", round, b.size() * (size >> 20), wrong); bad += wrong != 0; } }
  printf("%s\n", bad ? "FAILED" : "PASSED"); return bad != 0; } }
