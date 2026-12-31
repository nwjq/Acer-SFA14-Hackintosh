// SPDX-License-Identifier: MIT
// clang++ -O2 -std=c++20 -fobjc-arc fragment_scans.mm -framework Foundation -framework Metal -o fragment_scans
//
// simd_prefix_ functions of fragment functions at the end of a branch and of a loop. Each pixel gives its rank among
// the running threads, their number and the smallest pixel number among them; the ranks have to be 0, 1, 2 ... once
// each. Threads that got lost show in the number of threads before and after.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

int main() {
    @autoreleasepool {
        constexpr int W = 256, H = 128;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        printf("%s\n", dev.name.UTF8String);
        const std::string scans = "r = simd_prefix_exclusive_sum(1u); m = uint(simd_prefix_exclusive_product(1.0f)) * (simd_prefix_inclusive_sum(1u) - 1); ";
        const struct { const char *name; std::string body; } cases[] = {
            {"plain", "r = simd_prefix_exclusive_sum(1u); m = simd_prefix_inclusive_sum(1u) - 1;"},
            {"if", "if (on) { " + scans + "}"},
            {"if, other value in else", "uint q; if (on) { q = simd_prefix_exclusive_sum(1u); } else { q = id * 3; } r = q; m = q;"},
            {"if, scans in both", "uint q; if (on) { q = simd_prefix_exclusive_sum(1u); } else { q = simd_prefix_inclusive_sum(1u) + 6; } r = q; m = q;"},
            {"if, nested", "uint q = 1; if (on) { if ((id >> 1 & 3) != 9) { q = simd_prefix_exclusive_sum(1u); } else { q = id * 5; } } else { q = id * 3; } r = q; m = q;"},
            {"end of a loop", "uint q = 0; for (uint t = 0; t < k; ++t) { if (t == 2 && !on) break; q = simd_prefix_exclusive_sum(1u); if (t == 3) break; } r = q; m = q;"},
            {"mixed 138", "int4 v0 = int4(id % 3 + 1); int4 v1 = int4(id % 4 + 1); if ((id & 3) == 1) v1 = simd_prefix_inclusive_sum(v0); if ((id & 3) == 1) v1 = simd_prefix_inclusive_product(v0); { int4 q; if ((id & 3) == 1) q = simd_prefix_exclusive_sum(v0); else q = v0; v0 = q + v0; } { int4 q; if ((id & 3) == 1) q = simd_prefix_inclusive_product(v0); else q = v0; v1 = q + v0; } o[id] = uint4(v0.x+v1.x); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 139", "float v0 = float(id % 3 + 1); { float q = v0; if ((id & 3) == 1) { v0 += 1; q = simd_prefix_exclusive_product(v0); } v0 += q; } o[id] = uint4(v0); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 140", "uint v0 = uint(id % 3 + 1); for (uint t = 0; t < k; ++t) { if (t == 2 && !on) break; { uint q = v0; if (on) { v0 += 1; q = simd_prefix_inclusive_sum(v0); } v0 += q; } if (on) v0 = simd_prefix_inclusive_sum(v0); if ((id >> 2 & 7) < 5) v0 = simd_prefix_inclusive_product(v0); } o[id] = uint4(v0); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 141", "int4 v0 = int4(id % 3 + 1); { int4 q = v0; if (on) { v0 += 1; q = simd_prefix_exclusive_product(v0); } v0 += q; } { int4 q = v0; if ((id >> 2 & 7) < 5) { v0 += 1; q = simd_prefix_inclusive_product(v0); } v0 += q; } o[id] = uint4(v0.x); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 142", "uint4 v0 = uint4(id % 3 + 1); uint4 v1 = uint4(id % 4 + 1); uint4 v2 = uint4(id % 5 + 1); uint4 v3 = uint4(id % 6 + 1); if ((id >> 2 & 7) < 5) v2 = simd_prefix_exclusive_sum(v2); { uint4 q; if (on) q = simd_prefix_inclusive_sum(v1); else q = v1; v2 = q + v1; } if (on) v0 = simd_prefix_inclusive_product(v2); { uint4 q; if (on) q = simd_prefix_inclusive_product(v2); else q = v1; v0 = q + v1; } o[id] = uint4(v0.x+v1.x+v2.x+v3.x); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 143", "uint v0 = uint(id % 3 + 1); uint v1 = uint(id % 4 + 1); for (uint t = 0; t < k; ++t) { if (t == 2 && !on) break; { uint q = v0; if (on) { v0 += 1; q = simd_prefix_inclusive_product(v0); } v0 += q; } } o[id] = uint4(v0+v1); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 144", "uint v0 = uint(id % 3 + 1); uint v1 = uint(id % 4 + 1); uint v2 = uint(id % 5 + 1); uint v3 = uint(id % 6 + 1); { uint q = v3; if (on) { v1 += 1; q = simd_prefix_inclusive_product(v1); } v0 += q; } if ((id & 3) == 1) v3 = simd_prefix_inclusive_product(v1); { uint q = v0; if ((id & 3) == 1) { v3 += 1; q = simd_prefix_exclusive_product(v3); } v0 += q; } { uint q = v0; if ((id % 7) > 2) { v2 += 1; q = simd_prefix_exclusive_sum(v2); } v1 += q; } o[id] = uint4(v0+v1+v2+v3); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 145", "uint v0 = uint(id % 3 + 1); uint v1 = uint(id % 4 + 1); uint v2 = uint(id % 5 + 1); uint v3 = uint(id % 6 + 1); for (uint t = 0; t < k; ++t) { if (t == 2 && !on) break; if ((id >> 2 & 7) < 5) v0 = simd_prefix_exclusive_product(v2); if ((id % 7) > 2) v1 = simd_prefix_exclusive_product(v0); { uint q = v3; if ((id & 3) == 1) { v2 += 1; q = simd_prefix_exclusive_product(v2); } v2 += q; } if ((id & 3) == 1) v0 = simd_prefix_inclusive_sum(v3); } o[id] = uint4(v0+v1+v2+v3); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 146", "uint4 v0 = uint4(id % 3 + 1); uint4 v1 = uint4(id % 4 + 1); for (uint t = 0; t < k; ++t) { if (t == 2 && !on) break; { uint4 q; if (on) q = simd_prefix_exclusive_sum(v0); else q = v1; v0 = q + v1; } if ((id % 7) > 2) v0 = simd_prefix_exclusive_product(v1); { uint4 q; if (on) q = simd_prefix_exclusive_sum(v0); else q = v0; v1 = q + v0; } } o[id] = uint4(v0.x+v1.x); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 147", "int4 v0 = int4(id % 3 + 1); int4 v1 = int4(id % 4 + 1); for (uint t = 0; t < k; ++t) { if (t == 2 && !on) break; { int4 q; if ((id % 7) > 2) q = simd_prefix_exclusive_sum(v0); else q = v1; v1 = q + v1; } { int4 q; if ((id % 7) > 2) q = simd_prefix_exclusive_product(v1); else q = v0; v1 = q + v0; } if ((id & 3) == 1) v1 = simd_prefix_inclusive_product(v0); if ((id & 3) == 1) v0 = simd_prefix_exclusive_sum(v0); } o[id] = uint4(v0.x+v1.x); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 148", "uint v0 = uint(id % 3 + 1); uint v1 = uint(id % 4 + 1); uint v2 = uint(id % 5 + 1); uint v3 = uint(id % 6 + 1); for (uint t = 0; t < k; ++t) { if (t == 2 && !on) break; if (on) v2 = simd_prefix_inclusive_product(v2); { uint q; if ((id % 7) > 2) q = simd_prefix_inclusive_product(v2); else q = v1; v0 = q + v1; } if ((id >> 2 & 7) < 5) v0 = simd_prefix_exclusive_product(v3); { uint q; if (on) q = simd_prefix_inclusive_sum(v2); else q = v1; v0 = q + v1; } } o[id] = uint4(v0+v1+v2+v3); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"mixed 149", "uint v0 = uint(id % 3 + 1); for (uint t = 0; t < k; ++t) { if (t == 2 && !on) break; if (on) v0 = simd_prefix_inclusive_sum(v0); { uint q; if (on) q = simd_prefix_exclusive_sum(v0); else q = v0; v0 = q + v0; } { uint q; if (on) q = simd_prefix_exclusive_sum(v0); else q = v0; v0 = q + v0; } } o[id] = uint4(v0); if (on) r = m = simd_prefix_exclusive_sum(1u);"},
            {"loop in if", "uint q = 0; if (on) { for (uint t = 0; t < k; ++t) q = simd_prefix_exclusive_sum(q * 0 + 1); } else { q = id; } r = q; m = q;"},
        };
        id<MTLBuffer> seen = [dev newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
        int bad = 0;
        for (const auto &c : cases) {
            const std::string source = "#include <metal_stdlib>\nusing namespace metal;\n"
                "vertex float4 v(uint i [[vertex_id]]) { return float4(float2((i << 1) & 2, i & 2) * 2 - 1, 0, 1); }\n"
                "fragment void f(float4 p [[position]], device uint4 *o [[buffer(0)]], constant uint &k [[buffer(1)]]) {\n"
                "  uint2 at = uint2(p.xy); uint id = at.y * 256 + at.x; bool on = ((id * 2654435761u) >> 28) < 9;\n"
                "  uint before = simd_sum(1u), r = 0, m = 0, n = 0, low = 0;\n"
                "  " + c.body + "\n"
                "  if (on) { n = simd_sum(1u); low = simd_min(id); }\n"
                "  uint after = simd_sum(1u);\n"
                "  o[id] = uint4(r, m, n | uint(on) << 31, low | uint(before != after) << 31); }\n";
            NSError *error = nil;
            id<MTLLibrary> library = [dev newLibraryWithSource:@(source.c_str()) options:nil error:&error];
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [library newFunctionWithName:@"v"];
            d.fragmentFunction = [library newFunctionWithName:@"f"];
            d.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
            d.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
            id<MTLRenderPipelineState> state = library ? [dev newRenderPipelineStateWithDescriptor:d error:&error] : nil;
            if (!state) { printf("FAIL %s: %s\n", c.name, error.localizedDescription.UTF8String); ++bad; continue; }
            MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:W height:H mipmapped:NO];
            t.usage = MTLTextureUsageRenderTarget;
            t.storageMode = MTLStorageModePrivate;
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
            pass.colorAttachments[0].texture = [dev newTextureWithDescriptor:t];
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            memset(seen.contents, 0x55, seen.length);
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
            [encoder setRenderPipelineState:state];
            [encoder setFragmentBuffer:seen offset:0 atIndex:0];
            const uint32_t five = 5;
            [encoder setFragmentBytes:&five length:4 atIndex:1];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            const auto *o = static_cast<const uint32_t(*)[4]>(seen.contents);
            const bool all = !strcmp(c.name, "plain");
            std::map<uint32_t, std::vector<int>> groups;
            int wrong = 0, lost = 0;
            for (int i = 0; i < W * H; ++i) {
                lost += o[i][3] >> 31;
                if (!(o[i][2] >> 31) || all) continue;
                const uint32_t n = o[i][2] & 0x7fffffff;
                auto &g = groups[o[i][3] & 0x7fffffff];
                g.resize(n);
                if (o[i][0] >= n || o[i][1] != o[i][0] || g[o[i][0]]++) ++wrong;
            }
            for (auto &g : groups) for (int count : g.second) wrong += count != 1;
            printf("%s %s: %d ranks wrong, %d threads in torn groups%s\n", wrong || lost || commands.error ? "FAIL" : "ok  ", c.name, wrong, lost,
                   commands.error ? ", error" : "");
            bad += wrong || lost || commands.error;
        }
        printf("%d failed\n", bad);
        return bad ? 1 : 0;
    }
}
