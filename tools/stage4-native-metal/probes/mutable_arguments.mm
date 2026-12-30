// SPDX-License-Identifier: MIT
// Nested, mutable argument buffers. Compare reflected layouts, direct resource
// IDs and GPU copies with each other and a CPU reference.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <array>
#include <cstring>
static NSString *const src = @R"(
#include <metal_stdlib>
using namespace metal;
struct Leaf {
    texture2d<float> tex [[id(0)]];
    sampler smp [[id(1)]];
    device const uint *src [[id(2)]];
    texture2d<uint,access::write> dst [[id(3)]];
    uint4 tag [[id(4)]];
};
struct Page {
    device Leaf *leaves [[id(0)]];
    uint key [[id(1)]];
};
struct Root {
    array<device Page*,2> pages [[id(0)]];
    uint shift [[id(3)]];
};
inline void forward(constant Root &root,device Leaf *out,device const uint *base,uint i) {
    device const Page &p=*root.pages[(i+root.shift)&1];
    const uint leaf=((i>>1)^p.key)&1;
    out[i].src=base+i;
    out[i].tex=p.leaves[0].tex;
    out[i].smp=p.leaves[0].smp;
    out[i].dst=p.leaves[leaf].dst;
    out[i].tag=p.leaves[leaf].tag;
}
kernel void copy_leaves(constant Root &root [[buffer(0)]],device Leaf *out [[buffer(1)]],
                        device const uint *base [[buffer(2)]],constant uint &whole [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if(whole){
        device const Page &p=*root.pages[(i+root.shift)&1];
        out[i]=p.leaves[((i>>1)^p.key)&1];
    } else forward(root,out,base,i);
}
vertex void writeVS(constant Root &root [[buffer(0)]],device Leaf *out [[buffer(1)]],
                    device const uint *base [[buffer(2)]],uint i [[vertex_id]]) {
    forward(root,out,base,i);
}
vertex float4 full(uint i [[vertex_id]]) {
    return float4(i==1?3:-1,i==2?3:-1,.5,1);
}
fragment void writeFS(constant Root &root [[buffer(0)]],device Leaf *out [[buffer(1)]],
                      device const uint *base [[buffer(2)]],float4 pos [[position]]) {
    forward(root,out,base,uint(pos.x));
}
inline uint4 unpack(device const Leaf &l,uint i) {
    auto x=uint(round(255.f*l.tex.sample(l.smp,float2(.375,.5),level(0)).r));
    return uint4(x,l.src[i],l.tag[i&3],l.tex.get_width());
}
kernel void read_leaves(constant Root &root [[buffer(0)]], device const Leaf *list [[buffer(1)]],
                   device uint4 *out [[buffer(2)]],constant uint &copied [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    device const Page &p=*root.pages[(i+root.shift)&1];
    const uint leaf=((i>>1)^p.key)&1;
    bool useList=copied==1 || (copied==2 && (i&4));
    device const Leaf &l=useList?list[i]:p.leaves[leaf];
    uint4 v=unpack(l,i);
    out[i]=v;
    l.dst.write(v,uint2(i,0));
}
)";
using U = uint32_t;
using V = std::array<U, 4>;
constexpr U N = 64;
struct alignas(16) Leaf {
    MTLResourceID tex, smp;
    uint64_t addr;
    MTLResourceID dst;
    V tag;
};
struct Page {
    uint64_t leaves;
    U key, pad;
};
struct Root {
    uint64_t pages[2];
    U shift, pad;
};
static_assert(sizeof(Leaf) == 48 && sizeof(Page) == 16 && sizeof(Root) == 24);
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLFunction> fn;
static id<MTLComputePipelineState> writeList, readList;
static id<MTLBuffer> make(NSUInteger n) {
    auto b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (b)
        memset(b.contents, 0, n);
    return b;
}
static id<MTLRenderPipelineState> vs, fs;
static bool test(U f) {
    // Read the original table, copy it as a block, or write individual
    // fields from compute, vertex or fragment. Mode 5 mixes the original
    // and the fragment result within each SIMD group.
    const U mode = f / 8;
    const bool enc = f & 1, copy = mode > 0, shift = f & 2, flip = f & 4;
    auto root = make(512), out = make(N * 16), list = make(N * sizeof(Leaf));
    if (!root || !out || !list)
        return false;
    auto re = enc ? [fn newArgumentEncoderWithBufferIndex:0] : nil;
    if (enc && re.encodedLength != sizeof(Root)) {
        fprintf(stderr, "root %lu\n", re.encodedLength);
        return false;
    }
    if (enc)
        [re setArgumentBuffer:root offset:256];
    Root cpu{};
    cpu.shift = shift;
    id<MTLBuffer> pages[2], data[2], in[4];
    id<MTLTexture> tex[4], dst[4];
    id<MTLSamplerState> smp[2];
    for (U j = 0; j < 2; ++j) {
        auto sd = [MTLSamplerDescriptor new];
        sd.supportArgumentBuffers = YES;
        sd.minFilter = sd.magFilter = j ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        smp[j] = [dev newSamplerStateWithDescriptor:sd];
    }
    for (U i = 0; i < 2; i++) {
        pages[i] = make(512);
        data[i] = make(512);
        if (!pages[i] || !data[i])
            return false;
        auto pe = enc ? [re newArgumentEncoderForBufferAtIndex:i] : nil;
        auto le = pe ? [pe newArgumentEncoderForBufferAtIndex:0] : nil;
        if (enc && (pe.encodedLength != sizeof(Page) || le.encodedLength != sizeof(Leaf))) {
            fprintf(stderr, "i=%u page=%lu leaf=%lu\n", i, pe.encodedLength, le.encodedLength);
            return false;
        }
        cpu.pages[i] = pages[i].gpuAddress + 256;
        Page pg{data[i].gpuAddress + 256, i ^ U(flip), 0};
        if (enc) {
            [re setBuffer:pages[i] offset:256 atIndex:i];
            [pe setArgumentBuffer:pages[i] offset:256];
            [pe setBuffer:data[i] offset:256 atIndex:0];
            auto ptr = [pe constantDataAtIndex:1];
            if (!ptr)
                return false;
            memcpy(ptr, &pg.key, 4);
            if (memcmp(&pg, (char *)pages[i].contents + 256, 12)) {
                fprintf(stderr, "page bytes\n");
                return false;
            }
        } else
            memcpy((char *)pages[i].contents + 256, &pg, sizeof(pg));
        for (U j = 0; j < 2; j++) {
            const U k = i * 2 + j, filter = j ^ U(flip);
            auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                         width:2
                                                                        height:1
                                                                     mipmapped:NO];
            td.storageMode = MTLStorageModeShared;
            td.usage = MTLTextureUsageShaderRead;
            tex[k] = [dev newTextureWithDescriptor:td];
            uint8_t bytes[8] = {uint8_t(8 * k + 8), 0, 0, 255, uint8_t(8 * k + 136), 0, 0, 255};
            [tex[k] replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:bytes bytesPerRow:8];
            td.width = N;
            td.pixelFormat = MTLPixelFormatRGBA32Uint;
            td.usage = MTLTextureUsageShaderWrite;
            dst[k] = [dev newTextureWithDescriptor:td];
            V zero[N]{};
            [dst[k] replaceRegion:MTLRegionMake2D(0, 0, N, 1)
                      mipmapLevel:0
                        withBytes:zero
                      bytesPerRow:sizeof(zero)];
            in[k] = make(512);
            if (!tex[k] || !dst[k] || !smp[filter] || !in[k])
                return false;
            for (U t = 0; t < N; t++)
                ((U *)in[k].contents)[N + t] = k * 1000 + 61 + t;
            Leaf l{tex[k].gpuResourceID,
                   smp[filter].gpuResourceID,
                   in[k].gpuAddress + 256,
                   dst[k].gpuResourceID,
                   {k * 16 + 1, k * 16 + 2, k * 16 + 3, k * 16 + 4}};
            auto base = (char *)data[i].contents + 256 + sizeof(Leaf) * j;
            if (enc) {
                [le setArgumentBuffer:data[i] startOffset:256 arrayElement:j];
                [le setTexture:tex[k] atIndex:0];
                [le setSamplerState:smp[filter] atIndex:1];
                [le setBuffer:in[k] offset:256 atIndex:2];
                [le setTexture:dst[k] atIndex:3];
                auto ptr = [le constantDataAtIndex:4];
                if (!ptr)
                    return false;
                memcpy(ptr, &l.tag, 16);
                if (memcmp(&l, base, sizeof(l))) {
                    fprintf(stderr, "leaf bytes %u\n", k);
                    return false;
                }
            } else
                memcpy(base, &l, sizeof(l));
        }
    }
    if (enc) {
        auto ptr = [re constantDataAtIndex:3];
        if (!ptr)
            return false;
        memcpy(ptr, &cpu.shift, 4);
        if (memcmp((char *)root.contents + 256, &cpu, 20))
            return false;
    } else
        memcpy((char *)root.contents + 256, &cpu, sizeof(cpu));
    auto base = make(768);
    if (!base)
        return false;
    for (U i = 0; i < 2 * N; ++i)
        ((U *)base.contents)[N + i] = 7000 + i;
    auto cb = [q commandBuffer];
    if (mode >= 3) {
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.renderTargetWidth = N;
        rp.renderTargetHeight = 1;
        rp.defaultRasterSampleCount = 1;
        auto e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:mode == 3 ? vs : fs];
        if (mode == 3) {
            [e setVertexBuffer:root offset:256 atIndex:0];
            [e setVertexBuffer:list offset:0 atIndex:1];
            [e setVertexBuffer:base offset:256 atIndex:2];
        } else {
            [e setFragmentBuffer:root offset:256 atIndex:0];
            [e setFragmentBuffer:list offset:0 atIndex:1];
            [e setFragmentBuffer:base offset:256 atIndex:2];
        }
        for (U j = 0; j < 2; j++) {
            [e useResource:pages[j]
                     usage:MTLResourceUsageRead
                    stages:mode == 3 ? MTLRenderStageVertex : MTLRenderStageFragment];
            [e useResource:data[j]
                     usage:MTLResourceUsageRead
                    stages:mode == 3 ? MTLRenderStageVertex : MTLRenderStageFragment];
        }
        if (mode == 3)
            [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:N];
        else
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    }
    for (U stage = !copy || mode >= 3; stage < 2; stage++) {
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:stage ? readList : writeList];
        [e setBuffer:root offset:256 atIndex:0];
        [e setBuffer:list offset:0 atIndex:1];
        if (!stage) {
            [e setBuffer:base offset:256 atIndex:2];
            U whole = mode == 1;
            [e setBytes:&whole length:4 atIndex:3];
        }
        if (stage) {
            [e setBuffer:out offset:0 atIndex:2];
            U c = mode == 5 ? 2 : copy;
            [e setBytes:&c length:4 atIndex:3];
        }
        [e useResource:base usage:MTLResourceUsageRead];
        for (U j = 0; j < 2; j++) {
            [e useResource:pages[j] usage:MTLResourceUsageRead];
            [e useResource:data[j] usage:MTLResourceUsageRead];
        }
        for (U k = 0; k < 4; k++) {
            [e useResource:tex[k] usage:MTLResourceUsageRead];
            [e useResource:in[k] usage:MTLResourceUsageRead];
            [e useResource:dst[k] usage:MTLResourceUsageWrite];
        }
        [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"cb %@", cb.error);
        return false;
    }
    std::array<V, N> px[4];
    for (U k = 0; k < 4; k++)
        [dst[k] getBytes:px[k].data() bytesPerRow:N * 16 fromRegion:MTLRegionMake2D(0, 0, N, 1) mipmapLevel:0];
    for (U t = 0; t < N; t++) {
        U i = (t + shift) & 1, j = ((t >> 1) ^ i ^ flip) & 1, k = i * 2 + j;
        V exp{8 * k + 8 + 32 * (j ^ flip), k * 1000 + 61 + t, k * 16 + 1 + (t & 3), 2};
        Leaf ref{};
        memcpy(&ref, (char *)data[i].contents + 256 + j * sizeof(Leaf), sizeof(Leaf));
        if (mode >= 2) {
            ref.tex = tex[i * 2].gpuResourceID;
            ref.smp = smp[flip].gpuResourceID;
            ref.addr = base.gpuAddress + 256 + 4 * t;
            if (mode != 5 || (t & 4)) {
                exp[0] = 8 + 16 * i + 32 * flip;
                exp[1] = 7000 + 2 * t;
            }
        }
        if (copy && memcmp((char *)list.contents + t * sizeof(Leaf), &ref, sizeof(Leaf))) {
            fprintf(stderr, "table mismatch f=%u t=%u\n", f, t);
            return false;
        }
        V got = ((V *)out.contents)[t];
        if (got != exp) {
            fprintf(stderr, "read f=%u t=%u got=%u %u %u %u expected=%u %u %u %u\n", f, t, got[0], got[1], got[2],
                    got[3], exp[0], exp[1], exp[2], exp[3]);
            return false;
        }
        for (U b = 0; b < 4; b++)
            if (px[b][t] != (b == k ? exp : V{})) {
                fprintf(stderr, "tex f=%u t=%u b=%u k=%u\n", f, t, b, k);
                return false;
            }
    }
    return true;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            NSLog(@"lib %@", err);
            return 2;
        }
        fn = [lib newFunctionWithName:@"read_leaves"];
        writeList = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"copy_leaves"] error:&err];
        if (!writeList) {
            NSLog(@"write %@", err);
            return 2;
        }
        readList = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!readList) {
            NSLog(@"read %@", err);
            return 2;
        }
        for (bool vertex : {true, false}) {
            auto d = [MTLRenderPipelineDescriptor new];
            d.rasterizationEnabled = !vertex;
            d.vertexFunction = [lib newFunctionWithName:vertex ? @"writeVS" : @"full"];
            if (!vertex)
                d.fragmentFunction = [lib newFunctionWithName:@"writeFS"];
            auto p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
            if (!p) {
                NSLog(@"stage %d %@", vertex, err);
                return 2;
            }
            if (vertex)
                vs = p;
            else
                fs = p;
        }
        U errors = 0;
        for (U i = 0; i < 48; ++i)
            @autoreleasepool {
                if (!test(i))
                    errors++;
            }
        printf("Passed %u failed %u\n", 48 - errors, errors);
        return !!errors;
    }
}
