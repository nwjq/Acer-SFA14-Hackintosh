// SPDX-License-Identifier: MIT
// Read the current render target from a fragment shader, including implicit layer selection.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <initializer_list>
#include <cstring>
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib;
static NSString *const msl = @R"(
#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 pos [[position]]; uint layer [[render_target_array_index]]; };
vertex float4 flatVS(uint i [[vertex_id]]) {
   return float4(i==1 ? 3 : -1,i==2 ? 3 : -1,.5,1);
}
vertex Vertex vs(uint i [[vertex_id]],uint n [[instance_id]]) {
   return Vertex{float4(i==1 ? 3 : -1,i==2 ? 3 : -1,.5,1),n};
}
fragment float4 seed(Vertex v [[stage_in]],uint s [[sample_id]]){
   return float4(12+s*8,20+v.layer*16,4+uint(v.pos.x),255)/255.f;
}
fragment float4 flatSeed(float4 p [[position]],uint s [[sample_id]]){
   return float4(12+s*8,20,4+uint(p.x),255)/255.f;
}
fragment float4 fetch(float4 prev [[color(0)]]) {
   return prev + float4(8,4,12,0)/255.f;
}
fragment float4 perSample(float4 prev [[color(0)]], uint s [[sample_id]]) {
   return prev + float4(8+s*2,4,12,0)/255.f;
}
fragment float4 explicitLayer(Vertex v [[stage_in]],float4 prev [[color(0)]], uint s [[sample_id]]) {
   return prev + float4(8+s*2,4+v.layer*5,12,0)/255.f;
}
struct Pair { float4 a [[color(0)]]; float4 b [[color(2)]]; };
fragment Pair fillPair(Vertex v [[stage_in]],uint s [[sample_id]]) {
    return Pair{float4(12+s*8,20+v.layer*16,4+uint(v.pos.x),255)/255.f,
                float4(30+v.layer*11+s,10,12,255)/255.f};
}
fragment Pair fetchPair(float4 a [[color(0)]], float4 b [[color(2)]],uint s [[sample_id]]) {
    return Pair{a+float4((8+s*2)/255.f,4/255.f,b.x,0),b};
}
kernel void readFlat(texture2d<float,access::read> t [[texture(0)]],device uint *out [[buffer(0)]],uint2 p [[thread_position_in_grid]]){
    out[(p.y*t.get_width()+p.x)*4]=pack_float_to_unorm4x8(t.read(p));
}
kernel void readFlatMS(texture2d_ms<float,access::read> t [[texture(0)]],device uint *out [[buffer(0)]],uint2 p [[thread_position_in_grid]]){
    for(uint i=0;i<t.get_num_samples();i++) out[(p.y*t.get_width()+p.x)*4+i]=pack_float_to_unorm4x8(t.read(p,i));
}
kernel void readMS(texture2d_ms_array<float,access::read> t [[texture(0)]],device uint *out [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
   for(uint i=0;i<t.get_num_samples();i++)out[((p.z*t.get_height()+p.y)*t.get_width()+p.x)*4+i]=pack_float_to_unorm4x8(t.read(p.xy,p.z,i));
}
kernel void readOne(texture2d_array<float,access::read> t [[texture(0)]],device uint *out [[buffer(0)]],uint3 p [[thread_position_in_grid]]){
   out[((p.z*t.get_height()+p.y)*t.get_width()+p.x)*4]=pack_float_to_unorm4x8(t.read(p.xy,p.z));
}
)";
static bool test(unsigned samples, unsigned layers, unsigned mode, bool offset, bool barrier) {
    constexpr unsigned W = 53, H = 29;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                width:W << unsigned(offset && samples == 1)
                                                               height:H << unsigned(offset && samples == 1)
                                                            mipmapped:NO];
    d.textureType = samples == 1 ? MTLTextureType2DArray : MTLTextureType2DMultisampleArray;
    const bool flat = layers == 1 && !offset;
    const bool mrt = mode == 3;
    if (flat)
        d.textureType = samples == 1 ? MTLTextureType2D : MTLTextureType2DMultisample;
    d.mipmapLevelCount = 1 + (offset && samples == 1);
    d.storageMode = MTLStorageModePrivate;
    d.arrayLength = layers + offset;
    d.sampleCount = samples;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    auto t = [dev newTextureWithDescriptor:d];
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:layers == 1 ? @"flatVS" : @"vs"];
    desc.colorAttachments[0].pixelFormat = t.pixelFormat;
    if (mrt)
        desc.colorAttachments[2].pixelFormat = t.pixelFormat;
    desc.rasterSampleCount = samples;
    desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    NSError *error = nil;
    auto pipe = [&](NSString *name) {
        desc.fragmentFunction = [lib newFunctionWithName:name];
        auto p = [dev newRenderPipelineStateWithDescriptor:desc error:&error];
        if (!p)
            NSLog(@"pipeline %@ %@", name, error);
        return p;
    };
    auto seed = pipe(mrt ? @"fillPair" : layers == 1 ? @"flatSeed" : @"seed");
    auto blend = pipe(mrt ? @"fetchPair" : mode == 2 ? @"explicitLayer" : mode == 1 ? @"perSample" : @"fetch");
    auto fn = [lib newFunctionWithName:flat ? (samples == 1 ? @"readFlat" : @"readFlatMS")
                                            : (samples == 1 ? @"readOne" : @"readMS")];
    auto read = [dev newComputePipelineStateWithFunction:fn error:&error];
    if (!t || !seed || !blend || !read)
        return false;
    auto cb = [q commandBuffer];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.renderTargetArrayLength = layers;
    auto a = pass.colorAttachments[0];
    a.texture = t;
    a.level = offset && samples == 1;
    a.slice = offset;
    a.loadAction = MTLLoadActionClear;
    a.clearColor = MTLClearColorMake(.2, .4, .6, 1);
    a.storeAction = MTLStoreActionStore;
    if (mrt) {
        auto b = pass.colorAttachments[2];
        b.texture = [dev newTextureWithDescriptor:d];
        if (!b.texture)
            return false;
        b.level = a.level;
        b.slice = a.slice;
        b.loadAction = MTLLoadActionClear;
        b.clearColor = MTLClearColorMake(24. / 255., 0, 0, 1);
        b.storeAction = MTLStoreActionStore;
    }
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    if (!e)
        return false;
    [e setRenderPipelineState:seed];
    [e setScissorRect:MTLScissorRect{0, 0, W - 6, H}];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
    [e setRenderPipelineState:blend];
    [e setScissorRect:MTLScissorRect{0, 0, W, H - 5}];
    for (unsigned i = 0; i < 2; i++) {
        if (barrier)
            [e memoryBarrierWithScope:MTLBarrierScopeRenderTargets
                          afterStages:MTLRenderStageFragment
                         beforeStages:MTLRenderStageFragment];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
    }
    [e endEncoding];
    auto data = [dev newBufferWithLength:W * H * layers * 16 options:0];
    if (!data)
        return false;
    memset(data.contents, 0xcd, data.length);
    auto c = [cb computeCommandEncoder];
    if (offset)
        t = [t newTextureViewWithPixelFormat:t.pixelFormat
                                 textureType:t.textureType
                                      levels:NSMakeRange(a.level, 1)
                                      slices:NSMakeRange(offset, layers)];
    if (!t)
        return false;
    [c setComputePipelineState:read];
    [c setTexture:t atIndex:0];
    [c setBuffer:data offset:0 atIndex:0];
    [c dispatchThreads:MTLSizeMake(W, H, layers) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [c endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("error %s ", cb.error.localizedDescription.UTF8String);
        return false;
    }
    unsigned bad = 0;
    for (unsigned i = 0; i < W * H * layers; i++)
        for (unsigned j = 0; j < samples; j++) {
            unsigned layer = i / (W * H), x = i % W, y = i / W % H;
            unsigned r = x < W - 6 ? 12 + j * 8 : 51, g = x < W - 6 ? 20 + layer * 16 : 102,
                     b = x < W - 6 ? 4 + x : 153;
            if (y < H - 5) {
                r += 2 * (8 + (mode ? j * 2 : 0));
                g += 2 * (4 + (mode == 2 ? layer * 5 : 0));
                b += mrt ? 2 * (x < W - 6 ? 30 + layer * 11 + j : 24) : 24;
            }
            unsigned want = 0xff000000 | b << 16 | g << 8 | r;
            unsigned got = ((const unsigned *)data.contents)[4 * i + j];
            if (got != want && !bad++)
                printf("layer=%u x=%u y=%u sample=%u got=%08x want=%08x ", layer, x, y, j, got, want);
        }
    if (bad)
        printf("%u wrong ", bad);
    return bad == 0;
}
int main() {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib) {
            NSLog(@"shader %@", err);
            return 2;
        }
        unsigned n = 0, fail = 0;
        for (unsigned samples : {1u, 2u, 4u})
            for (unsigned layers : {1u, 3u})
                for (unsigned mode : {0u, 1u, 2u, 3u})
                    for (bool off : {false, true})
                        for (bool barrier : {false, true})
                            @autoreleasepool {
                                if (mode >= 2 && layers == 1)
                                    continue;
                                bool ok = test(samples, layers, mode, off, barrier);
                                n++;
                                fail += !ok;
                                if (!ok)
                                    printf("FAIL x%u layers=%u mode=%u off=%u barrier=%u\n", samples, layers, mode,
                                           off, barrier);
                                fflush(stdout);
                            }
        printf("%u cases %u failed\n", n, fail);
        return fail ? 1 : 0;
    }
}
