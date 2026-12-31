// SPDX-License-Identifier: MIT
// Exercise imageblocks, persistent tile memory, render ordering and partial tiles.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
struct Data { half4 a [[color(0)]]; float4 b [[color(1)]]; };
vertex float4 v(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
fragment Data paint(constant uint &value [[buffer(0)]]) {
 return {half4(float(value)/255.f,0,0,1),float4(0,0,1,1)};
}
fragment Data post(half4 c [[color(0)]], float4 d [[color(1)]],
                      ushort2 p [[pixel_position_in_tile]], constant uint &k [[buffer(1)]]) {
    return {c+half4(float(k)/255.f,float(p.x)/255.f,31.f/255.f,0),float4(1-d.xyz,1)};
}
kernel void tint(imageblock<Data,imageblock_layout_implicit> pixels,
 ushort2 lid [[thread_position_in_threadgroup]],uint2 gid [[threadgroup_position_in_grid]],
 device uint4* values [[buffer(0)]], constant uint &value [[buffer(1)]],
 texture2d<uint, access::read> blue [[texture(127)]]) {
 ushort2 step=ushort2(16);
 if (value > 255) step = ushort2(8);
 for(ushort y=lid.y;y<16;y+=step.y) for(ushort x=lid.x;x<16;x+=step.x){
    ushort2 xy=ushort2(x,y);
    Data v=pixels.read(xy);
    v.a.xy+=half2(float(value&255)/255.f, float(x)/255.f);
    v.a.z+=half(float(blue.read(uint2(0)).r)/255.f);
    v.b.xyz=1-v.b.xyz;
    pixels.write(v,xy);
 }
 if(all(lid==0))values[gid.x+3*gid.y]=uint4(pixels.get_width(), pixels.get_height(),gid);
}

struct Small {
 float a [[color(0)]];
 uint b [[color(1)]];
 half2 c [[color(2)]];
 int4 d [[color(3)]];
};
kernel void fill(imageblock<Small,imageblock_layout_implicit> pixels,ushort2 lid [[thread_position_in_threadgroup]]){
 Small v=pixels.read(lid);
 v.a+=0.5;
 v.b+=5;
 v.c+=half2(0.25,0.75);
 v.d-=int4(1,3,5,7);
 pixels.write(v,lid);
}
fragment uint4 coords(uint2 a [[pixel_position_in_tile]],uint2 b [[pixels_per_tile]],uint index [[tile_index]]){
    return uint4(a,b.x|(b.y<<16),index);
}
struct Payload { half4 color; uint index; float scale; };
kernel void seed(imageblock<Payload,imageblock_layout_explicit> block, ushort2 lid [[thread_position_in_threadgroup]],
 uint2 pos [[thread_position_in_grid]], constant uint &base [[buffer(30)]]) {
 auto p=block.data(lid);
 p->color=half4(half(pos.x),half(pos.y),0.25h,1.0h);
 p->index=base+pos.y*64+pos.x;
 p->scale=2.0;
}
kernel void consume(imageblock<Payload,imageblock_layout_explicit> block, ushort2 lid [[thread_position_in_threadgroup]],
 uint2 pos [[thread_position_in_grid]], device uint4 *output [[buffer(0)]]) {
 auto self=block.data(lid);
 self->scale=3.0+float(lid.y);
 threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
 auto p=block.data(ushort2(lid.y,lid.x));
 output[pos.x+48*pos.y]=uint4(uint2(p->color.xy),p->index,uint(p->scale));
}
kernel void check_slot(device uint *observed [[buffer(29)]], constant uint &token [[buffer(30)]]) {
    observed[0]=token;
}
kernel void swap_payload(imageblock<Payload,imageblock_layout_explicit> block,
 ushort2 lid [[thread_position_in_threadgroup]],uint2 pos [[thread_position_in_grid]],
 device uint4 *dest [[buffer(0)]],constant uint &extra [[buffer(30)]]) {
 auto p=block.data(lid);
 p->index=pos.y*64+pos.x+extra;
 p->color=half4(half(pos.x),half(pos.y),2.5,1);
 threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
 auto at=block.data(ushort2(lid.y,lid.x));
 dest[pos.y*48+pos.x]=uint4(uint2(at->color.xy),at->index,block.get_width()*block.get_height());
}
struct FI {
 half4 color [[raster_order_group(0)]];
 uint index [[user(id),raster_order_group(0)]];
 float scale [[raster_order_group(0)]];
};
struct Output {half4 pixel [[color(0)]];FI data [[imageblock_data(FI)]];};
struct Partial { float scale; uint serial [[user(id)]]; };
struct Updated { half4 pixel [[color(0)]]; Partial data [[imageblock_data(FI)]]; };
fragment Output initialize(float4 p [[position]],constant uint &base [[buffer(0)]]) {
 Output o;
 o.pixel=half4(0,0,0,1);
 o.data.color=half4(half(uint(p.x)),half(uint(p.y)),0,1);
 o.data.index=base+uint(p.x)+64*uint(p.y);
 o.data.scale=1;
 return o;
}
fragment Updated increment(Partial old [[imageblock_data(FI)]], constant uint &amount [[buffer(1)]]) {
 Updated o;
 o.data.serial=old.serial+amount;
 o.data.scale=old.scale+1;
 o.pixel=half4(o.data.serial&255,old.scale,0,255)/255.h;
 return o;
}
fragment half4 read_values(FI data [[imageblock_data(FI)]]) {
 return half4(data.color.xy,half(data.index&255),half(data.scale))/255.h;
}
kernel void snapshot(imageblock<FI,imageblock_layout_explicit> block,ushort2 lid [[thread_position_in_threadgroup]],
 uint2 p [[thread_position_in_grid]], device uint4 *dst [[buffer(0)]]) {
 if(p.x>=37||p.y>=29)return;
 auto a=block.data(lid);
 dst[p.x+p.y*37]=uint4(uint2(a->color.xy),a->index,uint(a->scale));
}
kernel void first(threadgroup uint *v [[threadgroup(1)]], threadgroup atomic_uint *n [[threadgroup(4)]],
                  uint i [[thread_index_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]],
                  device uint *out [[buffer(1)]]) {
    if (!i) atomic_store_explicit(n, 0, memory_order_relaxed);
    v[i] = g.x + 10 * g.y + i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(n, 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!i) out[g.x + 3 * g.y] = v[255] + atomic_load_explicit(n, memory_order_relaxed);
}
fragment uint4 readit(threadgroup uint *v [[threadgroup(0)]], threadgroup uint *n [[threadgroup(4)]],
                      uint2 p [[pixel_position_in_tile]], uint ti [[tile_index]]) {
    return uint4(v[p.y * 16 + p.x], *n, p.y, ti);
}

kernel void advance(threadgroup uint *v [[threadgroup(3)]], threadgroup uint *w [[threadgroup(2)]],
                    uint i [[thread_index_in_threadgroup]]) {
    w[i] = v[255 - i] + 2000;
}
)";
// Keep the layout shaders separate so that a frontend diagnostic here does
// not hide the results of the other tile tests.
static NSString *layoutSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct Inner { half2 h; float f; };
// grid is a row-major 2x2 matrix. On M1 Pro, three overlapping layout_edit
// draws intermittently lose one edit. This was seen with all three layouts
// tried, including a full view. The cause is unknown. Adreno X1-85 passes.
// Only --nested-edits runs that case, with the same exact checks.
struct Deep { uchar tag; Inner in[2]; ushort tail; short grid[4]; };
// Apple GPUs allow 64 bytes per sample. The color attachment and the rounding
// to the alignment of the structure count too, so use at most 48 bytes here.
struct Master {
 char lead [[raster_order_group(0)]];
 Deep deep [[raster_order_group(0)]];
 packed_short3 trio [[raster_order_group(0)]];
 bool odd [[raster_order_group(0)]];
 uint last [[user(id),raster_order_group(0)]];
};
static_assert(sizeof(Master)==48,"unexpected nested imageblock size");
// The nested member follows a scalar and all offsets differ from Master.
struct View { uint renamed [[user(id)]]; bool odd; Deep deep; };
struct Full { half4 pixel [[color(0)]]; Master data [[imageblock_data(Master)]]; };
struct Edited { half4 pixel [[color(0)]]; View data [[imageblock_data(Master)]]; };
vertex float4 layout_vertex(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
fragment Full layout_init(float4 pos [[position]], constant uint &base [[buffer(0)]]) {
 int x=int(pos.x),y=int(pos.y),id=x+64*y;
 Full o;
 o.pixel=half4(0);
 o.data.lead=char(x-20);
 o.data.deep.tag=uchar(id*7+3);
 for(int k=0;k<2;k++) {
  o.data.deep.in[k].h=half2(half(x)+0.5h*k,-half(y)-0.25h*k);
  o.data.deep.in[k].f=float(id)*0.5f+1000*k;
 }
 o.data.deep.tail=ushort(id*13+5);
 for(int i=0;i<2;i++) for(int j=0;j<2;j++) o.data.deep.grid[2*i+j]=short(id+100*i+10*j-500);
 o.data.trio=packed_short3(short(x-20),short(3*y),short(-id));
 o.data.odd=((x^y)&1)!=0;
 o.data.last=base+uint(id);
 return o;
}
fragment Edited layout_edit(View in [[imageblock_data(Master)]], constant uint &amount [[buffer(1)]]) {
 Edited o;
 o.pixel=half4(0);
 o.data=in;
 o.data.renamed+=amount;
 o.data.deep.tag=in.deep.tag^uchar(255);
 o.data.deep.in[1].h.x+=2.0h;
 o.data.deep.tail+=3;
 o.data.deep.grid[3]-=7;
 o.data.odd=!in.odd;
 return o;
}
kernel void layout_poke(imageblock<Master,imageblock_layout_explicit> block,
 ushort2 lid [[thread_position_in_threadgroup]]) {
 auto p=block.data(lid);
 Deep copy=p->deep;
 copy.tag+=1;
 p->deep=copy;
 p->deep.in[lid.x&1].f+=8;
 p->deep.grid[2*(lid.y&1)+((lid.x>>1)&1)]+=1000;
 p->trio[1]=short(p->trio[1]-1);
 p->odd=!p->odd;
}
kernel void layout_dump(imageblock<Master,imageblock_layout_explicit> block,
 ushort2 lid [[thread_position_in_threadgroup]],uint2 pos [[thread_position_in_grid]], device int *out [[buffer(0)]]) {
 if(pos.x>=37||pos.y>=29)return;
 auto p=block.data(lid);
 device int *v=out+19*(pos.x+37*pos.y);
 v[0]=p->lead;
 v[1]=p->deep.tag;
 for(int k=0;k<2;k++) {
  v[2+3*k]=int(float(p->deep.in[k].h.x)*4);
  v[3+3*k]=int(float(p->deep.in[k].h.y)*4);
  v[4+3*k]=int(p->deep.in[k].f*2);
 }
 v[8]=p->deep.tail;
 for(int i=0;i<4;i++) v[9+i]=p->deep.grid[i];
 for(int i=0;i<3;i++) v[13+i]=p->trio[i];
 v[16]=p->odd?1:0;
 v[17]=int(p->last);
 v[18]=block.get_width();
}
fragment half4 layout_show(Master in [[imageblock_data(Master)]]) {
 return half4(float4(in.deep.tag,int(in.deep.grid[3])&255,int(in.trio[2])&255,in.last&255)/255.f);
}

// Pixel storage has component alignment, so these offsets are mixed. The
// formats are split over two imageblocks to stay within 64 bytes per sample.
struct Pixels {
 r8unorm<half> a [[raster_order_group(0)]];
 rgba8snorm<half4> b [[raster_order_group(0)]];
 r8snorm<half> c [[raster_order_group(0)]];
 rg8unorm<half2> d [[raster_order_group(0)]];
 rg8snorm<half2> e [[raster_order_group(0)]];
 srgba8unorm<half4> f [[raster_order_group(0)]];
 r16unorm<float> g [[raster_order_group(0)]];
 r16snorm<float> h [[raster_order_group(0)]];
 rg16unorm<float2> i [[raster_order_group(0)]];
 rg16snorm<float2> j [[raster_order_group(0)]];
 rg11b10f<half3> n [[raster_order_group(0)]];
 rgba8unorm<half4> p [[raster_order_group(0)]];
 uint id [[raster_order_group(0)]];
};
// The alignment of float3 gives this structure and its view explicit padding
// at the end, which has no metadata.
struct Wide {
 rgba16unorm<float4> k [[raster_order_group(0)]];
 rgba16snorm<float4> l [[raster_order_group(0)]];
 float3 wide [[raster_order_group(0)]];
 rgb10a2<half4> m [[raster_order_group(0)]];
 rgb9e5<half3> o [[raster_order_group(0)]];
};
static_assert(sizeof(Pixels)==40 && sizeof(Wide)==48,"unexpected pixel imageblock size");
struct PixelView { rg11b10f<half3> n; rgba8unorm<half4> p; };
struct WideView { float3 wide; rgb9e5<half3> o; };
struct PixelRaw {
 r8unorm<half> a; rgba8snorm<half4> b; r8snorm<half> c; rg8unorm<half2> d; rg8snorm<half2> e;
 srgba8unorm<half4> f; r16unorm<float> g; r16snorm<float> h; rg16unorm<float2> i; rg16snorm<float2> j;
 rg11b10f<half3> n; rgba8unorm<half4> p; uint id;
};
struct WideRaw {
 rgba16unorm<float4> k; rgba16snorm<float4> l; packed_float3 wide; rgb10a2<half4> m; rgb9e5<half3> o;
};
struct PixelOut { half4 pixel [[color(0)]]; Pixels data [[imageblock_data(Pixels)]]; };
struct PixelEdit { half4 pixel [[color(0)]]; PixelView data [[imageblock_data(Pixels)]]; };
struct WideOut { half4 pixel [[color(0)]]; Wide data [[imageblock_data(Wide)]]; };
struct WideEdit { half4 pixel [[color(0)]]; WideView data [[imageblock_data(Wide)]]; };
fragment PixelOut pixels_init(float4 pos [[position]]) {
 float x=floor(pos.x),y=floor(pos.y),id=x+64*y;
 PixelOut o;
 o.pixel=half4(0);
 o.data.a=half(7*x/255.f);
 o.data.b=half4(float4(3*x-54,-4*y,127,-127)/127.f);
 o.data.c=half((4*y-56)/127.f);
 o.data.d=half2(float2(x,8*y)/255.f);
 o.data.e=half2(float2(-x,y)/127.f);
 o.data.f=half4(0.015h,0.25h,0.75h,half(5*x/255.f));
 o.data.g=17*id/65535.f;
 o.data.h=-9*id/32767.f;
 o.data.i=float2(3*id,65535-id)/65535.f;
 o.data.j=float2(100*x-1800,-32767)/32767.f;
 o.data.n=half3(half(x),half(y)*0.5h,1.5h);
 o.data.p=half4(float4(5*x,6*y,128,255)/255.f);
 o.data.id=uint(id);
 return o;
}
fragment WideOut wide_init(float4 pos [[position]]) {
 float x=floor(pos.x),y=floor(pos.y),id=x+64*y;
 WideOut o;
 o.pixel=half4(0);
 o.data.k=float4(id,2*id,5*id,65535)/65535.f;
 o.data.l=float4(-id,id,32767,x-18)/32767.f;
 o.data.wide=float3(id,-2*id-1,0.25f);
 o.data.m=half4(half3(float3(20*x,30*y,1023)/1023.f),half(2/3.f));
 o.data.o=half3(half(x)+1.0h,half(y)*0.5h,3.0h);
 return o;
}
fragment PixelEdit pixels_edit(PixelView in [[imageblock_data(Pixels)]]) {
 half3 n=in.n;
 half4 p=in.p;
 PixelEdit o;
 o.pixel=p;
 o.data.n=n.zyx;
 o.data.p=p.wzyx;
 return o;
}
fragment WideEdit wide_edit(WideView in [[imageblock_data(Wide)]]) {
 half3 shared=in.o;
 WideEdit o;
 o.pixel=half4(0);
 o.data.wide=in.wide.zxy;
 o.data.o=shared.zyx;
 return o;
}
kernel void pixels_dump(imageblock<Pixels,imageblock_layout_explicit> block,
 ushort2 lid [[thread_position_in_threadgroup]],uint2 pos [[thread_position_in_grid]],
 device PixelRaw *out [[buffer(0)]]) {
 if(pos.x>=37||pos.y>=29)return;
 auto s=block.data(lid);
 device PixelRaw *r=out+pos.x+37*pos.y;
 half a=s->a; r->a=a;
 half4 b=s->b; r->b=b;
 half c=s->c; r->c=c;
 half2 d=s->d; r->d=d;
 half2 e=s->e; r->e=e;
 half4 f=s->f; r->f=f;
 float g=s->g; r->g=g;
 float h=s->h; r->h=h;
 float2 i=s->i; r->i=i;
 float2 j=s->j; r->j=j;
 half3 n=s->n; r->n=n;
 half4 p=s->p; r->p=p;
 r->id=s->id;
}
kernel void wide_dump(imageblock<Wide,imageblock_layout_explicit> block,
 ushort2 lid [[thread_position_in_threadgroup]],uint2 pos [[thread_position_in_grid]],
 device WideRaw *out [[buffer(0)]]) {
 if(pos.x>=37||pos.y>=29)return;
 auto s=block.data(lid);
 device WideRaw *r=out+pos.x+37*pos.y;
 float4 k=s->k; r->k=k;
 float4 l=s->l; r->l=l;
 float3 wide=s->wide; r->wide=packed_float3(wide);
 half4 m=s->m; r->m=m;
 half3 o=s->o; r->o=o;
}
)";
static bool test(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, int mode, bool fragment = false) {
    constexpr int W = 37, H = 25;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [lib newFunctionWithName:@"v"];
    r.fragmentFunction = [lib newFunctionWithName:@"paint"];
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [lib newFunctionWithName:(fragment ? @"post" : @"tint")];
    t.rasterSampleCount = 1;
    t.threadgroupSizeMatchesTileSize = mode < 4;
    for (int i = 0; i < 2; ++i) {
        auto fmt = i ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatRGBA8Unorm;
        r.colorAttachments[i].pixelFormat = fmt;
        t.colorAttachments[i].pixelFormat = fmt;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto a = p.colorAttachments[i];
        a.texture = [d newTextureWithDescriptor:td];
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0, 0, 0, 1);
    }
    NSError *err = nil;
    auto draw = [d newRenderPipelineStateWithDescriptor:r error:&err];
    __block id<MTLRenderPipelineState> tile = nil;
    if (mode == 3) {
        dispatch_semaphore_t ready = dispatch_semaphore_create(0);
        __block MTLRenderPipelineReflection *bindings = nil;
        [d newRenderPipelineStateWithTileDescriptor:t
                                            options:MTLPipelineOptionBindingInfo
                                  completionHandler:^(id<MTLRenderPipelineState> state,
                                                      MTLRenderPipelineReflection *info, NSError *error) {
                                      if (error)
                                          NSLog(@"asynchronous tile pipeline %@", error);
                                      tile = state;
                                      bindings = info;
                                      dispatch_semaphore_signal(ready);
                                  }];
        if (dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC)))
            return false;
        unsigned mask = 0;
        for (id<MTLBinding> b in bindings.tileBindings) {
            if (b.type == MTLBindingTypeBuffer && b.index < 2)
                mask |= 1u << b.index;
            if (b.type == MTLBindingTypeTexture && b.index == 127)
                mask |= 4;
            if (b.type == MTLBindingTypeImageblock && b.index == 0 && b.isUsed &&
                [b.name isEqualToString:@"pixels"])
                mask |= 8;
            if (b.type == MTLBindingTypeTexture && b.index != 127)
                return false;
        }
        if (bindings.tileBindings.count != (fragment ? 1 : 4) || mask != (fragment ? 2u : 15u))
            return false;
    } else {
        tile = [d newRenderPipelineStateWithTileDescriptor:t
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
    }
    if (!draw || !tile || tile.threadgroupSizeMatchesTileSize != (mode < 4) ||
        tile.maxTotalThreadsPerThreadgroup < (mode < 4 ? 256 : 64)) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:1
                                                                height:1
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    auto blue = [d newTextureWithDescriptor:td];
    const uint32_t channel = 31;
    [blue replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&channel bytesPerRow:4];
    auto out = [d newBufferWithLength:6 * 16 options:MTLResourceStorageModeShared];
    memset(out.contents, 0xff, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    unsigned value = 81;
    if (mode) {
        [e setRenderPipelineState:draw];
        [e setFragmentBytes:&value length:4 atIndex:0];
        [e setScissorRect:MTLScissorRect{3, 1, 25, 12}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    if (mode == 2) {
        // The backend can batch this indexed draw until its next state change.
        // It must not execute after the first tile dispatch.
        uint16_t indices[3] = {0, 1, 2};
        auto ib = [d newBufferWithBytes:indices length:sizeof(indices) options:0];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                      indexCount:3
                       indexType:MTLIndexTypeUInt16
                     indexBuffer:ib
               indexBufferOffset:0];
    }
    [e setRenderPipelineState:tile];
    if (!fragment) {
        [e setTileTexture:blue atIndex:127];
        [e setTileBuffer:out offset:0 atIndex:0];
    }
    for (int i = 0; i < (mode == 2 ? 2 : 1); i++) {
        unsigned add = i ? 13 : 41;
        if (mode == 4)
            add += 256;
        [e setTileBytes:&add length:4 atIndex:1];
        [e dispatchThreadsPerTile:MTLSizeMake(mode == 4 ? 8 : 16, mode == 4 ? 8 : 16, 1)];
    }
    if (mode == 3) {
        [e setRenderPipelineState:draw];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    unsigned tw = e.tileWidth, th = e.tileHeight;
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    int bad = 0;
    auto stats = (uint32_t *)out.contents;
    for (int i = 0; !fragment && i < 6; i++) {
        auto s = stats + 4 * i;
        if (s[0] != 16 || s[1] != 16 || s[2] != i % 3 || s[3] != i / 3) {
            if (!bad++)
                printf("group %d got %u %u %u %u\n", i, s[0], s[1], s[2], s[3]);
        }
    }
    for (int i = 0; i < 2; i++) {
        uint8_t bytes[H][W][4];
        [p.colorAttachments[i].texture getBytes:bytes
                                    bytesPerRow:W * 4
                                     fromRegion:MTLRegionMake2D(0, 0, W, H)
                                    mipmapLevel:0];
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                bool painted = mode && x >= 3 && x < 28 && y >= 1 && y < 13;
                int n = mode == 2 ? 2 : mode == 3 && painted ? 0 : 1;
                int want[4] = {painted * 81 + (n == 2 ? 54 : n * 41), n * (x % 16), n * 31, 255};
                if (i) {
                    want[0] = painted ? 255 : 0;
                    want[1] = want[2] = 0;
                    if (n == 1)
                        for (int j = 0; j < 3; j++)
                            want[j] = 255 - want[j];
                }
                for (int j = 0; j < 4; j++)
                    if (abs(int(bytes[y][x][j]) - want[j]) > 1) {
                        if (bad++ < 3)
                            printf("target %d (%d,%d) ch%d %d expected %d\n", i, x, y, j, bytes[y][x][j], want[j]);
                    }
            }
    }
    printf("tile %s mode=%d dim=%ux%u mismatches=%d\n", fragment ? "fragment" : "kernel", mode, tw, th, bad);
    return !bad && tw == 16 && th == 16;
}
static bool smallFormats(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    constexpr int W = 17, H = 31;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.tileFunction = [lib newFunctionWithName:@"fill"];
    t.rasterSampleCount = 1;
    t.threadgroupSizeMatchesTileSize = YES;
    MTLPixelFormat fmts[] = {MTLPixelFormatR32Float, MTLPixelFormatR32Uint, MTLPixelFormatRG16Float,
                             MTLPixelFormatRGBA8Sint};
    for (int i = 0; i < 4; ++i) {
        auto fmt = fmts[i];
        t.colorAttachments[i].pixelFormat = fmt;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto a = p.colorAttachments[i];
        a.texture = [d newTextureWithDescriptor:td];
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0, 0, 0, 0);
    }
    NSError *err = nil;
    auto tile = [d newRenderPipelineStateWithTileDescriptor:t
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
    if (!tile) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:tile];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    int bad = 0;
    // IEEE float 0.5, unsigned 5, binary16 pair (0.25,0.75), int8 (-1,-3,-5,-7).
    uint32_t expected[] = {0x3f000000, 5, 0x3a003400, 0xf9fbfdff};
    for (int i = 0; i < 4; i++) {
        uint32_t bytes[H][W];
        [p.colorAttachments[i].texture getBytes:bytes
                                    bytesPerRow:W * 4
                                     fromRegion:MTLRegionMake2D(0, 0, W, H)
                                    mipmapLevel:0];
        int hits = 0;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if (bytes[y][x] != expected[i]) {
                    if (!hits++)
                        printf("target %d (%d,%d) %08x expected %08x\n", i, x, y, bytes[y][x], expected[i]);
                }
        bad += hits;
    }
    printf("tile mixed channels mismatches=%d\n", bad);
    return !bad;
}
static bool addresses(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, int tw, int th) {
    constexpr int W = 73, H = 53;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = tw;
    p.tileHeight = th;
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [lib newFunctionWithName:@"v"];
    r.fragmentFunction = [lib newFunctionWithName:@"coords"];
    auto fmt = MTLPixelFormatRGBA32Uint;
    r.colorAttachments[0].pixelFormat = fmt;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionDontCare;
    a.storeAction = MTLStoreActionStore;
    NSError *err = nil;
    auto draw = [d newRenderPipelineStateWithDescriptor:r error:&err];
    if (!draw) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:draw];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    unsigned width = e.tileWidth, height = e.tileHeight;
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    uint32_t bytes[H][W][4];
    [a.texture getBytes:bytes bytesPerRow:W * 16 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    printf("actual %u %u\n", width, height);
    if (!width || !height || (tw && width != tw) || (th && height != th))
        return false;
    int bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = bytes[y][x];
            if (v[0] != x % width || v[1] != y % height || v[2] != (width | (height << 16)) ||
                v[3] != x / width + (y / height) * ((W + width - 1) / width))
                bad++;
        }
    printf("tile coordinates mismatches=%d\n", bad);
    return !bad;
}
static bool explicitTiles(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    const int W = 48, H = 32;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto fmt = MTLPixelFormatRGBA8Unorm;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionDontCare;
    a.storeAction = MTLStoreActionDontCare;
    auto make = [&](NSString *name) {
        auto t = [MTLTileRenderPipelineDescriptor new];
        t.tileFunction = [lib newFunctionWithName:name];
        t.rasterSampleCount = 1;
        t.threadgroupSizeMatchesTileSize = YES;
        t.colorAttachments[0].pixelFormat = fmt;
        NSError *err = nil;
        auto tile = [d newRenderPipelineStateWithTileDescriptor:t
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&err];
        if (!tile)
            NSLog(@"pipeline %@", err);
        return tile;
    };
    auto seed = make(@"seed"), consume = make(@"consume");
    if (!seed || !consume)
        return false;
    p.imageblockSampleLength = MAX(seed.imageblockSampleLength, consume.imageblockSampleLength);
    printf("explicit sample length=%lu memory=%lu\n", p.imageblockSampleLength,
           [seed imageblockMemoryLengthForDimensions:MTLSizeMake(16, 16, 1)]);
    if (p.imageblockSampleLength < sizeof(uint32_t) * 4 ||
        [seed imageblockMemoryLengthForDimensions:MTLSizeMake(16, 16, 1)] != p.imageblockSampleLength * 256)
        return false;
    auto dst = [d newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
    memset(dst.contents, 0, dst.length);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    unsigned base = 4321;
    [e setRenderPipelineState:seed];
    [e setTileBytes:&base length:4 atIndex:30];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e setRenderPipelineState:consume];
    [e setTileBuffer:dst offset:0 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    int bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = (const uint32_t *)dst.contents + (x + y * W) * 4;
            unsigned rx = (x & ~15u) + (y & 15), ry = (y & ~15u) + (x & 15);
            if (v[0] != rx || v[1] != ry || v[2] != base + 64 * ry + rx || v[3] != 3 + (x & 15)) {
                if (bad++ < 3)
                    printf("pixel %u,%u got %u %u %u %u expected %u %u %u %u\n", x, y, v[0], v[1], v[2], v[3], rx,
                           ry, base + 64 * ry + rx, 3 + (x & 15));
            }
        }
    printf("explicit mismatches=%d\n", bad);
    return !bad;
}
static bool explicitCompute(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, unsigned side) {
    const int W = 48, H = 32;
    NSError *err = nil;
    auto pipeline = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"swap_payload"] error:&err];
    if (!pipeline) {
        NSLog(@"compute %@", err);
        return false;
    }
    auto n = [pipeline imageblockMemoryLengthForDimensions:MTLSizeMake(side, side, 1)];
    printf("compute explicit %u x %u memory=%lu\n", side, side, n);
    if (n != 16 * side * side)
        return false;
    auto dst = [d newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
    memset(dst.contents, 0, dst.length);
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipeline];
    [e setImageblockWidth:side height:side];
    [e setBuffer:dst offset:0 atIndex:0];
    // The following pipeline uses the temporary slot as a public binding.
    // Reuse it without rebinding, including the inline value at index 30.
    auto check = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"check_slot"] error:&err];
    if (!check)
        return false;
    auto marker = [d newBufferWithLength:4 options:MTLResourceStorageModeShared];
    *(uint32_t *)marker.contents = 0;
    [e setBuffer:marker offset:0 atIndex:29];
    unsigned base = 1234;
    [e setBytes:&base length:4 atIndex:30];
    [e dispatchThreadgroups:MTLSizeMake(W / side, H / side, 1) threadsPerThreadgroup:MTLSizeMake(side, side, 1)];
    [e setComputePipelineState:check];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    int bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = (const uint32_t *)dst.contents + (x + y * W) * 4;
            unsigned rx = x - x % side + y % side, ry = y - y % side + x % side;
            if (v[0] != rx || v[1] != ry || v[2] != base + 64 * ry + rx || v[3] != side * side) {
                if (bad++ < 3)
                    printf("compute %u,%u got %u %u %u %u\n", x, y, v[0], v[1], v[2], v[3]);
            }
        }
    if (*(uint32_t *)marker.contents != base) {
        printf("buffer 29 was not restored after compute imageblock\n");
        ++bad;
    }
    printf("compute explicit mismatches=%d\n", bad);
    return !bad;
}
static bool fragmentIB(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, int mode) {
    const int W = 37, H = 29;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto fmt = MTLPixelFormatRGBA8Unorm;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionClear;
    a.storeAction = MTLStoreActionStore;
    auto make = [&](NSString *name, bool tile) {
        NSError *error = nil;
        id<MTLRenderPipelineState> state = nil;
        auto f = [lib newFunctionWithName:name];
        if (tile) {
            auto t = [MTLTileRenderPipelineDescriptor new];
            t.tileFunction = f;
            t.rasterSampleCount = 1;
            t.threadgroupSizeMatchesTileSize = YES;
            t.colorAttachments[0].pixelFormat = fmt;
            state = [d newRenderPipelineStateWithTileDescriptor:t
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&error];
        } else {
            auto r = [MTLRenderPipelineDescriptor new];
            r.vertexFunction = [lib newFunctionWithName:@"v"];
            r.fragmentFunction = f;
            r.colorAttachments[0].pixelFormat = fmt;
            state = [d newRenderPipelineStateWithDescriptor:r error:&error];
        }
        if (!state)
            NSLog(@"%@ %@", name, error);
        return state;
    };
    auto init = make(@"initialize", false), inc = make(@"increment", mode == 2), snap = make(@"snapshot", true),
         last = make(@"read_values", false);
    if (!init || !inc || !snap || !last)
        return false;
    printf("lengths %lu %lu %lu %lu\n", init.imageblockSampleLength, inc.imageblockSampleLength,
           snap.imageblockSampleLength, last.imageblockSampleLength);
    p.imageblockSampleLength = MAX(MAX(init.imageblockSampleLength, inc.imageblockSampleLength),
                                   MAX(last.imageblockSampleLength, snap.imageblockSampleLength));
    if (init.imageblockSampleLength < 16 || init.imageblockSampleLength != last.imageblockSampleLength ||
        inc.imageblockSampleLength != init.imageblockSampleLength ||
        snap.imageblockSampleLength != inc.imageblockSampleLength)
        return false;
    auto out = [d newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
    memset(out.contents, 0, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    unsigned base = 1256, delta = 17;
    [e setRenderPipelineState:init];
    [e setFragmentBytes:&base length:4 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (mode == 1 || mode == 3) {
        [e setRenderPipelineState:inc];
        [e setScissorRect:MTLScissorRect{2, 4, 26, 16}];
        [e setFragmentBytes:&delta length:4 atIndex:1];
        if (mode == 3)
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:9];
        else
            for (int t = 0; t < 3; t++)
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e setScissorRect:MTLScissorRect{0, 0, W, H}];
    } else if (mode == 2) {
        [e setRenderPipelineState:inc];
        [e setTileBytes:&delta length:4 atIndex:1];
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    }
    [e setRenderPipelineState:snap];
    [e setTileBuffer:out offset:0 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e setRenderPipelineState:last];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    unsigned char bytes[H][W][4];
    [a.texture getBytes:bytes bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    int bad = 0;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = (const uint32_t *)out.contents + (x + y * W) * 4;
            unsigned n = mode == 2                                                          ? 1
                         : (mode == 1 || mode == 3) && x >= 2 && x < 28 && y >= 4 && y < 20 ? (mode == 3 ? 9 : 3)
                                                                                            : 0;
            unsigned expected[] = {x, y, base + x + 64 * y + delta * n, 1 + n};
            for (unsigned i = 0; i < 4; i++)
                if (v[i] != expected[i] || bytes[y][x][i] != (expected[i] & 255)) {
                    if (bad++ < 4)
                        printf("mode %d pixel %u,%u ch%u kernel %u fragment %u want %u\n", mode, x, y, i, v[i],
                               bytes[y][x][i], expected[i]);
                }
        }
    printf("explicit fragments mode %d mismatch %d\n", mode, bad);
    return !bad;
}
static id<MTLRenderPipelineState> layoutPipeline(id<MTLDevice> d, id<MTLLibrary> lib, NSString *name, bool tile) {
    NSError *error = nil;
    id<MTLRenderPipelineState> state = nil;
    auto f = [lib newFunctionWithName:name];
    if (tile) {
        auto t = [MTLTileRenderPipelineDescriptor new];
        t.tileFunction = f;
        t.rasterSampleCount = 1;
        t.threadgroupSizeMatchesTileSize = YES;
        t.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        state = [d newRenderPipelineStateWithTileDescriptor:t
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&error];
    } else {
        auto r = [MTLRenderPipelineDescriptor new];
        r.vertexFunction = [lib newFunctionWithName:@"layout_vertex"];
        r.fragmentFunction = f;
        r.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        state = [d newRenderPipelineStateWithDescriptor:r error:&error];
    }
    if (!state)
        NSLog(@"%@ %@", name, error);
    return state;
}
static MTLRenderPassDescriptor *layoutPass(id<MTLDevice> d, unsigned width, unsigned height) {
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:width
                                                                height:height
                                                             mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionClear;
    a.storeAction = MTLStoreActionStore;
    return p;
}
// The largest imageblockSampleLength of a render pass on Apple GPUs. Without
// API validation a larger pass is dropped silently, so check it explicitly.
static constexpr NSUInteger maxSampleBytes = 64;
// Check every nested leaf after full and partial fragment writes. Edge tiles
// are 5 pixels wide and 13 high. Mode 1 edits a region through a reordered
// view, mode 2 edits all pixels in a kernel with dynamic array indices.
static bool nestedLayout(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, int mode) {
    constexpr int W = 37, H = 29, N = 19;
    auto init = layoutPipeline(d, lib, @"layout_init", false), dump = layoutPipeline(d, lib, @"layout_dump", true),
         show = layoutPipeline(d, lib, @"layout_show", false);
    auto edit = mode ? layoutPipeline(d, lib, mode == 1 ? @"layout_edit" : @"layout_poke", mode == 2) : init;
    if (!init || !dump || !show || !edit)
        return false;
    auto p = layoutPass(d, W, H);
    p.imageblockSampleLength = init.imageblockSampleLength;
    if (init.imageblockSampleLength < 48 || init.imageblockSampleLength > maxSampleBytes ||
        dump.imageblockSampleLength != init.imageblockSampleLength ||
        show.imageblockSampleLength != init.imageblockSampleLength ||
        edit.imageblockSampleLength != init.imageblockSampleLength) {
        printf("nested layout lengths %lu %lu %lu %lu\n", init.imageblockSampleLength, edit.imageblockSampleLength,
               dump.imageblockSampleLength, show.imageblockSampleLength);
        return false;
    }
    // One extra record detects writes past the last visible pixel.
    auto out = [d newBufferWithLength:(W * H + 1) * N * 4 options:MTLResourceStorageModeShared];
    memset(out.contents, 0x5a, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    unsigned base = 70000, amount = 19;
    [e setRenderPipelineState:init];
    [e setFragmentBytes:&base length:4 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (mode == 1) {
        [e setRenderPipelineState:edit];
        [e setFragmentBytes:&amount length:4 atIndex:1];
        [e setScissorRect:MTLScissorRect{5, 3, 30, 24}];
        for (int i = 0; i < 3; i++)
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e setScissorRect:MTLScissorRect{0, 0, W, H}];
    } else if (mode == 2) {
        [e setRenderPipelineState:edit];
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    }
    [e setRenderPipelineState:dump];
    [e setTileBuffer:out offset:0 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e setRenderPipelineState:show];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    uint8_t bytes[H][W][4];
    [p.colorAttachments[0].texture getBytes:bytes
                                bytesPerRow:W * 4
                                 fromRegion:MTLRegionMake2D(0, 0, W, H)
                                mipmapLevel:0];
    int bad = 0;
    auto data = (const int32_t *)out.contents;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int id = x + 64 * y, lx = x % 16, ly = y % 16;
            const int n = mode == 1 && x >= 5 && x < 35 && y >= 3 && y < 27 ? 3 : 0;
            const int k = mode == 2;
            int want[N] = {x - 20, id * 7 + 3 + k, 4 * x, -4 * y, id, 4 * x + 2 + 8 * n, -4 * y - 1, id + 2000,
                           id * 13 + 5 + 3 * n};
            if (n & 1)
                want[1] ^= 255;
            want[1] &= 255;
            want[4 + 3 * (lx & 1)] += 16 * k;
            for (int i = 0; i < 4; i++)
                want[9 + i] = id + 100 * (i / 2) + 10 * (i % 2) - 500;
            want[12] -= 7 * n;
            want[9 + 2 * (ly & 1) + (lx >> 1 & 1)] += 1000 * k;
            want[13] = x - 20;
            want[14] = 3 * y - k;
            want[15] = -id;
            want[16] = ((x ^ y) & 1) ^ (n & 1) ^ k;
            want[17] = int(base) + id + int(amount) * n;
            want[18] = 16;
            auto v = data + N * (x + W * y);
            for (int i = 0; i < N; i++)
                if (v[i] != want[i] && bad++ < 4)
                    printf("nested mode %d pixel %d,%d word %d got %d want %d\n", mode, x, y, i, v[i], want[i]);
            const int color[4] = {want[1], want[12] & 255, want[15] & 255, want[17] & 255};
            for (int i = 0; i < 4; i++)
                if (bytes[y][x][i] != color[i] && bad++ < 4)
                    printf("nested mode %d pixel %d,%d ch%d got %u want %d\n", mode, x, y, i, bytes[y][x][i],
                           color[i]);
        }
    for (int i = 0; i < N; i++)
        if (data[W * H * N + i] != 0x5a5a5a5a)
            bad++;
    printf("nested layout mode %d mismatches=%d\n", mode, bad);
    return !bad;
}
// The CPU views of PixelRaw and WideRaw. Component alignment gives every member
// but the packed 32-bit formats the alignment of one component.
struct PixelBits {
    uint8_t a;
    int8_t b[4], c;
    uint8_t d[2];
    int8_t e[2];
    uint8_t f[4];
    uint16_t g;
    int16_t h;
    uint16_t i[2];
    int16_t j[2];
    uint32_t n;
    uint8_t p[4];
    uint32_t id;
};
struct WideBits {
    uint16_t k[4];
    int16_t l[4];
    float wide[3];
    uint32_t m, o;
};
static_assert(sizeof(PixelBits) == 40 && sizeof(WideBits) == 36, "unexpected pixel storage layout");
// Encode a value which an unsigned float with 5 exponent bits holds exactly.
static uint32_t smallFloat(float v, int mantissa) {
    if (v == 0)
        return 0;
    int exponent;
    float f = frexpf(v, &exponent);
    return uint32_t(exponent + 14) << mantissa | uint32_t((f * 2 - 1) * (1 << mantissa));
}
static uint32_t sharedExponent(const float *v) {
    int exponent;
    frexpf(fmaxf(v[0], fmaxf(v[1], v[2])), &exponent);
    uint32_t bits = uint32_t(exponent + 15) << 27;
    for (int i = 0; i < 3; i++)
        bits |= uint32_t(ldexpf(v[i], 9 - exponent)) << (9 * i);
    return bits;
}
// Fill an imageblock of the given size, edit it through a partial view and
// return the raw storage of each pixel, or nil after an error.
static id<MTLBuffer> pixelStorage(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q, NSString *prefix,
                                  size_t blockBytes, size_t rawBytes) {
    constexpr int W = 37, H = 29;
    auto init = layoutPipeline(d, lib, [prefix stringByAppendingString:@"_init"], false),
         edit = layoutPipeline(d, lib, [prefix stringByAppendingString:@"_edit"], false),
         dump = layoutPipeline(d, lib, [prefix stringByAppendingString:@"_dump"], true);
    if (!init || !edit || !dump)
        return nil;
    auto p = layoutPass(d, W, H);
    p.imageblockSampleLength = init.imageblockSampleLength;
    if (init.imageblockSampleLength < blockBytes || init.imageblockSampleLength > maxSampleBytes ||
        edit.imageblockSampleLength != init.imageblockSampleLength ||
        dump.imageblockSampleLength != init.imageblockSampleLength) {
        printf("%s layout lengths %lu %lu %lu\n", prefix.UTF8String, init.imageblockSampleLength,
               edit.imageblockSampleLength, dump.imageblockSampleLength);
        return nil;
    }
    auto out = [d newBufferWithLength:W * H * rawBytes options:MTLResourceStorageModeShared];
    memset(out.contents, 0x5a, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:init];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e setRenderPipelineState:edit];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e setRenderPipelineState:dump];
    [e setTileBuffer:out offset:0 atIndex:0];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return nil;
    }
    return out;
}
static bool sameStorage(const char *name, int x, int y, const void *got, const void *want, size_t bytes, bool print) {
    if (!memcmp(got, want, bytes))
        return true;
    auto g = (const uint8_t *)got, w = (const uint8_t *)want;
    for (size_t i = 0; print && i < bytes; i++)
        if (g[i] != w[i])
            printf("%s storage %d,%d byte %zu got %02x want %02x\n", name, x, y, i, g[i], w[i]);
    return false;
}
static bool pixelFormats(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    constexpr int W = 37, H = 29;
    auto pixels = pixelStorage(d, lib, q, @"pixels", 40, sizeof(PixelBits));
    auto wide = pixelStorage(d, lib, q, @"wide", 48, sizeof(WideBits));
    if (!pixels || !wide)
        return false;
    int bad = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int id = x + 64 * y;
            const float small[3] = {1.5f, y * 0.5f, float(x)}, shared[3] = {3.0f, y * 0.5f, x + 1.0f};
            // Every member is set below. The two padding bytes before n keep
            // the initial pattern of the buffer, as no kernel writes them.
            PixelBits want;
            memset(&want, 0x5a, sizeof(want));
            want.a = 7 * x;
            want.b[0] = 3 * x - 54;
            want.b[1] = -4 * y;
            want.b[2] = 127;
            want.b[3] = -127;
            want.c = 4 * y - 56;
            want.d[0] = x;
            want.d[1] = 8 * y;
            want.e[0] = -x;
            want.e[1] = y;
            // sRGB codes of 0.015, 0.25 and 0.75. Alpha remains linear.
            want.f[0] = 33;
            want.f[1] = 137;
            want.f[2] = 225;
            want.f[3] = 5 * x;
            want.g = 17 * id;
            want.h = -9 * id;
            want.i[0] = 3 * id;
            want.i[1] = 65535 - id;
            want.j[0] = 100 * x - 1800;
            want.j[1] = -32767;
            // The edit pass reverses these two members through a partial view.
            want.n = smallFloat(small[0], 6) | smallFloat(small[1], 6) << 11 | smallFloat(small[2], 5) << 22;
            want.p[0] = 255;
            want.p[1] = 128;
            want.p[2] = 6 * y;
            want.p[3] = 5 * x;
            want.id = id;
            // This structure has no padding. Its edit pass rotates the vector
            // and reverses the shared exponent color.
            const WideBits wideWant = {
                {uint16_t(id), uint16_t(2 * id), uint16_t(5 * id), 65535},
                {int16_t(-id), int16_t(id), 32767, int16_t(x - 18)},
                {0.25f, float(id), float(-2 * id - 1)},
                20u * x | 30u * y << 10 | 1023u << 20 | 2u << 30,
                sharedExponent(shared),
            };
            const int at = x + W * y;
            if (!sameStorage("pixel", x, y, (const PixelBits *)pixels.contents + at, &want, sizeof(want), bad < 3))
                bad++;
            if (!sameStorage("wide", x, y, (const WideBits *)wide.contents + at, &wideWant, sizeof(wideWant), bad < 3))
                bad++;
        }
    printf("explicit pixel formats mismatches=%d\n", bad);
    return !bad;
}
static bool checkGroups(id<MTLBuffer> buf) {
    auto values = static_cast<const uint32_t *>(buf.contents);
    for (unsigned i = 0; i < 6; i++)
        if (values[i] != 511 + i % 3 + 10 * (i / 3)) {
            printf("group %u got %u want %u\n", i, values[i], 511 + i % 3 + 10 * (i / 3));
            return false;
        }
    return true;
}
// Use precisely the same MTLFunction on both sides of the tile test.
// Its ordinary compute pipeline must still use dynamic shared memory.
static bool ordinary(id<MTLDevice> d, id<MTLFunction> first, id<MTLCommandQueue> q) {
    NSError *err = nil;
    auto pipe = [d newComputePipelineStateWithFunction:first error:&err];
    if (!pipe) {
        NSLog(@"compute %@", err);
        return false;
    }
    auto buf = [d newBufferWithLength:6 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!buf)
        return false;
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setBuffer:buf offset:0 atIndex:1];
    [e setThreadgroupMemoryLength:1024 atIndex:1];
    [e setThreadgroupMemoryLength:16 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(3, 2, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"compute %@", cb.error);
        return false;
    }
    return checkGroups(buf);
}
static bool persistent(id<MTLDevice> d, id<MTLLibrary> lib, id<MTLFunction> first, id<MTLCommandQueue> q,
                       int mode) {
    constexpr int W = 37, H = 29;
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    p.threadgroupMemoryLength = 2304;
    auto r = [MTLRenderPipelineDescriptor new];
    r.vertexFunction = [lib newFunctionWithName:@"v"];
    r.fragmentFunction = [lib newFunctionWithName:@"readit"];
    auto fmt = MTLPixelFormatRGBA32Uint;
    r.colorAttachments[0].pixelFormat = fmt;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:W height:H mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto a = p.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:td];
    a.loadAction = MTLLoadActionDontCare;
    a.storeAction = MTLStoreActionStore;
    NSError *err = nil;
    auto draw = [d newRenderPipelineStateWithDescriptor:r error:&err];
    if (!draw) {
        NSLog(@"pipeline %@", err);
        return false;
    }
    auto t = [MTLTileRenderPipelineDescriptor new];
    t.rasterSampleCount = 1;
    t.threadgroupSizeMatchesTileSize = YES;
    t.colorAttachments[0].pixelFormat = fmt;
    t.tileFunction = first;
    auto seed = [d newRenderPipelineStateWithTileDescriptor:t
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
    if (!seed) {
        NSLog(@"seed %@", err);
        return false;
    }
    t.tileFunction = [lib newFunctionWithName:@"advance"];
    auto advance = [d newRenderPipelineStateWithTileDescriptor:t
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&err];
    if (!advance) {
        NSLog(@"advance %@", err);
        return false;
    }
    t.tileFunction = r.fragmentFunction;
    auto show = [d newRenderPipelineStateWithTileDescriptor:t
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
    if (!show) {
        NSLog(@"show %@", err);
        return false;
    }
    auto buf = [d newBufferWithLength:6 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!buf)
        return false;
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:p];
    [e setRenderPipelineState:seed];
    [e setTileBuffer:buf offset:0 atIndex:1];
    [e setThreadgroupMemoryLength:1024 offset:128 atIndex:1];
    [e setThreadgroupMemoryLength:16 offset:0 atIndex:4];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    if (mode) {
        [e setRenderPipelineState:advance];
        [e setThreadgroupMemoryLength:1024 offset:128 atIndex:3];
        [e setThreadgroupMemoryLength:1024 offset:1152 atIndex:2];
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    }
    [e setRenderPipelineState:mode == 2 ? show : draw];
    [e setThreadgroupMemoryLength:1024 offset:mode ? 1152 : 128 atIndex:0];
    if (mode == 2)
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    else {
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (mode == 3) {
            [e setRenderPipelineState:advance];
            [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
            [e setRenderPipelineState:draw];
            [e setScissorRect:(MTLScissorRect){13, 0, W - 13, H}];
            [e setThreadgroupMemoryLength:1024 offset:128 atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        NSLog(@"command %@", cb.error);
        return false;
    }
    uint32_t bytes[H][W][4];
    [a.texture getBytes:bytes bytesPerRow:W * 16 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    int bad = 0;
    if (!checkGroups(buf))
        return false;
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            auto v = bytes[y][x];
            unsigned lane = y % 16 * 16 + x % 16;
            unsigned want = x / 16 + 10 * (y / 16) + ((mode && (mode != 3 || x < 13)) ? 2255 - lane : lane);
            if (v[0] != want || v[1] != 256 || v[2] != y % 16 || v[3] != x / 16 + 3 * (y / 16)) {
                if (bad++ < 3)
                    printf("pixel %u,%u got %u %u %u %u want %u 256 %u %u\n", x, y, v[0], v[1], v[2], v[3], want,
                           y % 16, x / 16 + 3 * (y / 16));
            }
        }
    printf("persistent tile mode %d mismatches=%d\n", mode, bad);
    return !bad;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        const bool nestedEdits = argc == 2 && !strcmp(argv[1], "--nested-edits");
        if (argc != 1 && !nestedEdits) {
            fprintf(stderr, "usage: %s [--nested-edits]\n", argv[0]);
            return 2;
        }
        const int cases = nestedEdits ? 29 : 28;
        auto d = MTLCreateSystemDefaultDevice();
        auto q = [d newCommandQueue];
        NSError *err = nil;
        auto lib = [d newLibraryWithSource:source options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 1;
        }
        auto first = [lib newFunctionWithName:@"first"];
        int ok = ordinary(d, first, q);
        for (int mode = 0; mode < 4; mode++)
            ok += persistent(d, lib, first, q, mode);
        ok += ordinary(d, first, q);
        for (int mode = 0; mode < 4; ++mode)
            ok += fragmentIB(d, lib, q, mode);
        ok += explicitTiles(d, lib, q);
        ok += explicitCompute(d, lib, q, 16);
        ok += explicitCompute(d, lib, q, 8);
        for (int i = 0; i < 5; i++)
            @autoreleasepool {
                ok += test(d, lib, q, i);
            }
        for (int i = 0; i < 4; i++)
            @autoreleasepool {
                ok += test(d, lib, q, i, true);
            }
        ok += smallFormats(d, lib, q);
        ok += addresses(d, lib, q, 16, 16);
        ok += addresses(d, lib, q, 0, 0);
        auto layouts = [d newLibraryWithSource:layoutSource options:nil error:&err];
        if (!layouts)
            NSLog(@"layout library %@", err);
        for (int mode = 0; layouts && mode < 3; mode++)
            @autoreleasepool {
                // Mode 1 is not stable on M1 Pro, see struct Deep.
                if (mode != 1 || nestedEdits)
                    ok += nestedLayout(d, layouts, q, mode);
            }
        if (layouts)
            ok += pixelFormats(d, layouts, q);
        printf("tile %s %d/%d\n", d.name.UTF8String, ok, cases);
        printf("%d cases, %d failures\n", cases, cases - ok);
        return ok == cases ? 0 : 1;
    }
}
