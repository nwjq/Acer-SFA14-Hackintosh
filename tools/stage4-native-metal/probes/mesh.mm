// SPDX-License-Identifier: MIT
// Exercise public mesh pipelines and compare to an independent coverage and colour model.
// Triangles exclude the shared diagonal because fill conventions affect ties.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <initializer_list>
static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void write_grid(device uint *out [[buffer(0)]],constant uint &nx [[buffer(1)]]) {
    out[0]=99; out[1]=nx; out[2]=2; out[3]=2;
}
struct V {float4 pos [[position]];float2 uv;half4 color;};
struct P {uint index [[flat]]; bool culled [[primitive_culled]];};
struct Interp {float4 pos [[position]];float2 uv;half4 color;uint index [[flat]];};
using Output=metal::mesh<V,P,4,3,topology::triangle>;
[[mesh,max_total_threads_per_threadgroup(32)]]
void tiles(Output o, uint i [[thread_index_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]],
 uint3 size [[threadgroups_per_grid]],constant uint4 &u [[buffer(0)]],device const float *scale [[buffer(30)]]) {
 uint g=gid.x+size.x*(gid.y+size.y*gid.z);
 if(i<4) {
    float2 xy=float2(i&1,i>>1);
    float2 base=float2(gid.x,gid.y+size.y*gid.z);
    float2 pos=(base+xy)*float2(2.f/size.x,2.f/(size.y*size.z))-1.f;
    o.set_vertex(i,V{float4(pos,0,1),xy,half4(scale[0],xy.x,xy.y,1)});
 }
 if(i<2)o.set_primitive(i,P{u.x+g*2+i,i==u.y});
 if(!i){
    o.set_indices(0,uchar4(0,1,2,2));
    o.set_indices(4,uchar2(1,3));
    o.set_primitive_count(u.z);
 }
}
fragment float4 frag(Interp f [[stage_in]]) {return float4(f.uv.x,float(f.color.z),float(f.index)/255.f,float(f.color.x));}
struct Payload { uint4 cell; float4 samples[3]; };
[[object,max_total_threads_per_threadgroup(16),max_total_threadgroups_per_mesh_grid(4)]]
void make_cells(object_data Payload &out [[payload]],mesh_grid_properties mgp,
 uint3 g [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],constant uint &drop [[buffer(0)]]) {
   if(lid==0) {
     out.cell=uint4(g,0);
     if(g.x!=drop)mgp.set_threadgroups_per_grid(uint3(1+g.x,1,1));
   }
   if(lid<3)out.samples[lid]=float4(lid,g.x,g.y,g.z);
}
[[mesh,max_total_threads_per_threadgroup(8)]]
void cells(const object_data Payload &in [[payload]],Output o,uint i [[thread_index_in_threadgroup]],
 uint3 gid [[threadgroup_position_in_grid]],uint3 size [[threadgroups_per_grid]],constant uint4 &u [[buffer(0)]]) {
    uint gx=in.cell.x,gy=in.cell.y+2*in.cell.z;
    if (i<4) {
      float2 xy=float2(i&1,i>>1);
      float2 pos=(float2(gx+(xy.x+gid.x)/size.x,gy+xy.y)*float2(2.f/3.f,.5f))-1.f;
      o.set_vertex(i,V{float4(pos,0,1),xy,half4(.5h,0,xy.y,1)});
    }
    if(i<2)o.set_primitive(i,P{u.x+uint(in.samples[gid.x].x)+8*gx+32*gy,false});
    if(!i){
      o.set_indices(0,uchar4(0,1,2,2)); o.set_indices(4,uchar2(1,3)); o.set_primitive_count(2);
    }
}
struct Point { float4 pos [[position]]; float size [[point_size]]; float4 tint [[user(locn5)]]; };
struct End { float4 pos [[position]]; float4 tint [[user(locn5)]]; };
struct Color { float4 tint [[user(locn5)]]; };
[[mesh,max_total_threads_per_threadgroup(8)]]
void points(metal::mesh<Point,void,2,2,topology::point> o, uint i [[thread_index_in_threadgroup]],
  constant uint &row [[buffer(0)]],texture2d<float> tex [[texture(3)]],sampler samp [[sampler(2)]]) {
 if(i<2) {
    float4 value=tex.sample(samp,float2((i+.5)*.5,.5),level(0));
    o.set_vertex(i,Point{float4(float(i)-.5,row*.5f-.25f,0,1),4,value});
    o.set_index(i,i);
 }
 if(!i)o.set_primitive_count(2);
}
[[mesh,max_total_threads_per_threadgroup(8)]]
void lines(metal::mesh<End,void,2,2,topology::line> o,uint i [[thread_index_in_threadgroup]],constant uint &row [[buffer(0)]]) {
 if(i<2) {
    o.set_vertex(i,End{float4(float(i)*1.5-.75,row*.5f-.25f+1.f/64.f,0,1),float4(0,0,1,1)});
    o.set_index(i,i);
 }
 if(!i)o.set_primitive_count(1);
}
fragment float4 flatcolor(Color f [[stage_in]]) {return f.tint;}
)";
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        auto q = [d newCommandQueue];
        NSError *e = nil;
        auto l = [d newLibraryWithSource:source options:nil error:&e];
        if (!l) {
            NSLog(@"%@", e);
            return 2;
        }
        MTLMeshRenderPipelineDescriptor *desc = [MTLMeshRenderPipelineDescriptor new];
        desc.meshFunction = [l newFunctionWithName:@"tiles"];
        desc.fragmentFunction = [l newFunctionWithName:@"frag"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.rasterSampleCount = 1;
        NSLog(@"%@ type=%lu", d.name, (unsigned long)desc.meshFunction.functionType);
        auto p = [d newRenderPipelineStateWithMeshDescriptor:desc options:0 reflection:nil error:&e];
        if (!p) {
            NSLog(@"%@", e);
            return 2;
        }
        NSLog(@"max=%lu wave=%lu grid=%lu", p.maxTotalThreadsPerMeshThreadgroup, p.meshThreadExecutionWidth,
              p.maxTotalThreadgroupsPerMeshGrid);
        desc.meshFunction = [l newFunctionWithName:@"cells"];
        desc.objectFunction = [l newFunctionWithName:@"make_cells"];
        auto op = [d newRenderPipelineStateWithMeshDescriptor:desc options:0 reflection:nil error:&e];
        if (!op) {
            NSLog(@"obj:%@", e);
            return 2;
        }
        NSLog(@"object max=%lu wave=%lu grid=%lu", op.maxTotalThreadsPerObjectThreadgroup,
              op.objectThreadExecutionWidth, op.maxTotalThreadgroupsPerMeshGrid);
        auto gridPso = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"write_grid"] error:&e];
        if (!gridPso) {
            NSLog(@"grid %@", e);
            return 2;
        }
        unsigned W = 96, H = 64;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:W
                                                                    height:H
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto t = [d newTextureWithDescriptor:td];
        auto pd = [MTLRenderPassDescriptor renderPassDescriptor];
        pd.colorAttachments[0].texture = t;
        pd.colorAttachments[0].loadAction = MTLLoadActionClear;
        pd.colorAttachments[0].storeAction = MTLStoreActionStore;
        pd.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
        uint32_t px[64][96] = {};
        float data[] = {0, .5f, 0, 1.f};
        auto buf = [d newBufferWithBytes:data length:sizeof data options:0];
        unsigned bad = 0, total = 0;
        for (unsigned mode = 0; mode < 14; mode++) {
            unsigned nx = mode ? 3 : 1, ny = mode ? 2 : 1, nz = mode ? 2 : 1;
            auto c = [q commandBuffer];
            id<MTLBuffer> indirect = nil;
            if (mode == 7 || mode == 8 || mode == 11) {
                indirect = [d newBufferWithLength:16 options:MTLResourceStorageModePrivate];
                auto write = [c computeCommandEncoder];
                [write setComputePipelineState:gridPso];
                [write setBuffer:indirect offset:0 atIndex:0];
                uint32_t width = mode == 8 ? 0 : nx;
                [write setBytes:&width length:4 atIndex:1];
                [write dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [write endEncoding];
            }
            auto enc = [c renderCommandEncoderWithDescriptor:pd];
            [enc setMeshBuffer:buf offset:4 atIndex:30];
            bool obj = mode == 9 || mode == 10 || mode == 13;
            [enc setRenderPipelineState:obj ? op : p];
            uint32_t skip = mode == 9 ? 3 : 1;
            if (obj)
                [enc setObjectBytes:&skip length:4 atIndex:0];
            if (mode == 11) {
                [enc setRenderPipelineState:op];
                [enc setObjectBytes:&skip length:4 atIndex:0];
                uint32_t first[4] = {37};
                [enc setMeshBytes:first length:16 atIndex:0];
                [enc drawMeshThreadgroups:MTLSizeMake(nx, ny, nz)
                    threadsPerObjectThreadgroup:MTLSizeMake(4, 1, 1)
                      threadsPerMeshThreadgroup:MTLSizeMake(8, 1, 1)];
                [enc setRenderPipelineState:p];
            }
            if (mode == 12)
                [enc setMeshBufferOffset:12 atIndex:30];
            uint32_t u[] = {10, mode == 2 ? 0u : mode == 3 ? 1u : 3u, mode == 4 ? 1u : mode == 5 ? 0u : 2u, 0u};
            [enc setMeshBytes:u length:16 atIndex:0];
            if (mode == 13)
                [enc drawMeshThreads:MTLSizeMake(11, ny, nz)
                    threadsPerObjectThreadgroup:MTLSizeMake(4, 1, 1)
                      threadsPerMeshThreadgroup:MTLSizeMake(8, 1, 1)];
            else if (mode == 6)
                [enc drawMeshThreads:MTLSizeMake(nx * 8 + 3, ny, nz)
                    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                      threadsPerMeshThreadgroup:MTLSizeMake(8, 1, 1)];
            else if (indirect) {
                [enc drawMeshThreadgroupsWithIndirectBuffer:indirect
                                       indirectBufferOffset:4
                                threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                  threadsPerMeshThreadgroup:MTLSizeMake(8, 1, 1)];
            } else
                [enc drawMeshThreadgroups:MTLSizeMake(nx, ny, nz)
                    threadsPerObjectThreadgroup:MTLSizeMake(4, 1, 1)
                      threadsPerMeshThreadgroup:MTLSizeMake(8, 1, 1)];
            [enc endEncoding];
            [c commit];
            [c waitUntilCompleted];
            if (c.error) {
                NSLog(@"%@", c.error);
                return 3;
            }
            [t getBytes:px bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            unsigned errors = 0;
            for (unsigned row = 0; row < H; row++)
                for (unsigned x = 0; x < W; x++) {
                    unsigned y = H - 1 - row;
                    float fx = (x + .5f) * nx / W, fy = (y + .5f) * ny * nz / H;
                    unsigned g = (unsigned)fx + nx * (unsigned)fy;
                    unsigned gx = (unsigned)fx, gy = (unsigned)fy;
                    fx -= floorf(fx);
                    fy -= floorf(fy);
                    unsigned cell = 0;
                    if (obj) {
                        fx *= gx + 1;
                        cell = (unsigned)fx;
                        fx -= floorf(fx);
                    }
                    if (fabsf(fx + fy - 1) < 1e-4)
                        continue;
                    unsigned i = fx + fy > 1;
                    bool live = obj ? gx != skip : (mode != 8 && i != u[1] && i < u[2]);
                    unsigned index = obj ? u[0] + cell + gx * 8 + gy * 32 : u[0] + g * 2 + i;
                    uint8_t *pix = (uint8_t *)&px[row][x];
                    bool match = live ? fabs(pix[0] - 255 * fx) <= 1.01 && fabs(pix[1] - 255 * fy) <= 1.01 &&
                                            pix[2] == index && abs(pix[3] - (mode == 12 ? 255 : 128)) <= 1
                                      : px[row][x] == 0;
                    if (!match && !errors++)
                        printf("x%u y%u value=%08x live=%u g%u/%u want %.1f %.1f %u\n", x, y, px[row][x], live, g,
                               i, 255 * fx, 255 * fy, index);
                }
            printf("mode %u errors %u\n", mode, errors);
            fflush(stdout);
            bad += !!errors;
            total++;
        }
        auto texDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                          width:2
                                                                         height:1
                                                                      mipmapped:NO];
        texDesc.usage = MTLTextureUsageShaderRead;
        auto tex = [d newTextureWithDescriptor:texDesc];
        uint32_t colors[] = {0xff0000ff, 0xff00ff00};
        [tex replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:colors bytesPerRow:8];
        auto sampler = [d newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
        for (unsigned mode = 0; mode < 2; mode++) {
            auto rd = [MTLMeshRenderPipelineDescriptor new];
            rd.meshFunction = [l newFunctionWithName:mode ? @"lines" : @"points"];
            rd.fragmentFunction = [l newFunctionWithName:@"flatcolor"];
            rd.rasterSampleCount = 1;
            rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            MTLRenderPipelineReflection *ref = nil;
            auto pipe = [d newRenderPipelineStateWithMeshDescriptor:rd
                                                            options:MTLPipelineOptionBindingInfo
                                                         reflection:&ref
                                                              error:&e];
            if (!pipe) {
                NSLog(@"%@", e);
                return 2;
            }
            printf("bindings v%lu m%lu o%lu\n", (unsigned long)ref.vertexBindings.count,
                   (unsigned long)ref.meshBindings.count, (unsigned long)ref.objectBindings.count);
            if (ref.vertexBindings.count || ref.meshBindings.count != (mode ? 1 : 3) || ref.objectBindings.count)
                return 4;
            auto c = [q commandBuffer];
            auto enc = [c renderCommandEncoderWithDescriptor:pd];
            [enc setRenderPipelineState:pipe];
            if (!mode) {
                [enc setMeshTexture:tex atIndex:3];
                [enc setMeshSamplerState:sampler atIndex:2];
            }
            for (uint32_t j = 0; j < 2; j++) {
                [enc setMeshBytes:&j length:4 atIndex:0];
                [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                      threadsPerMeshThreadgroup:MTLSizeMake(8, 1, 1)];
            }
            [enc endEncoding];
            [c commit];
            [c waitUntilCompleted];
            if (c.error) {
                NSLog(@"%@", c.error);
                return 3;
            }
            [t getBytes:px bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            int errors = 0;
            for (int y = 0; y < 64; y++)
                for (int x = 0; x < 96; x++) {
                    uint32_t expect = 0;
                    for (int row : {24, 40}) {
                        if (mode) {
                            if (y == row - 1 && x >= 12 && x < 84)
                                expect = 0xffff0000;
                        } else if (y >= row - 2 && y < row + 2) {
                            if (x >= 22 && x < 26)
                                expect = colors[0];
                            if (x >= 70 && x < 74)
                                expect = colors[1];
                        }
                    }
                    if (px[y][x] != expect && !errors++)
                        printf("at (%d,%d) got %x want %x\n", x, y, px[y][x], expect);
                }
            printf("topology %u errors %u\n", mode, errors);
            total++;
            bad += !!errors;
        }
        printf("%u cases %u failed\n", total, bad);
        return !!bad;
    }
}
