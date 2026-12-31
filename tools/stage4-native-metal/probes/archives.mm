// SPDX-License-Identifier: MIT
// Call once with "store" and again with "load" in another process.
// "strict" skips the fallback pipelines and checks the Adreno archive contents.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
[[stitchable]] uint times19(uint i){return 19*i;}
[[stitchable]] uint plus3(uint i){return i+3;}
constant uint multiplier [[function_constant(3)]];
[[visible]] uint rule(uint i){return multiplier*i+3;}
[[visible]] uint absent(uint i){return i;}
kernel void apply(visible_function_table<uint(uint)> t [[buffer(1)]],device uint *out [[buffer(0)]],
                  uint i [[thread_position_in_grid]]) {out[i]=t[0](i);}
kernel void writeA(device uint *out [[buffer(0)]],uint i [[thread_position_in_grid]]) {out[i]=19*i+3;}
kernel void writeB(device uint *out [[buffer(0)]],uint i [[thread_position_in_grid]]) {out[i]=5*i+21;}
vertex float4 tri(uint i [[vertex_id]]) {
    float2 xy=float2((i<<1)&2,i&2)*2.0f-1.0f;
    return float4(xy,0,1);
}
fragment uint value(float4 pos [[position]]) {return uint(pos.x)+uint(pos.y)*16+17;}
fragment uint other(float4 pos [[position]]) {return uint(pos.x)+uint(pos.y)*16+11;}
)";
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib;
static unsigned passed, failed;
static void check(bool ok, const char *test, NSError *err = nil) {
    if (ok)
        ++passed;
    else {
        ++failed;
        NSLog(@"FAIL %s %@", test, err);
    }
}
static bool submit(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}
static bool dispatch(id<MTLComputePipelineState> p, bool second, id<MTLFunction> rule = nil) {
    auto out = [dev newBufferWithLength:128 * 4 options:MTLResourceStorageModeShared];
    if (!p || !out.contents)
        return false;
    memset(out.contents, 0xcd, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    if (rule) {
        auto d = [MTLVisibleFunctionTableDescriptor new];
        d.functionCount = 1;
        auto v = [p newVisibleFunctionTableWithDescriptor:d];
        auto f = [p functionHandleWithFunction:rule];
        if (!v || !f)
            return false;
        [v setFunction:f atIndex:0];
        [e setVisibleFunctionTable:v atBufferIndex:1];
    }
    [e setBuffer:out offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    if (!submit(cb))
        return false;
    auto ptr = (uint32_t *)out.contents;
    for (unsigned i = 0; i < 128; i++)
        if (ptr[i] != (second ? 5 * i + 21 : 19 * i + 3))
            return false;
    return true;
}
static bool draw(id<MTLRenderPipelineState> p, bool second) {
    if (!p)
        return false;
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:16
                                                                height:8
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto color = [dev newTextureWithDescriptor:td];
    if (!color)
        return false;
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = color;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    if (!submit(cb))
        return false;
    uint32_t pixels[128] = {};
    [color getBytes:pixels bytesPerRow:64 fromRegion:MTLRegionMake2D(0, 0, 16, 8) mipmapLevel:0];
    for (unsigned i = 0; i < 128; i++)
        if (pixels[i] != i + (second ? 11 : 17))
            return false;
    return true;
}

static MTLStitchedLibraryDescriptor *graph(NSString *name) {
    auto a = [lib newFunctionWithName:@"times19"], b = [lib newFunctionWithName:@"plus3"];
    if (!a || !b)
        return nil;
    auto input = [[MTLFunctionStitchingInputNode alloc] initWithArgumentIndex:0];
    auto multiply = [[MTLFunctionStitchingFunctionNode alloc] initWithName:a.name
                                                                 arguments:@[ input ]
                                                       controlDependencies:@[]];
    auto plus = [[MTLFunctionStitchingFunctionNode alloc] initWithName:b.name
                                                             arguments:@[ multiply ]
                                                   controlDependencies:@[]];
    auto g = [[MTLFunctionStitchingGraph alloc] initWithFunctionName:name
                                                               nodes:@[ multiply, plus ]
                                                          outputNode:plus
                                                          attributes:@[]];
    auto d = [MTLStitchedLibraryDescriptor new];
    d.functionGraphs = @[ g ];
    d.functions = @[ a, b ];
    return d;
}

static bool stitched(id<MTLBinaryArchive> archive, bool store) {
    NSError *error = nil;
    auto d = graph(@"joined");
    if (!d)
        return false;
    if (store)
        check([archive addLibraryWithDescriptor:d error:&error], "add stitched", error);
    else {
        d.binaryArchives = @[ archive ];
        d.options = MTLStitchedLibraryOptionFailOnBinaryArchiveMiss;
    }
    auto l = [dev newLibraryWithStitchedDescriptor:d error:&error];
    if (!l) {
        NSLog(@"stitch %@", error);
        return false;
    }
    auto f = [l newFunctionWithName:@"joined"];
    if (!f)
        return false;
    auto desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = [lib newFunctionWithName:@"apply"];
    auto links = [MTLLinkedFunctions new];
    links.functions = @[ f ];
    desc.linkedFunctions = links;
    if (store)
        check([archive addComputePipelineFunctionsWithDescriptor:desc error:&error], "add stitched pipeline",
              error);
    else {
        desc.binaryArchives = @[ archive ];
        auto p = [dev newComputePipelineStateWithDescriptor:desc
                                                    options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                 reflection:nil
                                                      error:&error];
        check(dispatch(p, false, f), "stitched dispatch", error);
        auto missing = graph(@"absentGraph");
        missing.binaryArchives = @[ archive ];
        missing.options = MTLStitchedLibraryOptionFailOnBinaryArchiveMiss;
        error = nil;
        auto miss = [dev newLibraryWithStitchedDescriptor:missing error:&error];
        check(!miss && error != nil, "stitched miss", error);
    }
    return true;
}

// Tile and mesh programs live in their own library because every sibling
// function takes part in the identity of an archived program.
static NSString *stageSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct Px { half4 a [[color(0)]]; };
kernel void tileA(imageblock<Px,imageblock_layout_implicit> px,ushort2 p [[thread_position_in_threadgroup]]) {
    Px v=px.read(p); v.a+=half4(41,half(p.x),31,0)/255.h; px.write(v,p);
}
kernel void tileB(imageblock<Px,imageblock_layout_implicit> px,ushort2 p [[thread_position_in_threadgroup]]) {
    Px v=px.read(p); v.a+=half4(90,half(p.x),12,0)/255.h; px.write(v,p);
}
fragment half4 coverA(half4 c [[color(0)]],ushort2 p [[pixel_position_in_tile]]) {
    return c+half4(23,half(p.x),9,0)/255.h;
}
fragment half4 coverB(half4 c [[color(0)]],ushort2 p [[pixel_position_in_tile]]) {
    return c+half4(70,half(p.x),5,0)/255.h;
}
struct V { float4 pos [[position]]; };
struct P { uint index [[flat]]; };
struct In { float4 pos [[position]]; uint index [[flat]]; };
struct Cell { uint4 at; };
using Quad=metal::mesh<V,P,4,2,topology::triangle>;
METAL_FUNC void emit(Quad o,uint i,uint2 cell,uint index) {
    if(i<4) {
        float2 xy=(float2(cell)+float2(i&1,i>>1))*float2(.5f,1.f)-1.f;
        o.set_vertex(i,V{float4(xy,0,1)});
    }
    if(i<2)o.set_primitive(i,P{index});
    if(!i) {
        o.set_indices(0,uchar4(0,1,2,2)); o.set_indices(4,uchar2(1,3)); o.set_primitive_count(2);
    }
}
[[object,max_total_threads_per_threadgroup(4),max_total_threadgroups_per_mesh_grid(1)]]
void objectA(object_data Cell &out [[payload]],mesh_grid_properties grid,
 uint3 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]) {
    if(!i){out.at=uint4(g.x,g.y,17+g.x+4*g.y,0);grid.set_threadgroups_per_grid(uint3(1,1,1));}
}
[[object,max_total_threads_per_threadgroup(4),max_total_threadgroups_per_mesh_grid(1)]]
void objectB(object_data Cell &out [[payload]],mesh_grid_properties grid,
 uint3 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]) {
    if(!i){out.at=uint4(g.x,g.y,80+g.x+4*g.y,0);grid.set_threadgroups_per_grid(uint3(1,1,1));}
}
[[mesh,max_total_threads_per_threadgroup(8)]]
void meshA(const object_data Cell &in [[payload]],Quad o,uint i [[thread_index_in_threadgroup]]) {
    emit(o,i,in.at.xy,in.at.z);
}
[[mesh,max_total_threads_per_threadgroup(8)]]
void meshB(const object_data Cell &in [[payload]],Quad o,uint i [[thread_index_in_threadgroup]]) {
    emit(o,i,in.at.xy,in.at.z+100);
}
[[mesh,max_total_threads_per_threadgroup(8)]]
void plain(Quad o,uint i [[thread_index_in_threadgroup]],uint3 g [[threadgroup_position_in_grid]]) {
    emit(o,i,g.xy,40+g.x+4*g.y);
}
fragment float4 shadeA(In f [[stage_in]]) {return float4(float(f.index),floor(f.pos.x),7,255)/255.f;}
fragment float4 shadeB(In f [[stage_in]]) {return float4(float(f.index),floor(f.pos.x),99,255)/255.f;}
)";
static id<MTLLibrary> stages;
static MTLRenderPassDescriptor *stagePass(unsigned w, unsigned h) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:w
                                                                height:h
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = [dev newTextureWithDescriptor:td];
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    return pass;
}
static bool near(const uint8_t *got, const unsigned *want) {
    for (unsigned c = 0; c < 4; c++)
        if (abs(int(got[c]) - int(want[c])) > 1)
            return false;
    return true;
}
static MTLTileRenderPipelineDescriptor *tileDesc(id<MTLFunction> f, NSArray *archives = nil) {
    auto d = [MTLTileRenderPipelineDescriptor new];
    d.tileFunction = f;
    d.rasterSampleCount = 1;
    d.threadgroupSizeMatchesTileSize = YES;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    if (archives)
        d.binaryArchives = archives;
    return d;
}
static MTLTileRenderPipelineDescriptor *tileDesc(NSString *name, NSArray *archives = nil) {
    return tileDesc([stages newFunctionWithName:name], archives);
}
static MTLMeshRenderPipelineDescriptor *meshDesc(NSString *object, NSString *mesh, NSString *fragment,
                                                 NSArray *archives = nil) {
    auto d = [MTLMeshRenderPipelineDescriptor new];
    if (object)
        d.objectFunction = [stages newFunctionWithName:object];
    d.meshFunction = [stages newFunctionWithName:mesh];
    d.fragmentFunction = [stages newFunctionWithName:fragment];
    d.rasterSampleCount = 1;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    if (archives)
        d.binaryArchives = archives;
    return d;
}
static id<MTLRenderPipelineState> make(MTLTileRenderPipelineDescriptor *d, bool strict, NSError **error) {
    return [dev newRenderPipelineStateWithTileDescriptor:d
                                                 options:strict ? MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                : MTLPipelineOptionNone
                                              reflection:nil
                                                   error:error];
}
static id<MTLRenderPipelineState> make(MTLMeshRenderPipelineDescriptor *d, bool strict, NSError **error) {
    return [dev newRenderPipelineStateWithMeshDescriptor:d
                                                 options:strict ? MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                : MTLPipelineOptionNone
                                              reflection:nil
                                                   error:error];
}
template <class Descriptor> static void expectMiss(Descriptor d, const char *test) {
    NSError *error = nil;
    auto p = make(d, true, &error);
    check(!p && error != nil, test, error);
}
// The target is not a multiple of the tile size, so partial tiles count too.
static bool drawTile(id<MTLRenderPipelineState> p, unsigned red, unsigned blue) {
    constexpr unsigned W = 37, H = 25;
    if (!p)
        return false;
    auto pass = stagePass(W, H);
    pass.tileWidth = 16;
    pass.tileHeight = 16;
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    if (!submit(cb))
        return false;
    uint8_t px[H][W][4] = {};
    [pass.colorAttachments[0].texture getBytes:px
                                   bytesPerRow:W * 4
                                    fromRegion:MTLRegionMake2D(0, 0, W, H)
                                   mipmapLevel:0];
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            const unsigned want[4] = {red, x % 16, blue, 255};
            if (!near(px[y][x], want))
                return false;
        }
    return true;
}
// Eight groups tile the target. Both triangles of a cell share one index, so
// the result does not depend on the fill rule along the diagonal.
static bool drawMesh(id<MTLRenderPipelineState> p, unsigned base, unsigned blue) {
    constexpr unsigned W = 16, H = 8;
    if (!p)
        return false;
    auto pass = stagePass(W, H);
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [e drawMeshThreadgroups:MTLSizeMake(4, 2, 1)
        threadsPerObjectThreadgroup:MTLSizeMake(4, 1, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(8, 1, 1)];
    [e endEncoding];
    if (!submit(cb))
        return false;
    uint8_t px[H][W][4] = {};
    [pass.colorAttachments[0].texture getBytes:px
                                   bytesPerRow:W * 4
                                    fromRegion:MTLRegionMake2D(0, 0, W, H)
                                   mipmapLevel:0];
    for (unsigned y = 0; y < H; y++)
        for (unsigned x = 0; x < W; x++) {
            const unsigned want[4] = {base + x / 4 + 4 * ((H - 1 - y) / 4), x, blue, 255};
            if (!near(px[y][x], want))
                return false;
        }
    return true;
}
static id<MTLBinaryArchive> openArchive(NSString *path, NSError **error) {
    auto d = [MTLBinaryArchiveDescriptor new];
    if (path)
        d.url = [NSURL fileURLWithPath:path];
    return [dev newBinaryArchiveWithDescriptor:d error:error];
}
// Adreno archives are property lists of independent programs. Remove or damage
// one at a time: each must be required, and none may be silently recompiled.
static bool everyProgramRequired(NSString *path, NSUInteger expected, bool (^complete)(id<MTLBinaryArchive>)) {
    NSData *data = [NSData dataWithContentsOfFile:path];
    id root = data ? [NSPropertyListSerialization propertyListWithData:data options:0 format:nil error:nil] : nil;
    NSDictionary *all = [root isKindOfClass:[NSDictionary class]] ? root[@"NMIR3-1"] : nil;
    if (all.count != expected) {
        NSLog(@"%@ has %lu programs, expected %lu", path, (unsigned long)all.count, (unsigned long)expected);
        return false;
    }
    NSString *temporary = [path stringByAppendingString:@".mutated"];
    bool ok = true;
    // The unmodified copy is a control for the rewritten container.
    for (NSString *key in [@[ @"" ] arrayByAddingObjectsFromArray:all.allKeys])
        for (int damage = 0; damage < 2; damage++) {
            const bool control = !key.length;
            // Generated AIR has no checksum of its own; test only its removal.
            if (damage && (control || [key hasPrefix:@"msl:"]))
                continue;
            NSMutableDictionary *programs = [all mutableCopy];
            if (damage) {
                NSMutableData *bytes = [all[key] mutableCopy];
                ((uint8_t *)bytes.mutableBytes)[bytes.length - 1] ^= 1;
                programs[key] = bytes;
            } else if (!control)
                [programs removeObjectForKey:key];
            NSData *copy = [NSPropertyListSerialization dataWithPropertyList:@{@"NMIR3-1" : programs}
                                                                     format:NSPropertyListBinaryFormat_v1_0
                                                                    options:0
                                                                      error:nil];
            NSError *error = nil;
            id<MTLBinaryArchive> archive =
                [copy writeToFile:temporary atomically:YES] ? openArchive(temporary, &error) : nil;
            if (!archive || complete(archive) != control) {
                NSLog(@"%s program %@ gave the wrong result %@", damage ? "damaged" : "removed", key, error);
                ok = false;
            }
        }
    [[NSFileManager defaultManager] removeItemAtPath:temporary error:nil];
    return ok;
}
static bool storeStages(NSString *prefix) {
    NSError *err = nil;
    auto tiles = openArchive(nil, &err), meshes = openArchive(nil, &err);
    if (!tiles || !meshes) {
        NSLog(@"stage archives %@", err);
        return false;
    }
    check([tiles addTileRenderPipelineFunctionsWithDescriptor:tileDesc(@"tileA") error:&err], "add tile kernel", err);
    check([tiles addTileRenderPipelineFunctionsWithDescriptor:tileDesc(@"coverA") error:&err], "add tile fragment",
          err);
    check([meshes addMeshRenderPipelineFunctionsWithDescriptor:meshDesc(@"objectA", @"meshA", @"shadeA") error:&err],
          "add object and mesh", err);
    check([meshes addMeshRenderPipelineFunctionsWithDescriptor:meshDesc(nil, @"plain", @"shadeA") error:&err],
          "add mesh", err);
    check([tiles serializeToURL:[NSURL fileURLWithPath:[prefix stringByAppendingString:@".ts"]] error:&err],
          "save tile", err);
    check([meshes serializeToURL:[NSURL fileURLWithPath:[prefix stringByAppendingString:@".ms"]] error:&err],
          "save mesh", err);
    return true;
}
static bool loadStages(NSString *prefix, bool strictOnly, id<MTLBinaryArchive> compute) {
    NSError *err = nil;
    NSString *ts = [prefix stringByAppendingString:@".ts"], *ms = [prefix stringByAppendingString:@".ms"];
    auto tiles = openArchive(ts, &err);
    auto meshes = tiles ? openArchive(ms, &err) : nil;
    if (!tiles || !meshes) {
        NSLog(@"stage archives %@", err);
        return false;
    }
    // Put the unrelated archive first to exercise the search order.
    NSArray *forTile = @[ meshes, tiles ], *forMesh = @[ tiles, meshes ];
    err = nil;
    check(drawTile(make(tileDesc(@"tileA", forTile), true, &err), 41, 31), "tile kernel hit", err);
    err = nil;
    check(drawTile(make(tileDesc(@"coverA", forTile), true, &err), 23, 9), "tile fragment hit", err);
    err = nil;
    check(drawMesh(make(meshDesc(@"objectA", @"meshA", @"shadeA", forMesh), true, &err), 17, 7), "object mesh hit",
          err);
    err = nil;
    check(drawMesh(make(meshDesc(nil, @"plain", @"shadeA", forMesh), true, &err), 40, 7), "mesh hit", err);
    expectMiss(tileDesc(@"tileB", forTile), "tile kernel miss");
    expectMiss(tileDesc(@"coverB", forTile), "tile fragment miss");
    expectMiss(meshDesc(@"objectB", @"meshA", @"shadeA", forMesh), "object stage miss");
    expectMiss(meshDesc(@"objectA", @"meshB", @"shadeA", forMesh), "mesh stage miss");
    expectMiss(meshDesc(@"objectA", @"meshA", @"shadeB", forMesh), "mesh fragment miss");
    if (strictOnly) {
        // writeA is archived as an ordinary kernel. Its tile translation has
        // another memory ABI and must not reuse that program.
        expectMiss(tileDesc([lib newFunctionWithName:@"writeA"], @[ compute ]), "compute program is not a tile");
        // Kernel; fragment, covering vertex and its AIR.
        check(everyProgramRequired(ts, 4,
                                   ^bool(id<MTLBinaryArchive> archive) {
                                       return make(tileDesc(@"tileA", @[ archive ]), true, nullptr) &&
                                              make(tileDesc(@"coverA", @[ archive ]), true, nullptr);
                                   }),
              "every tile program");
        // Object, two mesh kernels, fragment, shared vertex and its AIR.
        check(everyProgramRequired(ms, 6,
                                   ^bool(id<MTLBinaryArchive> archive) {
                                       return make(meshDesc(@"objectA", @"meshA", @"shadeA", @[ archive ]), true,
                                                   nullptr) &&
                                              make(meshDesc(nil, @"plain", @"shadeA", @[ archive ]), true, nullptr);
                                   }),
              "every mesh program");
        return true;
    }
    auto tile = tileDesc(@"tileB", forTile);
    auto mesh = meshDesc(@"objectB", @"meshB", @"shadeB", forMesh);
    err = nil;
    check(drawTile(make(tile, false, &err), 90, 12), "tile fallback", err);
    err = nil;
    check(drawMesh(make(mesh, false, &err), 180, 99), "mesh fallback", err);
    expectMiss(tile, "ordinary tile compile did not populate archive");
    expectMiss(mesh, "ordinary mesh compile did not populate archive");
    err = nil;
    check([tiles addTileRenderPipelineFunctionsWithDescriptor:tile error:&err], "append tile", err);
    check([meshes addMeshRenderPipelineFunctionsWithDescriptor:mesh error:&err], "append mesh", err);
    err = nil;
    check(drawTile(make(tile, true, &err), 90, 12), "added tile", err);
    err = nil;
    check(drawMesh(make(mesh, true, &err), 180, 99), "added mesh", err);
    tile.binaryArchives = @[];
    mesh.binaryArchives = @[];
    err = nil;
    check(drawTile(make(tile, true, &err), 90, 12), "tile no archive", err);
    err = nil;
    check(drawMesh(make(mesh, true, &err), 180, 99), "mesh no archive", err);
    return true;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 || (strcmp(argv[1], "store") && strcmp(argv[1], "load") && strcmp(argv[1], "strict")))
            return 2;
        bool save = !strcmp(argv[1], "store");
        NSString *prefix = @(argv[2]);
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithSource:source options:nil error:&err];
        stages = lib ? [dev newLibraryWithSource:stageSource options:nil error:&err] : nil;
        if (!lib || !stages || !q) {
            NSLog(@"setup %@", err);
            return 3;
        }
        auto cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = [lib newFunctionWithName:@"writeA"];
        auto rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = [lib newFunctionWithName:@"tri"];
        rd.fragmentFunction = [lib newFunctionWithName:@"value"];
        rd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
        auto cs = [NSURL fileURLWithPath:[prefix stringByAppendingString:@".cs"]];
        auto rs = [NSURL fileURLWithPath:[prefix stringByAppendingString:@".rs"]];
        auto spec = [MTLBinaryArchiveDescriptor new];
        if (!save)
            spec.url = cs;
        auto a = [dev newBinaryArchiveWithDescriptor:spec error:&err];
        if (!a) {
            NSLog(@"compute archive %@", err);
            return 4;
        }
        if (!save)
            spec.url = rs;
        auto b = [dev newBinaryArchiveWithDescriptor:spec error:&err];
        if (!b) {
            NSLog(@"render archive %@", err);
            return 5;
        }
        if (!stitched(b, save))
            return 9;
        auto strict = MTLPipelineOptionFailOnBinaryArchiveMiss;
        auto fd = [MTLFunctionDescriptor functionDescriptor];
        fd.name = @"rule";
        fd.options = MTLFunctionOptionCompileToBinary;
        uint32_t k = 19;
        auto values = [MTLFunctionConstantValues new];
        [values setConstantValue:&k type:MTLDataTypeUInt atIndex:3];
        fd.constantValues = values;
        auto ad = [MTLComputePipelineDescriptor new];
        ad.computeFunction = [lib newFunctionWithName:@"apply"];
        auto links = [MTLLinkedFunctions new];
        if (save) {
            auto fn = [lib newFunctionWithDescriptor:fd error:&err];
            if (!fn)
                return 6;
            links.binaryFunctions = @[ fn ];
            ad.linkedFunctions = links;
            check([a addFunctionWithDescriptor:fd library:lib error:&err], "add function", err);
            check([a addComputePipelineFunctionsWithDescriptor:ad error:&err], "add linked compute", err);
            check([a addComputePipelineFunctionsWithDescriptor:cd error:&err], "add compute", err);
            check([b addRenderPipelineFunctionsWithDescriptor:rd error:&err], "add render", err);
            check([a serializeToURL:cs error:&err], "save compute", err);
            check([b serializeToURL:rs error:&err], "save render", err);
            if (!storeStages(prefix))
                return 10;
        } else {
            cd.binaryArchives = @[ b, a ];
            rd.binaryArchives = @[ a, b ];
            auto p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(dispatch(p, false), "compute hit", err);
            auto r = [dev newRenderPipelineStateWithDescriptor:rd options:strict reflection:nil error:&err];
            check(draw(r, false), "render hit", err);
            fd.binaryArchives = @[ b, a ];
            fd.options = MTLFunctionOptionCompileToBinary | MTLFunctionOptionFailOnBinaryArchiveMiss;
            err = nil;
            auto fn = [lib newFunctionWithDescriptor:fd error:&err];
            check(fn != nil, "function hit", err);
            if (!fn)
                return 7;
            links.binaryFunctions = @[ fn ];
            ad.linkedFunctions = links;
            ad.binaryArchives = @[ a ];
            auto linked = [dev newComputePipelineStateWithDescriptor:ad options:strict reflection:nil error:&err];
            check(dispatch(linked, false, fn), "linked compute hit", err);
            k = 4;
            [values setConstantValue:&k type:MTLDataTypeUInt atIndex:3];
            fd.constantValues = values;
            err = nil;
            auto other = [lib newFunctionWithDescriptor:fd error:&err];
            check(!other && err != nil, "function constant miss", err);
            fd.name = @"absent";
            fd.constantValues = nil;
            err = nil;
            auto absent = [lib newFunctionWithDescriptor:fd error:&err];
            check(!absent && err != nil, "function miss", err);
            err = nil;
            auto alternate = [dev newLibraryWithSource:@"kernel void writeA(device uint* out [[buffer(0)]],uint i "
                                                       @"[[thread_position_in_grid]]){out[i]=5*i;}"
                                               options:nil
                                                 error:&err];
            cd.computeFunction = [alternate newFunctionWithName:@"writeA"];
            if (!cd.computeFunction)
                return 8;
            p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(!p && err != nil, "same name with different code", err);
            cd.computeFunction = [lib newFunctionWithName:@"writeB"];
            rd.fragmentFunction = [lib newFunctionWithName:@"other"];
            err = nil;
            p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(!p && err != nil, "compute miss", err);
            err = nil;
            r = [dev newRenderPipelineStateWithDescriptor:rd options:strict reflection:nil error:&err];
            check(!r && err != nil, "render miss", err);
            if (!loadStages(prefix, !strcmp(argv[1], "strict"), a))
                return 10;
            if (!strcmp(argv[1], "strict")) {
                printf("Passed %u failed %u\n", passed, failed);
                return failed != 0;
            }
            err = nil;
            p = [dev newComputePipelineStateWithDescriptor:cd
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
            check(dispatch(p, true), "compute fallback", err);
            r = [dev newRenderPipelineStateWithDescriptor:rd error:&err];
            check(draw(r, true), "render fallback", err);
            err = nil;
            auto wrong = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(!wrong && err != nil, "ordinary compile did not populate archive", err);
            err = nil;
            check([a addComputePipelineFunctionsWithDescriptor:cd error:&err], "append", err);
            p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(dispatch(p, true), "added compute", err);
            // Without a lookup archive the flag has no effect.
            cd.binaryArchives = @[];
            rd.binaryArchives = @[];
            err = nil;
            p = [dev newComputePipelineStateWithDescriptor:cd options:strict reflection:nil error:&err];
            check(dispatch(p, true), "compute no archive", err);
            r = [dev newRenderPipelineStateWithDescriptor:rd options:strict reflection:nil error:&err];
            check(draw(r, true), "render no archive", err);
        }
        printf("Passed %u failed %u\n", passed, failed);
        return failed != 0;
    }
}
