// SPDX-License-Identifier: MIT
// Exercise MSL visible functions via the public Metal API. Reference values
// are computed on the CPU, including calls selected by adjacent GPU lanes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
using op = uint(uint);
using blend = float4(float4,float);
using store = void(device uint *,uint);

[[visible]] uint add(uint x) { return x+11; }
[[visible]] uint mul(uint x) { return 3*x; }
[[visible]] float4 shift(float4 v,float k) { return v.wzyx+k; }
[[visible]] float4 scale(float4 v,float k) { return v*k; }
[[visible]] void writeA(device uint *p,uint v) { *p = 7+v; }
[[visible]] void writeB(device uint *p,uint v) { *p = 5*v; }

constant uint factor [[function_constant(0)]];
[[visible]] uint affine(uint x) { return factor*x+1; }
kernel void variants(device uint *out [[buffer(0)]],
    visible_function_table<op> a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    out[i] = a[i%4](i);
    auto f = (i&1)?a[2]:a[3];
    out[64+i] = f(i);
}
kernel void step(device uint *out [[buffer(0)]],
    visible_function_table<op> a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    out[i] = a[i&1](i);
}
struct Pair { uint x; uint y; };
using pair_fn = Pair(Pair,uint);
[[visible]] Pair both(Pair p,uint y){return {p.y+y,p.x+5};}
[[visible]] Pair diff(Pair p,uint y){return {p.x*2,p.y-y};}
kernel void pairTest(device uint2 *out [[buffer(0)]],
    visible_function_table<pair_fn> a [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    Pair p={i,90};
    auto f = a[i&1];
    Pair r = f(p,9);
    out[i] = uint2(r.x,r.y);
}
kernel void apply(device uint *out [[buffer(0)]],
    visible_function_table<op> a [[buffer(1)]],
    visible_function_table<op> b [[buffer(2)]],
    visible_function_table<blend> c [[buffer(4)]],
    visible_function_table<store> d [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    auto f = a[i%3];
    out[i] = f ? f(i) : 55u;
    out[64+i] = b[0](b[1](i));
    float4 v = c[i&1](float4(i,1,2,3),2.0f);
    for(uint j=0;j<4;++j) out[128+4*i+j] = uint(v[j]);
    d[i&1](out+384+i,i);
}

struct Holder {
    uint bias [[id(0)]];
    visible_function_table<op> a [[id(1)]];
    visible_function_table<op> b [[id(2)]];
};
kernel void indirect(device uint *out [[buffer(0)]],
    constant Holder& table [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    auto fn=table.a[i%3]; out[i]= (fn ? fn(i):0) + table.b[1](i) + table.bias;
}
struct V { float4 pos [[position]]; uint value [[flat]]; };
vertex V vertexMain(uint i [[vertex_id]],visible_function_table<op> a [[buffer(2)]],
                    device uint *values [[buffer(0)]]) {
    float2 xy = float2((i<<1)&2,i&2)*2.0f-1.0f;
    values[i]=a[i&1](i);
    return {float4(xy,0,1),a[1](4)};
}
fragment uint fragmentMain(V in [[stage_in]],visible_function_table<op> a [[buffer(2)]]) {
    uint n=uint(in.pos.y)*16+uint(in.pos.x);
    return a[n&1](n)+in.value;
}
)";

static int passed = 0, failed = 0;
template <class Fn> static void check(const char *test, unsigned n, const uint32_t *data, Fn reference) {
    for (unsigned i = 0; i < n; i++) {
        uint32_t want = reference(i);
        if (data[i] != want) {
            printf("FAIL %s [%u] got %u expected %u\n", test, i, data[i], want);
            ++failed;
            return;
        }
    }
    ++passed;
}
static bool submit(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted)
        return true;
    NSLog(@"command buffer failed %@", cb.error);
    return false;
}
static uint32_t op(unsigned slot, unsigned x) { return (slot & 1) ? 3 * x : 11 + x; }
static MTLLinkedFunctions *linkSet(NSArray *functions, bool reverse) {
    auto linked = [MTLLinkedFunctions new];
    linked.functions = reverse ? functions.reverseObjectEnumerator.allObjects : functions;
    return linked;
}
static bool compute(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, bool reverse) {
    NSError *err = nil;
    auto add = [lib newFunctionWithName:@"add"], mul = [lib newFunctionWithName:@"mul"];
    auto shift = [lib newFunctionWithName:@"shift"], scale = [lib newFunctionWithName:@"scale"];
    auto writeA = [lib newFunctionWithName:@"writeA"], writeB = [lib newFunctionWithName:@"writeB"];
    auto d = [MTLComputePipelineDescriptor new];
    d.computeFunction = [lib newFunctionWithName:@"apply"];
    d.linkedFunctions = linkSet(@[ add, mul, shift, scale, writeA, writeB ], reverse);
    auto p = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!p) {
        NSLog(@"compute pipeline %@", err);
        return false;
    }
    auto desc = [MTLVisibleFunctionTableDescriptor new];
    desc.functionCount = 3;
    id<MTLVisibleFunctionTable> tables[4];
    for (auto &table : tables)
        if (!(table = [p newVisibleFunctionTableWithDescriptor:desc]))
            return false;
    id<MTLFunctionHandle> funcs[6];
    int index = 0;
    for (id<MTLFunction> f in @[ add, mul, shift, scale, writeA, writeB ]) {
        if (!(funcs[index++] = [p functionHandleWithFunction:f]))
            return false;
    }
    auto out = [dev newBufferWithLength:448 * 4 options:MTLResourceStorageModeShared];
    if (!out.contents)
        return false;
    for (unsigned phase = 0; phase < 2; phase++) {
        memset(out.contents, 0xcd, out.length);
        [tables[0] setFunction:funcs[phase] atIndex:0];
        [tables[0] setFunction:funcs[1 - phase] atIndex:1];
        [tables[0] setFunction:funcs[1] atIndex:2];
        [tables[0] setFunction:nil atIndex:2];
        for (unsigned i = 1; i < 4; i++) {
            unsigned start = (i - 1) * 2;
            id<MTLFunctionHandle> pair[] = {funcs[start + 1 - phase], funcs[start + phase]};
            [tables[i] setFunctions:pair withRange:NSMakeRange(0, 2)];
        }
        auto cb = [q commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:out offset:0 atIndex:0];
        [e setVisibleFunctionTables:tables withBufferRange:NSMakeRange(1, 2)];
        [e setVisibleFunctionTable:tables[2] atBufferIndex:4];
        [e setVisibleFunctionTable:tables[3] atBufferIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        if (!submit(cb))
            return false;
        auto data = (uint32_t *)out.contents;
        check("sparse", 64, data, [=](unsigned i) { return i % 3 == 2 ? 55 : op(i % 3 + phase, i); });
        check("nested", 64, data + 64, [=](unsigned i) { return op(1 - phase, op(phase, i)); });
        check("float4", 256, data + 128, [=](unsigned i) {
            unsigned j = i / 4, x[] = {j, 1, 2, 3};
            return ((j + phase) & 1) ? x[3 - i % 4] + 2 : x[i % 4] * 2;
        });
        check("void", 64, data + 384, [=](unsigned i) { return ((i + phase) & 1) ? 7 + i : 5 * i; });
    }
    auto function = [lib newFunctionWithName:@"indirect"];
    d.computeFunction = function;
    auto p2 = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!p2) {
        NSLog(@"argument buffer pipeline %@", err);
        return false;
    }
    auto ae = [function newArgumentEncoderWithBufferIndex:3];
    if (!ae || ae.encodedLength < 24) {
        NSLog(@"invalid argument encoder %@", ae);
        return false;
    }
    auto args = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
    if (!args.contents)
        return false;
    [ae setArgumentBuffer:args offset:0];
    auto bias = (uint32_t *)[ae constantDataAtIndex:0];
    if (!bias)
        return false;
    *bias = 19;
    auto a = [p2 functionHandleWithFunction:add], b = [p2 functionHandleWithFunction:mul];
    if (!a || !b)
        return false;
    for (unsigned i = 0; i < 2; i++) {
        tables[i] = [p2 newVisibleFunctionTableWithDescriptor:desc];
        if (!tables[i])
            return false;
        [tables[i] setFunction:i ? a : b atIndex:0];
        [tables[i] setFunction:i ? b : a atIndex:1];
    }
    for (unsigned phase = 0; phase < 2; phase++) {
        memset(out.contents, 0xcd, out.length);
        id<MTLVisibleFunctionTable> pair[] = {tables[phase], tables[1 - phase]};
        if (phase) {
            [ae setVisibleFunctionTable:pair[0] atIndex:1];
            [ae setVisibleFunctionTable:pair[1] atIndex:2];
        } else
            [ae setVisibleFunctionTables:pair withRange:NSMakeRange(1, 2)];
        auto cb = [q commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:p2];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBuffer:args offset:0 atIndex:3];
        for (auto v : pair)
            [e useResource:v usage:MTLResourceUsageRead];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        if (!submit(cb))
            return false;
        check("argument buffer", 64, (uint32_t *)out.contents,
              [=](unsigned i) { return 19 + op(1 - phase, i) + (i % 3 == 2 ? 0 : op(i % 3 + 1 + phase, i)); });
    }
    return true;
}
static bool specialize(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, bool reverse) {
    NSError *err = nil;
    NSMutableArray<id<MTLFunction>> *funcs = [NSMutableArray array];
    for (unsigned i = 0; i < 4; ++i) {
        auto fd = [MTLFunctionDescriptor functionDescriptor];
        fd.name = @"affine";
        fd.specializedName = [NSString stringWithFormat:@"variant%u", 3 - i];
        auto fc = [MTLFunctionConstantValues new];
        uint32_t k = 3 + i * 11 + unsigned(reverse) * 47;
        [fc setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
        fd.constantValues = fc;
        auto f = [lib newFunctionWithDescriptor:fd error:&err];
        if (!f) {
            NSLog(@"specialize %@", err);
            return false;
        }
        [funcs addObject:f];
    }
    auto pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = [lib newFunctionWithName:@"variants"];
    pd.linkedFunctions = linkSet(funcs, reverse);
    auto p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!p) {
        NSLog(@"specialized pipeline %@", err);
        return false;
    }
    auto desc = [MTLVisibleFunctionTableDescriptor new];
    desc.functionCount = 4;
    auto table = [p newVisibleFunctionTableWithDescriptor:desc];
    if (!table)
        return false;
    for (unsigned i = 0; i < 4; i++) {
        auto fn = [p functionHandleWithFunction:funcs[i]];
        if (!fn)
            return false;
        [table setFunction:fn atIndex:i];
    }
    auto out = [dev newBufferWithLength:128 * 4 options:MTLResourceStorageModeShared];
    if (!out.contents)
        return false;
    memset(out.contents, 0xcd, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:out offset:0 atIndex:0];
    [e setVisibleFunctionTable:table atBufferIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    if (!submit(cb))
        return false;
    auto data = (uint32_t *)out.contents;
    check("specialize", 64, data, [=](unsigned i) { return i * (3 + 11 * (i % 4) + unsigned(reverse) * 47) + 1; });
    check("select", 64, data + 64,
          [=](unsigned i) { return i * (3 + 11 * ((i % 2) ? 2 : 3) + unsigned(reverse) * 47) + 1; });
    return true;
}
static id<MTLFunction> binary(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    auto fd = [MTLFunctionDescriptor functionDescriptor];
    fd.name = name;
    fd.options = MTLFunctionOptionCompileToBinary;
    auto f = [lib newFunctionWithDescriptor:fd error:&err];
    if (!f)
        NSLog(@"binary function %@", err);
    return f;
}
static bool incremental(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, bool empty) {
    NSError *err = nil;
    auto add = binary(lib, @"add"), mul = binary(lib, @"mul");
    if (!add || !mul)
        return false;
    auto pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = [lib newFunctionWithName:@"step"];
    pd.supportAddingBinaryFunctions = YES;
    if (!empty) {
        auto lf = [MTLLinkedFunctions new];
        lf.binaryFunctions = @[ mul ];
        pd.linkedFunctions = lf;
    }
    // Prime the cache with the same functions and extension disabled.
    if (!empty) {
        MTLComputePipelineDescriptor *fixed = [pd copy];
        [fixed setSupportAddingBinaryFunctions:NO];
        if (![dev newComputePipelineStateWithDescriptor:fixed
                                                options:MTLPipelineOptionNone
                                             reflection:nil
                                                  error:&err])
            return false;
    }
    auto base = [dev newComputePipelineStateWithDescriptor:pd
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
    if (!base) {
        NSLog(@"initial pipeline %@", err);
        return false;
    }
    auto parent = empty ? [base newComputePipelineStateWithAdditionalBinaryFunctions:@[ mul ] error:&err] : base;
    if (!parent) {
        NSLog(@"add mul %@", err);
        return false;
    }
    auto t = [MTLVisibleFunctionTableDescriptor new];
    t.functionCount = 2;
    auto vt = [parent newVisibleFunctionTableWithDescriptor:t];
    auto h = [parent functionHandleWithFunction:mul];
    if (!vt || !h)
        return false;
    [vt setFunction:h atIndex:0];
    [vt setFunction:h atIndex:1];
    pd.supportAddingBinaryFunctions = NO;
    auto child = [parent newComputePipelineStateWithAdditionalBinaryFunctions:@[ add ] error:&err];
    if (!child) {
        NSLog(@"add add %@", err);
        return false;
    }
    auto ft = [child newVisibleFunctionTableWithDescriptor:t];
    auto a = [child functionHandleWithFunction:add];
    auto m = [child functionHandleWithFunction:mul];
    if (!ft || !a || !m)
        return false;
    [ft setFunction:a atIndex:0];
    [ft setFunction:m atIndex:1];
    auto out = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
    if (!out.contents)
        return false;
    for (unsigned phase = 0; phase < 3; phase++) {
        memset(out.contents, 0xcd, out.length);
        auto cb = [q commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:phase == 2 ? parent : child];
        [e setBuffer:out offset:0 atIndex:0];
        [e setVisibleFunctionTable:phase == 0 ? ft : vt atBufferIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        if (!submit(cb))
            return false;
        check("incremental", 64, (uint32_t *)out.contents, [=](unsigned i) { return op(phase ? 1 : i % 2, i); });
    }
    return true;
}
static bool aggregates(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, bool reverse) {
    NSError *err = nil;
    auto both = [lib newFunctionWithName:@"both"], diff = [lib newFunctionWithName:@"diff"];
    auto pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = [lib newFunctionWithName:@"pairTest"];
    pd.linkedFunctions = linkSet(@[ both, diff ], reverse);
    MTLComputePipelineReflection *info = nil;
    auto p = [dev newComputePipelineStateWithDescriptor:pd
                                                options:MTLPipelineOptionBindingInfo
                                             reflection:&info
                                                  error:&err];
    if (!p) {
        NSLog(@"pair pipeline %@", err);
        return false;
    }
    bool reflected = false;
    for (id<MTLBinding> b in info.bindings)
        if (b.type == MTLBindingTypeVisibleFunctionTable && b.index == 3)
            reflected = true;
    if (!reflected) {
        NSLog(@"missing table binding %@", info.bindings);
        return false;
    }
    auto t = [MTLVisibleFunctionTableDescriptor new];
    t.functionCount = 2;
    auto table = [p newVisibleFunctionTableWithDescriptor:t];
    auto a = [p functionHandleWithFunction:both], b = [p functionHandleWithFunction:diff];
    if (!table || !a || !b)
        return false;
    [table setFunction:reverse ? b : a atIndex:0];
    [table setFunction:reverse ? a : b atIndex:1];
    auto out = [dev newBufferWithLength:128 * 4 options:MTLResourceStorageModeShared];
    if (!out.contents)
        return false;
    memset(out.contents, 0xcd, out.length);
    auto cb = [q commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:out offset:0 atIndex:0];
    [e setVisibleFunctionTable:table atBufferIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    if (!submit(cb))
        return false;
    check("struct", 128, (uint32_t *)out.contents, [=](unsigned i) {
        unsigned j = i / 2;
        return ((j + reverse) & 1) ? (i % 2 ? 81 : j * 2) : (i % 2 ? j + 5 : 99);
    });
    return true;
}
static bool byReference(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    NSError *err = nil;
    auto kernel = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
using update = void(thread uint4 &,constant uint &);
kernel void invoke(device uint4 *out [[buffer(0)]],constant uint &factor [[buffer(1)]],
    visible_function_table<update> table [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint4 x=uint4(i,i+2,7,9);
    table[i&1](x,factor);
    out[i]=x;
}
)" options:nil error:&err];
    if (!kernel) {
        NSLog(@"calling library %@", err);
        return false;
    }
    auto lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
[[visible]] void inc(thread uint4 &v,constant uint &k){v+=k;}
[[visible]] void times(thread uint4 &v,constant uint &k){v*=k;}
)" options:nil error:&err];
    if (!lib) {
        NSLog(@"linked library %@", err);
        return false;
    }
    auto inc = [lib newFunctionWithName:@"inc"], times = [lib newFunctionWithName:@"times"];
    auto pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = [kernel newFunctionWithName:@"invoke"];
    pd.linkedFunctions = linkSet(@[ inc, times ], false);
    auto p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!p) {
        NSLog(@"reference pipeline %@", err);
        return false;
    }
    auto t = [MTLVisibleFunctionTableDescriptor new];
    t.functionCount = 2;
    auto table = [p newVisibleFunctionTableWithDescriptor:t];
    auto a = [p functionHandleWithFunction:inc], b = [p functionHandleWithFunction:times];
    if (!table || !a || !b)
        return false;
    [table setFunction:a atIndex:0];
    [table setFunction:b atIndex:1];
    auto out = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
    if (!out.contents)
        return false;
    for (unsigned k : {5u, 11u}) {
        memset(out.contents, 0xcd, out.length);
        auto cb = [q commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBytes:&k length:4 atIndex:1];
        [e setVisibleFunctionTable:table atBufferIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        if (!submit(cb))
            return false;
        check("reference", 256, (uint32_t *)out.contents, [=](unsigned i) {
            unsigned j = i / 4, v[] = {j, j + 2, 7, 9};
            return (j & 1) ? v[i % 4] * k : v[i % 4] + k;
        });
    }
    return true;
}
static bool draw(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, bool reverse, bool extend = false) {
    NSError *err = nil;
    auto add = extend ? binary(lib, @"add") : [lib newFunctionWithName:@"add"];
    auto mul = extend ? binary(lib, @"mul") : [lib newFunctionWithName:@"mul"];
    if (!add || !mul)
        return false;
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"vertexMain"];
    desc.fragmentFunction = [lib newFunctionWithName:@"fragmentMain"];
    desc.vertexLinkedFunctions = linkSet(@[ add, mul ], reverse);
    desc.fragmentLinkedFunctions = linkSet(@[ mul, add ], reverse);
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
    if (extend) {
        desc.supportAddingVertexBinaryFunctions = YES;
        desc.supportAddingFragmentBinaryFunctions = YES;
        desc.vertexLinkedFunctions = nil;
        desc.fragmentLinkedFunctions = nil;
        MTLRenderPipelineDescriptor *vertexOnly = [desc copy];
        [vertexOnly setSupportAddingFragmentBinaryFunctions:NO];
        if (![dev newRenderPipelineStateWithDescriptor:vertexOnly error:&err])
            return false;
    }
    auto p = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
    if (extend && p) {
        auto v = [MTLRenderPipelineFunctionsDescriptor new];
        v.vertexAdditionalBinaryFunctions = @[ mul, add ];
        p = [p newRenderPipelineStateWithAdditionalBinaryFunctions:v error:&err];
        auto f = [MTLRenderPipelineFunctionsDescriptor new];
        f.fragmentAdditionalBinaryFunctions = @[ add, mul ];
        p = [p newRenderPipelineStateWithAdditionalBinaryFunctions:f error:&err];
    }
    if (!p) {
        NSLog(@"render pipeline %@", err);
        return false;
    }
    auto t = [MTLVisibleFunctionTableDescriptor new];
    t.functionCount = 2;
    auto vt = [p newVisibleFunctionTableWithDescriptor:t stage:MTLRenderStageVertex];
    auto ft = [p newVisibleFunctionTableWithDescriptor:t stage:MTLRenderStageFragment];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                 width:16
                                                                height:8
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto color = [dev newTextureWithDescriptor:td];
    auto out = [dev newBufferWithLength:12 options:MTLResourceStorageModeShared];
    if (!vt || !ft || !color || !out.contents)
        return false;
    for (unsigned phase = 0; phase < 2; phase++) {
        memset(out.contents, 0xcd, out.length);
        for (unsigned i = 0; i < 2; i++) {
            auto v = [p functionHandleWithFunction:phase == i ? add : mul stage:MTLRenderStageVertex];
            auto f = [p functionHandleWithFunction:phase == i ? mul : add stage:MTLRenderStageFragment];
            if (!v || !f)
                return false;
            [vt setFunction:v atIndex:i];
            [ft setFunction:f atIndex:i];
        }
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = color;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto cb = [q commandBuffer];
        auto parallel = phase ? [cb parallelRenderCommandEncoderWithDescriptor:pass] : nil;
        auto e = phase ? [parallel renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:p];
        [e setVertexBuffer:out offset:0 atIndex:0];
        [e setVertexVisibleFunctionTable:vt atBufferIndex:2];
        [e setFragmentVisibleFunctionTable:ft atBufferIndex:2];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        [parallel endEncoding];
        if (!submit(cb))
            return false;
        uint32_t pixels[128] = {};
        [color getBytes:pixels bytesPerRow:64 fromRegion:MTLRegionMake2D(0, 0, 16, 8) mipmapLevel:0];
        check("vertex", 3, (uint32_t *)out.contents, [=](unsigned i) { return op(i + phase, i); });
        check("fragment", 128, pixels, [=](unsigned i) { return op(i + phase + 1, i) + op(phase + 1, 4); });
    }
    return true;
}
int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!lib || !q) {
            NSLog(@"library %@", err);
            return 2;
        }
        for (bool reverse : {false, true}) {
            if (!compute(dev, q, lib, reverse))
                return 3;
            if (!specialize(dev, q, lib, reverse))
                return 5;
            if (!incremental(dev, q, lib, reverse))
                return 6;
            if (!aggregates(dev, q, lib, reverse))
                return 8;
            if (!draw(dev, q, lib, reverse))
                return 4;
        }
        if (!draw(dev, q, lib, false, true))
            return 7;
        if (!byReference(dev, q))
            return 9;
        printf("Passed %d failed %d\n", passed, failed);
        return failed != 0;
    }
}
