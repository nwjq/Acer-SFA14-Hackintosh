// Convolutions of MPSGraph, as in person segmentation and background blur. Each output is compared with the same sum on the CPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <cmath>
#include <vector>

struct Case { int kernel, stride, dilation, groups, in, out; bool nhwc, half, tail; const char *name; };

static float value(int i, int salt) { return float((i * 37 + salt * 11) % 29 - 14) / 8.0f; }

static NSData *pack(const std::vector<float> &v, bool half) {
    if (!half) return [NSData dataWithBytes:v.data() length:v.size() * 4];
    std::vector<__fp16> h(v.begin(), v.end());
    return [NSData dataWithBytes:h.data() length:h.size() * 2];
}

static bool run(id<MTLDevice> device, id<MTLCommandQueue> queue, const Case &c) {
    const int W = 23, H = 19, K = c.kernel, per = c.in / c.groups, pad = c.dilation * (K - 1) / 2;
    const int OW = (W + 2 * pad - c.dilation * (K - 1) - 1) / c.stride + 1, OH = (H + 2 * pad - c.dilation * (K - 1) - 1) / c.stride + 1;
    std::vector<float> src(c.in * H * W), weight(c.out * per * K * K), bias(c.out), want(c.out * OH * OW);
    auto at = [&](int ch, int y, int x, int n, int h, int w) { return c.nhwc ? (y * w + x) * n + ch : (ch * h + y) * w + x; };
    for (size_t i = 0; i < src.size(); i++) src[i] = value(int(i), 1);
    for (size_t i = 0; i < weight.size(); i++) weight[i] = value(int(i), 5);
    for (int i = 0; i < c.out; i++) bias[i] = value(i, 9);
    for (int o = 0; o < c.out; o++) for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) {
        float sum = bias[o]; const int first = o / (c.out / c.groups) * per;
        for (int i = 0; i < per; i++) for (int ky = 0; ky < K; ky++) for (int kx = 0; kx < K; kx++) {
            const int sy = y * c.stride + ky * c.dilation - pad, sx = x * c.stride + kx * c.dilation - pad;
            if (sy < 0 || sx < 0 || sy >= H || sx >= W) continue;
            sum += src[at(first + i, sy, sx, c.in, H, W)] * weight[((o * per + i) * K + ky) * K + kx];
        }
        want[at(o, y, x, c.out, OH, OW)] = c.tail ? std::fmax(sum, 0.0f) * 0.5f : sum;
    }
    const MPSDataType type = c.half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    const auto layout = c.nhwc ? MPSGraphTensorNamedDataLayoutNHWC : MPSGraphTensorNamedDataLayoutNCHW;
    NSArray *shape = c.nhwc ? @[@1, @(H), @(W), @(c.in)] : @[@1, @(c.in), @(H), @(W)];
    MPSGraph *graph = [MPSGraph new];
    MPSGraphTensor *input = [graph placeholderWithShape:shape dataType:type name:nil], *t;
    if (c.groups == c.in && c.out == c.in) {
        auto *d = [MPSGraphDepthwiseConvolution2DOpDescriptor descriptorWithStrideInX:c.stride strideInY:c.stride dilationRateInX:c.dilation
            dilationRateInY:c.dilation paddingLeft:pad paddingRight:pad paddingTop:pad paddingBottom:pad
            paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:layout weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        // one input channel for each group: the weights are 1 x channels
        auto *w = [graph constantWithData:pack(weight, c.half) shape:@[@1, @(c.out), @(K), @(K)] dataType:type];
        t = [graph depthwiseConvolution2DWithSourceTensor:input weightsTensor:w descriptor:d name:nil];
    } else {
        auto *d = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:c.stride strideInY:c.stride dilationRateInX:c.dilation
            dilationRateInY:c.dilation groups:c.groups paddingLeft:pad paddingRight:pad paddingTop:pad paddingBottom:pad
            paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:layout weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        auto *w = [graph constantWithData:pack(weight, c.half) shape:@[@(c.out), @(per), @(K), @(K)] dataType:type];
        t = [graph convolution2DWithSourceTensor:input weightsTensor:w descriptor:d name:nil];
    }
    auto *b = [graph constantWithData:pack(bias, c.half) shape:c.nhwc ? @[@1, @1, @1, @(c.out)] : @[@1, @(c.out), @1, @1] dataType:type];
    t = [graph additionWithPrimaryTensor:t secondaryTensor:b name:nil];
    if (c.tail) t = [graph multiplicationWithPrimaryTensor:[graph reLUWithTensor:t name:nil]
                                           secondaryTensor:[graph constantWithScalar:0.5 dataType:type] name:nil];
    NSData *bytes = pack(src, c.half);
    id<MTLBuffer> buffer = [device newBufferWithBytes:bytes.bytes length:bytes.length options:MTLResourceStorageModeShared];
    auto *feed = [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:shape dataType:type];
    auto *result = [graph runWithMTLCommandQueue:queue feeds:@{input: feed} targetTensors:@[t] targetOperations:nil][t];
    std::vector<float> got(want.size());
    if (c.half) {
        std::vector<__fp16> h(want.size());
        [result.mpsndarray readBytes:h.data() strideBytes:nil];
        got.assign(h.begin(), h.end());
    } else [result.mpsndarray readBytes:got.data() strideBytes:nil];
    size_t bad = 0, where = 0;
    for (size_t i = 0; i < want.size(); i++)
        if (!(std::fabs(got[i] - want[i]) <= (c.half ? 0.02f * (std::fabs(want[i]) + 1) : 1e-3f)) && !bad++) where = i;
    printf("%-34s %s", c.name, bad ? "WRONG" : "ok");
    if (bad) printf(" %zu of %zu, first at %zu: %f for %f", bad, want.size(), where, got[where], want[where]);
    printf("\n"); fflush(stdout);
    return !bad;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        const Case cases[] = {
            {3, 1, 1, 16, 16, 16, true, true, true, "depthwise 3x3 half nhwc"},
            {3, 1, 1, 16, 16, 16, false, true, true, "depthwise 3x3 half nchw"},
            {3, 1, 1, 16, 16, 16, true, false, false, "depthwise 3x3 float nhwc plain"},
            {3, 2, 1, 16, 16, 16, true, true, true, "depthwise 3x3 stride 2"},
            {3, 1, 2, 16, 16, 16, true, true, true, "depthwise 3x3 dilated"},
            {5, 1, 1, 16, 16, 16, true, true, true, "depthwise 5x5 half nhwc"},
            {5, 2, 1, 12, 12, 12, false, false, true, "depthwise 5x5 float nchw stride 2"},
            {7, 1, 1, 16, 16, 16, true, true, false, "depthwise 7x7 half nhwc"},
            {1, 1, 1, 1, 16, 24, true, true, true, "convolution 1x1 half nhwc"},
            {3, 1, 1, 1, 8, 12, true, true, true, "convolution 3x3 half nhwc"},
            {3, 2, 1, 1, 3, 16, false, false, true, "convolution 3x3 float nchw stride 2"},
            {3, 1, 1, 4, 16, 16, true, true, true, "convolution 3x3 in 4 groups"},
        };
        int bad = 0, n = 0;
        for (const Case &c : cases) if (argc < 2 || strstr(c.name, argv[1])) { n++; @autoreleasepool { bad += !run(device, queue, c); } }
        printf("%s: %d of %d\n", bad || !n ? "FAILED" : "PASSED", n - bad, n);
        return bad || !n;
    }
}
