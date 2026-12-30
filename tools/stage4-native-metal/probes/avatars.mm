// SPDX-License-Identifier: MIT
// Offscreen macOS 27 AvatarKit regression. Only factory characters and
// the neutral face are used. Reference pixels live in the test directory.
// clang++ -std=c++20 -O2 -fobjc-arc -Wno-deprecated-declarations -framework SceneKit -framework AppKit -framework
// Foundation avatars.mm -o avatars
#import <AppKit/AppKit.h>
#import <SceneKit/SceneKit.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>
@interface NSObject (SnapshotTest)
+ (NSArray<NSString *> *)animojiNames;
+ (id)neutralMemoji;
+ (id)animojiNamed:(NSString *)name;
- (NSImage *)snapshotWithSize:(CGSize)size scale:(double)scale options:(NSDictionary *)options;
- (SCNNode *)avatarNode;
@end

constexpr unsigned side = 330;
struct Pixel {
    uint8_t r, g, b, a;
};
static_assert(sizeof(Pixel) == 4);
using Frame = std::vector<Pixel>;
static bool snapshot(id avatar, Frame &out) {
    if (![avatar respondsToSelector:@selector(snapshotWithSize:scale:options:)])
        return false;
    // Idle animations (notably the shark and octopus) change the projected
    // silhouette between renders. Freeze the model before capturing it.
    if (![avatar respondsToSelector:@selector(avatarNode)])
        return false;
    SCNNode *root = [avatar avatarNode];
    if (!root)
        return false;
    [root removeAllAnimations];
    [root enumerateChildNodesUsingBlock:^(SCNNode *node, BOOL *) {
        [node removeAllAnimations];
        [node.morpher removeAllAnimations];
    }];
    root.paused = YES;
    NSImage *img = [avatar snapshotWithSize:CGSizeMake(165, 165) scale:2 options:@{}];
    if (![img isKindOfClass:NSImage.class])
        return false;
    CGImageRef ref = [img CGImageForProposedRect:NULL context:nil hints:nil];
    if (!ref || CGImageGetWidth(ref) != side || CGImageGetHeight(ref) != side)
        return false;
    auto space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    auto ctx = CGBitmapContextCreate(out.data(), side, side, 8, side * sizeof(Pixel), space,
                                     CGBitmapInfo(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(space);
    if (!ctx)
        return false;
    CGContextDrawImage(ctx, CGRectMake(0, 0, side, side), ref);
    CGContextRelease(ctx);
    return true;
}
static bool compare(NSString *name, const Frame &img, const Frame &ref) {
    unsigned overlap = 0, area = 0, opaque = 0, colors = 0, changed = 0, peak = 0;
    uint64_t sum = 0;
    for (size_t i = 0; i < img.size(); ++i) {
        const Pixel a = img[i], b = ref[i];
        opaque += a.a > 0;
        colors += (a.r + a.g + a.b) > 0;
        if (!a.a && !b.a)
            continue;
        area++;
        overlap += a.a && b.a;
        int red = std::abs(a.r - b.r), green = std::abs(a.g - b.g), blue = std::abs(a.b - b.b),
            alpha = std::abs(a.a - b.a);
        unsigned err = std::max({red, green, blue, alpha});
        changed += err > 24;
        peak = std::max(peak, err);
        sum += red + green + blue + alpha;
    }
    double iou = double(overlap) / std::max(1u, area), mean = double(sum) / (4 * std::max(1u, area)),
           fraction = double(changed) / std::max(1u, area);
    // Compare only covered pixels. Do not let an empty background hide a
    // missing part, or let a large color error on the eyes hide in the mean.
    bool pass = opaque > 20000 && colors > 20000 && iou > .995 && mean < 1.0 && fraction < .02;
    printf("%s %-12s lit=%u rgb=%u overlap=%.6f mean=%.5f peak=%u outliers=%.6f\n", pass ? "PASS" : "FAIL",
           name.UTF8String, opaque, colors, iou, mean, peak, fraction);
    fflush(stdout);
    return pass;
}
static int exercise(FILE *file, bool record) {
    Class c = NSClassFromString(@"AVTAnimoji"), m = NSClassFromString(@"AVTMemoji");
    if (![c respondsToSelector:@selector(animojiNames)] || ![c respondsToSelector:@selector(animojiNamed:)] ||
        ![m respondsToSelector:@selector(neutralMemoji)])
        return 2;
    NSArray<NSString *> *names =
        [[[c animojiNames] sortedArrayUsingSelector:@selector(compare:)] arrayByAddingObject:@"_neutral"];
    if (names.count < 2)
        return 2;
    unsigned failed = 0;
    for (NSString *name in names)
        @autoreleasepool {
            Frame frame(side * side), reference(side * side);
            id avatar = [name isEqualToString:@"_neutral"] ? [m neutralMemoji] : [c animojiNamed:name];
            if (!snapshot(avatar, frame)) {
                fprintf(stderr, "cannot render %s\n", name.UTF8String);
                return 2;
            }
            char label[64] = {};
            if (record) {
                if (strlen(name.UTF8String) >= sizeof label)
                    return 2;
                strcpy(label, name.UTF8String);
                if (fwrite(label, 1, sizeof label, file) != sizeof label ||
                    fwrite(frame.data(), sizeof(Pixel), frame.size(), file) != frame.size())
                    return 2;
            } else {
                if (fread(label, 1, sizeof label, file) != sizeof label || label[63] ||
                    strcmp(name.UTF8String, label) ||
                    fread(reference.data(), sizeof(Pixel), reference.size(), file) != reference.size()) {
                    fprintf(stderr, "bad reference for %s\n", name.UTF8String);
                    return 2;
                }
            }
            failed += !compare(name, frame, record ? frame : reference);
        }
    if (!record && fgetc(file) != EOF)
        return 2;
    printf("%lu cases %u failed\n", (unsigned long)names.count, failed);
    return failed ? 1 : 0;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 || (strcmp(argv[1], "write") && strcmp(argv[1], "check"))) {
            fprintf(stderr, "usage: avatars write|check pixels.bin\n");
            return 2;
        }
        if (!dlopen("/System/Library/PrivateFrameworks/AvatarKit.framework/AvatarKit", RTLD_NOW | RTLD_LOCAL)) {
            fprintf(stderr, "%s\n", dlerror());
            return 2;
        }
        bool record = !strcmp(argv[1], "write");
        auto file = fopen(argv[2], record ? "wb" : "rb");
        if (!file)
            return 2;
        int result = exercise(file, record);
        int error = ferror(file);
        if (fclose(file) || error)
            return 2;
        return result;
    }
}
