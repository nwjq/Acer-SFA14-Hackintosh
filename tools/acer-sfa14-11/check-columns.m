// SPDX-License-Identifier: MIT
// Which columns and rows of the desktop reach the panel? Lights one at a time on black and compares the checksums that the two
// display mixers compute of their output. A screenshot cannot show this, it is taken before the scaler.
// Needs root and a diagnostic kernel, built with X1E_MDP_LAB=1. The screen is black for about 15 seconds.
//   clang -fobjc-arc -O2 -framework AppKit -framework QuartzCore check-columns.m -o check-columns
//   sudo launchctl asuser 501 ./check-columns            all columns where the halves meet and at the edges
//   sudo launchctl asuser 501 ./check-columns quick      a line for each "NAME OFFSET VALUE ..." on stdin, pipe registers in hex
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include <sys/sysctl.h>
static NSString *lab(NSString *op) {
    if (sysctlbyname("debug.x1e_lab", NULL, NULL, (void *)op.UTF8String, strlen(op.UTF8String) + 1)) { perror(op.UTF8String); exit(1); }
    static char reply[65536]; size_t n = sizeof(reply) - 1; sysctlbyname("debug.x1e_lab", reply, &n, NULL, 0); reply[n] = 0; return @(reply);
}
static uint32_t rd(uint32_t a) {
    NSString *s = lab([NSString stringWithFormat:@"r 0x%08x 1", a]); NSRange c = [s rangeOfString:@":" options:NSBackwardsSearch];
    NSString *t = [[(c.length ? [s substringFromIndex:c.location + 1] : s) componentsSeparatedByCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet] filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"length>0"]].lastObject;
    return (uint32_t)strtoul(t.UTF8String, NULL, 16);
}
static void wr(uint32_t a, uint32_t v) { lab([NSString stringWithFormat:@"w 0x%08x 0x%08x", a, v]); }
static void spin(double s) { [NSRunLoop.mainRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:s]]; }
enum { mdp = 0x0ae01000, lm = mdp + 0x44000 };
static void sums(uint32_t out[2]) {
    for (int i = 0; i < 2; i++) { wr(lm + i * 0x1000 + 0x310, 1 << 10); }
    for (int i = 0; i < 2; i++) { wr(lm + i * 0x1000 + 0x310, 1 | 1 << 8 | 1u << 31); }
    spin(0.06);
    for (int i = 0; i < 2; i++) out[i] = rd(lm + i * 0x1000 + 0x314);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        [NSApplication sharedApplication]; [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSRect f = NSScreen.screens[0].frame; const int W = f.size.width * 2, H = f.size.height * 2;
        NSWindow *w = [[NSWindow alloc] initWithContentRect:f styleMask:0 backing:NSBackingStoreBuffered defer:NO];
        w.level = CGShieldingWindowLevel(); w.backgroundColor = NSColor.blackColor; w.contentView.wantsLayer = YES;
        CALayer *line = [CALayer layer]; line.backgroundColor = NSColor.whiteColor.CGColor; [w.contentView.layer addSublayer:line];
        [w orderFrontRegardless]; CGWarpMouseCursorPosition(CGPointMake(3, f.size.height - 3)); spin(0.6);
        printf("desktop %dx%d, left pipe ext %08x input %08x, right %08x %08x\n", W, H, rd(mdp + 0x4100), rd(mdp + 0x4a40), rd(mdp + 0x6100), rd(mdp + 0x6a40));
        uint32_t none[2], again[2];
        void (^show)(CGRect) = ^(CGRect r) { [CATransaction begin]; [CATransaction setDisableActions:YES]; line.frame = r; [CATransaction commit]; spin(0.09); };
        show(CGRectZero); sums(none); sums(again);
        printf("black: %08x %08x, again %s\n", none[0], none[1], memcmp(none, again, 8) ? "DIFFERENT, no use" : "the same");
        if (argc > 1) { // one line for each setting read from stdin: NAME, then pairs of register offset and value for both pipes
            char buf[1024];
            while (fgets(buf, sizeof(buf), stdin)) {
                char *save, *name = strtok_r(buf, " \n", &save), *o, *v; uint32_t old[32], at[32]; int n = 0;
                while ((o = strtok_r(NULL, " \n", &save)) && (v = strtok_r(NULL, " \n", &save))) { uint32_t off = strtoul(o, NULL, 16); at[n] = mdp + off; old[n] = rd(at[n]); n++; wr(mdp + off, strtoul(v, NULL, 16)); }
                wr(mdp + 0x15018, 3); spin(0.1); show(CGRectZero); sums(none); printf("%-26s", name);
                const int M = W / 2; int set[] = {0,1,2, -1, M-6,M-5,M-4,M-3,M-2,M-1, -1, M,M+1,M+2, -1, W-6,W-5,W-4,W-3,W-2,W-1, -2, 0,1,2, -1, H-4,H-3,H-2,H-1};
                BOOL row = NO;
                for (int k = 0; k < (int)(sizeof(set) / 4); k++) {
                    if (set[k] == -1) { printf(" "); continue; } if (set[k] == -2) { row = YES; printf(" | rows "); continue; }
                    uint32_t s[2]; const double p = set[k] / 2.0;
                    show(row ? CGRectMake(0, f.size.height - p - 0.5, f.size.width, 0.5) : CGRectMake(p, 0, 0.5, f.size.height)); sums(s);
                    const BOOL l = s[0] != none[0], r = s[1] != none[1]; printf("%c", l && r ? 'B' : l ? 'L' : r ? 'R' : '-');
                }
                printf("\n"); fflush(stdout);
                for (int k = 0; k < n; k++) wr(at[k], old[k]); wr(mdp + 0x15018, 3); spin(0.05);
            }
            return 0;
        }
        int bad = 0;
        for (int kind = 0; kind < 2; kind++) {
            const int n = kind ? H : W, mid = W / 2; int at[64], c = 0;
            if (!kind) { for (int x = 0; x < 6; x++) at[c++] = x; for (int x = mid - 9; x < mid + 7; x++) at[c++] = x; }
            else for (int y = 0; y < 5; y++) at[c++] = y;
            for (int x = n - 9; x < n; x++) at[c++] = x;
            for (int k = 0; k < c; k++) {
                uint32_t s[2]; const double p = at[k] / 2.0;
                show(kind ? CGRectMake(0, f.size.height - p - 0.5, f.size.width, 0.5) : CGRectMake(p, 0, 0.5, f.size.height)); sums(s);
                const BOOL l = s[0] != none[0], r = s[1] != none[1], ok = kind ? l && r : at[k] < mid ? l && !r : r && !l;
                bad += !ok;
                printf("%s %4d: %s%s%s\n", kind ? "row" : "column", at[k], l ? "left " : "", r ? "right " : "", ok ? "" : !l && !r ? " <- NOT SHOWN" : " <- WRONG HALF");
            }
        }
        printf("%d wrong\n", bad);
        for (int i = 0; i < 2; i++) wr(lm + i * 0x1000 + 0x310, 0);
        return bad != 0;
    }
}
