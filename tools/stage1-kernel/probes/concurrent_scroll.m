/* AppKit's concurrent scrolling on the path that reports work intervals. Apps
 * linked against older SDKs take it by default, this one is told to.
 * A kernel without work_interval_ctl operations 6 to 8 gets it killed:
 * "assertion failure: !rv" on the thread com.apple.NSScrollingConcurrentVBLMonitor.
 * clang -fobjc-arc concurrent_scroll.m -framework AppKit -o concurrent_scroll
 * ./concurrent_scroll    in a login session with the display on, about 4 s
 * Exit status: 0 scrolled, 3 the scrolling thread never ran, a signal: aborted. */
#import <AppKit/AppKit.h>
#import <objc/runtime.h>

static int resumed;
static void (*resumeWas)(id, SEL);
static void resume(id self, SEL sel) { resumed++; resumeWas(self, sel); }

@interface NSScrollView (AutomatedTest)
- (void)_automateLiveScroll;    /* AppKit's own test: a live scroll without a trackpad */
@end

int main(void) {
    @autoreleasepool {
        [NSUserDefaults.standardUserDefaults setVolatileDomain:@{
            @"NSScrollingConcurrentVBLMonitorUsesWorkInterval": @YES,
            @"NSApplicationUpdateCycleEnabled": @NO,
        } forName:NSArgumentDomain];
        Method m = class_getInstanceMethod(objc_getClass("_NSScrollingConcurrentVBLMonitor"), sel_registerName("resume"));
        if (m) resumeWas = (void (*)(id, SEL))method_setImplementation(m, (IMP)resume);

        [NSApplication sharedApplication];
        NSApp.activationPolicy = NSApplicationActivationPolicyAccessory;
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(80, 80, 320, 320) styleMask:NSWindowStyleMaskTitled
                                                         backing:NSBackingStoreBuffered defer:NO];
        NSScrollView *view = [[NSScrollView alloc] initWithFrame:window.contentView.bounds];
        view.hasVerticalScroller = YES;
        NSTextView *text = [[NSTextView alloc] initWithFrame:NSMakeRect(0, 0, 300, 20000)];
        NSMutableString *lines = [NSMutableString string];
        for (int i = 0; i < 2000; i++) [lines appendFormat:@"line %d\n", i];
        text.string = lines;
        view.documentView = text;
        [window.contentView addSubview:view];
        [window orderFrontRegardless];

        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC / 2), dispatch_get_main_queue(), ^{
            [view _automateLiveScroll];
        });
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 4 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            printf("scrolled to %.0f, scrolling thread started %d times\n", view.contentView.bounds.origin.y, resumed);
            printf("RESULT: %s\n", resumed ? "PASS" : "NOT EXERCISED");
            exit(resumed ? 0 : 3);
        });
        [NSApp run];
    }
}
