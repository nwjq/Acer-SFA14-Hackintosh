// SPDX-License-Identifier: MIT
#import <Cocoa/Cocoa.h>
#include <sys/sysctl.h>

// Follow macOS when Low Power Mode changes, including scheduled changes
// on AC/battery transitions. Leave an explicit panel choice alone until
// the next change. A second login in normal mode must not reset it.
static void powerChanged(void)
{
    static BOOL low;
    BOOL active = NSProcessInfo.processInfo.lowPowerModeEnabled;
    if (low == active) return;
    low = active;
    const char *key = "debug.x1e_power_mode";
    int mode = 0, target = active ? 2 : 1;
    size_t length = sizeof(mode);
    if (!sysctlbyname(key, &mode, &length, NULL, 0) &&
        (mode == 1 || mode == 2) && mode != target)
        (void)sysctlbyname(key, NULL, NULL, &target, sizeof(target));
}

int main(void)
{
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyProhibited];
        [NSNotificationCenter.defaultCenter
            addObserverForName:NSProcessInfoPowerStateDidChangeNotification
            object:nil queue:NSOperationQueue.mainQueue
            usingBlock:^(NSNotification *note) { powerChanged(); }];
        powerChanged();
        [NSApp run];
    }
    return 0;
}
