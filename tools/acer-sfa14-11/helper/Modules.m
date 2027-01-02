// SPDX-License-Identifier: MIT
// The hardware services of this laptop. launchd runs and watches each of them, but reads their jobs from a folder of its own
// only when this asks for it at boot, so that one entry stands for all of them in Login Items.
#import "Power.h"
#import <Foundation/Foundation.h>
#include <os/log.h>

static void run(NSString *tool, NSArray<NSString *> *arguments) {
    NSTask *task = [NSTask new];
    task.executableURL = [NSURL fileURLWithPath:tool];
    task.arguments = arguments;
    task.standardError = NSFileHandle.fileHandleWithNullDevice;
    NSError *error;
    if (![task launchAndReturnError:&error]) {
        os_log_error(OS_LOG_DEFAULT, "AcerHelper: %{public}@: %{public}@", tool, error);
        return;
    }
    [task waitUntilExit];
    os_log(OS_LOG_DEFAULT, "AcerHelper: %{public}@ %d", arguments.lastObject.lastPathComponent, task.terminationStatus);
}

// A job that is loaded already stays as it is: a new version of the helper must not take the network down.
void acerModulesStart(void) {
    NSString *folder = @"/Library/Application Support/Acer/Modules";
    for (NSString *name in [NSFileManager.defaultManager contentsOfDirectoryAtPath:folder error:nil])
        if ([name.pathExtension isEqualToString:@"plist"])
            run(@"/bin/launchctl", @[@"bootstrap", @"system", [folder stringByAppendingPathComponent:name]]);
    // Read-only after this boot chain, unlike on a Mac. macOS keeps the wallpapers of the login window there.
    run(@"/sbin/mount", @[@"-u", @"-o", @"rw,nobrowse", @"/System/Volumes/Preboot"]);
}
