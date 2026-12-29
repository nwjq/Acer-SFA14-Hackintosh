// SPDX-License-Identifier: MIT
#pragma once
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <sys/stat.h>

#define ACER_MATCH_SERVICE @"org.unixnu.acer.screen-match"

typedef NS_ENUM(NSInteger, ScreenResult) {
    ScreenUnavailable = 0,
    ScreenTimedOut,
    ScreenRejected,
    ScreenMatched
};
@protocol ScreenMatch
- (void)identify:(void (^)(ScreenResult result))reply;
@end

// Read the actual console session in both processes. Screen lock notifications
// are hints to refresh this state, never proof that it is safe to fill.
static inline BOOL consoleOwner(uid_t uid, au_asid_t session, pid_t secureInput) {
    struct stat console;
    if (uid < 501 || session <= 0 || stat("/dev/console", &console) || console.st_uid != uid) return NO;
    io_registry_entry_t root = IORegistryGetRootEntry(kIOMainPortDefault);
    if (!root) return NO;
    NSArray *users =
        CFBridgingRelease(IORegistryEntryCreateCFProperty(root, CFSTR("IOConsoleUsers"), NULL, 0));
    IOObjectRelease(root);
    if (![users isKindOfClass:NSArray.class]) return NO;
    for (NSDictionary *user in users) {
        if (![user isKindOfClass:NSDictionary.class]) continue;
        if ([user[@"kCGSSessionOnConsoleKey"] isEqual:@YES] &&
            [user[@"kCGSessionLoginDoneKey"] isEqual:@YES] &&
            [user[@"kCGSSessionUserIDKey"] isEqual:@(uid)] &&
            [user[@"kCGSSessionAuditIDKey"] isEqual:@(session)] &&
            [user[@"CGSSessionScreenIsLocked"] isEqual:@YES] &&
            (!secureInput ||
             (secureInput > 0 && [user[@"kCGSSessionSecureInputPID"] isEqual:@(secureInput)])))
            return YES;
    }
    return NO;
}
static inline BOOL currentLock(uid_t uid, au_asid_t session) { return consoleOwner(uid, session, 0); }
