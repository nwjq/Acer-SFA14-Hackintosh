// SPDX-License-Identifier: MIT
// Read-only checks through the same clients used by macOS. No enrollment.
#import <Foundation/Foundation.h>
#import <LocalAuthentication/LocalAuthentication.h>
#include <objc/message.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

@interface BiometricKit : NSObject
+ (instancetype)manager;
- (id)identities:(NSDictionary *)filter;
- (id)getDeviceState;
@end
int main(void) {
    @autoreleasepool {
        if (geteuid()) return EPERM;
        BiometricKit *manager=[BiometricKit manager];
        if (!manager) return 1;
        struct stat console;
        if (stat("/dev/console",&console)) return 1;
        id identities=[manager identities:@{@"BKFilterUserID":@(console.st_uid)}];
        printf("BiometricKit unentitled client rejected=%d\n",identities==nil);
        LAContext *context=LAContext.new;
        NSError *error=nil;
        BOOL available=[context canEvaluatePolicy:LAPolicyDeviceOwnerAuthenticationWithBiometrics error:&error];
        printf("LocalAuthentication available=%d type=%ld error=%ld\n",available,(long)context.biometryType,(long)error.code);
        // Native authorization must remain unavailable until a supported secure
        // credential transport is integrated, even with enrolled sensor slots.
        if (available) { fprintf(stderr,"Unexpected native authorization capability.\n"); return 2; }
        return identities==nil ? 0 : 3;
    }
}
