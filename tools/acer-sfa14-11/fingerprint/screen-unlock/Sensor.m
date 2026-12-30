// SPDX-License-Identifier: MIT
// A connection is good for a single, cancellable, physical identification.
// No password, template, UUID, account name or caller-supplied match result
// crosses the service boundary.
#import "Match.h"
#import "../AcerNativeTouchID.h"

@interface Scan : NSObject <ScreenMatch>
@property(nonatomic) uid_t uid;
@property(nonatomic) au_asid_t session;
@property(nonatomic) BOOL started, cancelled;
@property(nonatomic, strong) AcerNativeTouchID *reader;
@end

@implementation Scan
- (void)cancel {
    @synchronized(self) {
        self.cancelled = YES;
        [self.reader performCancelCommand];
    }
}
- (void)identify:(void (^)(ScreenResult))reply {
    @synchronized(self) {
        if (self.started || self.cancelled || !currentLock(self.uid, self.session)) {
            reply(ScreenUnavailable);
            return;
        }
        self.started = YES;
    }
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            int error = 0;
            AcerNativeTouchID *reader = [AcerNativeTouchID openForConsoleWithError:&error];
            if (!reader) {
                reply(ScreenUnavailable);
                return;
            }
            @synchronized(self) {
                self.reader = reader;
                if (self.cancelled || !currentLock(self.uid, self.session)) [reader performCancelCommand];
            }
            BiometricKitIdentity *identity = nil;
            int rc = [reader identifyWithin:7000 identity:&identity];
            BOOL valid = rc == OK && identity && identity.uuid && identity.userID == self.uid;
            [reader closeSession];
            ScreenResult result = rc == TIMEOUT  ? ScreenTimedOut
                                  : rc == REJECT ? ScreenRejected
                                                 : ScreenUnavailable;
            @synchronized(self) {
                self.reader = nil;
                if (valid && !self.cancelled && currentLock(self.uid, self.session)) result = ScreenMatched;
            }
            reply(result);
        }
    });
}
@end

@interface Server : NSObject <NSXPCListenerDelegate>
@end
@implementation Server
- (BOOL)listener:(NSXPCListener *)listener shouldAcceptNewConnection:(NSXPCConnection *)connection {
    (void)listener;
    Scan *scan = [Scan new];
    scan.uid = connection.effectiveUserIdentifier;
    scan.session = connection.auditSessionIdentifier;
    if (!currentLock(scan.uid, scan.session)) return NO;
    [connection setCodeSigningRequirement:@CLIENT_REQUIREMENT];
    connection.exportedInterface = [NSXPCInterface interfaceWithProtocol:@protocol(ScreenMatch)];
    connection.exportedObject = scan;
    connection.invalidationHandler = ^{
        [scan cancel];
    };
    connection.interruptionHandler = ^{
        [scan cancel];
    };
    [connection resume];
    return YES;
}
@end

void acerStartScreenMatch(void) {
    static Server *server;
    static NSXPCListener *listener;
    server = [Server new];
    listener = [[NSXPCListener alloc] initWithMachServiceName:ACER_MATCH_SERVICE];
    listener.delegate = server;
    [listener resume];
}

#ifndef ACER_HELPER
int main(void) {
    @autoreleasepool {
        if (geteuid()) return 1;
        acerStartScreenMatch();
        dispatch_main();
    }
}
#endif
