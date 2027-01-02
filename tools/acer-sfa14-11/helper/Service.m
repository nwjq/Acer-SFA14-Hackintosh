// SPDX-License-Identifier: MIT
#import "Controls.h"
#import "Power.h"
#include <membership.h>
#include <sys/stat.h>
#include <unistd.h>

extern void acerStartScreenMatch(void);

static dispatch_queue_t controls;
// The signed panel encloses this daemon. Its final CDHash is pinned in
// the root-owned launchd job after signing, never supplied by an XPC peer.
static NSString *panelRequirement;
static BOOL consoleUser(uid_t uid) {
    struct stat st;
    return uid >= 501 && !stat("/dev/console", &st) && st.st_uid == uid;
}

@interface PanelSession : NSObject <AcerControls>
@property(nonatomic) uid_t uid;
@end
@implementation PanelSession
- (void)selectMode:(int)mode reply:(AcerReply)reply {
    dispatch_async(controls, ^{
        reply(consoleUser(self.uid) ? acerModeRequest(mode) : EPERM);
    });
}
- (void)setLamp:(int)value reply:(AcerReply)reply {
    dispatch_async(controls, ^{
        reply(consoleUser(self.uid) ? acerLampRequest(value) : EPERM);
    });
}
- (void)setTopRow:(int)swapped reply:(AcerReply)reply {
    dispatch_async(controls, ^{
        reply(consoleUser(self.uid) ? acerTopRowRequest(swapped) : EPERM);
    });
}
- (void)setThreadClock:(int)on reply:(AcerReply)reply {
    dispatch_async(controls, ^{
        reply(consoleUser(self.uid) ? acerThreadClockRequest(on) : EPERM);
    });
}
- (void)setGPU:(int)curve live:(BOOL)live startup:(BOOL)startup reply:(AcerReply)reply {
    dispatch_async(controls, ^{
        // Match the existing root:admin permissions on the curve file.
        uuid_t user, group;
        int member = 0;
        if (!consoleUser(self.uid) || mbr_uid_to_uuid(self.uid, user) || mbr_gid_to_uuid(80, group) ||
            mbr_check_membership(user, group, &member) || !member) { reply(EPERM); return; }
        reply(acerCurveRequest(curve, live, startup));
    });
}
@end

@interface PanelListener : NSObject <NSXPCListenerDelegate>
@end
@implementation PanelListener
- (BOOL)listener:(NSXPCListener *)listener shouldAcceptNewConnection:(NSXPCConnection *)connection {
    (void)listener;
    uid_t uid = connection.effectiveUserIdentifier;
    if (!panelRequirement || !consoleUser(uid)) return NO;
    [connection setCodeSigningRequirement:panelRequirement];
    PanelSession *session = [PanelSession new];
    session.uid = uid;
    connection.exportedInterface = [NSXPCInterface interfaceWithProtocol:@protocol(AcerControls)];
    connection.exportedObject = session;
    [connection resume];
    return YES;
}
@end

void acerHelperStart(void) {
    static PanelListener *panels;
    static NSXPCListener *listener;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ acerModulesStart(); });
    controls = dispatch_queue_create("org.unixnu.acer.power", DISPATCH_QUEUE_SERIAL);
    acerPowerStart(controls);
    NSArray<NSString *> *args = NSProcessInfo.processInfo.arguments;
    if (args.count == 2 && args[1].length == 40 &&
        [args[1] rangeOfCharacterFromSet:
            [NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdef"].invertedSet].location == NSNotFound)
        panelRequirement = [NSString stringWithFormat:@"cdhash H\"%@\"", args[1]];
    panels = [PanelListener new];
    listener = [[NSXPCListener alloc] initWithMachServiceName:ACER_CONTROLS];
    listener.delegate = panels;
    [listener resume];
    acerStartScreenMatch();
}
