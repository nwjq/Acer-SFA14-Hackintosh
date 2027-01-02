// SPDX-License-Identifier: MIT
#import "Controls.h"
#include "../monitor/GPU.h"

// Called on the panel's sampling queue only. A dead helper must never
// freeze the UI, and a delayed reply must not send a second command.
static int request(void (^send)(id<AcerControls>, AcerReply)) {
    NSXPCConnection *connection = [[NSXPCConnection alloc] initWithMachServiceName:ACER_CONTROLS
                                                                         options:NSXPCConnectionPrivileged];
    connection.remoteObjectInterface = [NSXPCInterface interfaceWithProtocol:@protocol(AcerControls)];
    [connection resume];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block int result = EIO;
    AcerReply finish = ^(int error) {
        result = error;
        dispatch_semaphore_signal(done);
    };
    id<AcerControls> remote = [connection remoteObjectProxyWithErrorHandler:^(NSError *error) {
        (void)error;
        finish(ENOTCONN);
    }];
    send(remote, finish);
    long timedOut = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 4 * NSEC_PER_SEC));
    [connection invalidate];
    return timedOut ? ETIMEDOUT : result;
}
int acerSelectMode(int mode) {
    return request(^(id<AcerControls> service, AcerReply reply) { [service selectMode:mode reply:reply]; });
}
int acerSetKeyboardLight(int value) {
    return request(^(id<AcerControls> service, AcerReply reply) { [service setLamp:value reply:reply]; });
}
int acerSetTopRow(int swapped) {
    return request(^(id<AcerControls> service, AcerReply reply) { [service setTopRow:swapped reply:reply]; });
}
int acerSetThreadClock(int on) {
    return request(^(id<AcerControls> service, AcerReply reply) { [service setThreadClock:on reply:reply]; });
}
int acerGPUSet(int curve, int live, int startup) {
    return request(^(id<AcerControls> service, AcerReply reply) {
        [service setGPU:curve live:live != 0 startup:startup != 0 reply:reply];
    });
}
