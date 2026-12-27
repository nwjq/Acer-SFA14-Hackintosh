// SPDX-License-Identifier: MIT
// Tells the drivers when macOS turns Low Power Mode on or off. On a Mac, thermalmonitord tells Apple's power controller.
// launchd runs this at boot and on every change, so nothing stays in memory in between.
#include <dispatch/dispatch.h>
#include <notify.h>
#include <stdlib.h>
#include <sys/sysctl.h>
#include <xpc/xpc.h>

static void follow(void)
{
    static const char key[] = "debug.x1e_power_mode"; // 1 normal, 2 power saving
    int token, mode = 0;
    uint64_t low = 0;
    size_t size = sizeof(mode);
    if (notify_register_check("com.apple.system.lowpowermode", &token) || notify_get_state(token, &low)) return;
    int wanted = low ? 2 : 1;
    if (!sysctlbyname(key, &mode, &size, NULL, 0) && (mode == 1 || mode == 2) && mode != wanted)
        (void)sysctlbyname(key, NULL, NULL, &wanted, sizeof(wanted));
}

int main(void)
{
    // launchd starts the job again and again until the notification has been taken.
    xpc_set_event_stream_handler("com.apple.notifyd.matching", dispatch_get_main_queue(), ^(xpc_object_t event) {
        (void)event;
        follow();
    });
    follow();
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dispatch_get_main_queue(), ^{ exit(0); });
    dispatch_main();
}
