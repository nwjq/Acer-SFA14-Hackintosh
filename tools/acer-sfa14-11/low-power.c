// SPDX-License-Identifier: MIT
// Keeps the drivers and macOS's Low Power Mode alike, whichever of the two was changed. On a Mac, thermalmonitord tells Apple's
// power controller. launchd runs this at boot and on every change, so nothing stays in memory in between.
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/ps/IOPowerSources.h>
#include <IOKit/ps/IOPSKeys.h>
#include <notify.h>
#include <spawn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <xpc/xpc.h>

static const char driverKey[] = "debug.x1e_power_mode"; // 1 normal, 2 power saving
static unsigned events;
static int expected = -1; // what macOS will announce because of us

static int systemLow(void)
{
    int token;
    uint64_t low = 0;
    return notify_register_check("com.apple.system.lowpowermode", &token) || notify_get_state(token, &low) ? -1 : low != 0;
}

static int driverMode(void)
{
    int mode = 0;
    size_t size = sizeof(mode);
    return sysctlbyname(driverKey, &mode, &size, NULL, 0) ? 0 : mode;
}

static void systemChanged(void)
{
    const int low = systemLow(), mode = driverMode(), ours = low == expected;
    int wanted = low ? 2 : 1;
    expected = -1;
    if (!ours && low >= 0 && (mode == 1 || mode == 2) && mode != wanted)
        (void)sysctlbyname(driverKey, NULL, NULL, &wanted, sizeof(wanted));
}

// The control panel changed the drivers. macOS has one setting for battery and one for AC. Only the one in use follows.
static void panelChanged(void)
{
    extern char **environ;
    const int low = systemLow(), mode = driverMode();
    if (low < 0 || (mode != 1 && mode != 2) || low == (mode == 2)) return;
    CFTypeRef sources = IOPSCopyPowerSourcesInfo();
    CFStringRef source = sources ? IOPSGetProvidingPowerSourceType(sources) : NULL;
    if (source) {
        char *arguments[] = {"pmset", CFEqual(source, CFSTR(kIOPSBatteryPowerValue)) ? "-b" : "-c", "lowpowermode", low ? "0" : "1", NULL};
        pid_t child;
        expected = !low;
        if (!posix_spawn(&child, "/usr/bin/pmset", NULL, NULL, arguments, environ)) (void)waitpid(child, NULL, 0);
        // Another choice may already be waiting. It has to find macOS where this one put it.
        for (int i = 0; i < 50 && systemLow() != expected; ++i) usleep(20000);
    }
    if (sources) CFRelease(sources);
}

static void leaveSoon(void)
{
    const unsigned seen = events;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        if (seen != events) return;
        if (!seen) systemChanged(); // started at boot, not by a change
        exit(0);
    });
}

int main(void)
{
    xpc_set_event_stream_handler("com.apple.notifyd.matching", dispatch_get_main_queue(), ^(xpc_object_t event) {
        const char *name = xpc_dictionary_get_string(event, XPC_EVENT_KEY_NAME);
        ++events;
        if (name && !strcmp(name, "org.x1e.power-mode")) panelChanged();
        else systemChanged();
        leaveSoon();
    });
    leaveSoon();
    dispatch_main();
}
