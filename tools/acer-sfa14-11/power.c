// SPDX-License-Identifier: MIT
// One launchd job handles macOS power mode notifications and restores GPU and keyboard settings.
#include "monitor/GPU.h"
#include "monitor/KeyLight.h"
#include <errno.h>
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
static unsigned events, retries;
static int curveError, modeEvent, lampError;
static dispatch_source_t writes;
static int expected = -1; // what macOS will announce because of us

static int systemLow(void)
{
    int token;
    uint64_t low = 0;
    if (notify_register_check("com.apple.system.lowpowermode", &token)) return -1;
    int error = notify_get_state(token, &low);
    notify_cancel(token);
    return error ? -1 : low != 0;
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

static int restoreLamp(void)
{
    int value = acerSavedLamp();
    if (value < 0) return 0;
    // Repeated launches for mode or GPU changes must not undo Fn+Space.
    if (!sysctlbyname("debug.acer_keylight_boot", NULL, NULL, &value, sizeof(value))) return 0;
    // The lid interface is registered after the lamp on this board.
    // A working lid with no lamp control denotes an earlier kernel.
    int lid;
    size_t size = sizeof(lid);
    if (errno == ENOENT && !sysctlbyname("debug.x1e_lid_open", &lid, &size, NULL, 0)) return 0;
    return EAGAIN;
}

static void leaveSoon(void)
{
    const unsigned seen = events;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        if (seen != events) return;
        // Let any queued panel notification win over boot reconciliation.
        if (!modeEvent) systemChanged();
        if ((curveError == EAGAIN || lampError == EAGAIN) && retries++ < 60) {
            if (curveError == EAGAIN) curveError = acerGPUApply();
            if (lampError == EAGAIN) lampError = restoreLamp();
            leaveSoon();
            return;
        }
        exit(curveError ? 1 : 0);
    });
}

int main(void)
{
    // WatchPaths starts the job. While it is alive, catch further writes
    // from existing panels, even when a mode change started the job.
    int fd = acerGPUWatch();
    if (fd >= 0) {
        writes = dispatch_source_create(DISPATCH_SOURCE_TYPE_VNODE, fd, DISPATCH_VNODE_WRITE,
                                        dispatch_get_main_queue());
        if (writes) {
            dispatch_source_set_event_handler(writes, ^{
                ++events;
                curveError = acerGPUApply();
                leaveSoon();
            });
            dispatch_resume(writes);
        } else close(fd);
    }
    xpc_set_event_stream_handler("com.apple.notifyd.matching", dispatch_get_main_queue(), ^(xpc_object_t event) {
        const char *name = xpc_dictionary_get_string(event, XPC_EVENT_KEY_NAME);
        ++events;
        modeEvent = 1;
        if (name && !strcmp(name, "org.x1e.power-mode")) panelChanged();
        else systemChanged();
        leaveSoon();
    });
    curveError = acerGPUApply();
    lampError = restoreLamp();
    leaveSoon();
    dispatch_main();
}
