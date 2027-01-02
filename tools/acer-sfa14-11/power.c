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
#include <IOKit/IOKitLib.h>
#include <os/log.h>
#include "helper/Power.h"

static const char driverKey[] = "debug.x1e_power_mode"; // 1 normal, 2 power saving
static dispatch_queue_t powerQueue;
static dispatch_source_t lampTimer;
static int saved = -1;
static int lampError, curveError;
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
static int panelChanged(void)
{
    extern char **environ;
    const int low = systemLow(), mode = driverMode();
    if (low < 0 || (mode != 1 && mode != 2)) return EIO;
    if (low == (mode == 2)) return 0;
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
    if (systemLow() == (mode == 2)) return 0;
    expected = -1;
    systemChanged();
    return EIO;
}

static int restoreLamp(void)
{
    int value = acerSavedLamp();
    if (value < 0) return 0;
    // A service restart must not undo Fn+Space. The driver restores once.
    if (!sysctlbyname("debug.acer_keylight_boot", NULL, NULL, &value, sizeof(value))) return 0;
    // The lid interface is registered after the lamp on this board.
    // A working lid with no lamp control denotes an earlier kernel.
    int lid;
    size_t size = sizeof(lid);
    if (errno == ENOENT && !sysctlbyname("debug.x1e_lid_open", &lid, &size, NULL, 0)) return 0;
    return EAGAIN;
}

static int integer(const char *key) {
    int value = -1;
    size_t n = sizeof(value);
    return sysctlbyname(key, &value, &n, NULL, 0) || n != sizeof(value) ? -1 : value;
}

// On older Acer drivers a late PWM ramp overwrites the compositor's wake
// request with the final dimming frame. Replay only this mismatch and only
// after the internal panel is lit. New drivers queue the request themselves.
static int backlightValue(CFDictionaryRef diag, CFStringRef key) {
    CFNumberRef value = CFDictionaryGetValue(diag, key);
    int number = -1;
    return value && CFGetTypeID(value) == CFNumberGetTypeID() &&
           CFNumberGetValue(value, kCFNumberIntType, &number) ? number : -1;
}

static void restoreWakeBrightness(void) {
    if (integer("debug.x1e_brightness") != 1) return;
    io_service_t light = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("X1EBacklight"));
    if (!light) return;
    CFDictionaryRef diag = IORegistryEntryCreateCFProperty(light, CFSTR("X1EBacklightDiag"), kCFAllocatorDefault, 0);
    if (diag && CFGetTypeID(diag) == CFDictionaryGetTypeID() &&
        !CFDictionaryContainsKey(diag, CFSTR("ReplaysWakeRequests"))) {
        const int level = backlightValue(diag, CFSTR("Level"));
        const int nits = backlightValue(diag, CFSTR("LastNitsQ16"));
        if ((level == 20 || level == 21) && nits > (5 << 16) && nits <= (500 << 16) &&
            backlightValue(diag, CFSTR("MaxRaw")) == 2047) {
            IORegistryEntrySetCFProperty(light, CFSTR("brightness-nits"),
                                         CFDictionaryGetValue(diag, CFSTR("LastNitsQ16")));
        }
    }
    if (diag) CFRelease(diag);
    IOObjectRelease(light);
}

static const char lampKey[] = "debug.acer_keylight";

static int rememberLamp(int on)
{
    if (on == saved) return 0;
    if (on != 0 && on != 1) return EINVAL;
    int fd = acerLampFile(O_WRONLY);
    if (fd < 0) return errno;
    char c = '0' + on;
    int rc = write(fd, &c, 1) == 1 ? 0 : EIO;
    close(fd);
    if (!rc) saved = on;
    return rc;
}

int acerLampRequest(int value)
{
    if (value != 0 && value != 1) return EINVAL;
    if (sysctlbyname(lampKey, NULL, NULL, &value, sizeof(value))) return errno;
    lampError = 0; // a user choice takes precedence over a pending restore
    return rememberLamp(value);
}

// Whether F1 to F12 act as their symbols. The file holds 0 or 1, and may have a second line for the driver's table of keys.
static const char topRowKey[] = "debug.x1e_top_row", topRowFile[] = "/Library/Preferences/org.x1e.toprow";

static int restoreTopRow(void)
{
    int fd = open(topRowFile, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return 0;
    char text[96] = {0};
    struct stat st;
    const ssize_t n = fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid ? -1 : read(fd, text, sizeof(text) - 1);
    close(fd);
    int swapped = text[0] - '0';
    if (n < 1 || (swapped != 0 && swapped != 1)) return 0;
    if (sysctlbyname(topRowKey, NULL, NULL, &swapped, sizeof(swapped))) return errno == ENOENT ? 0 : errno;
    char *map = text[1] == '\n' ? text + 2 : NULL;
    if (map) map[strcspn(map, "\n")] = 0;
    return map && *map && sysctlbyname("debug.x1e_top_row_map", NULL, NULL, map, strlen(map)) ? errno : 0;
}

int acerTopRowRequest(int swapped)
{
    if (swapped != 0 && swapped != 1) return EINVAL;
    if (sysctlbyname(topRowKey, NULL, NULL, &swapped, sizeof(swapped))) return errno;
    int fd = open(topRowFile, O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0644);
    if (fd < 0) return errno;
    const char c = '0' + swapped; // keeps a second line
    const int rc = pwrite(fd, &c, 1, 0) == 1 ? 0 : EIO;
    close(fd);
    return rc;
}

// Whether the processor clock follows each thread across cores, or looks at the cores alone as before.
static const char threadClockKey[] = "debug.x1e_cpufreq_thread", threadClockFile[] = "/Library/Preferences/org.x1e.threadclock";

static int restoreThreadClock(void)
{
    int fd = open(threadClockFile, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return 0;
    char c = 0;
    struct stat st;
    const ssize_t n = fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid ? -1 : read(fd, &c, 1);
    close(fd);
    const int on = c - '0';
    if (n != 1 || (on != 0 && on != 1)) return 0;
    return sysctlbyname(threadClockKey, NULL, NULL, (void *)&on, sizeof(on)) && errno != ENOENT ? errno : 0;
}

int acerThreadClockRequest(int on)
{
    if (on != 0 && on != 1) return EINVAL;
    if (sysctlbyname(threadClockKey, NULL, NULL, &on, sizeof(on))) return errno;
    int fd = open(threadClockFile, O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0644);
    if (fd < 0) return errno;
    const char c = '0' + on;
    const int rc = pwrite(fd, &c, 1, 0) == 1 ? 0 : EIO;
    close(fd);
    return rc;
}

int acerModeRequest(int mode)
{
    if (mode != 1 && mode != 2) return EINVAL;
    if (sysctlbyname(driverKey, NULL, NULL, &mode, sizeof(mode))) return errno;
    if (driverMode() != mode) return EIO;
    return panelChanged();
}

int acerCurveRequest(int curve, int live, int startup)
{
    if (live && acerGPURead().requested < 0) return ENOTSUP;
    int rc = acerGPUSet(curve, live, startup);
    if (rc || !live) return rc;
    curveError = acerGPUApply();
    return curveError;
}

// Fn+Space switches the EC directly, without a keyboard report. Read only
// the logical state during display sleep, never save its temporary PWM=0.
static void sampleLamp(void)
{
    if (lampError) return;
    int value = integer(lampKey);
    if (value >= 0 && rememberLamp(value)) os_log_error(OS_LOG_DEFAULT, "AcerHelper: saving keyboard light failed");
}

static void displayChanged(void)
{
    // Screen blanking and the driver transition may be a few frames apart.
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 1800 * NSEC_PER_MSEC), powerQueue, ^{
        sampleLamp();
        restoreWakeBrightness();
    });
}

static void restore(unsigned attempt)
{
    if (lampError == EAGAIN) lampError = restoreLamp();
    if (curveError == EAGAIN) curveError = acerGPUApply();
    if (!driverMode() || curveError == EAGAIN || lampError == EAGAIN) {
        if (attempt < 60) {
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), powerQueue, ^{ restore(attempt + 1); });
            return;
        }
    }
    if (lampError || curveError)
        os_log_error(OS_LOG_DEFAULT, "AcerHelper: keyboard restore %d, GPU restore %d", lampError, curveError);
    systemChanged();
    displayChanged();
}

void acerPowerStart(dispatch_queue_t queue)
{
    powerQueue = queue;
    dispatch_async(queue, ^{
        int token;
        notify_register_dispatch("com.apple.system.lowpowermode", &token, queue, ^(int unused) {
            (void)unused;
            systemChanged();
        });
        notify_register_dispatch("com.apple.iokit.hid.displayStatus", &token, queue, ^(int unused) {
            (void)unused;
            displayChanged();
        });
        const int row = restoreTopRow();
        if (row) os_log_error(OS_LOG_DEFAULT, "AcerHelper: top row restore %d", row);
        const int clock = restoreThreadClock();
        if (clock) os_log_error(OS_LOG_DEFAULT, "AcerHelper: thread clock restore %d", clock);
        saved = acerSavedLamp();
        curveError = lampError = EAGAIN;
        restore(0);
        lampTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue);
        const int64_t step = 5 * NSEC_PER_SEC;
        dispatch_source_set_timer(lampTimer, dispatch_time(DISPATCH_TIME_NOW, step), step, NSEC_PER_SEC);
        dispatch_source_set_event_handler(lampTimer, ^{
            if (integer("debug.x1e_brightness") != 0) sampleLamp();
        });
        dispatch_resume(lampTimer);
    });
}
