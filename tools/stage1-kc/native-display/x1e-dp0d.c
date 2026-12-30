#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef sysctlbyname
#include <sys/sysctl.h>
#endif
#include <sys/types.h>
#include <unistd.h>

static const char autoKey[] = "debug.x1e_dp0_auto";
static const char controlKey[] = "debug.x1e_dp0_ctrl";
static const char portKey[] = "debug.x1e_dp0_port";
static const char changesKey[] = "debug.x1e_dp0_changes";
static const char heartbeatKey[] = "debug.x1e_hb_wdog";
static const char hardwareKey[] = "debug.x1e_hw_wdog";
static const char usbKey[] = "debug.x1e_dp_usb";
static const char adspKey[] = "debug.x1e_adsp_pas";
static const char touchKey[] = "debug.x1e_dp_touch";
enum { portActive = 1 << 8, portRateFailed = 1 << 9, portSignalled = 1 << 10, portDark = 1 << 11, portStandby = 1 << 12 };
static volatile sig_atomic_t stopping;

static void stopService(int reason)
{
    (void)reason;
    stopping = 1;
}

static int readValue(const char *name)
{
    int value = -1;
    size_t length = sizeof(value);
    if (sysctlbyname(name, &value, &length, NULL, 0) || length != sizeof(value)) return -1;
    return value;
}

static int failure;     // errno of the last write that failed

static bool writeValue(const char *name, int value)
{
    if (sysctlbyname(name, NULL, NULL, &value, sizeof(value)) == 0) return true;
    failure = errno;
    fprintf(stderr, "%s=%d failed (%s)\n", name, value, strerror(errno));
    return false;
}

static void report(int command)
{
    char status[512] = {0};
    size_t length = sizeof(status);
    if (!sysctlbyname("debug.x1e_dp0_status", status, &length, NULL, 0))
        fprintf(stderr, "dp0 ctrl=%d %.*s\n", command, (int)sizeof(status), status);
}

static bool control(int command)
{
    bool passed = writeValue(controlKey, command);
    report(command);
    return passed;
}

// The pixels of the mode that control 3 has just read, in kHz, or 0.
static unsigned pixelClock(void)
{
    char status[512] = {0};
    size_t length = sizeof(status) - 1;
    const char *clock = sysctlbyname("debug.x1e_dp0_status", status, &length, NULL, 0) ? NULL : strstr(status, "pclk=");
    return clock ? (unsigned)strtoul(clock + 5, NULL, 10) : 0;
}

// Whether four lanes carry them. To train a link only to give it up takes a second.
static bool carries(int rate, unsigned pixels)
{
    const uint64_t lane = rate == 5 ? 2700000 : 5400000;
    return (uint64_t)pixels * 24 <= lane * 4 * 8 / 10;
}

static bool plugged(int orientation, int policy, int changes)
{
    return !stopping && readValue(autoKey) == policy && (readValue(portKey) & 255) == orientation &&
           readValue(changesKey) == changes;
}

// Reads what the monitor can show. One that has just been switched on or woken up says nothing for some seconds, the more so
// behind the HDMI bridge, which answers by itself. Only then is it known which rate it needs.
static bool probe(int attempts, int orientation, int policy, int changes)
{
    int command = 3;
    bool passed = false;
    for (int attempt = 1; attempt <= attempts && !passed; ++attempt) {
        if (attempt > 1) usleep(400000);
        if (!plugged(orientation, policy, changes) || !writeValue(heartbeatKey, 20)) return false;
        passed = !sysctlbyname(controlKey, NULL, NULL, &command, sizeof(command));
        failure = passed ? 0 : errno;
        if (failure == ENXIO) break;    // an adapter without a monitor
        if (passed && attempt > 1) fprintf(stderr, "dp0 monitor read, attempt %d\n", attempt);
    }
    report(command);
    return passed;
}

static bool monitorNotReady(int error)
{
    return error == ETIMEDOUT || error == EAGAIN;
}

// A monitor that sleeps does not answer while it wakes up. That takes it a few seconds, and it goes back to sleep when the
// link is given up before. One that answers while the link does not come up has a poor cable, and there is no use in waiting.
static bool train(int rate, int attempts, int orientation, int policy, int changes)
{
    int refused = 0;
    for (int attempt = 1; attempt <= attempts && refused < 6; ++attempt) {
        if (attempt > 1) usleep(200000);
        if (!plugged(orientation, policy, changes) || !writeValue(heartbeatKey, 20)) return false;
        if (!sysctlbyname(controlKey, NULL, NULL, &rate, sizeof(rate))) {
            fprintf(stderr, "dp0 trained, attempt %d\n", attempt);
            return true;
        }
        if (!monitorNotReady(errno)) ++refused;
    }
    report(rate);
    return false;
}

enum Change { connectPort, connectAgain, wakeDisplay, standbyDisplay, recoverUSB, releasePort };

// Again: the monitor has been in use on this port until now and has only lost the link. Wake: it slept with the screens.
static bool connectDisplay(int orientation, int policy, int changes, enum Change change)
{
    if (!plugged(orientation, policy, changes)) return false;
    if (change == connectAgain) {
        if (!control(14)) return false;
    } else if (change == connectPort) {
        if (!control(2)) return false;
        sleep(1);
        usleep(500000);
    }
    const int rates[] = {4, 4, 4, 5, 4, 5};
    const int modes[] = {18, 17, 17, 16, 16, 16};
    const size_t last = sizeof(rates) / sizeof(rates[0]) - 1;   // here the kernel may still find a smaller mode
    int patience = 40, reads = 20;
    for (size_t index = policy == 3 ? 0 : policy == 2 ? 1 : 3; index <= last; ++index) {
        if (!probe(reads, orientation, policy, changes)) break;
        reads = 3;
        if (index < last && !carries(rates[index], pixelClock())) continue;
        usleep(250000);
        const bool trained = train(rates[index], patience, orientation, policy, changes);
        patience = 4;
        if (trained && plugged(orientation, policy, changes) &&
            control(modes[index]) && plugged(orientation, policy, changes) && control(13) &&
            plugged(orientation, policy, changes))
            return true;
        if (!control(14)) break;
        usleep(600000);
    }
    return false;
}

static bool guardedChange(int orientation, int policy, int changes, enum Change change)
{
    if (readValue(heartbeatKey) != 0 || readValue(hardwareKey) != 0) return false;
    if (!writeValue(heartbeatKey, 20)) return false;
    // For three minutes after a sleep the kernel has the hardware timer itself and feeds it. That guards this as well.
    int value = 1;
    const bool armed = sysctlbyname(hardwareKey, NULL, NULL, &value, sizeof(value)) == 0;
    const bool guarded = armed ? readValue(hardwareKey) == 1 : errno == EBUSY;
    bool passed = false;
    if (!guarded) fprintf(stderr, "%s not armed\n", hardwareKey);
    if (guarded) {
        if (change == recoverUSB) {
            passed = plugged(orientation, policy, changes) && writeValue(usbKey, 1);
            fprintf(stderr, "USB2 display port recovery %s\n", passed ? "requested" : "not completed");
        } else if (change == standbyDisplay) {
            passed = control(22);
        } else if (change != releasePort && connectDisplay(orientation, policy, changes, change)) {
            passed = true;
        } else {
            bool released = control(14) && control(19);
            passed = change == releasePort && released;
        }
    }
    if (armed && (!writeValue(hardwareKey, 0) || readValue(hardwareKey) != 0)) {
        fprintf(stderr, "dp0 cannot disarm hardware timer, leaving heartbeat armed\n");
        return false;
    }
    if (!writeValue(heartbeatKey, 0)) return false;
    return passed;
}

int main(void)
{
    signal(SIGINT, stopService);
    signal(SIGTERM, stopService);
    int candidate = 0, connected = 0, failures = 0, delay = 0;
    int candidateChanges = -1, connectedChanges = -1;
    int pollCount = 0, recoveries = 0, lost = 0, dark = 0;
    bool managed = false;
    int bootWait = 0;
    bool waitForADSP = readValue(touchKey) == 2 && readValue("debug.x1e_boot_wdog") == 1;
    while (!stopping) {
        sleep(1);
        int policy = readValue(autoKey);
        if (policy < 0) continue;
        int changes = readValue(changesKey);
        int port = readValue(portKey);
        if (port < 0) continue;
        if (waitForADSP) {
            const int stage = readValue(adspKey);
            if (!(port & portActive) && stage >= 0 && stage < 12 && ++bootWait <= 16) continue;
            waitForADSP = false;
            if (bootWait && !(port & portActive)) continue;
        }
        int orientation = policy ? port & 255 : 0;
        int request = orientation ? (policy << 8) | orientation : 0;
        if (request != candidate || changes != candidateChanges) {
            candidate = request;
            candidateChanges = changes;
            failures = delay = 0;
            pollCount = recoveries = lost = 0;
            continue;
        }
        dark = port & portDark ? dark + 1 : 0;
        if ((port & portStandby) && (!request || changes != connectedChanges)) {
            // Unplugged, or another one plugged in, while the screens were off.
            if (guardedChange(0, policy, changes, releasePort)) {
                managed = false;
                connected = 0;
            }
        } else if (port & portActive) {
            const bool failedRate = (port & portRateFailed) != 0;
            if (!managed && !failedRate) {
                connected = request;
                connectedChanges = changes;
                managed = true;
            }
            if (failedRate || !request || request != connected || changes != connectedChanges) {
                if (guardedChange(0, policy, changes, releasePort)) {
                    managed = false;
                    connected = 0;
                }
            } else if (dark) {
                // The screens are off. The monitor sleeps as well then, and the system keeps it in its place.
                if (dark >= 3) guardedChange(orientation, policy, changes, standbyDisplay);
            } else if (port & portSignalled) {
                // It lowered HPD for a moment, as monitors do when they wake up. Only if its receiver let go of the link as
                // well, and does not find it again, or if it is another monitor, the link has to be made anew.
                lost = control(21) ? 0 : lost + 1;
                if (lost && failure == ENXIO) {     // unplugged behind its adapter
                    lost = 0;
                    if (guardedChange(0, policy, changes, releasePort)) {
                        managed = false;
                        connected = 0;
                    }
                } else if (lost >= (monitorNotReady(failure) ? 5 : 2)) {
                    lost = 0;
                    managed = guardedChange(orientation, policy, changes, connectAgain);
                    if (!managed) connected = 0;
                }
            } else if (recoveries == 0 && policy == 3 && pollCount < 20) {
                ++pollCount;
                const int state = readValue(usbKey);
                if (pollCount >= 5 && state > 0 && (state & 0x1203fb) == 0x202e1 &&
                    readValue(heartbeatKey) == 0 && readValue(hardwareKey) == 0) {
                    ++recoveries;
                    guardedChange(orientation, policy, changes, recoverUSB);
                }
            }
        } else if (request && !dark) {
            // What it signals is a reason to try again. Without one, a monitor that does not answer or has no use for us is
            // left alone after a few minutes.
            if (port & portSignalled) failures = delay = 0;
            if (failures >= 6) continue;
            if (delay > 0) {
                --delay;
                continue;
            }
            if (readValue(heartbeatKey) != 0 || readValue(hardwareKey) != 0) continue;
            managed = guardedChange(orientation, policy, changes, port & portStandby ? wakeDisplay : connectPort);
            connected = managed ? request : 0;
            connectedChanges = changes;
            if (managed) failures = 0;
            else delay = ++failures == 1 ? 2 : failures == 2 ? 5 : failures == 3 ? 30 : 60;
        }
    }
    return 0;
}
