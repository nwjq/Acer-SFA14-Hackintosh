#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

static unsigned simulatedSleep(unsigned seconds);
static int simulatedDelay(unsigned microseconds);
static int simulatedSysctl(const char *name, void *out, size_t *length, void *in, size_t size);

#define main runDaemon
#define sysctlbyname simulatedSysctl
#define sleep simulatedSleep
#define usleep simulatedDelay
#include "x1e-dp0d.c"
#undef usleep
#undef sleep
#undef sysctlbyname
#undef main

enum Scenario { replug, disconnect, failTraining, failAux, changeDuringTraining, manual, otherOwner, moveCable,
                fastest, noExtension, serviceRestart, stalledUSB, failedRateRestart, failedRateInUse,
                savedLowRate, savedLowRateRestart, bootADSP, bootNoADSP, overcurrentUSB, narrowLink, wakePulse,
                wakePulseLost, asleep, afterSleep, emptyAdapter,
                adapterUnplugged, silent, wakeAfterTimeout, screensOff, screensOffUnplugged, screensOffFirst,
                slowMonitor, unplugDuringTimeout };
static struct {
    enum Scenario scenario;
    int tick, policy, port, changes, armed, heartbeat;
    int starts, releases, probes, attempts, activations, retrains, mode, checks;
    int recoveries, trainingPauses;
} sim;

static unsigned simulatedSleep(unsigned seconds)
{
    assert(seconds == 1);
    if (sim.armed || (sim.scenario == afterSleep && sim.heartbeat == 20)) return 0;
    assert(sim.heartbeat == 0 || sim.scenario == otherOwner);
    ++sim.tick;
    if (sim.scenario == bootADSP && sim.tick == 10) {
        sim.port = 0;
        ++sim.changes;
    }
    if (sim.scenario == bootADSP && sim.tick == 13) {
        sim.port = 6;
        ++sim.changes;
    }
    if (sim.tick == 5) {
        if (sim.scenario == replug) sim.changes += 2;
        if (sim.scenario == disconnect) {
            ++sim.changes;
            sim.port &= 256;
        }
        if (sim.scenario == failedRateInUse) {
            ++sim.changes;
            sim.port |= 512;
        }
    }
    if (sim.scenario == screensOffFirst && sim.tick == 1) sim.port |= 2048;
    if ((sim.scenario == screensOff || sim.scenario == screensOffUnplugged) && sim.tick == 10) sim.port |= 2048;
    if ((sim.scenario == screensOff || sim.scenario == screensOffFirst) && sim.tick == 40) {
        assert(sim.port == (sim.scenario == screensOff ? 1 | 2048 | 4096 : 1 | 2048));
        sim.port &= ~2048;
    }
    if (sim.scenario == screensOffUnplugged && sim.tick == 40) {
        assert(sim.port == (1 | 2048 | 4096));
        sim.port &= ~255;
        ++sim.changes;
    }
    if (sim.scenario == emptyAdapter && sim.tick == 60) sim.port |= 1024;     // a monitor comes
    if (sim.scenario == adapterUnplugged && (sim.tick == 5 || sim.tick == 60)) sim.port |= 1024;     // and goes, and comes
    if ((sim.scenario == wakePulse || sim.scenario == wakePulseLost) && (sim.tick == 5 || sim.tick == 20)) sim.port |= 1024;
    if (sim.scenario == moveCable && (sim.tick == 5 || sim.tick == 10)) {
        sim.port = (sim.port & 256) | (sim.tick == 5 ? 4 : 5);
        sim.changes += 2;
    }
    if (sim.scenario == wakeAfterTimeout && sim.tick == 250) {
        assert(sim.starts == 6 && sim.port == 1 && !sim.activations);
        ++sim.changes;  // system wake, same plug and HPD
    }
    if (sim.tick == (sim.scenario == silent || sim.scenario == wakeAfterTimeout ? 2000 : 100)) stopping = 1;
    return 0;
}

static int simulatedDelay(unsigned microseconds)
{
    assert((sim.armed || sim.scenario == afterSleep) && sim.heartbeat == 20 && microseconds > 0);
    if (microseconds == 200000) ++sim.trainingPauses;
    return 0;
}

static int simulatedSysctl(const char *name, void *out, size_t *length, void *in, size_t size)
{
    if (!strcmp(name, "debug.x1e_dp0_status")) {
        if (sim.scenario != narrowLink) return -1;
        strlcpy(out, "2560x1600@119.999Hz pclk=549980kHz", *length);
        return 0;
    }
    if (!strcmp(name, touchKey) || !strcmp(name, "debug.x1e_boot_wdog") || !strcmp(name, adspKey)) {
        if (!strcmp(name, touchKey)) *(int *)out = 2;
        else if (!strcmp(name, adspKey)) *(int *)out = sim.scenario == bootADSP && sim.tick >= 10 ? 12 : 0;
        else *(int *)out = sim.scenario == bootADSP || sim.scenario == bootNoADSP;
        return 0;
    }
    if (!strcmp(name, usbKey)) {
        if (in) {
            assert(sim.scenario == stalledUSB && sim.heartbeat == 20 && sim.armed);
            assert(sim.activations == 1 && sim.port == 257);
            ++sim.recoveries;
        } else {
            *(int *)out = sim.scenario == stalledUSB ? 0xe0206e1 :
                          sim.scenario == overcurrentUSB ? 0xe1206e1 : 0xe000e03;
        }
        return 0;
    }
    if (!strcmp(name, "debug.x1e_dp0_ctrl")) {
        assert(in && size == sizeof(int) && (*(int *)in == 21 || ((sim.armed || sim.scenario == afterSleep) && sim.heartbeat == 20)));
        switch (*(int *)in) {
        case 21:
            assert((sim.port & 1280) == 1280);
            ++sim.checks;
            if (sim.scenario == wakePulseLost) { errno = EIO; return -1; }
            if (sim.scenario == adapterUnplugged) { errno = ENXIO; return -1; }
            sim.port &= ~1024;
            break;
        case 2:
            if (sim.scenario == bootADSP) assert(sim.tick >= 14 && sim.port == 6);
            if (sim.scenario == bootNoADSP) assert(sim.tick > 16 && sim.tick < 22);
            ++sim.starts;
            break;
        case 3:
            ++sim.probes;
            if (sim.scenario == failAux || sim.scenario == silent || (sim.scenario == wakeAfterTimeout && sim.tick < 250) ||
                (sim.scenario == slowMonitor && sim.probes <= 15)) { errno = EIO; return -1; }
            sim.port &= ~1024;
            if ((sim.scenario == emptyAdapter && sim.tick < 60) ||
                (sim.scenario == adapterUnplugged && sim.tick >= 5 && sim.tick < 60)) { errno = ENXIO; return -1; }
            break;
        case 4:
            ++sim.attempts;
            if (sim.scenario == unplugDuringTimeout) {
                sim.port = 0;
                ++sim.changes;
                errno = ETIMEDOUT;
                return -1;
            }
            if (sim.scenario == failTraining) { errno = EIO; return -1; }
            if (sim.scenario == asleep && sim.attempts < 9) {
                assert(sim.trainingPauses == sim.attempts - 1);
                errno = ETIMEDOUT;
                return -1;
            }
            if (sim.scenario == changeDuringTraining && sim.attempts == 1) sim.changes += 2;
            break;
        case 5:
            ++sim.retrains;
            break;
        case 18:
            if (sim.scenario == noExtension) { errno = EINVAL; return -1; }
            sim.mode = 18;
            break;
        case 16:
        case 17:
            sim.mode = *(int *)in;
            break;
        case 13:
            assert(sim.mode && (sim.port & ~4096) >= 1 && (sim.port & ~4096) <= 6);
            if (sim.scenario == moveCable) {
                const int expected[] = {1, 4, 5};
                assert(sim.activations < 3 && sim.port == expected[sim.activations]);
                assert(sim.releases == sim.activations);
            }
            ++sim.activations;
            sim.port = (sim.port & ~4096) | 256;
            if (sim.scenario == savedLowRate) sim.mode = 16;
            break;
        case 22:
            assert(sim.port & 256);
            sim.port = (sim.port & (255 | 2048)) | 4096;
            sim.mode = 0;
            break;
        case 14:
            sim.port &= 255 | 2048;
            sim.mode = 0;
            break;
        case 19:
            assert(!(sim.port & 256));
            ++sim.releases;
            break;
        default:
            assert(false);
        }
        return 0;
    }
    int *slot = NULL;
    if (!strcmp(name, autoKey)) slot = &sim.policy;
    if (!strcmp(name, portKey)) slot = &sim.port;
    if (!strcmp(name, changesKey)) slot = &sim.changes;
    if (!strcmp(name, heartbeatKey)) slot = &sim.heartbeat;
    if (!strcmp(name, hardwareKey)) slot = &sim.armed;
    assert(slot);
    if (in) {
        assert(size == sizeof(int));
        if (slot == &sim.armed) assert(sim.heartbeat == 20);
        if (slot == &sim.armed && sim.scenario == afterSleep) {
            assert(*(int *)in);     // it is not ours to stop
            errno = EBUSY;
            return -1;
        }
        if (slot == &sim.heartbeat && !*(int *)in) assert(!sim.armed);
        *slot = *(int *)in;
    } else {
        assert(out && *length == sizeof(int));
        *(int *)out = *slot;
    }
    return 0;
}

static void simulate(enum Scenario scenario)
{
    memset(&sim, 0, sizeof(sim));
    sim.scenario = scenario;
    sim.policy = scenario == manual ? 0 : scenario == narrowLink ? 1 : 2;
    sim.heartbeat = scenario == otherOwner ? 135 : 0;
    sim.port = 1;
    if (scenario == fastest || scenario == noExtension || scenario == stalledUSB || scenario == overcurrentUSB ||
        scenario == bootADSP || scenario == bootNoADSP ||
        scenario == failedRateInUse || scenario == failedRateRestart ||
        scenario == savedLowRate || scenario == savedLowRateRestart) sim.policy = 3;
    if (scenario == serviceRestart) {
        sim.policy = 0;
        sim.port = 257;
    }
    if (scenario == failedRateRestart || scenario == savedLowRateRestart) {
        sim.port = 257 | (scenario == failedRateRestart ? 512 : 0);
        sim.changes = 4;
        sim.mode = 16;
    }
    stopping = 0;
    assert(runDaemon() == 0);
    assert(!sim.armed && sim.heartbeat == (scenario == otherOwner ? 135 : 0));
}

int main(void)
{
    simulate(replug);
    assert(sim.starts == 2 && sim.releases == 1 && sim.activations == 2 && sim.mode == 17);
    simulate(disconnect);
    assert(sim.starts == 1 && sim.releases == 1 && sim.port == 0);
    simulate(failTraining);
    assert(sim.attempts == 10 && sim.retrains == 1 && sim.mode == 16 && sim.activations == 1);
    simulate(failAux);
    assert(sim.starts == 4 && sim.probes == 80 && sim.releases == 4 && !sim.activations);
    simulate(changeDuringTraining);
    assert(sim.starts == 2 && sim.releases == 1 && sim.activations == 1);
    simulate(unplugDuringTimeout);
    assert(sim.attempts == 1 && sim.releases == 1 && !sim.activations);
    simulate(manual);
    assert(!sim.starts);
    simulate(otherOwner);
    assert(!sim.starts);
    simulate(moveCable);
    assert(sim.starts == 3 && sim.releases == 2 && sim.activations == 3 && sim.port == 261);
    simulate(fastest);
    assert(sim.activations == 1 && sim.mode == 18);
    simulate(noExtension);
    assert(sim.activations == 1 && sim.mode == 17);
    simulate(serviceRestart);
    assert(!sim.starts && sim.releases == 1 && sim.port == 1);
    simulate(stalledUSB);
    assert(sim.recoveries == 1 && sim.releases == 0 && sim.activations == 1);
    simulate(savedLowRate);
    assert(sim.starts == 1 && !sim.releases && sim.activations == 1 && sim.mode == 16);
    simulate(savedLowRateRestart);
    assert(!sim.starts && !sim.releases && !sim.activations && sim.mode == 16);
    simulate(failedRateInUse);
    assert(sim.starts == 2 && sim.releases == 1 && sim.activations == 2 && sim.mode == 18);
    simulate(failedRateRestart);
    assert(sim.starts == 1 && sim.releases == 1 && sim.activations == 1 && sim.mode == 18 && sim.port == 257);
    simulate(bootADSP);
    assert(sim.starts == 1 && sim.releases == 0 && sim.activations == 1 && sim.port == 262);
    simulate(bootNoADSP);
    assert(sim.starts == 1 && sim.activations == 1);
    simulate(overcurrentUSB);
    assert(sim.recoveries == 0 && sim.activations == 1);
    simulate(narrowLink);       // 2.7 GHz is not tried
    assert(sim.starts == 1 && sim.attempts == 1 && !sim.retrains && sim.activations == 1 && sim.mode == 16);
    simulate(wakePulse);        // the picture stays
    assert(sim.starts == 1 && sim.activations == 1 && !sim.releases && sim.checks == 2 && sim.port == 257);
    simulate(wakePulseLost);    // the link is made again, the port is kept
    assert(sim.starts == 1 && sim.activations == 3 && !sim.releases && sim.checks == 4 && sim.port == 257);
    simulate(asleep);           // it answers in the end, the port is not let go in between
    assert(sim.starts == 1 && sim.probes == 1 && sim.attempts == 9 && !sim.releases && sim.activations == 1);
    assert(sim.trainingPauses == 8 && monitorNotReady(EAGAIN) && !monitorNotReady(EIO));
    simulate(afterSleep);       // the hardware timer is taken
    assert(sim.starts == 1 && sim.activations == 1 && !sim.releases);
    simulate(emptyAdapter);     // looked at a few times, not started, and used as soon as a monitor is there
    assert(sim.activations == 1 && sim.probes == sim.starts && sim.starts <= 6 && !sim.checks && sim.port == 257);
    simulate(adapterUnplugged);
    assert(sim.activations == 2 && sim.checks == 1 && sim.port == 257);
    simulate(silent);           // left alone in the end
    assert(sim.starts == 6 && !sim.activations);
    simulate(wakeAfterTimeout);
    assert(sim.starts == 7 && sim.activations == 1 && sim.port == 257);
    simulate(screensOff);           // it sleeps and comes back, the port is kept
    assert(sim.starts == 1 && sim.activations == 2 && !sim.releases && sim.port == 257);
    simulate(screensOffUnplugged);
    assert(sim.starts == 1 && sim.activations == 1 && sim.releases == 1 && sim.port == 2048);
    simulate(screensOffFirst);      // nobody looks yet
    assert(sim.starts == 1 && sim.activations == 1 && sim.port == 257);
    simulate(slowMonitor);          // used as soon as it can be read, at the rate it needs
    assert(sim.starts == 1 && sim.probes == 16 && sim.attempts == 1 && !sim.retrains && sim.activations == 1 && !sim.releases);
    puts("test_dp0d: ALL_PASSED");
    return 0;
}
