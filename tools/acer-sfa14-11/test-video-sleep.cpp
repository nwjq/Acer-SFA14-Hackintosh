// SPDX-License-Identifier: BSD-2-Clause-Patent
// clang -c ../stage1-kc/native-video/X1EVpu33Hfi.c -o /tmp/hfi.o
// clang++ -std=c++17 test-video-sleep.cpp /tmp/hfi.o -o /tmp/video && /tmp/video
#include "../stage1-kc/native-video/X1EVpu33Hfi.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>

namespace x1e_vpu33 {
constexpr int kMaxSessions = 2, kMaxDecSessions = 2;
struct Session { bool active, inFlight, quarantined; };
Session *gDecSess[kMaxDecSessions];
struct EngineState {
    Session sess[kMaxSessions];
    X1EHfiQueueCtx qctx;
    bool sysReady, fwAuthed, fwBooted, ctrlInited, ucMapped, clocksUp, systemSuspended, idleOff, systemAsleep;
    uint64_t usedUs;
    int sysErrCode, stage, lastErr;
    unsigned hdrId, pktId, mvs0Mhz;
    char detail[64];
    bool *lock;
    struct {
        unsigned ctrl, wfi;
        bool va;
        unsigned rd32(unsigned reg) { return reg == X1E_VPU_CTRL_STATUS ? ctrl : wfi; }
    } vpu;
} engine, *gVpuPtr = &engine;

std::string steps;
char fail;
uint64_t us; // the time
uint64_t nowUs() { return us; }
int sendHfiMsgLocked(uint8_t *buf, unsigned n)
{
    steps += 'p';
    X1EHfiMsgHeader h;
    X1EHfiPacket pkt;
    assert(n == sizeof(h) + sizeof(pkt));
    memcpy(&h, buf, sizeof(h));
    memcpy(&pkt, buf + sizeof(h), sizeof(pkt));
    assert(!h.session_id && h.num_packets == 1 && pkt.type == X1E_HFI_CMD_POWER_COLLAPSE);
    if (fail != 'p') engine.vpu.ctrl = X1E_VPU_CTRL_PC_READY | 1;
    return 0;
}
bool powerOffVpuLocked(unsigned *, unsigned *) { steps += 'o'; return fail != 'o'; }
char lateFail;
bool bringUpClocksWithFallback() {
    if (!engine.clocksUp) steps += 'c';
    return engine.clocksUp = fail != 'c' && lateFail != 'c';
}
bool voteRpmhVideoRails(bool on) { assert(on && *engine.lock); steps += 'v'; return true; }
int pictures; // that the firmware still has to finish
int drainHfiMsgToMailboxesLocked() { return 0; }
int decPumpOnceLocked(Session &s, unsigned)
{
    assert(s.active && *engine.lock);
    if (pictures && !--pictures) engine.vpu.ctrl |= X1E_VPU_CTRL_IDLE_MSG;
    return 0;
}
void dropSessionsLocked()
{
    assert(*engine.lock);
    steps += 'D';
    for (auto &s : engine.sess) s = {};
    for (auto *s : gDecSess) if (s) *s = {};
}
int triggerCtrlInitLocked()
{
    steps += 'i';
    if (fail == 'i') return -110;
    engine.ctrlInited = true;
    return 0;
}
bool reloadFails;
int resetVpuHardwareLocked(bool force)
{
    assert(force && engine.clocksUp && *engine.lock);
    steps += 'R';
    engine.sysReady = engine.fwAuthed = engine.fwBooted = engine.ctrlInited = engine.clocksUp = !reloadFails;
    return reloadFails ? -5 : 0;
}
int (*gIdleResume)(EngineState &);
void (*gIdleNote)();
unsigned gVideoIdleMs = 3000;
}

using namespace x1e_vpu33;
enum { QCOM_SCM_VAL };
unsigned qcom_scm_args(int, int, int, int) { return 2; }
struct Result { int x0, x1; };
Result scmCall4(int service, int call, int args, int on, int id, int, int) {
    assert(service == 1 && call == 10 && args == 2 && id == 0);
    steps += on ? 'r' : 's';
    return {0, steps.back() == fail ? -2 : 0};
}
bool x1e_sleep_enabled() { return true; }
void IODelay(unsigned) {}
void IOSleep(unsigned) {}
enum : uint32_t { kKeepForVideo = 4 };
bool kept;
void x1e_sleep_keep_buses(uint32_t who, bool keep) { assert(who == kKeepForVideo); kept = keep; }
void IOLog(const char *, ...) {}
struct Display {
    bool getProperty(const char *) { return true; }
    void setProperty(const char *, const char *) { assert(!*engine.lock); }
} display, *gX1EDisplay = &display;
struct Shared { unsigned systemSleeping; } shared;
unsigned woken;
void IOLockWakeup(bool *p, void *event, bool one) { assert(*p && event == &engine.systemSuspended && !one); ++woken; }
bool IOLockTryLock(bool *p) { if (*p) return false; *p = true; return true; }
void IOLockLock(bool *p) { assert(!*p); *p = true; }
void IOLockUnlock(bool *p) { assert(*p); *p = false; }
Shared *x1ePlatformShared() { return &shared; }
using thread_call_param_t = void *;
using thread_call_t = void (*)(void *, void *);
enum { kMillisecondScale };
unsigned armed, delay;
thread_call_t thread_call_allocate(thread_call_t f, void *) { return f; }
void thread_call_enter_delayed(thread_call_t, uint64_t t) { ++armed; delay = t; }
void thread_call_cancel_wait(thread_call_t) { armed = 0; }
void clock_interval_to_deadline(unsigned ms, int, uint64_t *t) { *t = ms; }
void clock_get_uptime(uint64_t *t) { *t = 1; }
void absolutetime_to_nanoseconds(uint64_t t, uint64_t *ns) { *ns = t; }
#include "AcerVideoSleep.h"

static void testIdle()
{
    auto &s = acer_video::stats;
    X1EHfiQueueTable q = {};
    Session dec = {};
    bool held = false;
    auto fresh = [&] {
        engine = {};
        engine.lock = &held;
        engine.qctx.base_va = reinterpret_cast<uint8_t *>(&q);
        engine.sysReady = engine.fwAuthed = engine.fwBooted = engine.ctrlInited = true;
        engine.ucMapped = engine.clocksUp = true;
        engine.vpu = {X1E_VPU_CTRL_IDLE_MSG | 1, 1, true};
        engine.usedUs = us = 10000000;
        s = {};
        steps.clear();
        fail = 0;
        gDecSess[1] = &dec;
        gIdleNote();
        assert(armed && delay == 3000);
        armed = 0;
        us += 3000000;
    };
    fresh();
    held = true;
    acer_video::idleOff(nullptr, nullptr);
    assert(armed && steps.empty());
    held = false;
    shared.systemSleeping = 1;
    acer_video::idleOff(nullptr, nullptr);
    assert(steps.empty());
    shared.systemSleeping = 0;
    acer_video::idleOff(nullptr, nullptr);
    assert(engine.idleOff && engine.systemSuspended && steps == "pso" && !held);
    acer_video::idleOff(nullptr, nullptr);
    woken = 0;
    acerVideoStandby(true);  // system sleep and wake leave it off, who needs it meanwhile waits
    assert(engine.systemAsleep && !kept && !woken);
    acerVideoStandby(false);
    assert(engine.idleOff && steps == "pso" && !engine.systemAsleep && woken == 1 && !armed);
    held = true;
    fail = 'c'; // no clocks: the next session tries again
    assert(gIdleResume(engine) && engine.idleOff && s.errors == 1);
    fail = 'i'; // no answer: the firmware is loaded again, and the new session goes on
    assert(!gIdleResume(engine) && !engine.idleOff && engine.sysReady && !engine.systemSuspended && s.errors == 1);
    held = false;
    assert(steps == "psocDcriR" && s.exits == 1 && s.reloads == 1);
    fail = 0;
    engine.vpu.ctrl = X1E_VPU_CTRL_IDLE_MSG | 1;
    acer_video::idleOff(nullptr, nullptr); // and may go off again
    assert(engine.idleOff && steps == "psocDcriRpso");
    fail = 'i';
    reloadFails = held = true; // not even that: the next session starts the block from nothing
    assert(gIdleResume(engine) && !engine.idleOff && !engine.sysReady && !engine.systemSuspended && s.errors == 2);
    reloadFails = held = false;
    fresh();
    fail = 'o'; // could not switch off: back in service at once
    acer_video::idleOff(nullptr, nullptr);
    assert(!engine.idleOff && engine.sysReady && s.errors == 1 && steps == "psocri");

    fresh(); // a paused video: its session stays open
    dec.active = true;
    us -= 1000000;
    acer_video::idleOff(nullptr, nullptr); // only two seconds
    assert(!engine.idleOff && steps.empty() && armed == 1 && delay == 1000);
    us += 1000000;
    gVideoIdleMs = 500; // shorter only without one
    us -= 2000000;
    acer_video::idleOff(nullptr, nullptr);
    assert(!engine.idleOff && armed == 2 && delay == 2000);
    dec.active = false;
    acer_video::idleOff(nullptr, nullptr);
    assert(engine.idleOff && armed == 2);
    gVideoIdleMs = 3000;
    fresh();
    dec.active = engine.sess[0].active = true; // not while something is encoded
    acer_video::idleOff(nullptr, nullptr);
    assert(!engine.idleOff && steps.empty() && armed == 1 && delay == 3000);
    engine.sess[0].active = false;
    engine.vpu.ctrl = 1; // nor with pictures to come. The firmware has 20 ms, then the next try.
    pictures = 30;
    acer_video::idleOff(nullptr, nullptr);
    assert(!engine.idleOff && steps.empty() && pictures == 10 && armed == 2 && !held);
    acer_video::idleOff(nullptr, nullptr);
    assert(engine.idleOff && !pictures && steps == "pso" && dec.active && armed == 2 && !engine.sysReady);
    acerVideoStandby(true);
    acerVideoStandby(false);
    assert(engine.idleOff && dec.active && !engine.systemAsleep);
    held = true;
    armed = 0;
    assert(!gIdleResume(engine) && engine.sysReady && !engine.idleOff && dec.active && steps == "psocri");
    assert(armed == 1 && delay == 3000); // for the next pause
    held = false;
    engine.vpu.ctrl = X1E_VPU_CTRL_IDLE_MSG | 1;
    acer_video::idleOff(nullptr, nullptr);
    fail = 'c';
    held = true; // no clocks: the session is lost, its owner gets an error
    assert(gIdleResume(engine) && engine.idleOff && !dec.active && steps == "psocripsocD" && s.errors == 1);
    held = false;
    fresh();
    dec.active = true;
    fail = 'o'; // off only half way, and no clocks to come back with: the next request tries again
    engine.vpu.ctrl = X1E_VPU_CTRL_IDLE_MSG | 1;
    lateFail = 'c';
    acer_video::idleOff(nullptr, nullptr);
    assert(engine.idleOff && engine.systemSuspended && s.phase == acer_video::Stats::RemoteStopped && dec.active && steps == "psoc");
    fail = lateFail = 0;
    held = true;
    assert(!gIdleResume(engine) && engine.sysReady && dec.active && steps == "psoccri");
    held = false;
    fresh(); // awake again after a sleep that left it on: look after it as before
    kept = true;
    engine.vpu.wfi = 0;
    acerVideoStandby(true);
    acerVideoStandby(false);
    assert(!engine.systemSuspended && armed == 1 && s.busy == 1);

    fresh();
    dec.active = engine.sess[0].active = true; // open sessions go to sleep and come back, once the pictures are done
    engine.vpu.ctrl = 1;
    pictures = 5;
    acerVideoStandby(true);
    assert(!pictures && engine.systemSuspended && !kept && steps == "pso" && s.entries == 1);
    woken = 0;
    acerVideoStandby(false);
    assert(!engine.systemSuspended && engine.sysReady && dec.active && engine.sess[0].active && woken == 1);
    assert(steps == "psocri" && !s.errors);
    steps.clear();
    engine.vpu.ctrl = 1; // a firmware that does not get done keeps the supply, and its bus vote is repeated once
    acerVideoStandby(true);
    assert(kept && !engine.systemSuspended && steps.empty() && s.busy == 1 && !held);
    shared.systemSleeping = 1;
    acerVideoStandby(false);
    assert(steps == "v" && !held);
    engine.clocksUp = false;
    acerVideoStandby(false);
    shared.systemSleeping = 0;
    acerVideoStandby(false);
    assert(steps == "v" && !held);
    dec.active = false;
    fresh();
    gVideoIdleMs = 0;
    acer_video::idleOff(nullptr, nullptr);
    gIdleNote();
    assert(!armed && steps.empty());
    gVideoIdleMs = 3000;
}

int main()
{
    testIdle();
    auto &s = acer_video::stats;
    for (char scenario : std::string("0adbefghklmnpsocri")) {
        X1EHfiQueueTable q = {};
        Session dec = {};
        bool held = false;
        engine = {};
        engine.lock = &held;
        engine.qctx.base_va = reinterpret_cast<uint8_t *>(&q);
        engine.sysReady = engine.fwAuthed = engine.fwBooted = engine.ctrlInited = true;
        engine.ucMapped = engine.clocksUp = true;
        engine.vpu = {X1E_VPU_CTRL_IDLE_MSG | 1, 1, true};
        s = {};
        steps.clear();
        fail = scenario;
        gDecSess[1] = &dec;
        switch (scenario) {
            case 'a': engine.sess[1].active = true; break;
            case 'b': engine.sess[0].inFlight = true; break;
            case 'd': dec.active = true; break;
            case 'e': dec.quarantined = true; break;
            case 'f': q.q_hdr[0].write_idx = 2; break;
            case 'g': q.q_hdr[1].read_idx = 1; break;
            case 'h': engine.sysReady = false; break;
            case 'k': engine.vpu.wfi = 0; break;
            case 'l': engine.vpu.ctrl |= 2; break;
            case 'm': engine.qctx.base_va = nullptr; break;
            case 'n': engine.sess[0].quarantined = true; break;
        }
        acerVideoStandby(false);
        acerVideoStandby(true);
        assert(kept == engine.clocksUp);
        if (s.entries) {
            assert(engine.systemSuspended && !engine.sysReady && steps == "pso");
            acerVideoStandby(true);
            acerVideoStandby(false);
            if (scenario == '0' || scenario == 'a' || scenario == 'd') {
                assert(!s.errors && steps == "psocri" && dec.active == (scenario == 'd') && engine.sess[1].active == (scenario == 'a'));
            } else {
                if (scenario == 'c') assert(s.errors == 1 && engine.systemSuspended && engine.idleOff && !s.exits);
                else assert(!s.errors && !engine.systemSuspended && s.reloads == 1);
                fail = 0;
                acerVideoStandby(false);
                if (scenario == 'c') { // the next session starts the block
                    assert(steps == "psocD" && !(held = true, gIdleResume(engine)) && steps == "psocDcri");
                    held = false;
                }
                if (scenario == 'r') assert(steps == "psocrR");
                if (scenario == 'i') assert(steps == "psocriR");
            }
            assert(engine.sysReady && s.entries == 1 && s.exits == 1);
        } else if (scenario == 's' || scenario == 'o') {
            assert(s.errors == 1 && !s.busy && !s.exits);
            assert(steps == (scenario == 's' ? "ps" : "psocri"));
        } else {
            assert(!s.errors && s.busy == 1 && steps == (scenario == 'p' ? "ppp" : ""));
        }
        assert(!held && !engine.systemSuspended);
        const auto before = steps;
        acerVideoStandby(false);
        assert(steps == before);
    }
}
