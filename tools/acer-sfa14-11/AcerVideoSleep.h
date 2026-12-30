// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

// Use the existing Iris engine, queues and clock sequencing. Only the
// two video islands can be collapsed here. Display shares MXC/MMCX.
namespace acer_video {
using namespace x1e_vpu33;

constexpr unsigned kMaxErrors = 3; // then the block stays on
constexpr unsigned kSettleMs = 1000, kRestSettleMs = 20;
constexpr uint32_t kRestMs = 3000; // so long an open decoder has nothing to do, as with a paused video, before the block goes off
struct Stats {
    unsigned entries, exits, busy, errors, reloads;
    uint32_t ctrl, wfi, codec, controller;
    // Changes under the engine's lock only, together with systemSuspended,
    // which the general engine checks before it asks for anything.
    enum Phase { Running, RemoteStopped, Off, Restarting } phase;
    const char *skip;
    int result;
};
static Stats stats;

// Decoders may stay open, an encoder only through a system sleep.
static bool closed(EngineState &engine, bool system)
{
    for (unsigned i = 0; i < kMaxSessions; ++i) {
        auto &s = engine.sess[i];
        if ((s.active && !system) || s.inFlight || s.quarantined) return false;
    }
    for (unsigned i = 0; i < kMaxDecSessions; ++i)
        if (gDecSess[i] && gDecSess[i]->quarantined) return false;
    return true;
}

static bool decoding()
{
    for (unsigned i = 0; i < kMaxDecSessions; ++i)
        if (gDecSess[i] && gDecSess[i]->active) return true;
    return false;
}

static bool drained(EngineState &engine)
{
    const auto *table = reinterpret_cast<volatile X1EHfiQueueTable *>(engine.qctx.base_va);
    if (!table) return false;
    for (unsigned i = X1E_HFI_Q_CMD; i <= X1E_HFI_Q_MSG; ++i)
        if (table->q_hdr[i].read_idx != table->q_hdr[i].write_idx) return false;
    return true;
}

static bool idle(EngineState &engine)
{
    stats.ctrl = engine.vpu.rd32(X1E_VPU_CTRL_STATUS);
    stats.wfi = engine.vpu.rd32(X1E_VPU_TZ_CPU_STATUS);
    return (stats.wfi & 1u) && !(stats.ctrl & X1E_VPU_CTRL_ERR_MASK);
}

static bool prepare(EngineState &engine)
{
    if (!idle(engine)) return false;
    if (stats.ctrl & X1E_VPU_CTRL_PC_READY) return true;
    if (!(stats.ctrl & X1E_VPU_CTRL_IDLE_MSG)) return false;

    uint8_t packet[128] = {};
    X1EHfiBuilder b;
    x1e_hfi_msg_begin(&b, packet, sizeof(packet), 0, engine.hdrId++);
    x1e_hfi_msg_add(&b, X1E_HFI_CMD_POWER_COLLAPSE, X1E_HFI_HOST_FLAG_NONE,
                    X1E_HFI_PAYLOAD_NONE, X1E_HFI_PORT_NONE, engine.pktId++, nullptr, 0);
    if (sendHfiMsgLocked(packet, x1e_hfi_msg_finish(&b))) return false;
    for (unsigned i = 0; i < 20; ++i) {
        IODelay(250);
        if (idle(engine) && (stats.ctrl & X1E_VPU_CTRL_PC_READY)) return true;
    }
    return false;
}

// The firmware keeps its sessions in memory. Take what it still finishes until it has nothing left to do. Nobody can give
// it more while the lock is held, and prepare() then has it store the rest. The pictures wait for the next poll.
static bool settle(EngineState &engine, unsigned limit)
{
    for (unsigned ms = 0, refused = 0; ms < limit && refused < 3; ++ms) {
        (void)drainHfiMsgToMailboxesLocked();
        for (unsigned i = 0; i < kMaxDecSessions; ++i)
            if (gDecSess[i] && gDecSess[i]->active) (void)decPumpOnceLocked(*gDecSess[i], 0u);
        if (drained(engine) && idle(engine) && (stats.ctrl & (X1E_VPU_CTRL_PC_READY | X1E_VPU_CTRL_IDLE_MSG))) {
            if (prepare(engine)) return true;
            ++refused;
        }
        IOSleep(1);
    }
    return false;
}

// SCM BOOT SET_REMOTE_STATE, remote 0 (video).
static int remote(bool resume)
{
    auto r = scmCall4(0x01u, 0x0au, qcom_scm_args(2, QCOM_SCM_VAL, QCOM_SCM_VAL, 0),
                      resume ? 1 : 0, 0, 0, 0);
    return r.x0 ? static_cast<int>(r.x0) : static_cast<int32_t>(r.x1);
}

static int reconnect(EngineState &engine)
{
    if (!bringUpClocksWithFallback()) return -5;
    if (stats.phase != Stats::Restarting) {
        const int rc = remote(true);
        if (rc) return rc;
        stats.phase = Stats::Restarting;
    }
    // The firmware retains the HFI rings. Reconnect, without a new SYS_INIT.
    int err = triggerCtrlInitLocked();
#if X1E_POWER_LAB
    if (gX1ELabKnob[4] == 2u) { gX1ELabKnob[4] = 0; err = -110; }
#endif
    if (err) return err;
    engine.fwBooted = engine.sysReady = true;
    engine.lastErr = 0;
    engine.stage = 20;
    engine.systemSuspended = engine.idleOff = false;
    strlcpy(engine.detail, "READY after wake", sizeof(engine.detail));
    stats.phase = Stats::Running;
    if (stats.exits != stats.entries) ++stats.exits; // Exclude partial entry rollbacks.
    return 0;
}

static int restore(EngineState &engine)
{
    const int rc = reconnect(engine);
    if (!rc || !engine.clocksUp) return rc; // without clocks there is nothing to talk to, the next session tries again
    IOLog("[x1e-vpu33] the firmware does not come back, rc=%d, loading it again\n", rc);
    engine.systemSuspended = engine.idleOff = false;
    stats.phase = Stats::Running;
    ++stats.reloads;
    if (stats.exits != stats.entries) ++stats.exits;
    // If this fails as well, the next session starts the block from nothing, like the first one after boot.
    return resetVpuHardwareLocked(true);
}

static void failed(const char *what, int rc)
{
    if (++stats.errors <= kMaxErrors)
        IOLog("[x1e-vpu33] %s failed, rc=%d, %u since boot%s\n", what, rc, stats.errors,
              stats.errors == kMaxErrors ? ", the block stays on from now on" : "");
}

// Without work the block just goes off. Before a system sleep it has to, with whatever is open.
static int suspend(EngineState &engine, bool system)
{
    if (stats.errors >= kMaxErrors || !engine.sysReady || !engine.fwAuthed || !engine.fwBooted ||
        !engine.ctrlInited || !engine.ucMapped || !engine.clocksUp ||
        engine.sysErrCode || !engine.vpu.va) {
        stats.skip = "state";
        return 0;
    }
    if (!closed(engine, system)) {
        stats.skip = "session";
        return 0;
    }
    if (!settle(engine, system ? kSettleMs : kRestSettleMs)) {
        stats.skip = "firmware";
        return 0;
    }
    const int rc = remote(false);
    if (rc) return rc;
    stats.phase = Stats::RemoteStopped;
    engine.systemSuspended = true;
    engine.sysReady = false;
    const bool off = powerOffVpuLocked(&stats.controller, &stats.codec);
    engine.clocksUp = engine.ctrlInited = engine.fwBooted = false;
    engine.mvs0Mhz = 0;
    if (!off) {
        const int recover = restore(engine);
        return recover ? recover : -5;
    }
    stats.phase = Stats::Off;
    ++stats.entries;
    return 0;
}

// Without work the block uses the same path. The next request pays for the restore.
static thread_call_t idleCall;
static unsigned resumeMs;

static bool systemSleeping()
{
    auto *shared = x1ePlatformShared();
    return shared && __atomic_load_n(&shared->systemSleeping, __ATOMIC_ACQUIRE);
}

static uint32_t idleMs() { return __atomic_load_n(&gVideoIdleMs, __ATOMIC_RELAXED); }

static void idleArm(uint32_t ms)
{
    if (!idleCall || !ms) return;
    uint64_t deadline = 0;
    clock_interval_to_deadline(ms, kMillisecondScale, &deadline);
    thread_call_enter_delayed(idleCall, deadline);
}

static void idleOff(thread_call_param_t, thread_call_param_t)
{
    auto *p = __atomic_load_n(&gVpuPtr, __ATOMIC_ACQUIRE);
    if (!p || !p->lock || systemSleeping()) return;
    const uint32_t ms = idleMs();
    if (!IOLockTryLock(p->lock)) {
        idleArm(ms);
        return;
    }
    if (stats.phase == Stats::Running && ms) {
        const bool open = decoding();
        const uint32_t rest = open && ms < kRestMs ? kRestMs : ms;
        const uint64_t used = (nowUs() - p->usedUs) / 1000u;
        if (used >= rest) {
            stats.skip = nullptr;
            stats.result = suspend(*p, false);
            if (stats.result) failed("power off", stats.result);
        }
        if (stats.phase != Stats::Running) {
            strlcpy(p->detail, "OFF until there is work", sizeof(p->detail));
            p->idleOff = true;
        } else if (open || used < rest) { // otherwise the next close arms this again
            idleArm(used < rest ? static_cast<uint32_t>(rest - used) : rest);
        }
    }
    IOLockUnlock(p->lock);
}

// Both run under the engine lock.
static void idleNote()
{
    if (!idleCall && gX1EDisplay && gX1EDisplay->getProperty("AcerPanel"))
        idleCall = thread_call_allocate(idleOff, nullptr);
    idleArm(idleMs());
}

static int idleResume(EngineState &engine)
{
    uint64_t start = 0, end = 0, ns = 0;
    clock_get_uptime(&start);
    const int rc = restore(engine);
    clock_get_uptime(&end);
    absolutetime_to_nanoseconds(end - start, &ns);
    resumeMs = static_cast<unsigned>(ns / 1000000u);
    if (rc) failed("power on", rc);
    if (engine.systemSuspended) dropSessionsLocked(); // no clocks, the next session tries again
    idleArm(idleMs());
    return rc;
}

// If the block stayed up through the sleep, restore() does not run and nobody repeats the MM1 vote.
// The wake set of the RSC may have replaced it with the lower one of the boot chain.
static void voteAgain()
{
    auto *p = __atomic_load_n(&gVpuPtr, __ATOMIC_ACQUIRE);
    if (!p || !p->lock) return;
    IOLockLock(p->lock);
    if (p->clocksUp) (void)voteRpmhVideoRails(true);
    IOLockUnlock(p->lock);
}

static const bool idleHooks = (gIdleResume = idleResume, gIdleNote = idleNote, true);
}

static void acerVideoStandby(bool enter)
{
    auto &s = acer_video::stats;
    using Stats = acer_video::Stats;
    if (enter && acer_video::idleCall) thread_call_cancel_wait(acer_video::idleCall);
    if (!enter && s.phase == Stats::Running && acer_video::systemSleeping()) acer_video::voteAgain();
    if (enter) x1e_sleep_keep_buses(kKeepForVideo, false);
    if (enter && (!gX1EDisplay || !gX1EDisplay->getProperty("AcerPanel") || !x1e_sleep_enabled())) return;
    auto *p = __atomic_load_n(&x1e_vpu33::gVpuPtr, __ATOMIC_ACQUIRE);
    if (!p || !p->lock) return;
    IOLockLock(p->lock);
    p->systemAsleep = enter; // from here on whoever finds the block off waits for the wake-up
    const bool on = s.phase == Stats::Running, change = enter ? on : !on && !p->idleOff; // without work it stays off
    if (change) {
        s.skip = nullptr;
        if (enter) s.ctrl = s.wfi = s.codec = s.controller = 0;
        s.result = enter ? acer_video::suspend(*p, true) : acer_video::restore(*p);
        if (enter) x1e_sleep_keep_buses(kKeepForVideo, p->clocksUp); // without the core supply it would forget everything
        if (!enter && p->systemSuspended) { // no clocks. The open sessions are lost, the next one tries again.
            x1e_vpu33::dropSessionsLocked();
            p->idleOff = true;
        }
    }
    if (!enter) {
        IOLockWakeup(p->lock, &p->systemSuspended, false);
        if (s.phase == Stats::Running) acer_video::idleArm(acer_video::idleMs());
    }
    IOLockUnlock(p->lock);
    if (!change) return;
    if (s.skip) ++s.busy;
    if (s.result) acer_video::failed(enter ? "system sleep" : "system wake", s.result);
    if (!gX1EDisplay) return;
    char buf[220];
    snprintf(buf, sizeof(buf),
             "pending=%u entries=%u exits=%u busy=%u errors=%u reloads=%u rc=%d skip=%s ctrl=%#x wfi=%#x codec=%#x controller=%#x resumeMs=%u",
             s.phase != Stats::Running, s.entries, s.exits, s.busy, s.errors, s.reloads, s.result,
             s.skip ? s.skip : "-", s.ctrl, s.wfi, s.codec, s.controller, acer_video::resumeMs);
    gX1EDisplay->setProperty("AcerVideoSleep", buf);
}
