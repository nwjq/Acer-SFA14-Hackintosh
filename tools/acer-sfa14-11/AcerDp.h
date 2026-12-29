// SPDX-License-Identifier: MIT
#pragma once
#include "X1ETypecDp.h"
#include "X1EUcsi.h"

namespace acer_dp {
static inline bool arcIdentity(const uint8_t *edid, unsigned length) {
    return length >= 128 && edid[8] == 0x4a && edid[9] == 0x8b && edid[10] == 0x46 && edid[11] == 0x7f;
}

// DDC/CI over DP AUX. Only VCP 0x10 (luminance) is exposed.
static inline uint8_t ddcXor(uint8_t seed, const uint8_t *p, unsigned n) {
    while (n--) seed ^= *p++;
    return seed;
}
static inline bool parseLuminance(const uint8_t *p, unsigned n, unsigned &cur, unsigned &maxValue) {
    if (n != 11 || p[0] != 0x6e || p[1] != 0x88 || p[2] != 2 || p[3] || p[4] != 0x10 ||
        p[5] || ddcXor(0x50, p, n)) return false;
    unsigned m = (unsigned(p[6]) << 8) | p[7];
    unsigned v = (unsigned(p[8]) << 8) | p[9];
    if (!m || v > m) return false;
    maxValue = m;
    cur = v;
    return true;
}

#ifdef KERNEL
static inline int arcLuminance(int &level, bool set, const x1e_typec_dp::DpConnectors &ports) {
    using namespace x1e_typec_dp;
    auto *st = __atomic_load_n(&gDp0State, __ATOMIC_ACQUIRE);
    if (!st || !st->lock) return ENODEV;
    IOLockLock(st->lock);
    auto connected = [&]() {
        return st->pipeActive && !st->standby && st->portIndex == 0 && ports.candidate() == 0 &&
            st->generation == ports.changes() && desktopPort(ports.info(0)) &&
            arcIdentity(st->edid, st->edidLen);
    };
    int rc = connected() ? dp0SameMonitor(st) : ENODEV;
    volatile uint8_t *dp = nullptr;
    auto *map = !rc ? mapPhys(st->hardware().dpBase, kDpPhysSize, &dp) : nullptr;
    if (!rc && !map) rc = ENOMEM;
    unsigned cur = 0, peak = 0;
    uint8_t reply[11] = {};
    const unsigned value = set ? unsigned(level) : 0;
    if (map) {
        KernMmioCtx ctx{dp};
        MmioOps io{&ctx, kernRd32, kernWr32, kernDelayUs};
        auto readLevel = [&]() -> int {
            if (!connected()) return ENODEV;
            uint8_t msg[] = {0x51, 0x82, 1, 0x10, 0xac};
            if (dpAuxTransfer(io, kAuxI2cWr, 0x37, msg, sizeof(msg), true)) return EIO;
            IOSleep(50);
            if (!connected()) return ENODEV;
            if (dpAuxTransfer(io, kAuxI2cRd, 0x37, reply, sizeof(reply), true)) return EIO;
            if (!parseLuminance(reply, sizeof(reply), cur, peak)) return EIO;
            return 0;
        };
        rc = readLevel();
        if (!rc && peak != 100) rc = ENOTSUP;
        if (!rc && set && value > peak) rc = EINVAL;
        if (!rc && set && value != cur) {
            uint8_t msg[] = {0x51, 0x84, 3, 0x10, uint8_t(value >> 8), uint8_t(value), 0};
            msg[6] = ddcXor(0x6e, msg, 6);
            if (!connected() || dp0SameMonitor(st)) rc = ENODEV;
            else if (dpAuxTransfer(io, kAuxI2cWr, 0x37, msg, sizeof(msg), true)) rc = EIO;
            else {
                IOSleep(100);
                rc = readLevel();
                if (!rc && (cur != value || peak != 100)) rc = EIO;
            }
        }
        map->release();
    }
    if (!rc) level = int(cur);
    IOLockUnlock(st->lock);
    return rc;
}
#endif

constexpr uint32_t cursorSpace = (1600u << 16) | 2560u;

// SFA14-11 has one Type-C retimer (DP0). DP2 is wired straight to the CS5263.
// Its four QMP lanes [3,2,1,0] use normal orientation. ACPI routes GPIO126 to GPU0.
struct Connectors : x1e_typec_dp::DpConnectors {
    static constexpr uint32_t hdmi = 2;
    static constexpr uint64_t hpdBase = 0x0f100000ULL + 126 * 0x1000;
    int lastSample = -1;

    void pan(uint32_t port, uint32_t word, bool restarting = false, uint64_t until = 0) {
        if (port == 0) update(port, word, restarting, until);
    }

    // Called under the same battery work-loop lock as PAN. Ignore transient HPD pulses.
    void sample(uint32_t io) {
        const int level = io == 0xffffffffu ? -1 : int(io & 1u);
        if (level >= 0 && level == lastSample)
            update(hdmi, x1e_typec_dp::packFixedDp(level != 0));
        lastSample = level;
    }

    int hpd() const {
        const auto port = info(hdmi);
        return port.valid ? int(port.hpd) : -1;
    }
};

#ifdef KERNEL
// Read the four DP2 branch clocks after release. Neither a low HPD nor a
// stopped link says whether the soldered converter has lost its 5 V supply.
static inline int hdmiClocks() {
    using namespace x1e_typec_dp;
    volatile uint8_t *base = nullptr;
    IOMemoryMap *map = mapPhys(kGccPhysBase, kGccPhysSize, &base);
    if (!map) return -1;
    const bool accessible = !(mmioRd32(base, kGccDispAhbCbcr) & kClkOffBit);
    map->release();
    if (!accessible) return -1;
    map = mapPhys(kDispCcPhysBase, kDispCcPhysSize, &base);
    if (!map) return -1;
    int running = 0;
    if (mmioRd32(base, kDispCcMdssGdscr) & kGdscPwrOnBit) {
        const DpHardware &hw = kDpPorts[Connectors::hdmi];
        const uint32_t clocks[] = {hw.auxCbcr, hw.linkCbcr, hw.intfCbcr, hw.pixelCbcr};
        for (unsigned i = 0; i < 4; ++i)
            if (!(mmioRd32(base, clocks[i]) & kClkOffBit)) running |= 1 << i;
    }
    map->release();
    return running;
}
#endif

// Mirror the active 16:10 viewport, not the full 3600x2250 allocation.
// Both mixers consume equal halves and paint the margins using the black border.
constexpr uint32_t fit(uint32_t w, uint32_t h) {
    return x1e_typec_dp::externalMode(w, h) ? h * 8 / 5 : 0;
}

inline void resizeMirror(volatile uint32_t *mdp, uint32_t options, uint32_t w, uint32_t h) {
    using namespace x1e_typec_dp;
    if ((options & 0x7fffffffu) != (kDesktopOptions | kMirOptDualFetch)) return;
    const uint32_t mixer = mdp[(kMdpLm2 + kLmOutSize) / 4u];
    const uint32_t width = (mixer & 0xffffu) * 2u;
    const uint32_t height = mixer >> 16;
    const uint32_t fitted = fit(width, height);
    if (!fitted) return;
    for (unsigned i = 0; i < 2; ++i)
        dpuMirrorRect(mdp, i ? kMdpVig3 : kMdpVig2, (h << 16) | (w / 2u), (h << 16) | w,
                      i * (w / 2u), (height << 16) | (fitted / 2u), (width - fitted) / 2u + i * (fitted / 2u));
    dpuMirrorSyncFetch(mdp, options);
}
}
