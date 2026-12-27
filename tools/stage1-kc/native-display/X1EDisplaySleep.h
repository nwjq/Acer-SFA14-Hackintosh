// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// The display's clocks and registers over a sleep in which the chip turns its core supply off. The firmware set most of them
// up and this driver could not do that again, so keep them and write them back in the order in which Linux starts the block
// (dispcc-x1e80100.c, gdsc.c, clk-rcg2.c, dpu_kms.c): PLL, power domain, clocks, registers. The panel is off all the while,
// and turning it on trains its link anew.
#include <IOKit/IOService.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOLib.h>

class X1EDisplaySleep : public IOService {
    OSDeclareDefaultStructors(X1EDisplaySleep)

    static constexpr uint64_t kPhys = 0x0AE00000ULL;
    static constexpr uint32_t kBytes = 0x110000u;
    static constexpr uint32_t kMdp = 0x1000u, kDp = 0xA0000u, kVbif = 0xB0000u, kPhy = 0xC5000u, kCc = 0x100000u;
    static constexpr uint32_t kCtl = kMdp + 0x15000u, kIntf = kMdp + 0x39000u;
    static constexpr uint32_t kGdsc = kCc + 0x9000u, kOn = 1u << 31;
    // The panel's PHY, by the names of phy-qcom-edp.c.
    static constexpr uint32_t kPhyLane[] = { kPhy + 0x200u, kPhy + 0x600u }, kPhyDp = kPhy + 0xA00u;
    static constexpr uint32_t kPhyBias = kPhy + 0xDCu, kPhyRun = kPhy + 0x118u, kPhyPowered = kPhy + 0x1D0u, kPhyLocked = kPhy + 0x1F8u;
    static constexpr uint32_t kPhyCfg = kPhyDp + 0x10u, kPhyLanes = kPhyDp + 0x14u, kPhyPower = kPhyDp + 0x1Cu, kPhyMode = kPhyDp + 0x20u,
                              kPhyStatus = kPhyDp + 0xE0u, kLaneHighZ = 0x58u;
    struct Span { uint32_t at, words, count, step; };
    // What Linux reads for a snapshot (dpu_9_2_x1e80100.h). Some registers in between reset the machine when read.
    static constexpr Span kSpans[] = {
        { 0x0u, 88, 1, 0 }, { kMdp, 224, 1, 0 }, { kMdp + 0x3FCu, 38, 1, 0 },
        { kMdp + 0x4000u, 209, 4, 0x2000 }, { kMdp + 0x4A00u, 64, 4, 0x2000 }, { kMdp + 0x5A00u, 64, 4, 0x2000 }, // VIG, scaler, matrix
        { kMdp + 0x24000u, 209, 6, 0x2000 },                                                                  // DMA
        { kMdp + 0x44000u, 200, 6, 0x1000 }, { kMdp + 0x54000u, 1536, 2, 0x2000 },                            // mixers, colour
        { kMdp + 0x4E000u, 2, 3, 0x1000 }, { kMdp + 0x690E0u, 8, 6, 0x1000 }, { kVbif, 1053, 1, 0 },
        { kIntf, 160, 1, 0 }, { kCtl, 164, 6, 0x1000 },
        { kDp, 128, 1, 0 }, { kDp + 0x200u, 128, 1, 0 }, { kDp + 0x400u, 384, 1, 0 }, { kDp + 0x1000u, 256, 1, 0 },
    };
    static constexpr Span kPhySpans[] = { { kPhy, 114, 1, 0 }, { kPhy + 0x200u, 59, 1, 0 }, { kPhy + 0x600u, 59, 1, 0 }, { kPhy + 0xA00u, 103, 1, 0 } };
    static constexpr Span kClockSpans[] = { { kCc, 16, 1, 0 }, { kCc + 0x8000u, 192, 1, 0 }, { kGdsc, 1, 1, 0 }, { kCc + 0xC000u, 4, 1, 0 },
                                            { kCc + 0xE000u, 32, 1, 0 }, { kCc + 0xF000u, 2, 1, 0 } };
    // Clock generators with a command register at 0, the source at 4 and M, N, D behind it. The last two run from the PHY.
    static constexpr uint32_t kSources[] = { 0xE03C, 0xE05C, 0x82EC, 0x80DC, 0x80F4, 0x82D4, 0x82B8, 0x82A0 };
    static constexpr uint32_t kPhySources = 2u;
    // MDP, colour tables, vsync, the four of the panel's DisplayPort controller and, last, register access.
    static constexpr uint32_t kRunning[] = { 0x800C, 0x8018, 0x8024, 0x8094, 0x8098, 0x809C, 0x80A0, 0x80A8 };

    static constexpr uint64_t kGccPage = 0x00127000ULL; // GCC_DISP_HF_AXI_CLK at 0xC, the way to memory

    IOMemoryMap *map_, *gccMap_;
    volatile uint32_t *axi_;
    volatile uint32_t *regs_;
    uint32_t *kept_;
    uint32_t words_;
    bool saved_;

    struct { uint32_t written, phy, phyUs[3], pllUs, domainUs, offUs, badSource, badClock; const char *stuck; } found;
    uint32_t rd(uint32_t at) const { const uint32_t v = regs_[at / 4u]; __asm__ volatile("dsb sy" ::: "memory"); return v; }
    void wr(uint32_t at, uint32_t v) const { regs_[at / 4u] = v; __asm__ volatile("dsb sy" ::: "memory"); }

    template <class F> static void walk(const Span *span, uint32_t n, uint32_t &index, F &&f)
    {
        for (; n; --n, ++span)
            for (uint32_t c = 0; c < span->count; ++c)
                for (uint32_t w = 0; w < span->words; ++w) f(span->at + c * span->step + w * 4u, index++);
    }
    template <class F> static void all(F &&f)
    {
        uint32_t index = 0;
        walk(kClockSpans, sizeof(kClockSpans) / sizeof(Span), index, f);
        walk(kPhySpans, sizeof(kPhySpans) / sizeof(Span), index, f);
        walk(kSpans, sizeof(kSpans) / sizeof(Span), index, f);
    }
    uint32_t was(uint32_t at) const
    {
        uint32_t index = 0, value = 0;
        auto look = [&](uint32_t reg, uint32_t i) { if (reg == at) value = kept_[i]; };
        walk(kClockSpans, sizeof(kClockSpans) / sizeof(Span), index, look);
        walk(kPhySpans, sizeof(kPhySpans) / sizeof(Span), index, look);
        return value;
    }
    template <class F> static uint32_t wait(uint32_t limitUs, F &&done)
    {
        uint32_t us = 0;
        for (; !done() && us < limitUs; ++us) IODelay(1);
        return us;
    }

    void setAxi(bool on) const
    {
        *axi_ = on ? *axi_ | 1u : *axi_ & ~1u;
        __asm__ volatile("dsb sy" ::: "memory");
        IODelay(2);
    }

    // Registers that report or start something, not settings.
    static bool transient(uint32_t at)
    {
        if (at >= kMdp && at < kMdp + 0x30u) {
            const uint32_t reg = at - kMdp;
            return reg == 0x0Cu || reg == 0x14u || reg == 0x18u || reg == 0x20u || reg == 0x24u || reg == 0x2Cu;
        }
        if (at >= kCtl && at < kCtl + 0x6000u) {
            const uint32_t reg = (at - kCtl) & 0xFFFu;
            return reg == 0x18u || reg == 0x1Cu || reg == 0x30u || reg == 0xD0u || (reg >= 0x100u && reg <= 0x128u) || (reg >= 0x13Cu && reg <= 0x150u);
        }
        if (at >= kDp && at < kDp + 0x2000u) {
            const uint32_t reg = at - kDp;
            return reg == 0x10u || reg == 0x204u || reg == 0x208u || reg == 0x234u || reg == 0x238u || reg == 0x404u;
        }
        return false;
    }

    bool startPll()
    {
        static constexpr uint8_t kSettings[] = { 0x10, 0x14, 0x20, 0x24, 0x28, 0x18, 0x1C, 0x2C, 0x30, 0x34, 0x38 };
        for (uint32_t reg : kSettings) wr(kCc + reg, was(kCc + reg));
        wr(kCc, rd(kCc) & ~1u);      // output off
        wr(kCc + 4u, 0u);            // standby
        wr(kCc, rd(kCc) | 4u);       // out of reset
        wr(kCc + 4u, 1u);            // run
        found.pllUs = wait(1500u, [&] { return (rd(kCc) & kOn) != 0u; });
        if (!(rd(kCc) & kOn)) return false;
        wr(kCc, rd(kCc) | 1u);
        return true;
    }

    bool setSource(uint32_t cmd)
    {
        bool same = true;
        for (uint32_t reg = 4u; reg <= 0x10u; reg += 4u) same = same && rd(kCc + cmd + reg) == was(kCc + cmd + reg);
        if (same) return true;
        for (uint32_t reg = 8u; reg <= 0x10u; reg += 4u)
            if (was(kCc + cmd + 4u) & 0x3000u) wr(kCc + cmd + reg, was(kCc + cmd + reg)); // M, N, D
        wr(kCc + cmd + 4u, was(kCc + cmd + 4u));
        wr(kCc + cmd, rd(kCc + cmd) | 1u);
        wait(500u, [&] { return !(rd(kCc + cmd) & 1u); });
        return !(rd(kCc + cmd) & 1u);
    }

    // Power, settings, PLL, lanes. What the firmware chose for this panel (rate, drive levels, AUX timing) is in the kept values.
    bool startPhy(uint32_t index)
    {
        uint32_t differ = 0;
        const uint32_t first = index;
        walk(kPhySpans, sizeof(kPhySpans) / sizeof(Span), index, [&](uint32_t at, uint32_t i) { differ += rd(at) != kept_[i]; });
        found.phy = differ;
        if (!differ) return true;
        wr(kPhyPower, 0x65u); // main, AUX channel and PLL on, clamped
        wr(kPhyBias, 0x1Fu);
        wr(kPhyPower, 0x02u);
        IODelay(100);
        wr(kPhyPower, was(kPhyPower));
        wr(kPhyMode, was(kPhyMode));
        found.phyUs[0] = wait(1000u, [&] { return (rd(kPhyPowered) & 0x80u) != 0u; });
        if (!(rd(kPhyPowered) & 0x80u)) return false;
        index = first;
        walk(kPhySpans, sizeof(kPhySpans) / sizeof(Span), index, [&](uint32_t at, uint32_t i) {
            if (at == kPhyRun || at == kPhyCfg || at == kPhyLanes || at >= kPhyStatus) return;
            if (rd(at) != kept_[i]) wr(at, kept_[i]);
        });
        static constexpr uint8_t kStart[] = { 1, 5, 1, 9 };
        for (uint32_t step : kStart) wr(kPhyCfg, step);
        wr(kPhyRun, 0x20u);
        found.phyUs[1] = wait(10000u, [&] { return (rd(kPhyLocked) & 1u) != 0u; });
        if (!(rd(kPhyLocked) & 1u)) return false;
        wr(kPhyCfg, 0x19u);
        for (uint32_t lane : kPhyLane) {
            wr(lane + kLaneHighZ, 0x1Fu);
            wr(lane + kLaneHighZ, was(lane + kLaneHighZ));
        }
        wr(kPhyLanes, was(kPhyLanes));
        wr(kPhyCfg, 0x18u);
        IODelay(150);
        wr(kPhyCfg, 0x19u);
        found.phyUs[2] = wait(10000u, [&] { return (rd(kPhyStatus) & 2u) != 0u; });
        return (rd(kPhyStatus) & 2u) != 0u;
    }

    void setClocks(uint32_t from, uint32_t to)
    {
        for (uint32_t reg = from; reg <= to; reg += 4u) {
            uint32_t want = was(kCc + reg);
            // The external connectors' clocks come from a PHY that is not running now. Their service makes the link again.
            if (reg >= 0x8040u && reg <= 0x8090u) want &= ~1u;
            const uint32_t now = rd(kCc + reg);
            if (!((want ^ now) & ~kOn)) continue;
            wr(kCc + reg, want & ~kOn);
            if (!(want & 1u) || (want & kOn)) continue;
            wait(200u, [&] { return !(rd(kCc + reg) & kOn); });
            if (rd(kCc + reg) & kOn) found.badClock = reg;
        }
    }

public:
    static X1EDisplaySleep *create(IOService *display);
    IOReturn callPlatformFunction(const OSSymbol *name, bool block, void *a, void *b, void *c, void *d) override;

    void save()
    {
        if ((rd(kGdsc) & 1u) || (rd(kCc + 0x80A8u) & kOn)) return; // nothing there to read
        all([this](uint32_t at, uint32_t i) { kept_[i] = rd(at); });
        saved_ = true;
        // Stop it in order, as Linux does for a dark screen.
        for (uint32_t reg : kRunning) wr(kCc + reg, rd(kCc + reg) & ~1u);
        setAxi(false);
        wr(kGdsc, rd(kGdsc) | 1u);
        found.offUs = wait(1500u, [&] { return !(rd(kGdsc) & kOn); });
    }

    // False: the display is without a clock or power, and whoever reads its registers next stops the machine.
    bool restore()
    {
        if (!saved_) return true;
        saved_ = false;
        const uint32_t offUs = found.offUs;
        found = {};
        found.offUs = offUs;
        auto stuck = [this](const char *what) { found.stuck = what; return false; };
        if (!startPll()) return stuck("PLL");
        wr(kCc + 0xF004u, was(kCc + 0xF004u));
        for (uint32_t i = 0; i < 3u; ++i)
            if (!setSource(kSources[i])) found.badSource = kSources[i];
        wr(kGdsc, was(kGdsc) & ~(kOn | 1u));
        found.domainUs = wait(1500u, [&] { return (rd(kGdsc) & kOn) != 0u; });
        if (!(rd(kGdsc) & kOn)) return stuck("power domain");
        for (uint32_t i = 3; i < sizeof(kSources) / sizeof(uint32_t) - kPhySources; ++i)
            if (!setSource(kSources[i])) found.badSource = kSources[i];
        setClocks(0x80A8u, 0x80A8u); // registers
        setAxi(true);
        setClocks(0xE054u, 0xE058u);
        setClocks(0xE074u, 0xE074u);
        setClocks(0x8004u, 0x8090u);
        setClocks(0x80A0u, 0x80A0u);
        setClocks(0xC004u, 0xC00Cu);
        if (found.badSource || found.badClock) return stuck("clock");
        uint32_t index = 0;
        walk(kClockSpans, sizeof(kClockSpans) / sizeof(Span), index, [](uint32_t, uint32_t) {});
        const bool phy = startPhy(index);
        walk(kPhySpans, sizeof(kPhySpans) / sizeof(Span), index, [](uint32_t, uint32_t) {});
        for (uint32_t i = sizeof(kSources) / sizeof(uint32_t) - kPhySources; phy && i < sizeof(kSources) / sizeof(uint32_t); ++i)
            if (!setSource(kSources[i])) found.badSource = kSources[i];
        if (phy && !found.badSource) setClocks(0x8094u, 0x809Cu);
        const bool link = phy && !found.badSource && !found.badClock;
        walk(kSpans, sizeof(kSpans) / sizeof(Span), index, [&](uint32_t at, uint32_t i) {
            if (transient(at) || (at >= kDp + 0x400u && at < kDp + 0x2000u && !link)) return;
            uint32_t want = kept_[i];
            if (at >= kDp + 0x20u && at < kDp + 0x30u) want &= 0x24924924u; // which interrupts are wanted
            if (rd(at) == want) return;
            wr(at, want);
            ++found.written;
        });
        // Every block keeps a second set of its registers, and what was written reaches it at the first frame only when it is
        // named here. Without the merge block the panel gets the left mixer's lines for both of its halves and runs dry.
        wr(kCtl + 0x100u, rd(kCtl + 0xE4u));                         // merge
        wr(kCtl + 0x110u, rd(kCtl + 0xF4u));                         // interface
        wr(kCtl + 0x13Cu, 1u << 4); wr(kCtl + 0x140u, 1u << 4);      // colour matrices
        wr(kCtl + 0x18u, 0x7u | (3u << 6) | (3u << 11) | (1u << 17) | (1u << 23) | (1u << 29) | (1u << 31));
        return link || stuck(phy ? "link clock" : "PHY");
    }
    void report(bool ok) const
    {
        IOLog("[x1e-dpu] display %s after the sleep: PLL %u us, domain off %u on %u us, PHY %u words %u/%u/%u us, %u registers%s%s %x/%x\n",
              ok ? "back" : "LOST", found.pllUs, found.offUs, found.domainUs, found.phy, found.phyUs[0], found.phyUs[1], found.phyUs[2],
              found.written, found.stuck ? ", stuck at the " : "", found.stuck ? found.stuck : "", found.badSource, found.badClock);
    }
};
OSDefineMetaClassAndStructors(X1EDisplaySleep, IOService)

X1EDisplaySleep *X1EDisplaySleep::create(IOService *display)
{
    auto *service = new X1EDisplaySleep;
    if (!service || !service->init()) { OSSafeReleaseNULL(service); return nullptr; }
    uint32_t words = 0;
    all([&words](uint32_t, uint32_t) { ++words; });
    service->words_ = words;
    service->kept_ = static_cast<uint32_t *>(IOMallocZero(words * sizeof(uint32_t)));
    if (IODeviceMemory *memory = IODeviceMemory::withRange(kPhys, kBytes)) {
        service->map_ = memory->map(kIOMapAnywhere | kIOMapInhibitCache);
        memory->release();
    }
    if (IODeviceMemory *memory = IODeviceMemory::withRange(kGccPage, 0x1000u)) {
        service->gccMap_ = memory->map(kIOMapAnywhere | kIOMapInhibitCache);
        memory->release();
    }
    if (!service->kept_ || !service->map_ || !service->gccMap_ || !service->attach(display)) return nullptr;
    service->regs_ = reinterpret_cast<volatile uint32_t *>(service->map_->getVirtualAddress());
    service->axi_ = reinterpret_cast<volatile uint32_t *>(service->gccMap_->getVirtualAddress() + 0xCu);
    service->setProperty("IOPlatformQuiesceAction", 78000, 32);
    service->setProperty("IOPlatformActiveAction", 78000, 32);
    service->registerService();
    return service;
}

IOReturn X1EDisplaySleep::callPlatformFunction(const OSSymbol *name, bool block, void *a, void *b, void *c, void *d)
{
    if (name && name->isEqualTo("IOPlatformQuiesceAction")) { save(); return kIOReturnSuccess; }
    if (name && name->isEqualTo("IOPlatformActiveAction")) {
        const bool ok = restore();
        report(ok);
        if (!ok) panic("the display did not come back from the sleep");
        return kIOReturnSuccess;
    }
    return IOService::callPlatformFunction(name, block, a, b, c, d);
}

