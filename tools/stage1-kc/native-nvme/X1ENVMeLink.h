/* SPDX-License-Identifier: BSD-2-Clause-Patent
 *
 * X1ENVMeLink.h — the SSD's PCIe 6a link around the platform's sleep.
 * With the buses and the memory off nothing answers the SSD. When it leaves its low-power link state by itself then, the
 * link breaks. So the link is shut down like before a power cut, and the SSD and the PHY are held in reset for the sleep.
 * After it the port is reset too, since it does not train again otherwise, and gets back what the firmware had set up. The
 * PHY keeps its own set-up through this one of its resets.
 * The port runs on the PHY's clock: whoever reads it while that clock is off hangs. Its clock is switched before the PHY.
 * Written from the PCIe specification (r4.0 5.3.3.2.1, 6.6.1, 7.5.3) and the register names and order in Linux's
 * pcie-qcom.c, pcie-designware.h, phy-qcom-qmp-pcie.c and gcc-x1e80100.c.
 */
#pragma once

class X1ENVMeLink {
public:
    // The port's wrapper registers, its address windows, the PHY's status, their clock and resets, the SSD's reset pin.
    bool open(const Mapping &root, const Mapping &card, uint32_t resetPin)
    {
        root_ = &root;
        card_ = &card;
        kept_ = static_cast<Kept *>(IOMallocZero(sizeof(Kept)));
        return kept_ && port_.map_io(0x01bf8000ULL, 0x3000) && windows_.map_io(0x70001000ULL, 0x1000) && phy_.map_io(0x01bfc000ULL, 0x4000) &&
               clocks_.map_io(0x00131000ULL, 0x1000) && resets_.map_io(0x001ac000ULL, 0x1000) &&
               pin_.map_io(0x0f100000ULL + resetPin * 0x1000ULL, 0x1000);
    }

    // With interrupts masked and every other core off.
    void down()
    {
        save();
        stop();
        off_ = true;
    }
    // Takes some milliseconds. Training goes on by itself.
    void up()
    {
        clocks_.w32(kPortReset, 1);
        resets_.w32(kLinkDownReset, 1);
        IODelay(1000);
        clocks_.w32(kPortReset, 0);
        resets_.w32(kLinkDownReset, 0);
        IODelay(1000);
        changes_ = 0;
        restoreWrapper();
        restorePhy();
        resets_.w32(kPhyReset, 0);
        for (phyWait_ = 0; phyWait_ < 1000 && (phy_.r32(kPhyStatus) & kPhyBusy); ++phyWait_) IODelay(10);
        if (phyWait_ == 1000) return;       // without its clock the port must not be touched. It stays on the other one.
        clocks_.w32(kPipeSource, clocks_.r32(kPipeSource) & ~3u);
        IODelay(10);
        restorePort();
        IODelay(200);               // the reference clock has to run for 100 us before the SSD leaves reset
        pin_.w32(4, 2);
        port_.w32(kLtssm, port_.r32(kLtssm) | kTrain);
    }

    // Until the SSD answers, then as it was. pause(ms) waits. False: it does not answer, and may be asked again.
    template<class Pause> bool finish(Pause pause)
    {
        if (!off_) return true;
        IOLog("[x1e-nvme] link off in state %#x after %u0 us, back with PHY %#x after %u0 us, %u words written, %u of the PHY's lost\n", state_,
              l2Wait_, phy_.r32(kPhyStatus), phyWait_, changes_, phyLost_);
        for (unsigned attempt = 0; attempt < 3; ++attempt) {
            for (waited_ = 0; waited_ < 1500; ++waited_) {
                if ((root_->r32(kLinkStatus) & kLinkActive) && card_->r32(0) == id_) {
                    restoreCard();
                    off_ = false;
                    return true;
                }
                pause(1);
            }
            IOLog("[x1e-nvme] no link, LTSSM=%#x, PHY %#x after %u0 us, starting over\n", port_.r32(kLtssm), phy_.r32(kPhyStatus), phyWait_);
            stop();
            pause(2);
            up();
        }
        return false;
    }
    uint32_t waited() const { return waited_; }
    uint32_t status() const { return root_->r32(kLinkStatus) >> 16; }

private:
    static constexpr uint32_t kLtssm = 0x1b0, kTrain = 1u << 8, kStates = 0x3f, kL2 = 0x15, kLastDetect = 6;     // wrapper
    static constexpr uint32_t kPhyControl = 0x40, kPhyOff = 1;
    static constexpr uint32_t kLinkStatus = 0x80, kLinkActive = 1u << 29, kSpeed = 0x80c, kChangeSpeed = 1u << 17;  // port
    static constexpr uint32_t kUnlock = 0x8bc, kGen3 = 0x890, kGen3Rate = 3u << 24, kEqualize = 0x8a8, kFeedback = 0x8ac;
    static constexpr uint32_t kRequest = 0xf44, kPmeTurnOff = 1u << 4;
    static constexpr uint32_t kPhyStatus = 0x1214, kPhyBusy = 1u << 7;
    static constexpr uint32_t kPortReset = 0x000, kPipeSource = 0x088, kLinkDownReset = 0x14, kPhyReset = 0x20;     // clocks, resets
    static constexpr unsigned kWrapperWords = 0x3000 / 4, kPortWords = 0xf00 / 4, kWindowWords = 0x600 / 4, kCardWords = 16;
    struct Word { uint32_t at, value; };
    struct Kept {
        uint32_t wrapper[kWrapperWords], port[kPortWords], window[kWindowWords], phy[0x4000 / 4], equalize[2], feedback[2];
        Word card[kCardWords];
    };

    void stop()
    {
        root_->w32(kRequest, kPmeTurnOff);
        for (l2Wait_ = 0; l2Wait_ < 1000; ++l2Wait_) {
            state_ = port_.r32(kLtssm) & kStates;
            if (state_ == kL2 || state_ <= kLastDetect) break;
            IODelay(10);
        }
        IODelay(1);
        pin_.w32(4, 0);
        port_.w32(kLtssm, port_.r32(kLtssm) & ~kTrain);
        port_.w32(kPhyControl, port_.r32(kPhyControl) | kPhyOff);
        clocks_.w32(kPipeSource, (clocks_.r32(kPipeSource) & ~3u) | 2);
        IODelay(10);
        resets_.w32(kPhyReset, 1);
        IODelay(200);
    }

    static bool wrapperRange(unsigned at) { return at < 0x800 || (at >= 0x1000 && at < 0x1040) || (at >= 0x2c00 && at < 0x2e00); }
    void save()
    {
        for (unsigned at = 0; at < 0x3000; at += 4) if (wrapperRange(at)) kept_->wrapper[at / 4] = port_.r32(at);
        for (unsigned at = 0; at < 0x4000; at += 4) kept_->phy[at / 4] = phy_.r32(at);
        for (unsigned at = 0; at < 0xf00; at += 4) kept_->port[at / 4] = root_->r32(at);
        for (unsigned at = 0; at < 0x600; at += 4) kept_->window[at / 4] = windows_.r32(at);
        const uint32_t gen3 = root_->r32(kGen3);
        for (uint32_t rate = 0; rate < 2; ++rate) {
            root_->w32(kGen3, (gen3 & ~kGen3Rate) | rate << 24);
            kept_->equalize[rate] = root_->r32(kEqualize);
            kept_->feedback[rate] = root_->r32(kFeedback);
        }
        root_->w32(kGen3, gen3);
        saveCard();
    }
    void restorePhy()
    {
        phyLost_ = 0;
        for (unsigned at = 0x1000; at < 0x1600; at += 4) phyLost_ += phy_.r32(at) != kept_->phy[at / 4];
        if (phyLost_ < 100) return;         // what it measures itself differs each time
        for (unsigned at = 0; at < 0x4000; at += 4) if (phy_.r32(at) != kept_->phy[at / 4]) phy_.w32(at, kept_->phy[at / 4]);
    }
    void restoreWrapper()
    {
        port_.w32(0x1000, kept_->wrapper[0x1000 / 4]);      // a root port, before anything else
        for (unsigned at = 0; at < 0x3000; at += 4) {
            if (!wrapperRange(at) || at == 0x24 || at == 0x28 || at == kLtssm || (at >= 0x224 && at < 0x22c) || at == 0x230) continue;
            const uint32_t was = kept_->wrapper[at / 4], now = port_.r32(at);
            if (was == now) continue;
            ++changes_;
            port_.w32(at, was);
        }
    }
    // Status bits are cleared by writing 1, so those halves stay 0. The words of the debug and credit counters are left alone.
    void restorePort()
    {
        const uint32_t lock = kept_->port[kUnlock / 4];
        root_->w32(kUnlock, lock | 1);
        for (uint32_t rate = 0; rate < 2; ++rate) {
            root_->w32(kGen3, (kept_->port[kGen3 / 4] & ~kGen3Rate) | rate << 24);
            root_->w32(kEqualize, kept_->equalize[rate]);
            root_->w32(kFeedback, kept_->feedback[rate]);
        }
        for (unsigned at = 0; at < 0xf00; at += 4) {
            const uint32_t was = kept_->port[at / 4], now = root_->r32(at);
            if (was == now || at == kUnlock) continue;
            ++changes_;
            const bool halfStatus = at == 0x04 || at == 0x1c || at == 0x78 || at == 0x80 || at == 0x88 || at == 0xa0;
            const bool onlyStatus = at == 0x90 || at == 0x104 || at == 0x110 || at == 0x130 || at == 0x174 || at == 0x190 ||
                                    (at >= 0x33c && at < 0x360) || (at >= 0x728 && at < 0x73c);
            if (!onlyStatus) root_->w32(at, halfStatus ? was & 0xffff : was);
        }
        root_->w32(kSpeed, kept_->port[kSpeed / 4] | kChangeSpeed);     // past the 2.5 GT/s every link starts with
        root_->w32(kUnlock, lock);
        for (unsigned at = 0; at < 0x600; at += 4) {
            const uint32_t was = kept_->window[at / 4], now = windows_.r32(at);
            if (was == now) continue;
            ++changes_;
            if ((at & 0xff) != 4) windows_.w32(at, was);
        }
        for (unsigned at = 4; at < 0x600; at += 0x100) windows_.w32(at, kept_->window[at / 4]);     // turns the window on
    }
    void keep(uint32_t at, uint32_t mask = ~0u)
    {
        if (at && count_ < kCardWords) kept_->card[count_++] = {at, card_->r32(at) & mask};
    }
    uint32_t capability(uint8_t want) const
    {
        uint32_t at = card_->r32(0x34) & 0xfc;
        for (int n = 0; at && (card_->r32(at) & 0xff) != want; ++n) at = n < 48 ? (card_->r32(at) >> 8) & 0xfc : 0;
        return at;
    }
    uint32_t extended(uint16_t want) const
    {
        uint32_t at = 0x100;
        for (int n = 0; at && (card_->r32(at) & 0xffff) != want; ++n) at = n < 48 ? (card_->r32(at) >> 20) & 0xffc : 0;
        return at;
    }
    // In the order they go back: what may be used first, and the link's own power saving last. Status halves stay 0.
    void saveCard()
    {
        count_ = 0;
        id_ = card_->r32(0);
        const uint32_t express = capability(0x10), msi = capability(0x05), ltr = extended(0x18), sub = extended(0x1e);
        if (express) { keep(express + 0x08, 0xffff); keep(express + 0x28, 0xffff); }    // Device Control 1 and 2
        if (ltr) keep(ltr + 4);
        if (sub) { keep(sub + 0x0c); keep(sub + 0x08); }
        if (msi) { for (uint32_t at = 4; at <= 0x10; at += 4) keep(msi + at); keep(msi); }
        keep(0x10); keep(0x14); keep(0x04, 0xffff);
        if (express) keep(express + 0x10, 0xffff);                                      // Link Control
    }
    void restoreCard() const
    {
        for (unsigned i = 0; i < count_; ++i) card_->w32(kept_->card[i].at, kept_->card[i].value);
    }

    const Mapping *root_ = nullptr, *card_ = nullptr;
    Mapping port_, windows_, phy_, clocks_, resets_, pin_;
    Kept *kept_ = nullptr;
    unsigned changes_ = 0, count_ = 0;
    uint32_t id_ = 0, waited_ = 0, phyWait_ = 0, phyLost_ = 0, l2Wait_ = 0, state_ = 0;
    bool off_ = false;
};
