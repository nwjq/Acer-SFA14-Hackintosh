// SPDX-License-Identifier: BSD-2-Clause-Patent
// The SuperSpeed PHYs of the USB-C ports in a sleep: which ports get through it without the core supply.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include "../stage1-kc/native-display/X1EUcsi.h"
#define IOLog(...) ((void)0)
static void IODelay(unsigned) {}
static bool PE_parse_boot_argn(const char *, void *, int) { return false; }

namespace x1e_typec_dp {
constexpr unsigned kPortCount = 3;
constexpr uint32_t kQmpComTypecCtrl = 0x10, kQmpPhysSize = 0x3000;
struct { uint64_t phyBase; } constexpr kDpPorts[kPortCount] = {{0xfd5000}, {0xfda000}, {0xfdf000}};
struct Dp0State { uint32_t portIndex = 0; bool pipeActive = false, retimerSaved = false; struct { bool saved = false; } route; };
static Dp0State *gDp0State;
static unsigned retimerOn = 1;
static void retimer(uint32_t port, bool on) { if (port == 0) retimerOn = on; }
static void (*gRetimerPower)(uint32_t, bool) = retimer;
}
static std::map<uint64_t, uint32_t> reg;
namespace x1e_adsp_pas {
struct Window {
    uint64_t base = 0;
    volatile uint8_t *va = nullptr;
    bool open(uint64_t phys, uint64_t) { static uint8_t any; base = phys; va = &any; return true; }
    uint32_t rd32(uint64_t off) const {
        // A PHY is ready while it is started.
        if (off == 0x1414) return (reg[base + 0x1444] & 3u) == 3u ? 0u : 0x40u;
        return reg[base + off];
    }
    void wr32(uint64_t off, uint32_t value) const { reg[base + off] = value; }
};
}
struct Pan { struct { bool valid; uint8_t orientation, mux; } ports[3]; } pan = {};
static Pan *x1eTypecState() { return &pan; }
static uint32_t kept;
extern "C" void x1e_sleep_keep_buses(uint32_t who, bool keep) { kept = keep ? kept | who : kept & ~who; }
#include "../stage1-kc/native-display/X1EUsbPhyPower.h"

using namespace x1e_usb_phy;
static x1e_batt::UcsiSession ucsi{};
static x1e_typec_dp::Dp0State dp;
constexpr uint64_t kSuper[] = {0x0a600430, 0x0a800430, 0x0a000430};
static bool runs(unsigned port) { return (reg[x1e_typec_dp::kDpPorts[port].phyBase + 0x1444] & 3u) == 3u; }

int main()
{
    for (auto &port : x1e_typec_dp::kDpPorts) reg[port.phyBase + 0x1444] = 3, reg[port.phyBase + 0x1440] = 1;
    x1e_typec_dp::gDp0State = &dp;
    sleep(); // before anything is known about the connectors
    assert(!kept && runs(0));
    wake();
    ucsi.step = x1e_batt::UcsiSession::Idle;
    ucsi.numConn = 2;
    auto night = [&](uint32_t want, bool first, bool second) {
        update(ucsi);
        const bool before[] = {runs(0), runs(1), runs(2)};
        sleep();
        assert(kept == want && runs(0) == first && runs(1) == second && !runs(2));
        assert(x1e_typec_dp::retimerOn == first);
        ucsi.notified = true; // whatever comes in now has to wait
        update(ucsi);
        ucsi.notified = false;
        update(ucsi);
        assert(kept == want && runs(0) == first && runs(1) == second);
        wake();
        for (unsigned i = 0; i < 3; ++i) assert(runs(i) == before[i]);
        update(ucsi);
        for (unsigned i = 0; i < 3; ++i) assert(runs(i) == before[i]);
    };
    night(0, false, false); // nothing plugged in
    ucsi.conn[1].connected = true;
    ucsi.conn[1].partnerType = kPartnerDfp;
    night(0, false, false); // a charger
    ucsi.conn[1].partnerType = 2;
    night(0, false, false); // a USB 2 device
    assert(kept == kKeepForUsbC && runs(1)); // awake it may still turn out to be a faster one
    reg[kSuper[1]] = 1;
    night(kKeepForUsbC, false, true); // a USB 3 device
    reg[kSuper[1]] = 0;
    ucsi.conn[1] = {};

    ucsi.conn[0].connected = true;
    pan.ports[0] = {true, 0, 2};
    update(ucsi);
    dp.pipeActive = dp.route.saved = dp.retimerSaved = true;
    update(ucsi);
    dp = {}; // a display, which has let go of the port
    night(0, false, false);
    dp.route.saved = true; // it could not
    night(kKeepForUsbC, true, false);
    dp = {};
    reg[kSuper[0]] = 1; // a dock with a display and USB 3
    night(kKeepForUsbC, true, false);
    puts("usb phy ok");
}
