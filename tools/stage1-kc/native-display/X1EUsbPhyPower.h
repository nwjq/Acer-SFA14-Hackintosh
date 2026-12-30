// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// Firmware starts the SuperSpeed half of all three USB-C PHYs and leaves the PLLs running with nothing plugged in. Stop
// the ones without a device and start them again when one arrives. The order and the registers are those of Linux
// phy-qcom-qmp-combo.c (usb_power_off, usb_power_on): the PHY keeps its settings, so starting it needs no tables. Only
// lane B loses its own in a sleep without the core supply. The firmware gives both lanes the same ones, and lane A keeps them.
// USB 2 runs through another PHY. A device that comes up there first tries SuperSpeed again on the port reset.

// Kernel: the next sleep leaves the buses and the core supply on for whoever asks. Bit 0 is the wireless card's.
enum : uint32_t { kKeepForUsbC = 1u << 1, kKeepForVideo = 1u << 2, kKeepForDisplay = 1u << 3 };
extern "C" void x1e_sleep_keep_buses(uint32_t who, bool keep);
// Kernel: whether a USB keyboard or mouse may end a sleep with the lid down too.
extern "C" void x1e_sleep_usb_wake_lid_closed(bool allowed);

namespace x1e_usb_phy {
constexpr uint32_t kPcs = 0x1400, kReset = 0x00, kStatus = 0x14, kPower = 0x40, kStart = 0x44; // PCS, layout v6 n4
constexpr uint32_t kNotReady = 1u << 6, kSerdesAndPcs = 3u;
constexpr unsigned kPartnerDfp = 1; // UCSI connector partner type: the other side is the host or a plain charger
constexpr uint32_t kLanes = x1e_typec_dp::kQmpComTypecCtrl, kLanesByUs = 2u, kLanesSwapped = 3u;
constexpr uint32_t kLaneA = 0x400, kLaneB = 0xa00; // transmitter and receiver

struct Port {
    x1e_adsp_pas::Window regs{};
    bool off = false, bad = false;
    bool known = false, swapped = false; // whether the lanes are set for a plug that is in the other way round
    bool display = false; // a display has had the lanes since the last start
};
static Port gPorts[x1e_typec_dp::kPortCount];
static int gEnabled = -1;
static bool gAsleep = false;
static uint32_t gAfterSleep = 0; // the ports to start again

static bool needed(const x1e_batt::UcsiSession &ucsi, unsigned port)
{
    // Without a settled state of the connectors keep everything on.
    if (ucsi.step != x1e_batt::UcsiSession::Idle || !ucsi.numConn) return true;
#if X1E_POWER_LAB
    if (gX1ELabSockets & (1u << port)) return true; // as if something were plugged in
#endif
    if (port >= ucsi.numConn) return false; // no connector, the display half works on its own
    // A display counts even if the connector status lags behind the alternate mode.
    const auto *pan = x1eTypecState();
    if (pan && pan->ports[port].valid && pan->ports[port].mux >= 2u) return true;
    return ucsi.conn[port].connected && ucsi.conn[port].partnerType != kPartnerDfp;
}

// A display keeps the lanes until its service lets go of the port, a second or two after the cable is out.
static bool usedByDisplay(unsigned port)
{
    const auto *link = __atomic_load_n(&x1e_typec_dp::gDp0State, __ATOMIC_ACQUIRE);
    return link && link->portIndex == port && (link->pipeActive || link->route.saved || link->retimerSaved);
}

static bool map(unsigned index)
{
    Port &port = gPorts[index];
    return port.regs.va || port.regs.open(x1e_typec_dp::kDpPorts[index].phyBase, x1e_typec_dp::kQmpPhysSize);
}

// Whether the lanes have to change for the plug. The ADSP reports which way round it is, together with the use of the lanes.
// DisplayPort without USB 3 is left alone, that path sets the lanes itself.
static bool turn(unsigned index)
{
    const auto *pan = x1eTypecState();
    if (!pan || !pan->ports[index].valid || (pan->ports[index].mux != 1u && pan->ports[index].mux != 3u) || !map(index)) return false;
    bool reversed = pan->ports[index].orientation == 1u;
#if X1E_POWER_LAB
    if (gX1ELabSockets & (0x10u << index)) reversed = !reversed; // as if the plug were turned round
#endif
    Port &port = gPorts[index];
    if (!port.known) { // the firmware sets them for what was plugged in at power-on
        port.known = true;
        port.swapped = (port.regs.rd32(kLanes) & kLanesSwapped) == kLanesSwapped;
    }
    return port.swapped != reversed;
}

static void set(unsigned index, bool on)
{
    Port &port = gPorts[index];
    if (port.bad || port.off == !on || !map(index)) return;
    auto rd = [&](uint32_t offset) { return port.regs.rd32(kPcs + offset); };
    auto wr = [&](uint32_t offset, uint32_t value) { port.regs.wr32(kPcs + offset, value); (void)rd(offset); };
    auto ready = [&] {
        for (unsigned waited = 0; rd(kStatus) & kNotReady; waited += 20u) {
            if (waited >= 10000u) return false;
            IODelay(20);
        }
        return true;
    };
    if (!on) {
        // Only stop what the firmware left running and ready. After a display it need not be either.
        if (!port.display && ((rd(kStart) & kSerdesAndPcs) != kSerdesAndPcs || !ready())) { port.bad = true; return; }
        wr(kReset, rd(kReset) | 1u);
        wr(kStart, rd(kStart) & ~kSerdesAndPcs);
        wr(kPower, rd(kPower) & ~1u);
    } else {
        if (turn(index)) {
            port.swapped = !port.swapped;
            port.regs.wr32(kLanes, port.swapped ? kLanesSwapped : kLanesByUs);
            (void)port.regs.rd32(kLanes);
        }
        if (x1e_typec_dp::gRetimerPower) x1e_typec_dp::gRetimerPower(index, true); // sets its lanes to match
        wr(kPower, rd(kPower) | 1u);
        for (uint32_t a = kLaneA, b = kLaneB; a < kLaneB; a += 4u, b += 4u) {
            const uint32_t value = port.regs.rd32(a);
            if (port.regs.rd32(b) != value) port.regs.wr32(b, value);
        }
        wr(kReset, rd(kReset) & ~1u);
        wr(kStart, rd(kStart) | kSerdesAndPcs);
        port.bad = !ready();
        port.display = false;
    }
    port.off = !on;
    if (!on && x1e_typec_dp::gRetimerPower) x1e_typec_dp::gRetimerPower(index, false);
    IOLog("[x1e-power] USB-C %u SuperSpeed PHY %s%s%s\n", index, on ? "on" : "off", on && port.swapped ? ", plug reversed" : "",
          port.bad ? ", not ready" : "");
}

static void update(const x1e_batt::UcsiSession &ucsi)
{
    if (gEnabled < 0) {
        uint32_t enabled = 1;
        PE_parse_boot_argn("x1e-usb-phy-off", &enabled, sizeof(enabled));
        gEnabled = enabled != 0;
    }
    if (gAsleep) return;
    // A change being read must not switch a port that stays as it was.
    if (ucsi.active() || ucsi.notified) {
        if (ucsi.notified) {
            for (unsigned i = 0; i < x1e_typec_dp::kPortCount && i < ucsi.numConn; ++i) set(i, true);
            x1e_sleep_keep_buses(kKeepForUsbC, true);
        }
        return;
    }
    bool used = false;
    for (unsigned i = 0; i < x1e_typec_dp::kPortCount; ++i) {
        const bool display = usedByDisplay(i);
        gPorts[i].display |= display;
        if (display && i >= ucsi.numConn) continue; // the wired port has no use for this half, which the display has stopped
        const bool on = !gEnabled || display || needed(ucsi, i);
        if (on && !gPorts[i].off && turn(i)) set(i, false); // started before it was known which way round the plug is
        set(i, on);
        used |= !gPorts[i].off;
    }
    x1e_sleep_keep_buses(kKeepForUsbC, used); // sleep() looks closer
}

// Whether the controller behind the port has a SuperSpeed device, on the second of its root ports.
static bool superSpeed(unsigned index)
{
    static constexpr uint64_t controllers[x1e_typec_dp::kPortCount] = {0x0a600000ULL, 0x0a800000ULL, 0x0a000000ULL};
    static x1e_adsp_pas::Window regs[x1e_typec_dp::kPortCount];
    return !(regs[index].va || regs[index].open(controllers[index], 0x1000)) || (regs[index].rd32(0x430) & 1u);
}

#if X1E_POWER_LAB
// Whether a SuperSpeed link lives through a sleep without the core supply: what its PHY forgets, and with bit 9 of the
// sockets knob also writes it back.
static void labLink(unsigned index, bool after)
{
    constexpr uint32_t first = 0x400u, words = 0x500u;
    static uint32_t *kept;
    static x1e_adsp_pas::Window host[x1e_typec_dp::kPortCount];
    if (!kept) kept = static_cast<uint32_t *>(IOMallocZero(sizeof(uint32_t) * words * x1e_typec_dp::kPortCount));
    if (!kept || !map(index) || !host[index].open(index == 0 ? 0x0a600000ULL : index == 1 ? 0x0a800000ULL : 0x0a000000ULL, 0x1000)) return;
    uint32_t *was = kept + words * index, changed = 0;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t at = first + 4u * i, now = gPorts[index].regs.rd32(at);
        if (!after) was[i] = now;
        if (now == was[i]) continue;
        if (++changed <= 48u) IOLog("[x1e-lab] USB-C %u PHY %#x is %#x, was %#x\n", index, at, now, was[i]);
        if ((gX1ELabSockets & 0x200u) && at < 0x1400u) gPorts[index].regs.wr32(at, was[i]);
    }
    IOLog("[x1e-lab] USB-C %u %s the sleep: %u PHY registers changed, ports %#x %#x\n", index, after ? "after" : "before", changed,
          host[index].rd32(0x420), host[index].rd32(0x430));
}
#endif

// Just before a sleep, when the displays have let go of the ports. What is left then does not need this PHY, unless it is a
// SuperSpeed device: USB 2 has its own one, which gets through a sleep without the core supply, as the controllers do. So
// the port can sleep like an empty one. Only a SuperSpeed device, which would be cut off, keeps the supply on.
static void sleep()
{
    if (gEnabled < 0) return;
    gAsleep = true;
    gAfterSleep = 0;
    bool used = false;
    for (unsigned i = 0; i < x1e_typec_dp::kPortCount; ++i) {
        if (gPorts[i].off) continue;
        if (gEnabled && !usedByDisplay(i) && !superSpeed(i)) set(i, false);
#if X1E_POWER_LAB
        if (!gPorts[i].off && (gX1ELabSockets & 0x100u)) { labLink(i, false); continue; }
#endif
        if (gPorts[i].off) gAfterSleep |= 1u << i;
        else used = true;
    }
    x1e_sleep_keep_buses(kKeepForUsbC, used);
}

// Before the controllers go on and a display is connected again.
static void wake()
{
#if X1E_POWER_LAB
    if (gAsleep && (gX1ELabSockets & 0x100u))
        for (unsigned i = 0; i < x1e_typec_dp::kPortCount; ++i)
            if (!gPorts[i].off && !(gAfterSleep & (1u << i))) labLink(i, true);
#endif
    for (unsigned i = 0; i < x1e_typec_dp::kPortCount; ++i)
        if (gAfterSleep & (1u << i)) set(i, true);
    gAfterSleep = 0;
    gAsleep = false;
}
} // namespace x1e_usb_phy
